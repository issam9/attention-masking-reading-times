#!/usr/bin/env python3
"""
Compound Categories Experiment across all 18 models.

Evaluates 7 disjoint / near-disjoint union conditions spanning two lattices:
  - Lattice A (Rare Words, Prepositions, Determiners):
      det_prep, rare_prep, rare_det, rare_det_prep
  - Lattice B (Prepositions, Adjectives, Determiners):
      prep_adj, det_adj, det_prep, det_prep_adj (= pos_top3)

Extracts 4D-masked surprisals across isolated CUDA GPUs, runs parallel Julia MixedModels
on the held-out Natural Stories split, verifies convergence, and outputs full summary
and additivity analysis tables under output/compound/.
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import get_model_slug, load_model_and_tokenizer, tokenize_story_words
from src.models.attention_masking import compute_story_surprisal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CompoundExp")

ALL_SCALING_MODELS = [
    "openai-community/gpt2",
    "openai-community/gpt2-medium",
    "openai-community/gpt2-large",
    "openai-community/gpt2-xl",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1.4b",
    "EleutherAI/pythia-2.8b",
    "EleutherAI/pythia-6.9b",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Base",
    "Qwen/Qwen3-8B-Base",
]

COMPOUND_SPECS: Dict[str, Tuple[str, ...]] = {
    "prep_adj": ("prepositions", "adjectives"),
    "det_adj": ("determiners", "adjectives"),
    "det_prep": ("determiners", "prepositions"),
    "det_prep_adj": ("determiners", "prepositions", "adjectives"),
    "rare_prep": ("rare_words", "prepositions"),
    "rare_det": ("rare_words", "determiners"),
    "rare_det_prep": ("rare_words", "determiners", "prepositions"),
}

COMPOUND_CONDITIONS = list(COMPOUND_SPECS.keys())

EXPECTED_COUNTS = {
    "prep_adj": 1758,
    "det_adj": 2148,
    "det_prep": 2264,
    "det_prep_adj": 3085,
    "rare_prep": 2988,
    "rare_det": 3380,
    "rare_det_prep": 4315,
}

CONSTITUENT_COL = {
    "rare_words": "is_rare",
    "prepositions": "is_preposition",
    "adjectives": "is_adjective",
    "determiners": "is_determiner",
}

DEFAULT_JULIA = os.environ.get("JULIA_BIN") or shutil.which("julia") or "julia"


def build_compound_mask(df_slice: pd.DataFrame, condition: str) -> np.ndarray:
    """Builds the union boolean word mask for a compound condition."""
    if condition not in COMPOUND_SPECS:
        raise ValueError(f"Unsupported compound condition: {condition}")
    mask = np.zeros(len(df_slice), dtype=bool)
    for part in COMPOUND_SPECS[condition]:
        col = CONSTITUENT_COL[part]
        mask |= df_slice[col].fillna(False).astype(bool).values
    return mask


def verify_masks(features_file: str) -> None:
    """Validates compound word counts across Natural Stories without allocating GPUs."""
    df_features = pd.read_csv(features_file)
    total_words = len(df_features)
    logger.info(f"Verifying 7 compound condition masks on {features_file} ({total_words} words):")
    for cond in COMPOUND_CONDITIONS:
        mask = build_compound_mask(df_features, cond)
        cnt = int(mask.sum())
        pct = 100.0 * cnt / total_words
        expected = EXPECTED_COUNTS[cond]
        status = "OK" if cnt == expected else f"MISMATCH (expected {expected})"
        logger.info(f"  {cond:14s} = {' + '.join(COMPOUND_SPECS[cond]):42s} | count={cnt:4d} ({pct:5.2f}%) | {status}")
        if cnt != expected:
            raise ValueError(f"Mask count mismatch for {cond}: got {cnt}, expected {expected}")
    logger.info("All 7 compound condition masks matched expected word counts cleanly.")


def _is_extraction_cached(model_id: str, output_dir: str, expected_rows: int) -> bool:
    slug = get_model_slug(model_id)
    surp_path = os.path.join(output_dir, f"surprisals_compound_{slug}.csv")
    ppl_path = os.path.join(output_dir, f"ppl_compound_{slug}.csv")
    if not (os.path.exists(surp_path) and os.path.exists(ppl_path)):
        return False
    df_chk = pd.read_csv(surp_path)
    expected_cols = {f"surprisal_{c}" for c in COMPOUND_CONDITIONS}
    return (
        len(df_chk) == expected_rows
        and expected_cols.issubset(df_chk.columns)
        and not df_chk[list(expected_cols)].isna().any().any()
    )


def extract_model_compounds(
    model_id: str,
    df_features: pd.DataFrame,
    output_dir: str,
    device_str: str,
) -> Tuple[str, str]:
    """Extracts 4D-masked surprisals for all 7 compound conditions for a single model."""
    os.makedirs(output_dir, exist_ok=True)
    model_slug = get_model_slug(model_id)
    surp_path = os.path.join(output_dir, f"surprisals_compound_{model_slug}.csv")
    ppl_path = os.path.join(output_dir, f"ppl_compound_{model_slug}.csv")

    if _is_extraction_cached(model_id, output_dir, len(df_features)):
        logger.info(f"[{model_slug}] Valid cached compound extraction found. Skipping.")
        return surp_path, ppl_path

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    logger.info(f"[{model_slug}] Loading {model_id} onto {device}...")
    model, tokenizer = load_model_and_tokenizer(model_id, device)

    story_groups = {
        sid: grp.sort_values("wordnum").reset_index(drop=True)
        for sid, grp in df_features.groupby("story_id")
    }
    tokenized_cache = {
        sid: tokenize_story_words(tokenizer, grp["word"].astype(str).tolist())
        for sid, grp in story_groups.items()
    }

    base_df = df_features[["story_id", "wordnum", "word"]].sort_values(["story_id", "wordnum"]).reset_index(drop=True)
    keys = list(zip(base_df["story_id"], base_df["wordnum"]))
    ppl_records = []

    for cond in COMPOUND_CONDITIONS:
        total_words_masked = 0
        total_words_processed = 0
        total_lex_tokens_masked = 0
        total_lex_tokens = 0
        total_token_bits = 0.0
        total_tokens_count = 0
        word_surprisals: Dict[Tuple[int, int], float] = {}

        for sid, grp in story_groups.items():
            words = grp["word"].astype(str).tolist()
            wordnums = grp["wordnum"].tolist()
            pretok = tokenized_cache[sid]
            _, _, lex_spans = pretok
            lex_counts = np.array([e - s for s, e in lex_spans], dtype=int)
            mask_arr = build_compound_mask(grp, cond)

            total_words_masked += int(mask_arr.sum())
            total_words_processed += len(words)
            total_lex_tokens_masked += int(lex_counts[mask_arr].sum())
            total_lex_tokens += int(lex_counts.sum())

            story_records, story_bits, story_tokens = compute_story_surprisal(
                model=model,
                tokenizer=tokenizer,
                story_words=words,
                story_wordnums=wordnums,
                masked_words_mask=mask_arr,
                device=device,
                pretokenized=pretok,
            )
            total_token_bits += story_bits
            total_tokens_count += story_tokens
            for rec in story_records:
                word_surprisals[(sid, rec["wordnum"])] = rec["surprisal"]

        col_name = f"surprisal_{cond}"
        base_df[col_name] = [word_surprisals[k] for k in keys]
        ppl = 2.0 ** (total_token_bits / max(1, total_tokens_count))
        ppl_records.append({
            "model": model_slug,
            "condition": cond,
            "metric_col": col_name,
            "words_masked": total_words_masked,
            "pct_masked": (total_words_masked / max(1, total_words_processed)) * 100.0,
            "tokens_masked": total_lex_tokens_masked,
            "pct_tokens_masked": (total_lex_tokens_masked / max(1, total_lex_tokens)) * 100.0,
            "perplexity": ppl,
            "mean_surprisal": float(np.mean(list(word_surprisals.values()))),
        })

    if base_df.isna().any().any():
        raise ValueError(f"[{model_slug}] NaN values detected in extracted compound surprisals!")

    base_df.to_csv(surp_path, index=False)
    pd.DataFrame(ppl_records).to_csv(ppl_path, index=False)
    logger.info(f"[{model_slug}] Completed 7 compound conditions in {time.time() - t0:.1f}s -> {surp_path}")

    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return surp_path, ppl_path


def run_gpu_worker(model_ids: List[str], features_file: str, output_dir: str) -> None:
    df_features = pd.read_csv(features_file)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    for m in model_ids:
        extract_model_compounds(m, df_features, output_dir, device_str)


def launch_parallel_gpu_extraction(features_file: str, output_dir: str, num_gpus: int) -> None:
    expected_rows = len(pd.read_csv(features_file))
    pending = [m for m in reversed(ALL_SCALING_MODELS) if not _is_extraction_cached(m, output_dir, expected_rows)]
    if not pending:
        logger.info("All 18 compound extractions already cached. Proceeding to LMM evaluation.")
        return

    n_gpus = min(num_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    if n_gpus <= 1:
        run_gpu_worker(pending, features_file, output_dir)
        return

    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    gpu_ids = visible[:n_gpus] if visible else [str(i) for i in range(n_gpus)]

    shards: List[List[str]] = [[] for _ in range(len(gpu_ids))]
    for idx, m in enumerate(pending):
        shards[idx % len(gpu_ids)].append(m)

    logger.info(f"Distributing {len(pending)} pending models across isolated GPUs {gpu_ids}...")
    procs = []
    for gpu_id, shard in zip(gpu_ids, shards):
        if not shard:
            continue
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker-gpu", str(gpu_id),
            "--worker-models", *shard,
            "--features-file", features_file,
            "--output-dir", output_dir,
        ]
        procs.append((gpu_id, subprocess.Popen(cmd, env=env)))

    for gpu_id, proc in procs:
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"GPU worker {gpu_id} failed with exit code {ret}")


def run_single_model_lmm(
    model_slug: str,
    rts_file: str,
    output_dir: str,
    julia_bin: str,
    julia_script: str,
    openblas_threads: int,
) -> Dict[str, str]:
    surp_path = os.path.join(output_dir, f"surprisals_compound_{model_slug}.csv")
    lmm_dir = os.path.join(output_dir, "lmm_results")
    os.makedirs(lmm_dir, exist_ok=True)
    subset_id = os.path.splitext(os.path.basename(rts_file))[0]
    surp_id = f"surprisals_compound_{model_slug}"
    eval_path = os.path.join(lmm_dir, f"eval_{surp_id}_on_{subset_id}.csv")

    if os.path.exists(eval_path):
        df_existing = pd.read_csv(eval_path)
        expected = {f"surprisal_{c}" for c in COMPOUND_CONDITIONS}
        if expected.issubset(set(df_existing["metric_tested"])):
            return {"model_slug": model_slug, "eval_path": eval_path}

    metrics_arg = ",".join(f"surprisal_{c}" for c in COMPOUND_CONDITIONS)
    cmd = [
        julia_bin, julia_script,
        "--cleaned-data", rts_file,
        "--surprisal-file", surp_path,
        "--output-dir", lmm_dir,
        "--metrics", metrics_arg,
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(openblas_threads)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        logger.error(f"[{model_slug}] LMM failed:\n{proc.stdout}")
        raise RuntimeError(f"Julia LMM failed for {model_slug}")

    logger.info(f"[{model_slug}] LMM completed in {time.time() - t0:.1f}s -> {eval_path}")
    return {"model_slug": model_slug, "eval_path": eval_path}


def synthesize_results(output_dir: str, heldout_synthesis_path: str, rts_file: str) -> None:
    df_ref = pd.read_csv(heldout_synthesis_path)
    subset_id = os.path.splitext(os.path.basename(rts_file))[0]
    lmm_dir = os.path.join(output_dir, "lmm_results")

    unmasked_map = (
        df_ref[["model", "unmasked_ppl", "unmasked_dll"]]
        .drop_duplicates("model")
        .set_index("model")
    )

    records = []
    for model_id in ALL_SCALING_MODELS:
        model_slug = get_model_slug(model_id)
        ppl_path = os.path.join(output_dir, f"ppl_compound_{model_slug}.csv")
        eval_path = os.path.join(lmm_dir, f"eval_surprisals_compound_{model_slug}_on_{subset_id}.csv")
        df_ppl = pd.read_csv(ppl_path)
        df_lmm = pd.read_csv(eval_path)

        if not bool(df_lmm["base_converged"].all()) or not bool(df_lmm["full_converged"].all()):
            logger.warning(f"[{model_slug}] Non-converged LMM rows detected in {eval_path}")

        merged = pd.merge(df_ppl, df_lmm, left_on="metric_col", right_on="metric_tested", how="inner")
        unm_ppl = float(unmasked_map.loc[model_slug, "unmasked_ppl"])
        unm_dll = float(unmasked_map.loc[model_slug, "unmasked_dll"])

        for _, r in merged.iterrows():
            records.append({
                "model": model_slug,
                "condition": r["condition"],
                "words_masked": int(r["words_masked"]),
                "pct_masked": float(r["pct_masked"]),
                "tokens_masked": int(r["tokens_masked"]),
                "pct_tokens_masked": float(r["pct_tokens_masked"]),
                "unmasked_ppl": unm_ppl,
                "target_ppl": float(r["perplexity"]),
                "ppl_ratio": float(r["perplexity"]) / unm_ppl,
                "unmasked_dll": unm_dll,
                "target_dll": float(r["delta_ll"]),
                "diff_vs_unmasked": float(r["delta_ll"]) - unm_dll,
                "improves_baseline": float(r["delta_ll"]) > unm_dll,
                "coef": float(r["coef"]),
                "se": float(r["se"]),
                "p_value": float(r["p_value"]),
                "base_converged": bool(r["base_converged"]),
                "full_converged": bool(r["full_converged"]),
            })

    df_comp = pd.DataFrame(records)
    comp_csv = os.path.join(output_dir, "compound_18models.csv")
    df_comp.to_csv(comp_csv, index=False)

    piv_new = df_comp.pivot(index="model", columns="condition", values="diff_vs_unmasked")
    piv_ppl = df_comp.pivot(index="model", columns="condition", values="ppl_ratio")
    piv_pct = df_comp.pivot(index="model", columns="condition", values="pct_masked")
    piv_ref = df_ref.pivot(index="model", columns="condition", values="diff_vs_unmasked")

    model_order = [get_model_slug(m) for m in ALL_SCALING_MODELS]
    singles = ["rare_words", "prepositions", "adjectives", "determiners"]
    summary = pd.DataFrame(index=model_order)
    summary["unmasked_dll"] = unmasked_map.loc[model_order, "unmasked_dll"]
    for s in singles:
        summary[s] = piv_ref.loc[model_order, s]
    for c in COMPOUND_CONDITIONS:
        summary[c] = piv_new.loc[model_order, c]
    summary.index.name = "model"

    summary_csv = os.path.join(output_dir, "compound_summary_table.csv")
    summary.to_csv(summary_csv)

    # Cross-check det_prep_adj against existing pos_top3 on the 7 newer models
    if "pos_top3" in piv_ref.columns:
        pos_models = piv_ref.index[piv_ref["pos_top3"].notna()].tolist()
        if pos_models:
            max_diff = float((piv_new.loc[pos_models, "det_prep_adj"] - piv_ref.loc[pos_models, "pos_top3"]).abs().max())
            logger.info(f"Sanity check max |det_prep_adj - pos_top3| across {len(pos_models)} models: {max_diff:.6f}")

    lattices = {
        "A_rare_prep_det": ["det_prep", "rare_prep", "rare_det", "rare_det_prep"],
        "B_prep_adj_det": ["prep_adj", "det_adj", "det_prep", "det_prep_adj"],
    }
    add_rows = []
    for lattice_name, conds in lattices.items():
        for c in conds:
            parts = COMPOUND_SPECS[c]
            for m in model_order:
                obs = float(piv_new.loc[m, c])
                single_vals = [float(piv_ref.loc[m, p]) for p in parts]
                best_single = max(single_vals)
                sum_singles = sum(single_vals)
                add_rows.append({
                    "lattice": lattice_name,
                    "model": m,
                    "compound": c,
                    "constituents": "+".join(parts),
                    "pct_masked": float(piv_pct.loc[m, c]),
                    "ppl_ratio": float(piv_ppl.loc[m, c]),
                    "observed_diff": obs,
                    "best_single_diff": best_single,
                    "gain_over_best_single": obs - best_single,
                    "beats_best_single": obs > best_single,
                    "sum_singles_diff": sum_singles,
                    "interaction_diff": obs - sum_singles,
                    "additivity_ratio": (obs / sum_singles) if abs(sum_singles) > 1e-6 else np.nan,
                })

    df_add = pd.DataFrame(add_rows)
    add_csv = os.path.join(output_dir, "compound_additivity_analysis.csv")
    df_add.to_csv(add_csv, index=False)

    print("\n=== 18-MODEL COMPOUNDING SUMMARY (diff_vs_unmasked) ===")
    print(summary.round(2).to_string())

    print("\n=== LATTICE A & B AGGREGATES (18 MODELS) ===")
    large12_idx = [2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    for lattice_name, conds in lattices.items():
        print(f"\n--- {lattice_name} ---")
        sub_l = df_add[df_add["lattice"] == lattice_name]
        for c in conds:
            sc = sub_l[sub_l["compound"] == c].set_index("model").loc[model_order]
            obs = sc["observed_diff"]
            gain = sc["gain_over_best_single"]
            inter = sc["interaction_diff"]
            print(
                f"{c:14s} ({sc['pct_masked'].mean():5.2f}%, {sc['ppl_ratio'].mean():.2f}x PPL) | "
                f"obs={obs.mean():+6.2f} (sd={obs.std():5.2f}, pos={(obs>0).sum():2d}/18, lg12={obs.iloc[large12_idx].mean():+6.2f}) | "
                f"vs_best={gain.mean():+5.2f} (beats={(gain>0).sum():2d}/18) | "
                f"sum={sc['sum_singles_diff'].mean():+6.2f} | inter={inter.mean():+6.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Run compound category masking analysis across all 18 models.")
    parser.add_argument("--features-file", default="data/naturalstories/word_features.csv")
    parser.add_argument("--rts-file", default="data/naturalstories/processed_subsets/natural_stories_heldout.csv")
    parser.add_argument("--heldout-synthesis", default="output/heldout/cross_model_heldout_synthesis_18models.csv")
    parser.add_argument("--output-dir", default="output/compound")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--lmm-workers", type=int, default=18)
    parser.add_argument("--openblas-threads", type=int, default=3)
    parser.add_argument("--julia-bin", default=DEFAULT_JULIA)
    parser.add_argument("--julia-script", default="scripts/run_lmm.jl")
    parser.add_argument("--verify-masks-only", action="store_true")
    parser.add_argument("--worker-gpu", type=int, default=None, help="Internal worker flag")
    parser.add_argument("--worker-models", nargs="+", default=None, help="Internal worker flag")
    args = parser.parse_args()

    if args.verify_masks_only:
        verify_masks(args.features_file)
        return

    if args.worker_gpu is not None:
        run_gpu_worker(args.worker_models or [], args.features_file, args.output_dir)
        return

    verify_masks(args.features_file)

    t0 = time.time()
    launch_parallel_gpu_extraction(args.features_file, args.output_dir, args.num_gpus)
    logger.info(f"All 18 compound surprisal extractions finished in {(time.time() - t0) / 60:.2f} min.")

    t1 = time.time()
    model_slugs = [get_model_slug(m) for m in ALL_SCALING_MODELS]
    logger.info(f"Running {len(model_slugs)} held-out Julia LMM jobs across {args.lmm_workers} workers...")
    with ProcessPoolExecutor(max_workers=args.lmm_workers) as pool:
        futures = [
            pool.submit(
                run_single_model_lmm,
                slug,
                args.rts_file,
                args.output_dir,
                args.julia_bin,
                args.julia_script,
                args.openblas_threads,
            )
            for slug in model_slugs
        ]
        for fut in futures:
            fut.result()
    logger.info(f"All 18 Julia LMM evaluations finished in {(time.time() - t1) / 60:.2f} min.")

    synthesize_results(args.output_dir, args.heldout_synthesis, args.rts_file)


if __name__ == "__main__":
    main()

