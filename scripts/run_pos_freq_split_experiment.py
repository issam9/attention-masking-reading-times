#!/usr/bin/env python3
"""
Standalone POS x Frequency (rare_nouns, non_rare_nouns, rare_verbs, non_rare_verbs)
attention-masking experiment across all 18 scaling models on Natural Stories.

Extracts 4D-masked surprisals in parallel across available CUDA GPUs, runs held-out
Julia MixedModels evaluations, checks convergence, and synthesizes comparison tables
against unmasked, rare_words, nouns, and verbs from cross_model_heldout_synthesis_18models.csv.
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
logger = logging.getLogger("PosFreqSplit")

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

POS_FREQ_CONDITIONS = [
    "rare_nouns",
    "non_rare_nouns",
    "rare_verbs",
    "non_rare_verbs",
]

DEFAULT_JULIA = os.environ.get("JULIA_BIN") or shutil.which("julia") or "julia"


def build_condition_mask(df_story: pd.DataFrame, condition: str) -> np.ndarray:
    """Returns a boolean array over words in a story for a disjoint POS x Frequency cell."""
    is_noun = df_story["is_noun"].fillna(False).astype(bool).values
    is_verb = df_story["is_verb"].fillna(False).astype(bool).values
    is_rare = df_story["is_rare"].fillna(False).astype(bool).values

    if condition == "rare_nouns":
        return is_noun & is_rare
    if condition == "non_rare_nouns":
        return is_noun & (~is_rare)
    if condition == "rare_verbs":
        return is_verb & is_rare
    if condition == "non_rare_verbs":
        return is_verb & (~is_rare)
    raise ValueError(f"Unsupported condition: {condition}")


def extract_model_pos_freq(
    model_id: str,
    df_features: pd.DataFrame,
    output_dir: str,
    device_str: str,
) -> Tuple[str, str]:
    """Extracts the 4 POS x Frequency masked surprisal columns for one model."""
    os.makedirs(output_dir, exist_ok=True)
    model_slug = get_model_slug(model_id)
    surp_path = os.path.join(output_dir, f"surprisals_pos_freq_{model_slug}.csv")
    ppl_path = os.path.join(output_dir, f"ppl_pos_freq_{model_slug}.csv")

    if os.path.exists(surp_path) and os.path.exists(ppl_path):
        df_chk = pd.read_csv(surp_path)
        expected_cols = {f"surprisal_{c}" for c in POS_FREQ_CONDITIONS}
        if len(df_chk) == len(df_features) and expected_cols.issubset(df_chk.columns) and not df_chk[list(expected_cols)].isna().any().any():
            logger.info(f"[{model_slug}] Valid cached extraction found. Skipping.")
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

    for cond in POS_FREQ_CONDITIONS:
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
            mask_arr = build_condition_mask(grp, cond)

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
        raise ValueError(f"[{model_slug}] NaN values detected in extracted surprisals!")

    base_df.to_csv(surp_path, index=False)
    pd.DataFrame(ppl_records).to_csv(ppl_path, index=False)
    logger.info(f"[{model_slug}] Completed 4 conditions in {time.time() - t0:.1f}s -> {surp_path}")

    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return surp_path, ppl_path


def run_gpu_worker(gpu_id: int, model_ids: List[str], features_file: str, output_dir: str) -> None:
    df_features = pd.read_csv(features_file)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    for m in model_ids:
        extract_model_pos_freq(m, df_features, output_dir, device_str)


def _is_extraction_cached(model_id: str, output_dir: str, expected_rows: int) -> bool:
    slug = get_model_slug(model_id)
    surp_path = os.path.join(output_dir, f"surprisals_pos_freq_{slug}.csv")
    ppl_path = os.path.join(output_dir, f"ppl_pos_freq_{slug}.csv")
    if not (os.path.exists(surp_path) and os.path.exists(ppl_path)):
        return False
    df_chk = pd.read_csv(surp_path)
    expected_cols = {f"surprisal_{c}" for c in POS_FREQ_CONDITIONS}
    return len(df_chk) == expected_rows and expected_cols.issubset(df_chk.columns) and not df_chk[list(expected_cols)].isna().any().any()


def launch_parallel_gpu_extraction(features_file: str, output_dir: str, num_gpus: int) -> None:
    expected_rows = len(pd.read_csv(features_file))
    pending = [m for m in reversed(ALL_SCALING_MODELS) if not _is_extraction_cached(m, output_dir, expected_rows)]
    if not pending:
        logger.info("All 18 model extractions already cached. Proceeding to LMM evaluation.")
        return

    n_gpus = min(num_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    if n_gpus <= 1:
        run_gpu_worker(0, pending, features_file, output_dir)
        return

    shards: List[List[str]] = [[] for _ in range(n_gpus)]
    for idx, m in enumerate(pending):
        shards[idx % n_gpus].append(m)

    logger.info(f"Distributing {len(pending)} pending models across {n_gpus} GPUs...")
    procs = []
    for gpu_id, shard in enumerate(shards):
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
    surp_path = os.path.join(output_dir, f"surprisals_pos_freq_{model_slug}.csv")
    lmm_dir = os.path.join(output_dir, "lmm_results")
    os.makedirs(lmm_dir, exist_ok=True)
    subset_id = os.path.splitext(os.path.basename(rts_file))[0]
    surp_id = f"surprisals_pos_freq_{model_slug}"
    eval_path = os.path.join(lmm_dir, f"eval_{surp_id}_on_{subset_id}.csv")

    if os.path.exists(eval_path):
        df_existing = pd.read_csv(eval_path)
        expected = {f"surprisal_{c}" for c in POS_FREQ_CONDITIONS}
        if expected.issubset(set(df_existing["metric_tested"])):
            return {"model_slug": model_slug, "eval_path": eval_path}

    metrics_arg = ",".join(f"surprisal_{c}" for c in POS_FREQ_CONDITIONS)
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
        ppl_path = os.path.join(output_dir, f"ppl_pos_freq_{model_slug}.csv")
        eval_path = os.path.join(lmm_dir, f"eval_surprisals_pos_freq_{model_slug}_on_{subset_id}.csv")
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

    df_split = pd.DataFrame(records)
    split_csv = os.path.join(output_dir, "pos_freq_split_18models.csv")
    df_split.to_csv(split_csv, index=False)

    # Wide comparison alongside rare_words, nouns, common_nouns, proper_nouns, verbs
    piv_new = df_split.pivot(index="model", columns="condition", values="diff_vs_unmasked")
    piv_ref = df_ref.pivot(index="model", columns="condition", values="diff_vs_unmasked")

    model_order = [get_model_slug(m) for m in ALL_SCALING_MODELS]
    summary = pd.DataFrame({
        "unmasked_dll": unmasked_map.loc[model_order, "unmasked_dll"],
        "rare_words": piv_ref.loc[model_order, "rare_words"],
        "nouns": piv_ref.loc[model_order, "nouns"],
        "rare_nouns": piv_new.loc[model_order, "rare_nouns"],
        "non_rare_nouns": piv_new.loc[model_order, "non_rare_nouns"],
        "common_nouns": piv_ref.loc[model_order, "common_nouns"],
        "proper_nouns": piv_ref.loc[model_order, "proper_nouns"],
        "verbs": piv_ref.loc[model_order, "verbs"],
        "rare_verbs": piv_new.loc[model_order, "rare_verbs"],
        "non_rare_verbs": piv_new.loc[model_order, "non_rare_verbs"],
    }, index=model_order)
    summary.index.name = "model"

    summary_csv = os.path.join(output_dir, "pos_freq_split_summary_table.csv")
    summary.to_csv(summary_csv)

    print("\n=== 18-MODEL POS x FREQUENCY SPLIT SUMMARY (diff_vs_unmasked) ===")
    print(summary.round(2).to_string())

    print("\n=== CONDITION AGGREGATES ACROSS 18 MODELS ===")
    for col in ["rare_words", "nouns", "rare_nouns", "non_rare_nouns", "verbs", "rare_verbs", "non_rare_verbs"]:
        vals = summary[col]
        print(
            f"{col:15s} | mean={vals.mean():+6.2f} | sd={vals.std():5.2f} | "
            f"pos={(vals > 0).sum():2d}/18 | large12_mean={vals.iloc[[2,3,8,9,10,11,12,13,14,15,16,17]].mean():+6.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run POS x Frequency split masking analysis across all 18 models.")
    parser.add_argument("--features-file", default="data/naturalstories/word_features.csv")
    parser.add_argument("--rts-file", default="data/naturalstories/processed_subsets/natural_stories_heldout.csv")
    parser.add_argument("--heldout-synthesis", default="output/heldout/cross_model_heldout_synthesis_18models.csv")
    parser.add_argument("--output-dir", default="output/pos_freq_split")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--lmm-workers", type=int, default=12)
    parser.add_argument("--openblas-threads", type=int, default=4)
    parser.add_argument("--julia-bin", default=DEFAULT_JULIA)
    parser.add_argument("--julia-script", default="scripts/run_lmm.jl")
    parser.add_argument("--worker-gpu", type=int, default=None, help="Internal worker flag")
    parser.add_argument("--worker-models", nargs="+", default=None, help="Internal worker flag")
    args = parser.parse_args()

    if args.worker_gpu is not None:
        run_gpu_worker(args.worker_gpu, args.worker_models or [], args.features_file, args.output_dir)
        return

    t0 = time.time()
    launch_parallel_gpu_extraction(args.features_file, args.output_dir, args.num_gpus)
    logger.info(f"All 18 surprisal extractions finished in {(time.time() - t0) / 60:.2f} min.")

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

