#!/usr/bin/env python3
"""
Parallel Julia LMM Runner.
Distributes evaluation of surprisal columns (unmasked baseline + linguistic masking conditions)
across N concurrent Julia processes, aggregates log-likelihood improvements, and compares
each masked condition directly against the unmasked baseline.
"""

import argparse
import logging
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ParallelLMM")

DEFAULT_JULIA = os.environ.get("JULIA_BIN") or shutil.which("julia") or "julia"


def run_worker_chunk(
    worker_id: int,
    julia_bin: str,
    julia_script: str,
    rts_file: str,
    surprisals_file: str,
    chunk_dir: str,
    metrics: List[str],
    openblas_threads: int = 3,
) -> Dict[str, Any]:
    os.makedirs(chunk_dir, exist_ok=True)
    subset_id = os.path.splitext(os.path.basename(rts_file))[0]
    surp_id = os.path.splitext(os.path.basename(surprisals_file))[0]
    eval_csv_path = os.path.join(chunk_dir, f"eval_{surp_id}_on_{subset_id}.csv")

    if os.path.exists(eval_csv_path):
        existing = set(pd.read_csv(eval_csv_path)["metric_tested"].tolist())
        if all(m in existing for m in metrics):
            return {"worker_id": worker_id, "status": "success", "eval_csv": eval_csv_path}

    cmd = [
        julia_bin, julia_script,
        "--cleaned-data", rts_file,
        "--surprisal-file", surprisals_file,
        "--output-dir", chunk_dir,
        "--metrics", ",".join(metrics),
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(openblas_threads)

    t0 = time.time()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        logger.error(f"[Worker {worker_id}] Failed:\n{proc.stdout}")
        return {"worker_id": worker_id, "status": "failed", "error": proc.stdout}

    logger.info(f"[Worker {worker_id}] Completed {len(metrics)} metrics in {time.time() - t0:.1f}s")
    return {"worker_id": worker_id, "status": "success", "eval_csv": eval_csv_path}


def evaluate_model_lmm(
    rts_file: str,
    surprisals_file: str,
    ppl_file: str,
    output_dir: str,
    num_workers: int = 8,
    threads_per_worker: int = 3,
    julia_bin: str = DEFAULT_JULIA,
    julia_script: str = "scripts/run_lmm.jl",
) -> pd.DataFrame:
    lmm_base_dir = os.path.join(output_dir, "lmm_results")
    os.makedirs(lmm_base_dir, exist_ok=True)

    df_header = pd.read_csv(surprisals_file, nrows=1)
    all_metrics = [
        c for c in df_header.columns
        if c.startswith("surprisal_") and not c.endswith("_ctrl")
    ]

    subset_id = os.path.splitext(os.path.basename(rts_file))[0]
    surp_id = os.path.splitext(os.path.basename(surprisals_file))[0]
    model_slug = surp_id.replace("all_surprisals_", "")

    n_workers = max(1, min(num_workers, len(all_metrics)))
    chunks = [all_metrics[i::n_workers] for i in range(n_workers)]

    logger.info(f"Evaluating {len(all_metrics)} metrics across {n_workers} Julia workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [
            pool.submit(
                run_worker_chunk, w_id, julia_bin, julia_script, rts_file, surprisals_file,
                os.path.join(lmm_base_dir, f"chunk_{w_id}"), chunk_metrics, threads_per_worker,
            )
            for w_id, chunk_metrics in enumerate(chunks) if chunk_metrics
        ]
        results = [f.result() for f in futures]

    for res in results:
        if res["status"] != "success":
            raise RuntimeError(f"Worker {res['worker_id']} failed.")

    df_lmm_all = pd.concat([pd.read_csv(r["eval_csv"]) for r in results], ignore_index=True)
    df_lmm_all = df_lmm_all.drop_duplicates(subset=["metric_tested"])
    agg_lmm_path = os.path.join(lmm_base_dir, f"eval_{surp_id}_on_{subset_id}.csv")
    df_lmm_all.to_csv(agg_lmm_path, index=False)

    df_ppl = pd.read_csv(ppl_file)
    df_ppl = df_ppl[df_ppl["group_type"].isin(["baseline", "target"])].copy()
    df_merged = pd.merge(df_ppl, df_lmm_all, left_on="metric_col", right_on="metric_tested", how="inner")

    base_row = df_merged.loc[df_merged["condition"] == "unmasked"].iloc[0]
    base_dll = float(base_row["delta_ll"])
    base_ppl = float(base_row["perplexity"])
    base_surp = float(base_row["mean_surprisal"])

    comparison_rows = []
    for _, t in df_merged[df_merged["condition"] != "unmasked"].iterrows():
        t_dll = float(t["delta_ll"])
        t_ppl = float(t["perplexity"])
        row = {
            "condition": str(t["condition"]),
            "words_masked": int(t["words_masked"]),
            "pct_masked": float(t["pct_masked"]),
            "tokens_masked": int(t["tokens_masked"]) if "tokens_masked" in t else 0,
            "pct_tokens_masked": float(t["pct_tokens_masked"]) if "pct_tokens_masked" in t else 0.0,
            "unmasked_ppl": base_ppl,
            "target_ppl": t_ppl,
            "ppl_ratio": t_ppl / max(1e-4, base_ppl),
            "unmasked_surprisal": base_surp,
            "target_surprisal": float(t["mean_surprisal"]),
            "unmasked_dll": base_dll,
            "target_dll": t_dll,
            "diff_vs_unmasked": t_dll - base_dll,
            "improves_baseline": bool(t_dll > base_dll),
            "coef": float(t["coef"]),
            "se": float(t["se"]),
            "p_value": float(t["p_value"]),
        }
        comparison_rows.append(row)

    df_comp = pd.DataFrame(comparison_rows).sort_values("diff_vs_unmasked", ascending=False).reset_index(drop=True)
    master_path = os.path.join(output_dir, f"master_comparison_{model_slug}_{subset_id}.csv")
    df_comp.to_csv(master_path, index=False)
    logger.info(f"Saved master comparison to {master_path} (Unmasked ΔLL={base_dll:.2f})")
    return df_comp


def main():
    parser = argparse.ArgumentParser(description="Parallel Julia MixedModels evaluator.")
    parser.add_argument("--rts-file", default="data/naturalstories/processed_subsets/natural_stories_exploratory.csv")
    parser.add_argument("--surprisals-file", default="output/all_surprisals_gpt2.csv")
    parser.add_argument("--ppl-file", default="output/perplexity_summary_gpt2.csv")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--threads-per-worker", type=int, default=3)
    parser.add_argument("--julia-bin", default=DEFAULT_JULIA)
    parser.add_argument("--julia-script", default="scripts/run_lmm.jl")
    args = parser.parse_args()

    evaluate_model_lmm(
        rts_file=args.rts_file,
        surprisals_file=args.surprisals_file,
        ppl_file=args.ppl_file,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        threads_per_worker=args.threads_per_worker,
        julia_bin=args.julia_bin,
        julia_script=args.julia_script,
    )


if __name__ == "__main__":
    main()
