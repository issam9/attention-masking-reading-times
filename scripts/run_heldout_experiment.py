#!/usr/bin/env python3
"""
Held-out Scaling Orchestrator across all 18 language models (GPT-2, Pythia, Qwen2.5, Qwen3).
Runs parallel Julia MixedModels evaluations on natural_stories_heldout.csv and builds synthesis tables.
"""

import argparse
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("HeldoutOrchestrator")

ALL_MODELS = [
    "gpt2", "gpt2_medium", "gpt2_large", "gpt2_xl",
    "pythia_70m", "pythia_160m", "pythia_410m", "pythia_1_4b", "pythia_2_8b", "pythia_6_9b",
    "qwen2_5_0_5b", "qwen2_5_1_5b", "qwen2_5_3b", "qwen2_5_7b",
    "qwen3_0_6b_base", "qwen3_1_7b_base", "qwen3_4b_base", "qwen3_8b_base",
]


def run_model_heldout(
    model_slug: str,
    heldout_csv: str,
    base_dir: str,
    num_workers: int = 6,
    threads_per_worker: int = 3,
) -> Dict[str, Any]:
    surprisals_file = os.path.join(base_dir, f"all_surprisals_{model_slug}.csv")
    ppl_file = os.path.join(base_dir, f"perplexity_summary_{model_slug}.csv")
    model_out_dir = os.path.join(base_dir, "heldout", model_slug)
    os.makedirs(model_out_dir, exist_ok=True)

    subset_id = os.path.splitext(os.path.basename(heldout_csv))[0]
    master_csv = os.path.join(model_out_dir, f"master_comparison_{model_slug}_{subset_id}.csv")
    if os.path.exists(master_csv):
        logger.info(f"[{model_slug}] Found {master_csv}. Skipping.")
        return {"model_slug": model_slug, "status": "success", "master_csv": master_csv}

    cmd = [
        sys.executable, "scripts/run_parallel_lmm.py",
        "--rts-file", heldout_csv,
        "--surprisals-file", surprisals_file,
        "--ppl-file", ppl_file,
        "--output-dir", model_out_dir,
        "--num-workers", str(num_workers),
        "--threads-per-worker", str(threads_per_worker),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        logger.error(f"[{model_slug}] Failed:\n{proc.stdout}")
        return {"model_slug": model_slug, "status": "failed", "error": proc.stdout}

    logger.info(f"[{model_slug}] Finished held-out evaluation in {(time.time() - t0) / 60:.1f} min")
    return {"model_slug": model_slug, "status": "success", "master_csv": master_csv}


def main():
    parser = argparse.ArgumentParser(description="Run 18-model held-out scaling evaluation and synthesis.")
    parser.add_argument("--rts-file", default="data/naturalstories/processed_subsets/natural_stories_heldout.csv")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers-per-model", type=int, default=7)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    args = parser.parse_args()

    heldout_dir = os.path.join(args.output_dir, "heldout")
    os.makedirs(heldout_dir, exist_ok=True)
    subset_id = os.path.splitext(os.path.basename(args.rts_file))[0]

    completed = {}
    pending = []
    for m in ALL_MODELS:
        m_csv = os.path.join(heldout_dir, m, f"master_comparison_{m}_{subset_id}.csv")
        if os.path.exists(m_csv):
            completed[m] = m_csv
        else:
            pending.append(m)

    for i in range(0, len(pending), args.batch_size):
        batch = pending[i : i + args.batch_size]
        logger.info(f"Running model batch: {batch}")
        with ProcessPoolExecutor(max_workers=len(batch)) as pool:
            futs = [
                pool.submit(
                    run_model_heldout, m, args.rts_file, args.output_dir,
                    args.workers_per_model, args.threads_per_worker,
                )
                for m in batch
            ]
            for fut in futs:
                res = fut.result()
                if res["status"] != "success":
                    sys.exit(1)
                completed[res["model_slug"]] = res["master_csv"]

    dfs = []
    for m in ALL_MODELS:
        df = pd.read_csv(completed[m]).copy()
        df.insert(0, "model", m)
        dfs.append(df)

    df_synth = pd.concat(dfs, ignore_index=True)
    n_models = len(ALL_MODELS)
    synth_path = os.path.join(heldout_dir, f"cross_model_heldout_synthesis_{n_models}models.csv")
    df_synth.to_csv(synth_path, index=False)

    piv = df_synth.pivot(index="condition", columns="model", values="diff_vs_unmasked")[ALL_MODELS]
    piv["mean"] = piv.mean(axis=1)
    piv.sort_values("mean", ascending=False).to_csv(os.path.join(heldout_dir, f"heldout_diff_vs_unmasked_{n_models}models.csv"))

    logger.info(f"Saved {n_models}-model synthesis tables in {heldout_dir}")


if __name__ == "__main__":
    main()
