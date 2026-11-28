#!/usr/bin/env python3
"""
Soft Attention / Attention Shrinking Experiment for Reading Times.
Evaluates graded attention retention (100%, 75%, 50%, 25%, 10%, 0% / hard mask)
across key linguistic categories in autoregressive Transformers on human reading times.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from typing import Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.models.attention_masking import (
    extract_condition_surprisals,
    tokenize_story_words,
)
from src.models.loader import load_model_and_tokenizer

# Retention levels: gamma in (0, 1], with logit penalty lambda = -ln(gamma)
RETENTION_LEVELS = [
    {"pct": 75, "gamma": 0.75, "mask_val": float(-np.log(0.75)), "label": "75% Attention"},
    {"pct": 50, "gamma": 0.50, "mask_val": float(-np.log(0.50)), "label": "50% Attention"},
    {"pct": 25, "gamma": 0.25, "mask_val": float(-np.log(0.25)), "label": "25% Attention"},
    {"pct": 10, "gamma": 0.10, "mask_val": float(-np.log(0.10)), "label": "10% Attention"},
    {"pct": 0,  "gamma": 0.00, "mask_val": -10000.0,            "label": "0% (Hard Mask)"},
]

PILOT_CONDITIONS = [
    "determiners",
    "prepositions",
    "rare_words",
    "verbs",
    "pos_top3",
]


def extract_soft_attention_surprisals(
    model_name: str,
    device: str = "cuda",
    features_path: str = "data/naturalstories/word_features.csv",
    output_dir: str = "output/soft_attention",
    force_extract: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Runs forward extraction across unmasked and soft-attention conditions."""
    os.makedirs(output_dir, exist_ok=True)
    surprisals_path = os.path.join(output_dir, f"all_surprisals_soft_{model_name}.csv")
    ppl_path = os.path.join(output_dir, f"perplexity_soft_{model_name}.csv")

    if not force_extract and os.path.exists(surprisals_path) and os.path.exists(ppl_path):
        print(f"Loading existing extracted surprisals from: {surprisals_path}")
        return pd.read_csv(surprisals_path), pd.read_csv(ppl_path)

    df_features = pd.read_csv(features_path)

    print(f"\n=======================================================")
    print(f"LOADING MODEL: {model_name} on {device}")
    print(f"=======================================================")
    dev_obj = torch.device(device)
    model, tokenizer = load_model_and_tokenizer(model_name, device=dev_obj)
    model.eval()

    # Pre-tokenize all stories once
    print("Pre-tokenizing story zones...")
    tokenized_cache = {}
    for story_id, grp in df_features.groupby("story_id"):
        grp = grp.sort_values("wordnum").reset_index(drop=True)
        words = grp["word"].astype(str).tolist()
        tokenized_cache[story_id] = tokenize_story_words(tokenizer, words)

    all_surprisals_df = df_features[["story_id", "wordnum", "word"]].copy()
    ppl_records = []

    # 1. Unmasked Baseline (100% Retention)
    print("\n[1/26] Extracting unmasked baseline...")
    t0 = time.time()
    unm_res = extract_condition_surprisals(
        model=model,
        tokenizer=tokenizer,
        df_features=df_features,
        condition="unmasked",
        device=torch.device(device),
        tokenized_cache=tokenized_cache,
    )
    all_surprisals_df["surprisal_unmasked"] = [
        unm_res["word_surprisals"][(r.story_id, r.wordnum)]
        for r in all_surprisals_df.itertuples()
    ]
    ppl_records.append({
        "condition": "unmasked",
        "retention_pct": 100,
        "gamma": 1.0,
        "penalty_lambda": 0.0,
        "metric_col": "surprisal_unmasked",
        "perplexity": unm_res["perplexity"],
        "mean_surprisal": unm_res["mean_surprisal"],
        "words_masked": 0,
        "pct_masked": 0.0,
        "tokens_masked": 0,
        "pct_tokens_masked": 0.0,
    })
    print(f"  Unmasked PPL: {unm_res['perplexity']:.2f} ({time.time() - t0:.1f}s)")

    # 2. Sweep Conditions and Retention Levels
    step = 2
    total_steps = 1 + len(PILOT_CONDITIONS) * len(RETENTION_LEVELS)
    for cond in PILOT_CONDITIONS:
        for ret in RETENTION_LEVELS:
            pct = ret["pct"]
            mask_val = -ret["mask_val"] if ret["pct"] > 0 else -10000.0
            col_name = f"surprisal_{cond}_ret{pct:02d}"
            print(f"\n[{step}/{total_steps}] Condition: '{cond}' | Retention: {pct}% (mask_value: {mask_val:.3f})")
            t0 = time.time()
            res = extract_condition_surprisals(
                model=model,
                tokenizer=tokenizer,
                df_features=df_features,
                condition=cond,
                device=torch.device(device),
                tokenized_cache=tokenized_cache,
                mask_value=mask_val,
            )
            all_surprisals_df[col_name] = [
                res["word_surprisals"][(r.story_id, r.wordnum)]
                for r in all_surprisals_df.itertuples()
            ]
            ppl_records.append({
                "condition": cond,
                "retention_pct": pct,
                "gamma": ret["gamma"],
                "penalty_lambda": ret["mask_val"] if ret["pct"] > 0 else 10000.0,
                "metric_col": col_name,
                "perplexity": res["perplexity"],
                "mean_surprisal": res["mean_surprisal"],
                "words_masked": res["words_masked"],
                "pct_masked": res["pct_masked"],
                "tokens_masked": res["tokens_masked"],
                "pct_tokens_masked": res["pct_tokens_masked"],
            })
            print(f"  PPL: {res['perplexity']:.2f} | PPL ratio: {res['perplexity']/unm_res['perplexity']:.2f}x ({time.time() - t0:.1f}s)")
            step += 1

    surprisals_path = os.path.join(output_dir, f"all_surprisals_soft_{model_name}.csv")
    ppl_path = os.path.join(output_dir, f"perplexity_soft_{model_name}.csv")

    all_surprisals_df.to_csv(surprisals_path, index=False)
    ppl_df = pd.DataFrame(ppl_records)
    ppl_df.to_csv(ppl_path, index=False)
    print(f"\nSaved surprisals to: {surprisals_path}")
    print(f"Saved perplexity summary to: {ppl_path}")

    return all_surprisals_df, ppl_df


DEFAULT_JULIA = os.environ.get("JULIA_BIN") or shutil.which("julia") or "julia"


def run_julia_lmm(
    model_name: str,
    output_dir: str = "output/soft_attention",
    cleaned_data_path: str = "data/naturalstories/processed_subsets/natural_stories_heldout.csv",
    julia_bin: str = DEFAULT_JULIA,
) -> pd.DataFrame:
    """Executes Julia MixedModels.jl LMM on held-out RTs."""
    surprisals_path = os.path.join(output_dir, f"all_surprisals_soft_{model_name}.csv")
    lmm_output_file = os.path.join(
        output_dir,
        f"eval_all_surprisals_soft_{model_name}_on_natural_stories_heldout.csv",
    )

    if os.path.exists(lmm_output_file):
        os.remove(lmm_output_file)

    cmd = [
        julia_bin,
        "scripts/run_lmm.jl",
        "--cleaned-data", cleaned_data_path,
        "--surprisal-file", surprisals_path,
        "--output-dir", output_dir,
    ]
    print(f"\nExecuting Julia LMM: {' '.join(cmd)}")
    t0 = time.time()
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "8"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print("Julia STDOUT:", proc.stdout)
        print("Julia STDERR:", proc.stderr)
        raise RuntimeError(f"Julia LMM evaluation failed with return code {proc.returncode}")

    print(f"Julia LMM completed in {time.time() - t0:.1f}s")
    if not os.path.exists(lmm_output_file):
        raise FileNotFoundError(f"Expected Julia LMM output at {lmm_output_file}")

    return pd.read_csv(lmm_output_file)


def synthesize_results(
    model_name: str,
    ppl_df: pd.DataFrame,
    lmm_df: pd.DataFrame,
    output_dir: str = "output/soft_attention",
) -> pd.DataFrame:
    """Merges Julia LMM delta_ll with perplexities and computes diff vs unmasked baseline."""
    res_df = pd.merge(
        ppl_df,
        lmm_df[["metric_tested", "delta_ll", "coef", "se", "p_value"]],
        left_on="metric_col",
        right_on="metric_tested",
        how="inner",
    )

    unm_row = res_df[res_df["condition"] == "unmasked"]
    if unm_row.empty:
        raise ValueError("Could not find unmasked row in results.")
    unm_dll = float(unm_row["delta_ll"].values[0])
    unm_ppl = float(unm_row["perplexity"].values[0])

    res_df["unmasked_dll"] = unm_dll
    res_df["diff_vs_unmasked"] = res_df["delta_ll"] - unm_dll
    res_df["ppl_ratio"] = res_df["perplexity"] / unm_ppl

    # Sort logically
    res_df = res_df.sort_values(["condition", "retention_pct"], ascending=[True, False]).reset_index(drop=True)

    master_path = os.path.join(output_dir, f"master_comparison_soft_{model_name}.csv")
    res_df.to_csv(master_path, index=False)
    print(f"\nSaved master comparison to: {master_path}")

    return res_df


def plot_soft_attention_results(
    res_df: pd.DataFrame,
    model_name: str,
    output_dir: str = "output/soft_attention",
    fig_dir: str = "figures",
):
    """Plots Delta LL vs. Attention Retention % across all conditions."""
    os.makedirs(fig_dir, exist_ok=True)
    unm_dll = float(res_df[res_df["condition"] == "unmasked"]["delta_ll"].values[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

    COND_COLORS = {
        "determiners": "#2ca02c",
        "prepositions": "#1f77b4",
        "rare_words": "#ff7f0e",
        "pos_top3": "#9467bd",
        "verbs": "#d62728",
    }
    COND_MARKERS = {
        "determiners": "o",
        "prepositions": "s",
        "rare_words": "*",
        "pos_top3": "D",
        "verbs": "^",
    }

    # Include unmasked (100% retention) in each curve
    for cond in PILOT_CONDITIONS:
        c_df = res_df[res_df["condition"] == cond].copy()
        unm_pt = pd.DataFrame([{
            "retention_pct": 100,
            "delta_ll": unm_dll,
            "diff_vs_unmasked": 0.0,
            "perplexity": res_df[res_df["condition"] == "unmasked"]["perplexity"].values[0],
            "ppl_ratio": 1.0,
        }])
        plot_df = pd.concat([unm_pt, c_df], ignore_index=True).sort_values("retention_pct", ascending=False)

        col = COND_COLORS.get(cond, "#333333")
        mark = COND_MARKERS.get(cond, "o")

        # Panel A: Absolute Delta LL
        ax1.plot(
            plot_df["retention_pct"],
            plot_df["delta_ll"],
            marker=mark,
            color=col,
            linewidth=2.2,
            markersize=7,
            label=cond.replace("_", " ").title(),
        )

        # Panel B: Diff vs Unmasked (Delta Delta LL)
        ax2.plot(
            plot_df["retention_pct"],
            plot_df["diff_vs_unmasked"],
            marker=mark,
            color=col,
            linewidth=2.2,
            markersize=7,
            label=cond.replace("_", " ").title(),
        )

    # Reference lines
    ax1.axhline(unm_dll, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label=f"Unmasked Baseline ({unm_dll:.1f})")
    ax2.axhline(0.0, color="black", linestyle="-", linewidth=1.0, alpha=0.7)

    # Formatting Panel A
    ax1.set_xlabel("Attention Retention Level (%)", fontweight="bold", fontsize=10.5)
    ax1.set_ylabel(r"Psycholinguistic Fit ($\Delta LL$ over Spillover Baseline)", fontweight="bold", fontsize=10.5)
    ax1.set_title(f"(A) Absolute Fit vs. Attention Retention ({model_name.upper()})", fontweight="bold", loc="left", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.set_xlim(-5, 105)
    ax1.set_xticks([0, 10, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%\n(Hard Mask)", "10%", "25%", "50%", "75%", "100%\n(Unmasked)"])
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.2)

    # Formatting Panel B
    ax2.set_xlabel("Attention Retention Level (%)", fontweight="bold", fontsize=10.5)
    ax2.set_ylabel(r"Masking Effect vs. Unmasked ($\Delta LL_{\mathrm{soft}} - \Delta LL_{\mathrm{unmasked}}$)", fontweight="bold", fontsize=10.5)
    ax2.set_title(f"(B) Net Change vs. Unmasked Baseline Across Retention", fontweight="bold", loc="left", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.set_xlim(-5, 105)
    ax2.set_xticks([0, 10, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%\n(Hard Mask)", "10%", "25%", "50%", "75%", "100%\n(Unmasked)"])
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.2)

    plt.tight_layout()

    fig_png = os.path.join(fig_dir, f"fig_soft_attention_{model_name}.png")
    fig_pdf = os.path.join(fig_dir, f"fig_soft_attention_{model_name}.pdf")
    fig.savefig(fig_png, dpi=300)
    fig.savefig(fig_pdf)
    plt.close(fig)
    print(f"\nGenerated soft attention figures: {fig_png} and {fig_pdf}")


def print_summary_table(res_df: pd.DataFrame):
    """Prints a clear console summary table."""
    unm_dll = float(res_df[res_df["condition"] == "unmasked"]["delta_ll"].values[0])
    print(f"\n{'='*82}")
    print(f"SOFT ATTENTION EXPERIMENTAL SUMMARY (GPT-2 Held-out Natural Stories, N = 382,477)")
    print(f"Unmasked Baseline: ΔLL = {unm_dll:.2f} | PPL = {res_df[res_df['condition'] == 'unmasked']['perplexity'].values[0]:.2f}")
    print(f"{'='*82}")
    print(f"{'Condition':<16} {'Retention':<12} {'PPL':<8} {'PPL Ratio':<10} {'ΔLL':<8} {'Diff vs Unm':<12} {'p-value'}")
    print(f"{'-'*82}")

    for cond in PILOT_CONDITIONS:
        c_rows = res_df[res_df["condition"] == cond].sort_values("retention_pct", ascending=False)
        for _, r in c_rows.iterrows():
            pct_str = f"{int(r['retention_pct'])}%" if r['retention_pct'] > 0 else "0% (Hard)"
            diff_sign = "+" if r['diff_vs_unmasked'] >= 0 else ""
            print(f"{r['condition']:<16} {pct_str:<12} {r['perplexity']:<8.2f} {r['ppl_ratio']:<9.2f}x {r['delta_ll']:<8.2f} {diff_sign}{r['diff_vs_unmasked']:<11.2f} {r['p_value']:.2e}")
        print(f"{'-'*82}")
    print(f"{'='*82}")


def main():
    parser = argparse.ArgumentParser(description="Run Soft Attention / Attention Shrinking Pilot Experiment.")
    parser.add_argument("--model", type=str, default="gpt2", help="Model identifier (default: gpt2)")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--output-dir", type=str, default="output/soft_attention", help="Output directory")
    parser.add_argument("--fig-dir", type=str, default="figures", help="Figure output directory")
    parser.add_argument("--julia-bin", type=str, default=DEFAULT_JULIA, help="Path to Julia executable")
    args = parser.parse_args()

    # 1. Forward Extraction
    all_surprisals_df, ppl_df = extract_soft_attention_surprisals(
        model_name=args.model,
        device=args.device,
        output_dir=args.output_dir,
    )

    # 2. Julia LMM Evaluation
    lmm_df = run_julia_lmm(
        model_name=args.model,
        output_dir=args.output_dir,
        julia_bin=args.julia_bin,
    )

    # 3. Synthesize & Print Results
    res_df = synthesize_results(
        model_name=args.model,
        ppl_df=ppl_df,
        lmm_df=lmm_df,
        output_dir=args.output_dir,
    )

    print_summary_table(res_df)

    # 4. Generate Figure
    plot_soft_attention_results(
        res_df=res_df,
        model_name=args.model,
        output_dir=args.output_dir,
        fig_dir=args.fig_dir,
    )


if __name__ == "__main__":
    main()
