#!/usr/bin/env python3
"""
Correlation and Regression Analysis between Language Model Perplexity (PPL)
and Psycholinguistic Predictive Power (Delta LL / Diff vs. Unmasked) across all 18 scaling models.
"""

import argparse
import logging
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PPL_DLL_Corr")

MODELS = [
    "gpt2", "gpt2_medium", "gpt2_large", "gpt2_xl",
    "pythia_70m", "pythia_160m", "pythia_410m", "pythia_1_4b", "pythia_2_8b", "pythia_6_9b",
    "qwen2_5_0_5b", "qwen2_5_1_5b", "qwen2_5_3b", "qwen2_5_7b",
    "qwen3_0_6b_base", "qwen3_1_7b_base", "qwen3_4b_base", "qwen3_8b_base",
]


def load_full_model_eval(base_dir: str, model_slug: str, subset: str = "heldout") -> pd.DataFrame:
    ppl_file = os.path.join(base_dir, f"perplexity_summary_{model_slug}.csv")
    if subset == "heldout":
        eval_file = os.path.join(
            base_dir, "heldout", model_slug, "lmm_results",
            f"eval_all_surprisals_{model_slug}_on_natural_stories_heldout.csv",
        )
    else:
        eval_file = os.path.join(
            base_dir, "lmm_results",
            f"eval_all_surprisals_{model_slug}_on_natural_stories_exploratory.csv",
        )
    df_ppl = pd.read_csv(ppl_file)
    df_ppl = df_ppl[df_ppl["group_type"].isin(["baseline", "target"])].copy()
    df_ppl = df_ppl[df_ppl["condition"] != "pos_top3"].copy()
    merged = pd.merge(
        df_ppl, pd.read_csv(eval_file),
        left_on="metric_col", right_on="metric_tested", how="inner",
    )
    merged["model"] = model_slug
    merged["subset"] = subset
    merged["log2_ppl"] = np.log2(merged["perplexity"])
    unmasked_dll = float(merged.loc[merged["condition"] == "unmasked", "delta_ll"].iloc[0])
    unmasked_ppl = float(merged.loc[merged["condition"] == "unmasked", "perplexity"].iloc[0])
    merged["diff_vs_unmasked"] = merged["delta_ll"] - unmasked_dll
    merged["delta_log2_ppl"] = np.log2(merged["perplexity"]) - np.log2(unmasked_ppl)
    return merged


def evaluate_slice(model_slug: str, subset: str, sample_name: str, sub_df: pd.DataFrame) -> dict:
    r_raw, p_raw = stats.pearsonr(sub_df["perplexity"], sub_df["delta_ll"])
    r_log, p_log = stats.pearsonr(sub_df["log2_ppl"], sub_df["delta_ll"])
    rho, p_rho = stats.spearmanr(sub_df["perplexity"], sub_df["delta_ll"])
    ols = sm.OLS(sub_df["delta_ll"], sm.add_constant(sub_df["log2_ppl"])).fit()
    return {
        "model": model_slug,
        "subset": subset,
        "sample": sample_name,
        "n": len(sub_df),
        "pearson_r_raw_ppl": r_raw,
        "p_raw_ppl": p_raw,
        "pearson_r_log_ppl": r_log,
        "p_log_ppl": p_log,
        "spearman_rho": rho,
        "p_spearman": p_rho,
        "ols_slope": ols.params["log2_ppl"],
        "ols_r_squared": ols.rsquared,
        "ols_p_val": ols.pvalues["log2_ppl"],
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze PPL vs Delta LL across all 18 models.")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    heldout_dir = os.path.join(args.output_dir, "heldout")
    records = []
    pooled_dfs = []

    for m in MODELS:
        df_m = load_full_model_eval(args.output_dir, m, subset="heldout")
        pooled_dfs.append(df_m)
        for name, sub in [
            ("All Conditions incl. Unmasked (N=26)", df_m),
            ("Masked Conditions Only (N=25)", df_m[df_m["condition"] != "unmasked"]),
        ]:
            records.append(evaluate_slice(m, "heldout", name, sub))

    expl_eval = os.path.join(args.output_dir, "lmm_results", "eval_all_surprisals_gpt2_on_natural_stories_exploratory.csv")
    if os.path.exists(expl_eval):
        df_expl = load_full_model_eval(args.output_dir, "gpt2", subset="exploratory")
        for name, sub in [
            ("All Conditions incl. Unmasked (N=26)", df_expl),
            ("Masked Conditions Only (N=25)", df_expl[df_expl["condition"] != "unmasked"]),
        ]:
            records.append(evaluate_slice("gpt2", "exploratory", name, sub))

    df_corr = pd.DataFrame(records)
    df_corr.to_csv(os.path.join(heldout_dir, "ppl_vs_delta_ll_correlations.csv"), index=False)

    df_pooled = pd.concat([df[df["condition"] != "unmasked"] for df in pooled_dfs], ignore_index=True)
    m1 = smf.ols("diff_vs_unmasked ~ delta_log2_ppl", data=df_pooled).fit()
    m2 = smf.ols("diff_vs_unmasked ~ delta_log2_ppl + pct_masked + C(model)", data=df_pooled).fit()
    print(f"Pooled M1 (diff_vs_unmasked ~ delta_log2_ppl): R² = {m1.rsquared:.4f}, p = {m1.pvalues['delta_log2_ppl']:.4f}")
    print(f"Pooled M2 (+ pct_masked + model): R² = {m2.rsquared:.4f}")


if __name__ == "__main__":
    main()
