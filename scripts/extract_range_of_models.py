#!/usr/bin/env python3
"""
Batch extraction of 4D attention-masked word surprisals and corpus perplexity
across causal Transformer language models on the Natural Stories corpus.
"""

import argparse
import logging
import os
import sys
import time

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data.word_features import get_mask_condition_names
from src.models import (
    extract_condition_surprisals,
    get_model_slug,
    load_model_and_tokenizer,
    tokenize_story_words,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BatchExtractor")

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


def extract_for_model(
    model_id: str,
    features_file: str,
    output_dir: str,
    device_str: str = "cuda",
    stories: str = "",
):
    os.makedirs(output_dir, exist_ok=True)
    model_slug = get_model_slug(model_id)
    surprisals_path = os.path.join(output_dir, f"all_surprisals_{model_slug}.csv")
    ppl_path = os.path.join(output_dir, f"perplexity_summary_{model_slug}.csv")

    if os.path.exists(surprisals_path) and os.path.exists(ppl_path):
        logger.info(f"[{model_id}] Existing outputs found at {surprisals_path}. Skipping.")
        return surprisals_path, ppl_path

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    df_features = pd.read_csv(features_file)
    if stories.strip():
        story_ids = [int(s.strip()) for s in stories.split(",") if s.strip()]
        df_features = df_features[df_features["story_id"].isin(story_ids)].copy()

    logger.info(f"[{model_id}] Loading model on {device}...")
    model, tokenizer = load_model_and_tokenizer(model_id, device)

    tokenized_cache = {
        sid: tokenize_story_words(tokenizer, grp.sort_values("wordnum")["word"].astype(str).tolist())
        for sid, grp in df_features.groupby("story_id")
    }

    base_df = df_features[["story_id", "wordnum", "word"]].sort_values(["story_id", "wordnum"]).reset_index(drop=True)
    keys = list(zip(base_df["story_id"], base_df["wordnum"]))
    ppl_records = []

    def record_pass(cond: str, group_type: str, col_name: str):
        res = extract_condition_surprisals(
            model=model,
            tokenizer=tokenizer,
            df_features=df_features,
            condition=cond,
            device=device,
            tokenized_cache=tokenized_cache,
        )
        base_df[col_name] = [res["word_surprisals"][k] for k in keys]
        ppl_records.append({
            "condition": cond,
            "group_type": group_type,
            "metric_col": col_name,
            "words_masked": res["words_masked"],
            "pct_masked": res["pct_masked"],
            "tokens_masked": res["tokens_masked"],
            "pct_tokens_masked": res["pct_tokens_masked"],
            "perplexity": res["perplexity"],
            "mean_surprisal": res["mean_surprisal"],
        })
        return res

    t0 = time.time()
    res_base = record_pass("unmasked", "baseline", "surprisal_unmasked")
    logger.info(f"[{model_id}] Unmasked PPL={res_base['perplexity']:.2f}, Mean Surprisal={res_base['mean_surprisal']:.2f}")

    for cond in tqdm(get_mask_condition_names(), desc=f"Extracting {model_slug}"):
        record_pass(cond, "target", f"surprisal_{cond}")

    base_df.to_csv(surprisals_path, index=False)
    pd.DataFrame(ppl_records).to_csv(ppl_path, index=False)
    logger.info(f"[{model_id}] Completed {len(ppl_records)} conditions in {time.time() - t0:.1f}s -> {surprisals_path}")

    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return surprisals_path, ppl_path


def main():
    parser = argparse.ArgumentParser(description="Extract attention-masked surprisals across models.")
    parser.add_argument("--models", nargs="+", default=ALL_SCALING_MODELS)
    parser.add_argument("--features-file", default="data/naturalstories/word_features.csv")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--stories", default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    for m in args.models:
        extract_for_model(m, args.features_file, args.output_dir, args.device, args.stories)


if __name__ == "__main__":
    main()
