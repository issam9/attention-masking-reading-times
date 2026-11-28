#!/usr/bin/env python3
"""Single-condition CLI extractor for word-level surprisal under 4D attention masking."""

import argparse
import logging
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data.word_features import get_mask_condition_names
from src.models import extract_condition_surprisals, get_model_slug, load_model_and_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Extract word surprisals for a single attention-masking condition.")
    parser.add_argument("--model-id", default="openai-community/gpt2")
    parser.add_argument("--condition", default="unmasked")
    parser.add_argument("--features-file", default="data/naturalstories/word_features.csv")
    parser.add_argument("--output-dir", default="output/masked_attention")
    parser.add_argument("--stories", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    valid = ["unmasked"] + get_mask_condition_names()
    if args.condition not in valid:
        raise ValueError(f"Unknown condition '{args.condition}'. Supported: {valid}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"surprisal_{get_model_slug(args.model_id)}_{args.condition}.csv")
    if os.path.exists(out_file):
        logger.info(f"Output already exists at {out_file}. Skipping.")
        return

    df_features = pd.read_csv(args.features_file)
    if args.stories.strip():
        sids = [int(s.strip()) for s in args.stories.split(",") if s.strip()]
        df_features = df_features[df_features["story_id"].isin(sids)].copy()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, tokenizer = load_model_and_tokenizer(args.model_id, device)
    res = extract_condition_surprisals(
        model=model,
        tokenizer=tokenizer,
        df_features=df_features,
        condition=args.condition,
        device=device,
    )

    df_out = pd.DataFrame(res["records"])
    df_out["condition"] = args.condition
    cols = ["story_id", "wordnum", "word", "n_tokens", "surprisal", "is_masked_word", "condition"]
    df_out[cols].to_csv(out_file, index=False)
    logger.info(
        f"Saved {out_file} | Masked words: {res['words_masked']} ({res['pct_masked']:.2f}%), "
        f"BPE tokens: {res['tokens_masked']} ({res['pct_tokens_masked']:.2f}%), PPL: {res['perplexity']:.2f}"
    )


if __name__ == "__main__":
    main()
