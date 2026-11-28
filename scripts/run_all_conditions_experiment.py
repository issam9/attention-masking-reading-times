#!/usr/bin/env python3
"""End-to-end single-model pipeline: extracts attention-masked conditions and evaluates parallel LMMs."""

import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.extract_range_of_models import extract_for_model
from scripts.run_parallel_lmm import evaluate_model_lmm
from src.models import get_model_slug


def main():
    parser = argparse.ArgumentParser(description="Run single-model attention masking extraction and LMM evaluation.")
    parser.add_argument("--model-id", default="openai-community/gpt2")
    parser.add_argument("--features-file", default="data/naturalstories/word_features.csv")
    parser.add_argument("--rts-file", default="data/naturalstories/processed_subsets/natural_stories_exploratory.csv")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--stories", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--skip-extraction", action="store_true")
    args = parser.parse_args()

    slug = get_model_slug(args.model_id)
    surp_path = os.path.join(args.output_dir, f"all_surprisals_{slug}.csv")
    ppl_path = os.path.join(args.output_dir, f"perplexity_summary_{slug}.csv")

    if not args.skip_extraction or not os.path.exists(surp_path):
        surp_path, ppl_path = extract_for_model(
            model_id=args.model_id,
            features_file=args.features_file,
            output_dir=args.output_dir,
            device_str=args.device,
            stories=args.stories,
        )

    df_comp = evaluate_model_lmm(
        rts_file=args.rts_file,
        surprisals_file=surp_path,
        ppl_file=ppl_path,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
    )
    print(df_comp.to_string(index=False))


if __name__ == "__main__":
    main()
