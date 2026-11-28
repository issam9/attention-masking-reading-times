#!/usr/bin/env python3
import argparse
import sys
import os

# Add repo root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.preprocess import prepare_natural_stories_splits

def main():
    parser = argparse.ArgumentParser(description="Preprocess reading time corpora into exploratory/heldout splits.")
    parser.add_argument("--rts-file", default="data/naturalstories/naturalstories_RTS/processed_RTs.tsv",
                        help="Path to raw/processed RTs file from Natural Stories")
    parser.add_argument("--freq-file", default="data/naturalstories/natural_stories_frequencies.csv",
                        help="Path to precomputed frequency baselines CSV")
    parser.add_argument("--output-dir", default="data/naturalstories/processed_subsets",
                        help="Directory to save split CSVs")
    parser.add_argument("--min-rt", type=float, default=100.0)
    parser.add_argument("--max-rt", type=float, default=3000.0)
    parser.add_argument("--min-correct", type=int, default=3)
    args = parser.parse_args()

    prepare_natural_stories_splits(
        rts_file_path=args.rts_file,
        freq_file_path=args.freq_file,
        output_dir=args.output_dir,
        min_rt=args.min_rt,
        max_rt=args.max_rt,
        min_correct_answers=args.min_correct
    )

if __name__ == "__main__":
    main()

