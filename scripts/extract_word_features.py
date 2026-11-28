#!/usr/bin/env python3
"""
Command-line script to generate the comprehensive word feature dataset for Natural Stories.
Extracts Universal Dependencies parses, Penn Treebank POS tags, dependency relations,
tree depths, unigram frequencies, and Brysbaert concreteness norms.
"""

import os
import sys
import argparse
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data.word_features import (
    build_word_feature_table,
    get_mask_condition_names,
    get_words_for_condition
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract and join linguistic, syntactic, frequency, and semantic word features."
    )
    parser.add_argument(
        "--conllx-file",
        default="data/naturalstories/parses/ud/stories-aligned.conllx",
        help="Path to stories-aligned.conllx"
    )
    parser.add_argument(
        "--frequencies-file",
        default="data/naturalstories/natural_stories_frequencies.csv",
        help="Path to natural_stories_frequencies.csv"
    )
    parser.add_argument(
        "--concreteness-file",
        default="data/brysbaert_concreteness.csv",
        help="Path to Brysbaert concreteness CSV"
    )
    parser.add_argument(
        "--output-file",
        default="data/naturalstories/word_features.csv",
        help="Destination path for master word features CSV"
    )
    return parser.parse_args()


def print_feature_summary(df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("NATURAL STORIES WORD FEATURE CATALOG SUMMARY")
    print("=" * 70)
    total_words = len(df)
    total_stories = df['story_id'].nunique()
    total_sentences = df['sent_id'].nunique()
    print(f"Total Stories: {total_stories} | Total Sentences: {total_sentences} | Total Words: {total_words}")
    print("-" * 70)
    print(f"{'Condition / Category':<30} {'Count':>10} {'Percentage':>12}")
    print("-" * 70)

    conditions = get_mask_condition_names()
    for cond in conditions:
        mask = get_words_for_condition(df, cond)
        cnt = int(mask.sum())
        pct = (cnt / total_words) * 100
        print(f"{cond:<30} {cnt:>10d} {pct:>11.2f}%")
    print("=" * 70 + "\n")


def main():
    args = parse_args()
    print("Building master word feature table...")
    df = build_word_feature_table(
        conllx_path=args.conllx_file,
        frequencies_path=args.frequencies_file,
        concreteness_path=args.concreteness_file if os.path.exists(args.concreteness_file) else None,
        output_path=args.output_file
    )
    print_feature_summary(df)
    print(f"Successfully generated word features table at: {args.output_file}")


if __name__ == "__main__":
    main()

