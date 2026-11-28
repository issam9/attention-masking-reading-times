#!/usr/bin/env python3
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data.frequency import process_natural_stories_frequencies


def main():
    parser = argparse.ArgumentParser(description="Compute wordfreq log-frequencies and spillover lags.")
    parser.add_argument("--input-file", default="data/naturalstories/words.tsv")
    parser.add_argument("--output-file", default="data/naturalstories/natural_stories_frequencies.csv")
    parser.add_argument("--lang", default="en")
    args = parser.parse_args()

    df = process_natural_stories_frequencies(
        input_file=args.input_file,
        output_path=args.output_file,
        lang=args.lang,
    )
    print(f"Saved {len(df)} words to {args.output_file}")


if __name__ == "__main__":
    main()
