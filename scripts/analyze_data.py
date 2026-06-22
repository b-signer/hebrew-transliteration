#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from collections import Counter
import re

INPUT_PATH = "../data/processed/clean_pairs.tsv"

def analyze_dataset(path):
    hebrew_words = set()
    english_words = set()
    hebrew_lengths = []
    english_lengths = []
    char_counter = Counter()
    unusual_chars = set()

    allowed_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ' \u02BC")

    total_pairs = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                hebrew, english = line.split("\t")
            except ValueError:
                continue

            total_pairs += 1
            hebrew_words.add(hebrew)
            english_words.add(english)

            hebrew_lengths.append(len(hebrew))
            english_lengths.append(len(english))

            for c in english:
                char_counter[c] += 1
                if c not in allowed_chars:
                    unusual_chars.add(c)

    # Basic stats
    print(f"Total pairs: {total_pairs}")
    print(f"Unique Hebrew words: {len(hebrew_words)}")
    print(f"Unique transliterations: {len(english_words)}\n")

    print(f"Hebrew lengths: min={min(hebrew_lengths)}, max={max(hebrew_lengths)}, avg={sum(hebrew_lengths)/len(hebrew_lengths):.2f}")
    print(f"English lengths: min={min(english_lengths)}, max={max(english_lengths)}, avg={sum(english_lengths)/len(english_lengths):.2f}\n")

    print("Top 10 most common characters in transliterations:")
    for char, count in char_counter.most_common(10):
        print(f"'{char}': {count}")

    if unusual_chars:
        print("\nUnusual characters detected in transliterations:", sorted(unusual_chars))
    else:
        print("\nNo unusual characters detected in transliterations.")


def main():
    parser = argparse.ArgumentParser(description="Analyze Hebrew→Romanization dataset.")
    parser.add_argument("input", nargs="?", default=INPUT_PATH, help="Path to cleaned TSV file")
    args = parser.parse_args()

    analyze_dataset(args.input)


if __name__ == "__main__":
    main()
