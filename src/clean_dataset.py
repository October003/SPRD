"""Clean augmented dataset: remove inconsistent, balance hard negatives 1:1."""

import json
import random
import argparse


def clean_dataset(input_path: str, output_path: str, seed: int = 42):
    with open(input_path) as f:
        data = json.load(f)

    consistent = [s for s in data if s.get("is_consistent", True) and not s.get("is_hard_negative", False)]
    inconsistent = [s for s in data if not s.get("is_consistent", True) and not s.get("is_hard_negative", False)]
    hard_negatives = [s for s in data if s.get("is_hard_negative", False)]

    print(f"Original: {len(data)} total")
    print(f"  Consistent: {len(consistent)}")
    print(f"  Inconsistent: {len(inconsistent)} (removing)")
    print(f"  Hard negatives: {len(hard_negatives)}")

    # Balance hard negatives 1:1 with consistent
    random.seed(seed)
    num_hn = min(len(consistent), len(hard_negatives))
    selected_hn = random.sample(hard_negatives, num_hn)

    final = consistent + selected_hn
    random.shuffle(final)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print(f"\nCleaned dataset: {len(final)} total")
    print(f"  Consistent: {len(consistent)}")
    print(f"  Hard negatives: {num_hn}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="dataset/train_augmented_v3.json")
    parser.add_argument("--output", default="dataset/train_augmented_v4.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    clean_dataset(args.input, args.output, args.seed)
