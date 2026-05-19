"""Create dataset without hard negatives: consistent augmented + original samples."""

import json
import argparse


def make_no_hn(augmented_path: str, original_path: str, output_path: str):
    with open(augmented_path) as f:
        augmented = json.load(f)
    with open(original_path) as f:
        original = json.load(f)

    # Get consistent augmented (not hard negatives)
    consistent = [s for s in augmented if s.get("is_consistent", True) and not s.get("is_hard_negative", False)]
    aug_texts = {s["text"] for s in consistent}

    # Add original samples that weren't augmented
    merged = list(consistent)
    added_original = 0
    for s in original:
        if s["text"] not in aug_texts:
            merged.append(s)
            added_original += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Consistent augmented: {len(consistent)}")
    print(f"Original (not augmented): {added_original}")
    print(f"Total: {len(merged)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmented", default="dataset/train_augmented_v4.json")
    parser.add_argument("--original", default="dataset/train.json")
    parser.add_argument("--output", default="dataset/train_no_hn.json")
    args = parser.parse_args()
    make_no_hn(args.augmented, args.original, args.output)
