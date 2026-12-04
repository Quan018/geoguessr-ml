"""Compare a CLIP feature extractor using the same data and training procedure.

python -m pip install transformers
python train_clip.py
"""

import argparse
import hashlib
import json

import torch

from clip_features import MODEL_ID, extract_clip_features
from train_classifier import DATA, OUTPUT, train


def check_baseline(report, baseline, split_path):
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != baseline["split_sha256"]:
        raise ValueError("The saved split has changed since baseline training. Ask for help before comparing.")
    if report["countries"] != baseline["countries"]:
        raise ValueError("Country labels differ from the baseline.")
    missing = [r["file"] for split in ["train", "validation"] for r in report["splits"][split]
               if not (DATA / r["file"]).is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} required images.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="Verify the comparison setup without downloading weights or training")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    split_path = OUTPUT / "data_splits.json"
    report = json.loads(split_path.read_text())
    baseline = torch.load(OUTPUT / "country_classifier.pt", map_location="cpu", weights_only=True)
    check_baseline(report, baseline, split_path)
    print(f"Same {len(report['countries'])} countries and exact same data splits as the ResNet18 baseline.", flush=True)
    print("The original checkpoint will remain unchanged. Test images remain aside.", flush=True)
    if args.check_only:
        print("Comparison setup passed. CLIP download and feature extraction have not been run.")
        return
    train(args, report, feature_extractor=extract_clip_features,
          encoder_name="clip-vit-base-patch32", encoder_weights=MODEL_ID, run_prefix="clip_")
    clip = torch.load(OUTPUT / "clip_country_classifier.pt", map_location="cpu", weights_only=True)
    print("\nValidation comparison (not test results):")
    for name, result in [("ResNet18", baseline), ("CLIP", clip)]:
        metrics = result["validation_metrics"]
        print(f"{name}: first guess {metrics['top1']:.1%} | top three {metrics['top3']:.1%} | average country recall {metrics['macro_recall']:.1%}")
    print("Coverage is still 52 countries. This experiment tests representation quality, not expanded coverage.")


if __name__ == "__main__":
    main()
