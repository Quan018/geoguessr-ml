"""Train the broader CLIP model while preserving earlier evaluation locations.

python train_expanded.py
Preview only: python train_expanded.py --prepare-only
For a later data expansion, use a new --run-name and --reference-run expanded_clip.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

import torch

import train_classifier as training
from clip_features import MODEL_ID, extract_clip_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "world_sample"
ARTIFACTS = ROOT / "artifacts"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(row):
    return (row["country_code"], math.floor(row["latitude"] * 10), math.floor(row["longitude"] * 10))


def partition_new_country(rows, seed, country):
    """Find a geographically grouped split with enough examples in each group."""
    groups = defaultdict(list)
    for row in rows:
        groups[cell(row)].append(row)
    if len(groups) < 3:
        return None
    keys = sorted(groups)
    goal = max(3, round(len(rows) * 0.15))
    rng = random.Random(f"{seed}:{country}")
    best, best_score = None, float("inf")
    for _ in range(200):
        shuffled = keys.copy()
        rng.shuffle(shuffled)
        result = {"train": [], "validation": [], "test": []}
        cursor = 0
        for split, groups_to_leave in [("test", 2), ("validation", 1)]:
            while len(result[split]) < goal and len(shuffled) - cursor > groups_to_leave:
                result[split].extend(groups[shuffled[cursor]])
                cursor += 1
        for key in shuffled[cursor:]:
            result["train"].extend(groups[key])
        sizes = [len(result[s]) for s in ["train", "validation", "test"]]
        if sizes[0] < 10 or min(sizes[1:]) < 3:
            continue
        score = abs(sizes[1] - goal) + abs(sizes[2] - goal)
        if score < best_score:
            best, best_score = result, score
            if score == 0:
                break
    return best


def prepare_splits(args, output):
    manifest = DATA / "manifest.jsonl"
    manifest_sha = digest(manifest)
    reference_directory = ARTIFACTS / args.reference_run if args.reference_run else ARTIFACTS
    reference_path = reference_directory / "data_splits.json"
    reference_model = reference_directory / ("country_classifier.pt" if args.reference_run else "clip_country_classifier.pt")
    reference = json.loads(reference_path.read_text())
    checkpoint = torch.load(reference_model, map_location="cpu", weights_only=True)
    if checkpoint["split_sha256"] != digest(reference_path):
        raise ValueError("Reference split no longer matches its trained model.")
    split_path = output / "data_splits.json"
    if split_path.exists():
        report = json.loads(split_path.read_text())
        if report.get("manifest_sha256") != manifest_sha:
            raise ValueError("The dataset changed. Choose a new --run-name and use --reference-run to preserve evaluation locations.")
        if report.get("reference_split_sha256") != digest(reference_path) or report["seed"] != args.seed:
            raise ValueError("This run already has different reference settings. Choose a new run name.")
        return report

    targets = {entry["code"] for entry in json.loads((ROOT / "geoguessr_targets.json").read_text())["countries"]}
    raw = [json.loads(line) for line in manifest.read_text().splitlines()]
    by_panorama = {row["panoid"]: row for row in raw}
    if len(by_panorama) != len(raw):
        raise ValueError("Duplicate panorama IDs in the collection manifest.")
    reference_ids = set()
    for rows in reference["splits"].values():
        for row in rows:
            current = by_panorama.get(row["panoid"])
            if not current or current["file"] != row["file"] or current["country_code"] != row["country_code"]:
                raise ValueError("A protected reference image is missing or has changed labels.")
            reference_ids.add(row["panoid"])

    # Give reference held-out images priority during duplicate-image filtering.
    ordered = (reference["splits"]["validation"] + reference["splits"]["test"]
               + reference["splits"]["train"]
               + [r for r in raw if r["panoid"] not in reference_ids])
    seen_panoramas, seen_hashes = set(), set()
    unique = []
    dropped_duplicates = 0
    for row in ordered:
        image_sha = digest(DATA / row["file"])
        if row["panoid"] in seen_panoramas or image_sha in seen_hashes:
            if row["panoid"] in reference_ids:
                raise ValueError("Protected reference images contain duplicate content; review before continuing.")
            dropped_duplicates += 1
            continue
        seen_panoramas.add(row["panoid"])
        seen_hashes.add(image_sha)
        unique.append(row)

    counts = Counter(r["country_code"] for r in unique)
    old_countries = set(reference["countries"])
    eligible = {code for code in targets if counts[code] >= 20} | old_countries
    excluded = {code: f"Only {counts[code]} collected unique photos; need at least 20 to attempt a split"
                for code in sorted(targets - eligible)}
    splits = {name: list(reference["splits"][name]) for name in ["train", "validation", "test"]}
    old_heldout = splits["validation"] + splits["test"]
    old_heldout_cells = {cell(r) for r in old_heldout}
    new_rows = [r for r in unique if r["panoid"] not in reference_ids
                and r["country_code"] in eligible and cell(r) not in old_heldout_cells]
    new_rows = training.remove_nearby(new_rows, old_heldout)
    by_country = defaultdict(list)
    for row in new_rows:
        by_country[row["country_code"]].append(row)
    new_validation, new_test = [], []
    for country in sorted(eligible):
        if country in old_countries:
            splits["train"].extend(by_country[country])
            continue
        partition = partition_new_country(by_country[country], args.seed, country)
        if partition is None:
            excluded[country] = "Cannot form geographic groups with at least 10 training, 3 validation, and 3 test photos"
            continue
        splits["train"].extend(partition["train"])
        new_validation.extend(partition["validation"])
        new_test.extend(partition["test"])
    new_validation = training.remove_nearby(new_validation, new_test)
    splits["validation"].extend(new_validation)
    splits["test"].extend(new_test)
    splits["train"] = training.remove_nearby(splits["train"], splits["validation"] + splits["test"])
    split_counts = {name: Counter(r["country_code"] for r in rows) for name, rows in splits.items()}
    supported = []
    for country in sorted(eligible - set(excluded)):
        sizes = [split_counts[s][country] for s in ["train", "validation", "test"]]
        if sizes[0] >= 10 and min(sizes[1:]) >= 3:
            supported.append(country)
        else:
            excluded[country] = f"Too few after geographic buffering: training/validation/test={sizes}"
    if not old_countries.issubset(supported):
        raise ValueError("A reference country lost required training examples. Review the proposed expansion.")
    for name in splits:
        splits[name] = sorted((r for r in splits[name] if r["country_code"] in supported),
                              key=lambda r: (r["country_code"], r["panoid"]))
    report = {
        "seed": args.seed, "countries": supported, "excluded": excluded, "splits": splits,
        "manifest_sha256": manifest_sha, "reference_split_sha256": digest(reference_path),
        "reference_model_sha256": digest(reference_model),
        "reference_countries": sorted(old_countries),
        "reference_validation_ids": [r["panoid"] for r in reference["splits"]["validation"]],
        "reference_test_ids": [r["panoid"] for r in reference["splits"]["test"]],
        "geographic_cell_degrees": 0.1, "minimum_cross_split_distance_km": 1.0,
        "minimum_examples": 20, "duplicate_new_images_removed": dropped_duplicates,
    }
    output.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(report, indent=2))
    return report


def compare_reference_validation(report, features, saved, reference_checkpoint):
    """Compare old validation locations with matched and expanded answer choices."""
    countries = report["countries"]
    validation = report["splits"]["validation"]
    offset = len(report["splits"]["train"])
    reference_ids = set(report["reference_validation_ids"])
    positions = [i for i, row in enumerate(validation) if row["panoid"] in reference_ids]
    x = features[[offset + i for i in positions]]
    labels = torch.tensor([countries.index(validation[i]["country_code"]) for i in positions])
    classifier = torch.nn.Linear(512, len(countries))
    classifier.load_state_dict(saved["classifier_state"])
    with torch.no_grad():
        logits = classifier((x - saved["feature_mean"]) / saved["feature_std"])
        original_codes = report["reference_countries"]
        original_indices = [countries.index(code) for code in original_codes]
        restricted = logits[:, original_indices]
        restricted_labels = torch.tensor([original_codes.index(validation[i]["country_code"]) for i in positions])
        matched = {
            "top1": (restricted.argmax(1) == restricted_labels).float().mean().item(),
            "top3": (restricted.topk(min(3, len(original_codes)), dim=1).indices == restricted_labels[:, None]).any(1).float().mean().item(),
        }
        full = {
            "top1": (logits.argmax(1) == labels).float().mean().item(),
            "top3": (logits.topk(min(3, len(countries)), dim=1).indices == labels[:, None]).any(1).float().mean().item(),
        }
    print(f"\nOn the same {len(positions)} reference validation images:")
    previous = reference_checkpoint["validation_metrics"]
    print(f"Previous model, {len(original_codes)} choices: first {previous['top1']:.1%} | top three {previous['top3']:.1%}")
    print(f"Expanded model restricted to those same choices: first {matched['top1']:.1%} | top three {matched['top3']:.1%}")
    print(f"Expanded model using all {len(countries)} choices: first {full['top1']:.1%} | top three {full['top3']:.1%}")
    return {"reference_images": len(positions), "previous_model": previous,
            "expanded_model_matched_choices": matched, "expanded_model_all_choices": full}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-name", default="expanded_clip")
    parser.add_argument("--reference-run", help="Earlier expanded run whose evaluation locations must stay held out")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in [args.run_name, args.reference_run]:
        if name is not None and not re.fullmatch(r"[A-Za-z0-9_]+", name):
            parser.error("Run names must contain only letters, numbers, and underscores.")
    if args.run_name == args.reference_run:
        parser.error("Use a different name for the new experiment.")
    if min(args.batch_size, args.epochs) < 1:
        parser.error("Batch size and epochs must be positive.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = ARTIFACTS / args.run_name
    report = prepare_splits(args, output)
    print(f"Supported countries/territories: {len(report['countries'])}", flush=True)
    print(", ".join(report["countries"]), flush=True)
    for name, rows in report["splits"].items():
        print(f"{name.capitalize()}: {len(rows):,} images", flush=True)
    print(f"Preserved {len(report['reference_validation_ids'])} reference validation and {len(report['reference_test_ids'])} reference test locations.", flush=True)
    print(f"Excluded {len(report['excluded'])} target codes; reasons in {output / 'data_splits.json'}", flush=True)
    if args.prepare_only:
        print("Split preparation only; no model trained.")
        return
    training.OUTPUT = output
    store = {}

    def extractor(records, batch_size):
        values = extract_clip_features(records, batch_size, output_directory=output)
        store["features"] = values
        return values

    training.train(args, report, feature_extractor=extractor,
                   encoder_name="clip-vit-base-patch32", encoder_weights=MODEL_ID)
    saved = torch.load(output / "country_classifier.pt", map_location="cpu", weights_only=True)
    reference_directory = ARTIFACTS / args.reference_run if args.reference_run else ARTIFACTS
    name = "country_classifier.pt" if args.reference_run else "clip_country_classifier.pt"
    reference_checkpoint = torch.load(reference_directory / name, map_location="cpu", weights_only=True)
    comparison = compare_reference_validation(report, store["features"], saved, reference_checkpoint)
    (output / "reference_validation_comparison.json").write_text(json.dumps(comparison, indent=2))
    print("No reserved test images were used for training or model selection.")


if __name__ == "__main__":
    main()
