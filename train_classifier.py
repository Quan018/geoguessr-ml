"""Train a country classifier on frozen ResNet18 features.

Run: python train_classifier.py
Preview the data splits only: python train_classifier.py --prepare-only
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "world_sample"
OUTPUT = ROOT / "artifacts"


def remove_nearby(candidates, reference, distance_km=1.0):
    """Keep a one kilometre buffer from another split, including across borders."""
    if not reference:
        return candidates
    lat = torch.tensor([r["latitude"] for r in reference], dtype=torch.float64)
    lon = torch.tensor([r["longitude"] for r in reference], dtype=torch.float64)
    lat = torch.deg2rad(lat)
    lon = torch.deg2rad(lon)
    kept = []
    for row in candidates:
        point_lat, point_lon = map(math.radians, [row["latitude"], row["longitude"]])
        a = torch.sin((lat - point_lat) / 2).square()
        a += math.cos(point_lat) * torch.cos(lat) * torch.sin((lon - point_lon) / 2).square()
        distances = 6371.0 * 2 * torch.asin(torch.sqrt(a.clamp(0, 1)))
        if distances.min().item() >= distance_km:
            kept.append(row)
    return kept


def prepare_splits(seed, min_examples):
    records = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines()]
    by_country = defaultdict(list)
    seen_panoramas, seen_images = set(), set()
    # Deduplicate the actual photo bytes too, even if IDs differ.
    for row in records:
        digest = hashlib.sha256((DATA / row["file"]).read_bytes()).hexdigest()
        if row["panoid"] in seen_panoramas or digest in seen_images:
            continue
        seen_panoramas.add(row["panoid"])
        seen_images.add(digest)
        by_country[row["country_code"]].append(row)

    splits = {"train": [], "validation": [], "test": []}
    reasons = {}
    for country, rows in sorted(by_country.items()):
        if len(rows) < min_examples:
            reasons[country] = f"Only {len(rows)} examples; need {min_examples} to attempt a split"
            continue
        # Keep photos within the same ~0.1 degree geographic cell together.
        groups = defaultdict(list)
        for row in rows:
            cell = (math.floor(row["latitude"] * 10), math.floor(row["longitude"] * 10))
            groups[cell].append(row)
        if len(groups) < 3:
            reasons[country] = "Fewer than three geographic cells"
            continue
        keys = sorted(groups)
        random.Random(f"{seed}:{country}").shuffle(keys)
        heldout = max(1, round(len(keys) * 0.15))
        assignments = {
            "test": keys[:heldout],
            "validation": keys[heldout:2 * heldout],
            "train": keys[2 * heldout:],
        }
        for split, cells in assignments.items():
            for cell in cells:
                splits[split].extend(groups[cell])

    # Cell boundaries alone do not guarantee physical distance. Add a real buffer.
    splits["validation"] = remove_nearby(splits["validation"], splits["test"])
    splits["train"] = remove_nearby(splits["train"], splits["validation"] + splits["test"])
    counts = {split: Counter(r["country_code"] for r in rows) for split, rows in splits.items()}
    countries = []
    for country in sorted(by_country):
        if country in reasons:
            continue
        sizes = [counts[s][country] for s in ["train", "validation", "test"]]
        if sizes[0] >= 10 and sizes[1] >= 3 and sizes[2] >= 3:
            countries.append(country)
        else:
            reasons[country] = f"Too few after geographic splitting: train/validation/test={sizes}"
    for split in splits:
        splits[split] = sorted(
            (r for r in splits[split] if r["country_code"] in countries),
            key=lambda row: (row["country_code"], row["panoid"]),
        )
    report = {
        "seed": seed,
        "minimum_examples": min_examples,
        "geographic_cell_degrees": 0.1,
        "minimum_cross_split_distance_km": 1.0,
        "countries": countries,
        "excluded": reasons,
        "splits": splits,
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "data_splits.json").write_text(json.dumps(report, indent=2))
    print(f"Supported countries: {len(countries)}", flush=True)
    print(", ".join(countries), flush=True)
    for split, rows in splits.items():
        print(f"{split.capitalize()}: {len(rows):,} images", flush=True)
    print(f"Excluded {len(reasons)} codes with insufficient data. Details: artifacts/data_splits.json", flush=True)
    return report


def extract_features(records, batch_size):
    # Fingerprint the exact images, pretrained weights, and preprocessing choice.
    signature = hashlib.sha256(b"resnet18/IMAGENET1K_V1/default-transform/v1")
    for row in records:
        signature.update(row["file"].encode())
        signature.update(hashlib.sha256((DATA / row["file"]).read_bytes()).digest())
    cache = OUTPUT / f"features_{signature.hexdigest()[:20]}.pt"
    if cache.exists():
        print("Loading cached image features.", flush=True)
        return torch.load(cache, map_location="cpu", weights_only=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights = ResNet18_Weights.IMAGENET1K_V1
    encoder = resnet18(weights=weights)
    encoder.fc = nn.Identity()
    encoder.requires_grad_(False)
    encoder.eval().to(device)
    transform = weights.transforms()
    print(f"Extracting features on {device}; the encoder stays frozen.", flush=True)
    chunks = []
    for start in range(0, len(records), batch_size):
        images = []
        for row in records[start:start + batch_size]:
            with Image.open(DATA / row["file"]) as image:
                images.append(transform(image.convert("RGB")))
        with torch.no_grad():
            chunks.append(encoder(torch.stack(images).to(device)).cpu())
        print(f"Features: {min(start + batch_size, len(records)):,}/{len(records):,}", flush=True)
    features = torch.cat(chunks)
    torch.save(features, cache)
    return features


@torch.no_grad()
def evaluate(classifier, features, labels, number_of_countries):
    classifier.eval()
    logits = classifier(features)
    predicted = logits.argmax(dim=1)
    accuracy = (predicted == labels).float().mean().item()
    top3 = (logits.topk(min(3, number_of_countries), dim=1).indices == labels[:, None]).any(dim=1).float().mean().item()
    recalls = [(predicted[labels == i] == i).float().mean().item() for i in range(number_of_countries)]
    return {"top1": accuracy, "top3": top3, "macro_recall": sum(recalls) / len(recalls)}


def train(args, report, feature_extractor=None, encoder_name="resnet18",
          encoder_weights="IMAGENET1K_V1", run_prefix="", encoder_revision=None):
    countries = report["countries"]
    if len(countries) < 2:
        raise ValueError("Not enough supported countries to train.")
    torch.manual_seed(args.seed)
    # Test images stay untouched: extract only training and validation features.
    training_rows = report["splits"]["train"]
    validation_rows = report["splits"]["validation"]
    records = training_rows + validation_rows
    features = (feature_extractor or extract_features)(records, args.batch_size)
    if features.ndim != 2 or features.shape[0] != len(records) or not torch.isfinite(features).all():
        raise ValueError("Expected finite feature vectors aligned with training and validation rows.")
    label_map = {country: i for i, country in enumerate(countries)}
    labels = torch.tensor([label_map[r["country_code"]] for r in records])
    number_training = len(training_rows)
    x_train, x_val = features[:number_training], features[number_training:]
    y_train, y_val = labels[:number_training], labels[number_training:]
    # Fit scaling using training data alone.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0).clamp_min(1e-6)
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    classifier = nn.Linear(features.shape[1], len(countries))
    counts = torch.bincount(y_train, minlength=len(countries)).float()
    class_weights = counts.sum() / (len(countries) * counts)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.001, weight_decay=0.01)
    best_recall, stale = -1, 0
    history = []
    baseline = max(Counter(y_val.tolist()).values()) / len(y_val)
    print(f"Validation majority-country baseline: {baseline:.1%}", flush=True)
    print("Training only the classifier on CPU; cached feature vectors make this small.", flush=True)
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        order = torch.randperm(len(y_train))
        total_loss = 0
        for indices in order.split(128):
            optimizer.zero_grad()
            logits = classifier(x_train[indices])
            loss = criterion(logits, y_train[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        metrics = evaluate(classifier, x_val, y_val, len(countries))
        training_metrics = evaluate(classifier, x_train, y_train, len(countries))
        history.append({"epoch": epoch, "loss": total_loss / len(y_train), "train_top1": training_metrics["top1"], **metrics})
        print(f"Epoch {epoch:02d} | Train {training_metrics['top1']:.1%} | Validation {metrics['top1']:.1%} | Top 3 {metrics['top3']:.1%} | Average country recall {metrics['macro_recall']:.1%}", flush=True)
        if metrics["macro_recall"] > best_recall:
            best_recall, stale = metrics["macro_recall"], 0
            torch.save({
                "encoder": encoder_name, "encoder_weights": encoder_weights,
                "encoder_revision": encoder_revision, "feature_dimension": features.shape[1],
                "classifier_state": classifier.state_dict(), "countries": countries,
                "feature_mean": mean, "feature_std": std,
                "best_epoch": epoch, "validation_metrics": metrics,
                "split_sha256": hashlib.sha256((OUTPUT / "data_splits.json").read_bytes()).hexdigest(),
            }, OUTPUT / f"{run_prefix}country_classifier.pt")
        else:
            stale += 1
        if stale >= 10:
            print("Stopping because validation country recall has not improved for 10 epochs.")
            break
    (OUTPUT / f"{run_prefix}training_history.json").write_text(json.dumps(history, indent=2))
    saved = torch.load(OUTPUT / f"{run_prefix}country_classifier.pt", weights_only=True)
    print(f"\nSaved model: {OUTPUT / (run_prefix + 'country_classifier.pt')}")
    print(f"Best epoch: {saved['best_epoch']} | Validation: {saved['validation_metrics']}")
    print("Test images have not been used to train or select the model.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--min-examples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.min_examples < 1:
        parser.error("Batch size, epochs, and minimum examples must be positive.")
    # Avoid CPU thread overhead for tiny matrices and keep feature extraction predictable.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = prepare_splits(args.seed, args.min_examples)
    if not args.prepare_only:
        train(args, report)


if __name__ == "__main__":
    main()
