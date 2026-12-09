"""Audit validation errors and plan a geographically varied, bounded download.

python plan_expansion.py --audit-only
python plan_expansion.py
python collect_full.py --selection-plan .local-demo/expansion/selection.json --max-new 2000
Only validation photographs are evaluated. Test metadata is used for exclusion.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/world_sample"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cell(row):
    return (math.floor(float(row["latitude"]) * 10), math.floor(float(row["longitude"]) * 10))


def protected(row, heldout):
    """Exclude shared cells and a one-kilometre buffer, including across borders."""
    lat, lon = float(row["latitude"]), float(row["longitude"])
    if not math.isfinite(lat + lon) or abs(lat) > 90 or abs(lon) > 180:
        return True
    point = cell(row)
    for other in heldout:
        if point == cell(other):
            return True
        other_lat, other_lon = float(other["latitude"]), float(other["longitude"])
        if abs(lat - other_lat) > 1 / 110:
            continue
        a, b = math.radians(lat), math.radians(other_lat)
        value = math.sin((a-b)/2)**2 + math.cos(a)*math.cos(b)*math.sin(math.radians(lon-other_lon)/2)**2
        if 6371 * 2 * math.asin(math.sqrt(min(1, max(0, value)))) < 1:
            return True
    return False


def allocate(audit, counts, available, target=500, budget=2000, country_limit=8):
    """Rank smoothed validation error; allocate round-robin within the cap."""
    ranked = sorted((row for row in audit if row["validation_count"] >= 10
                     and min(target, available.get(row["code"], 0)) > counts[row["code"]]),
                    key=lambda r: ((r["correct"] + 1) / (r["validation_count"] + 2), r["code"]))
    chosen = ranked[:country_limit]
    quotas = Counter()
    while sum(quotas.values()) < budget:
        added = False
        for row in chosen:
            code = row["code"]
            capacity = max(0, min(target, available.get(code, 0)) - counts[code])
            if quotas[code] < capacity and sum(quotas.values()) < budget:
                quotas[code] += 1
                added = True
        if not added:
            break
    return dict(quotas)


def metadata_batches(source, revision, columns):
    """Read projected Parquet columns directly, without a training DataLoader."""
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as parquet
    files = sorted(path for path in HfApi().list_repo_files(source, repo_type="dataset", revision=revision)
                   if path.startswith("data/train-") and path.endswith(".parquet"))
    if not files:
        raise ValueError("Pinned source contains no training Parquet files.")
    fs = HfFileSystem()
    for path in files:
        with fs.open(f"datasets/{source}@{revision}/{path}", "rb", cache_type="none") as stream:
            reader = parquet.ParquetFile(stream)
            for batch in reader.iter_batches(batch_size=10000, columns=columns):
                yield batch.to_pydict()


def expanded_training_report(reference, rows, selected):
    """Extend training only; inspect held-out metadata but never photographs."""
    by_id = {r["panoid"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Collection manifest contains duplicate panorama IDs.")
    old_ids = set()
    for group in reference["splits"].values():
        for row in group:
            current = by_id.get(row["panoid"])
            if not current or any(current[k] != row[k] for k in ("file", "country_code", "latitude", "longitude")):
                raise ValueError("A protected reference location changed.")
            old_ids.add(row["panoid"])
    selected_ids = {r["panoid"] for r in selected}
    if len(selected_ids) != len(selected) or selected_ids & old_ids:
        raise ValueError("Expansion selections overlap protected reference IDs or each other.")
    if selected_ids - set(by_id):
        raise ValueError("Expansion download is incomplete. Finish collection before training.")
    heldout = reference["splits"]["validation"] + reference["splits"]["test"]
    additions = []
    for selection in selected:
        row = by_id[selection["panoid"]]
        if row["country_code"] not in reference["countries"]:
            raise ValueError("This experiment keeps exactly the same supported countries.")
        if any(row[k] != selection[k] for k in ("country_code", "latitude", "longitude")):
            raise ValueError("Collected location differs from its expansion plan.")
        if protected(row, heldout):
            raise ValueError("Expansion crosses a protected geographic boundary.")
        additions.append(row)
    result = dict(reference)
    result["splits"] = {**reference["splits"], "train": reference["splits"]["train"] + additions}
    result["expansion_train_additions"] = len(additions)
    return result


def audit_validation(reference, output):
    split_path = reference / "data_splits.json"
    model_path = reference / "country_classifier.pt"
    report = json.loads(split_path.read_text())
    signature = {"model_sha256": digest(model_path), "split_sha256": digest(split_path)}
    cache = output / "validation_audit.json"
    if cache.exists():
        previous = json.loads(cache.read_text())
        if previous.get("signature") == signature:
            return previous, report
    import torch
    from train_finetune import batches, configure_encoder, restore_encoder_state
    from clip_features import load_encoder
    from torch import nn
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    if saved["split_sha256"] != digest(split_path) or saved["countries"] != report["countries"]:
        raise ValueError("Reference checkpoint and split do not match.")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(4)
    encoder, transform = load_encoder(device)
    configure_encoder(encoder)
    restore_encoder_state(encoder, saved)
    encoder.requires_grad_(False).eval()
    head = nn.Linear(512, len(saved["countries"])).to(device)
    head.load_state_dict(saved["classifier_state"])
    head.eval()
    mean, std = (saved[k].to(device) for k in ("feature_mean", "feature_std"))
    labels = {c: i for i, c in enumerate(saved["countries"])}
    confusion = Counter()
    counts, correct = Counter(), Counter()
    top3 = 0
    print(f"Auditing {len(report['splits']['validation']):,} validation images on {device}; test images will not be opened.", flush=True)
    with torch.inference_mode():
        for pixels, targets in batches(report["splits"]["validation"], transform, labels, 16, device):
            scores = head((encoder(pixels)-mean)/std).cpu()
            targets = targets.cpu()
            top3 += (scores.topk(3, dim=1).indices == targets[:,None]).any(1).sum().item()
            for truth, pred in zip(targets.tolist(), scores.argmax(1).tolist()):
                a, b = saved["countries"][truth], saved["countries"][pred]
                counts[a] += 1
                correct[a] += int(a == b)
                if a != b: confusion[(a,b)] += 1
    rows = [{"code": c, "validation_count": counts[c], "correct": correct[c],
             "recall": correct[c]/counts[c],
             "confusions": [{"predicted": b, "count": n} for (a,b),n in confusion.most_common() if a == c][:3]}
            for c in saved["countries"]]
    metrics = {"top1": sum(correct.values())/sum(counts.values()), "top3": top3/sum(counts.values()),
               "macro_recall": sum(r["recall"] for r in rows)/len(rows)}
    if any(abs(metrics[k]-saved["validation_metrics"][k]) > .002 for k in metrics):
        raise ValueError(f"Validation does not reproduce reference: {metrics}")
    result = {"signature": signature, "metrics": metrics, "countries": rows}
    cache.write_text(json.dumps(result, indent=2))
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", default="clip_small_updates_lr1e6_w1")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--country-limit", type=int, default=8)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if min(args.budget, args.target, args.country_limit) < 1 or Path(args.reference_run).name != args.reference_run:
        parser.error("Use positive limits and a simple reference run name.")
    output = ROOT / ".local-demo/expansion"
    output.mkdir(parents=True, exist_ok=True)
    if not args.audit_only:
        # Keep model/GPU initialization out of the metadata-only process.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--audit-only",
                        "--reference-run", args.reference_run], check=True)
    audit, report = audit_validation(ROOT / "artifacts" / args.reference_run, output)
    print("Reference validation:", audit["metrics"], flush=True)
    if args.audit_only:
        print("Validation audit saved. No collection or model changes.")
        return
    manifest = DATA / "manifest.jsonl"
    existing = [json.loads(line) for line in manifest.read_text().splitlines()]
    counts = Counter(r["country_code"] for r in existing)
    inventory = json.loads((DATA / "full_inventory_target200.json").read_text())
    quotas = allocate(audit["countries"], counts, inventory["source_locations"], args.target, args.budget, args.country_limit)
    if not quotas:
        raise ValueError("No eligible countries with unused source locations.")
    print("New-location budgets:", quotas, flush=True)
    from collect_data import SOURCE
    columns = ["image_id", "panoid", "country_code", "latitude", "longitude"]
    revision = inventory["source_revision"]
    seen = {r["panoid"] for r in existing}
    pools = defaultdict(dict)
    current_cells = Counter((r["country_code"], cell(r)) for r in existing)
    scanned = 0
    print("Scanning pinned metadata only; selecting across geographic cells. No images downloaded yet.", flush=True)
    progress = 100000
    for batch in metadata_batches(SOURCE, revision, columns):
        for values in zip(*(batch[c] for c in columns)):
            row = dict(zip(columns, values)); row["row_idx"] = scanned; scanned += 1
            code = row["country_code"]
            if code not in quotas or row["panoid"] in seen:
                continue
            key = cell(row)
            rank = hashlib.sha256(row["panoid"].encode()).hexdigest()
            old = pools[code].get(key)
            if old is None or rank < old[0]: pools[code][key] = (rank, row)
        if scanned >= progress:
            print(f"Metadata rows checked: {scanned:,}", flush=True)
            progress = scanned + 100000
    heldout = report["splits"]["validation"] + report["splits"]["test"]
    buckets = {}
    for code, quota in quotas.items():
        candidates = sorted(pools[code].values(), key=lambda item: (current_cells[(code, cell(item[1]))], item[0]))
        safe = []
        for _, row in candidates:
            if not protected(row, heldout): safe.append(row)
            if len(safe) == quota: break
        buckets[code] = safe
        print(f"{code}: {len(safe)}/{quota} geographically separated locations planned", flush=True)
    # Interleave countries so an interrupted collection remains balanced.
    selected = []
    for index in range(max(map(len, buckets.values()), default=0)):
        selected.extend(rows[index] for rows in buckets.values() if index < len(rows))
    plan = {"source": SOURCE, "source_revision": revision, "complete": True,
            "countries": list(quotas), "target": args.target, "selected": selected,
            "rows_scanned": scanned, "reference_run": args.reference_run,
            "reference_split_sha256": audit["signature"]["split_sha256"],
            "reference_model_sha256": audit["signature"]["model_sha256"],
            "manifest_sha256": digest(manifest), "quotas": quotas,
            "selection_method": "validation-error priority; one location per 0.1-degree cell; heldout cells and 1km buffer excluded"}
    temporary = output / "selection.tmp"
    temporary.write_text(json.dumps(plan, indent=2))
    temporary.replace(output / "selection.json")
    print(f"Plan saved: {output / 'selection.json'} | {len(selected):,} new images | about {len(selected)*8/3600:.1f} hours of request pacing, plus network and cooldowns.", flush=True)


if __name__ == "__main__": main()
