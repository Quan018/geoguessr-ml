"""Audit broad GeoGuessr coverage and plan balanced collection; no photos downloaded.

python audit_coverage.py
Targets are the official Explorer catalog saved in geoguessr_targets.json.
This is a practical baseline, not a guarantee about every custom map/game mode.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import signal

from collect_data import ROOT, SOURCE, load_saved
from collect_full import METADATA_COLUMNS
from collect_targeted import save_json


def scan_metadata(batches, countries, collected, existing, target, stopped=lambda: False):
    """Count all source locations and select one new view per panorama per target."""
    source_rows, source_locations = Counter(), Counter()
    seen_source = {}
    known_selection = set(existing)
    planned = Counter(collected)
    requested = set(countries)
    selected = []
    scanned, conflicts = 0, 0
    for batch in batches:
        if len({len(batch[column]) for column in METADATA_COLUMNS}) != 1:
            raise ValueError("Metadata columns have different lengths.")
        for image_id, panorama, country in zip(*(batch[column] for column in METADATA_COLUMNS)):
            row_index = scanned
            scanned += 1
            if not country or not panorama:
                continue
            source_rows[country] += 1
            if panorama not in seen_source:
                seen_source[panorama] = country
                source_locations[country] += 1
            elif seen_source[panorama] != country:
                conflicts += 1
                continue
            if country in requested and panorama not in known_selection and planned[country] < target:
                selected.append({"row_idx": row_index, "image_id": image_id,
                                 "panoid": panorama, "country_code": country})
                known_selection.add(panorama)
                planned[country] += 1
        if scanned % 50000 == 0:
            print(f"Metadata checked: {scanned:,} rows | Source codes: {len(source_locations)} | New photos planned: {len(selected):,}", flush=True)
        if stopped():
            return {"complete": False, "rows_scanned": scanned}
    return {"complete": True, "rows_scanned": scanned,
            "source_image_rows": dict(source_rows), "source_locations": dict(source_locations),
            "conflicting_country_rows": conflicts,
            "selected": selected, "planned_counts": {c: planned[c] for c in countries}}


def write_report(directory, reference, inventory, collected, trained, target, existing=None):
    targets = reference["countries"]
    source = inventory["source_locations"]
    fields = ["code", "country_or_territory", "collected_locations", "source_locations",
              "current_model_support", "additional_locations_planned", "data_status"]
    rows = []
    existing = existing or set()
    selection_counts = Counter(item["country_code"] for item in inventory["selected"] if item["panoid"] not in existing)
    for entry in targets:
        code = entry["code"]
        available = source.get(code, 0)
        have = collected[code]
        if available == 0:
            status = "not found under this code; check label aliases or another source"
        elif available < 20:
            status = "fewer than 20 source locations; another source needed for a useful split"
        elif have < 20:
            status = "collection needed before attempting a split"
        elif have < target:
            status = "below collection target"
        else:
            status = "collection target met; split eligibility and quality still need checking"
        rows.append({"code": code, "country_or_territory": entry["name"],
                     "collected_locations": have, "source_locations": available,
                     "current_model_support": "yes" if code in trained else "no",
                     "additional_locations_planned": min(selection_counts[code], max(0, target - have)), "data_status": status})
    csv_path = directory / "coverage_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    target_codes = {entry["code"] for entry in targets}
    summary = {
        "scope": reference["scope"], "reference_source": reference["source"],
        "reference_date": reference["reference_date"], "collection_target": target,
        "metadata_rows_scanned": inventory["rows_scanned"],
        "target_countries_and_territories": len(targets),
        "targets_in_current_model": len(target_codes & set(trained)),
        "targets_present_in_source": sum(source.get(c, 0) > 0 for c in target_codes),
        "targets_with_at_least_20_source_locations": sum(source.get(c, 0) >= 20 for c in target_codes),
        "targets_with_at_least_target_source_locations": sum(source.get(c, 0) >= target for c in target_codes),
        "targets_not_found_by_code": [r["country_or_territory"] for r in rows if r["source_locations"] == 0],
        "targets_with_1_to_19_source_locations": [r["country_or_territory"] for r in rows if 0 < r["source_locations"] < 20],
        "source_codes_outside_reference": sorted(set(source) - target_codes),
        "new_images_selected": sum(r["additional_locations_planned"] for r in rows),
        "note": "A 20-location threshold is only an initial split eligibility check, not evidence of adequate training coverage. Code/territory mapping may require review.",
    }
    save_json(directory / "coverage_audit_summary.json", summary)
    return summary, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--refresh", action="store_true", help="Rescan instead of reusing the completed inventory")
    args = parser.parse_args()
    if args.target < 1:
        parser.error("Target must be positive.")
    reference = json.loads((ROOT / "geoguessr_targets.json").read_text())
    countries = [entry["code"] for entry in reference["countries"]]
    directory = ROOT / "data" / "world_sample"
    directory.mkdir(parents=True, exist_ok=True)
    seen, collected = load_saved(directory / "manifest.jsonl", directory)
    cache = directory / f"full_inventory_target{args.target}.json"
    if cache.exists() and not args.refresh:
        inventory = json.loads(cache.read_text())
        if inventory.get("countries") != countries:
            raise ValueError("Target list changed. Use --refresh to build a matching inventory.")
        print("Reusing completed full-source inventory.", flush=True)
    else:
        from datasets import Features, Value, load_dataset
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info(SOURCE).sha
        print(f"Auditing {len(countries)} reference countries/territories across the full source.", flush=True)
        print("Reading IDs and labels only. No photographs will be downloaded.", flush=True)
        stop = False

        def request_stop(signum, frame):
            nonlocal stop
            stop = True
            print("Stopping after the current metadata batch...", flush=True)

        old_handler = signal.signal(signal.SIGINT, request_stop)
        try:
            dataset = load_dataset(SOURCE, split="train", streaming=True, revision=revision,
                                   columns=METADATA_COLUMNS,
                                   features=Features({c: Value("string") for c in METADATA_COLUMNS}))
            inventory = scan_metadata(dataset.iter(batch_size=10000), countries, collected, seen,
                                      args.target, lambda: stop)
        finally:
            signal.signal(signal.SIGINT, old_handler)
        if not inventory["complete"]:
            print("Audit interrupted. No images or models were changed. Rerun to restart the metadata audit.")
            return 130
        inventory.update({"source": SOURCE, "source_revision": revision, "countries": countries,
                          "target": args.target, "counts_before_scan": dict(collected)})
        save_json(cache, inventory)

    # Reuse this selection with the full collector later; this command never downloads photos.
    key = hashlib.sha256(json.dumps({"countries": sorted(countries), "target": args.target,
                                    "source": SOURCE, "format": 1}, sort_keys=True).encode()).hexdigest()[:16]
    save_json(directory / f"full_selection_{key}.json", inventory)
    import torch
    model_path = ROOT / "artifacts" / "clip_country_classifier.pt"
    trained = torch.load(model_path, map_location="cpu", weights_only=True)["countries"] if model_path.exists() else []
    summary, csv_path = write_report(directory, reference, inventory, collected, trained, args.target, existing=seen)
    print("\nCOVERAGE AUDIT SUMMARY")
    for key, value in summary.items():
        if key not in {"scope", "note"}:
            print(f"{key}: {value}")
    print(f"Detailed table: {csv_path}")
    print("No photographs downloaded. Current classifiers and evaluation splits are unchanged.")
    print("Use these counts to choose the next collection budget before starting downloads.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
