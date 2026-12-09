"""Select countries from full Parquet metadata, then download selected row images.

python collect_full.py --countries JO LU KR IE --target 200 --max-new 800
Keeps the current trained models and saved evaluation splits intact.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import signal
import sys
import time
import urllib.parse

from PIL import Image

from collect_data import ROOT, SOURCE, load_saved
from collect_targeted import image_url, save_json
from download_client import DownloadStopped, configure_requests, fetch_bytes

METADATA_COLUMNS = ["image_id", "panoid", "country_code"]


def prepare_image(row):
    payload = fetch_bytes(image_url(row), 10 * 1024 * 1024)
    with Image.open(io.BytesIO(payload)) as photo:
        photo.verify()
        image_format = photo.format
    suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image_format, ".img")
    record = {
        "file": hashlib.sha256(str(row["panoid"]).encode()).hexdigest() + suffix,
        "country_code": row["country_code"], "panoid": row["panoid"],
        "image_id": row["image_id"], "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]), "source": SOURCE, "source_split": "train",
    }
    return record, payload


def select_rows(batches, countries, counts, seen, target, stopped=lambda: False):
    """Keep original row indices: no filtering/shuffling before enumeration."""
    selected = []
    planned = Counter(counts)
    known = set(seen)
    scanned = 0
    requested = set(countries)
    complete = False
    for batch in batches:
        sizes = [len(batch[column]) for column in METADATA_COLUMNS]
        if len(set(sizes)) != 1:
            raise ValueError("Metadata columns do not have matching lengths.")
        for image_id, panorama, country in zip(*(batch[column] for column in METADATA_COLUMNS)):
            row_index = scanned
            scanned += 1
            if country in requested and panorama not in known and planned[country] < target:
                selected.append({"row_idx": row_index, "image_id": image_id,
                                 "panoid": panorama, "country_code": country})
                known.add(panorama)
                planned[country] += 1
            if all(planned[code] >= target for code in countries):
                complete = True
                break
        if scanned % 50000 == 0 or complete:
            print(f"Metadata rows checked: {scanned:,} | New locations selected: {len(selected):,}", flush=True)
        if complete or stopped():
            break
    else:
        # Reaching the end is also a complete scan, even if some countries are scarce.
        complete = True
    return {"selected": selected, "rows_scanned": scanned, "complete": complete,
            "planned_counts": {country: planned[country] for country in countries}}


def metadata_plan(directory, countries, counts, seen, target, stopped, refresh):
    plan_key = hashlib.sha256(json.dumps({"countries": sorted(countries), "target": target,
                                        "source": SOURCE, "format": 1}, sort_keys=True).encode()).hexdigest()[:16]
    plan_path = directory / f"full_selection_{plan_key}.json"
    if plan_path.exists() and not refresh:
        cached = json.loads(plan_path.read_text())
        if cached.get("complete"):
            print("Reusing the completed metadata scan; saved images will be skipped.", flush=True)
            return cached

    # A larger completed audit already contains candidate rows for a smaller
    # collection target. Derive the plan locally instead of rescanning metadata.
    if not refresh:
        for inventory_path in sorted(directory.glob("full_inventory_target*.json")):
            inventory = json.loads(inventory_path.read_text())
            if (not inventory.get("complete") or inventory.get("source") != SOURCE
                    or inventory.get("target", 0) < target
                    or not set(countries).issubset(inventory.get("countries", []))):
                continue
            planned = Counter(counts)
            selected = []
            known = set(seen)
            requested = set(countries)
            for item in inventory["selected"]:
                code = item["country_code"]
                if code in requested and item["panoid"] not in known and planned[code] < target:
                    selected.append(item)
                    known.add(item["panoid"])
                    planned[code] += 1
            plan = {"source": SOURCE, "source_revision": inventory["source_revision"],
                    "countries": countries, "target": target, "complete": True,
                    "rows_scanned": inventory["rows_scanned"], "selected": selected,
                    "planned_counts": {c: planned[c] for c in countries},
                    "counts_before_scan": dict(counts), "derived_from": inventory_path.name}
            save_json(plan_path, plan)
            print("Derived this collection plan from the completed audit. No metadata rescan needed.", flush=True)
            return plan

    from datasets import Features, Value, load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(SOURCE).sha
    print("Scanning full-source metadata: IDs and country codes only, not image bytes.", flush=True)
    print("This may take several minutes. Progress prints every 50,000 rows.", flush=True)
    # Explicit column projection ensures the large image column is not requested.
    # Pin the metadata to a source revision and verify every later row lookup by ID.
    dataset = load_dataset(
        SOURCE, split="train", streaming=True, revision=revision,
        columns=METADATA_COLUMNS,
        features=Features({column: Value("string") for column in METADATA_COLUMNS}),
    )
    plan = select_rows(dataset.iter(batch_size=10000), countries, counts, seen, target, stopped)
    plan.update({"source": SOURCE, "source_revision": revision, "countries": countries,
                 "target": target, "counts_before_scan": dict(counts)})
    save_json(plan_path, plan)
    print(f"Metadata scan: {plan['rows_scanned']:,} rows; selected {len(plan['selected']):,} new panoramas.", flush=True)
    for country in countries:
        print(f"  {country}: {counts[country]} saved; {plan['planned_counts'][country]} available in this plan", flush=True)
    return plan


def fetch_selected_image(selection, stopped):
    if stopped():
        return None
    parameters = {"dataset": SOURCE, "config": "default", "split": "train",
                  "offset": selection["row_idx"], "length": 1}
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(parameters)
    result = json.loads(fetch_bytes(url, 8 * 1024 * 1024))
    entries = result.get("rows", [])
    if len(entries) != 1 or entries[0].get("row_idx") != selection["row_idx"]:
        raise ValueError("The row service did not return the selected row index.")
    row = entries[0]["row"]
    for key in METADATA_COLUMNS:
        if row.get(key) != selection[key]:
            raise ValueError(f"Dataset ordering/revision mismatch in {key}; no image was saved for this row.")
    for key in ("latitude", "longitude"):
        if key in selection and abs(float(row[key]) - float(selection[key])) > 1e-8:
            raise ValueError("Selected coordinates changed; no image was saved for this row.")
    record, payload = prepare_image(row)
    record["collection_method"] = "full_metadata_then_row_lookup"
    record["source_row_idx"] = selection["row_idx"]
    return record, payload


def collect(args):
    directory = ROOT / "data" / "world_sample"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    seen, counts = load_saved(manifest, directory)
    countries = list(dict.fromkeys(code.upper() for code in args.countries))
    if any(len(code) != 2 or not code.isascii() or not code.isalpha() for code in countries):
        raise ValueError("Use two-letter country codes, for example JO LU KR IE.")
    before = {country: counts[country] for country in countries}
    if all(counts[country] >= args.target for country in countries):
        print("All requested countries already meet the target. Nothing to download.")
        return 0
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        print("\nStopping after the current metadata batch or in-flight downloads...", flush=True)

    old_handler = signal.signal(signal.SIGINT, request_stop)
    configure_requests(interval=args.request_interval, stopped=lambda: stop)
    added, errors = 0, []
    plan = None
    try:
        plan = (load_selection_plan(args.selection_plan) if getattr(args, "selection_plan", None)
                else metadata_plan(directory, countries, counts, seen, args.target,
                                   lambda: stop, args.refresh_plan))
        if stop:
            print("Metadata scan stopped. Rerunning may restart the metadata scan; no saved photos are lost.")
            return 130
        pending = []
        planned_counts = Counter(counts)
        for item in plan["selected"]:
            country = item["country_code"]
            if item["panoid"] not in seen and planned_counts[country] < args.target:
                pending.append(item)
                planned_counts[country] += 1
        # Fetch the countries in the requested order, so missing-country coverage
        # (JO/LU in this experiment) improves before we add more common examples.
        priority = {country: i for i, country in enumerate(countries)}
        if not getattr(args, "selection_plan", None):
            pending.sort(key=lambda item: (priority[item["country_code"]], item["row_idx"]))
        pending = pending[:args.max_new]
        print(f"Downloading up to {len(pending):,} selected images. Existing files, models, and splits stay intact.", flush=True)
        print(f"Requests are spaced by at least {args.request_interval:g}s; service-requested cooldowns are automatic.", flush=True)
        if args.plan_only:
            estimated_hours = len(pending) * 2 * args.request_interval / 3600
            print(f"Plan only: {len(pending):,} new photos across {len(countries)} eligible country codes.", flush=True)
            print(f"Request pacing alone: approximately {estimated_hours:.1f} hours, plus network time and cooldowns.", flush=True)
            return 0
        with manifest.open("a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
            # Submit small chunks so Ctrl+C does not leave hundreds of queued requests.
            for start in range(0, len(pending), args.workers * 3):
                if stop:
                    break
                futures = [pool.submit(fetch_selected_image, item, lambda: stop)
                           for item in pending[start:start + args.workers * 3]]
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        if result is None:
                            continue
                        record, payload = result
                    except DownloadStopped:
                        continue
                    except Exception as error:
                        errors.append(f"{type(error).__name__}: {error}")
                        print(f"Image skipped: {errors[-1]}", flush=True)
                        if "mismatch" in str(error):
                            stop = True
                        continue
                    destination = directory / record["file"]
                    temporary = destination.with_suffix(destination.suffix + ".part")
                    temporary.write_bytes(payload)
                    temporary.replace(destination)
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    seen.add(record["panoid"])
                    counts[record["country_code"]] += 1
                    added += 1
                    if added % 10 == 0 or added == len(pending):
                        print(f"Saved {added}/{len(pending)} new images | " + " | ".join(f"{c}: {counts[c]}" for c in countries), flush=True)
                if len(errors) >= 5:
                    print("Stopping after repeated errors. Share the summary before rerunning.", flush=True)
                    break
    finally:
        signal.signal(signal.SIGINT, old_handler)
        report = {"source": SOURCE, "target": args.target, "added": added,
                  "before": before, "after": {c: counts[c] for c in countries}, "errors": errors,
                  "metadata_rows_scanned": plan["rows_scanned"] if plan else None,
                  "plan_only": args.plan_only}
        report_name = "full_collection_plan_preview.json" if args.plan_only else "full_collection_report.json"
        if getattr(args, "selection_plan", None):
            report_name = "expansion_collection_plan_preview.json" if args.plan_only else "expansion_collection_report.json"
        save_json(directory / report_name, report)
        print(f"\nNew images saved: {added}")
        for country in countries:
            print(f"{country}: {before[country]} -> {counts[country]}")
        print("Current classifiers and saved evaluation splits were not modified.")
        print("Do not rerun the old trainers yet; we will prepare a separate expanded experiment.")
    return 1 if errors else (130 if stop else 0)


def load_selection_plan(path):
    """Accept a pinned, protected expansion plan; never rebuild it implicitly."""
    # Older planners wrote directly to the final name. Allow an in-flight write
    # to finish; new planners publish the complete plan atomically.
    for attempt in range(3):
        try:
            plan = json.loads(Path(path).read_text())
            break
        except json.JSONDecodeError:
            if attempt == 2:
                raise
            time.sleep(0.2)
    if plan.get("source") != SOURCE or not plan.get("complete") or not plan.get("source_revision"):
        raise ValueError("Expected a completed selection plan for the current source.")
    reference_run = plan.get("reference_run", "")
    if not reference_run or Path(reference_run).name != reference_run:
        raise ValueError("Selection plan needs a protected reference run.")
    reference = ROOT / "artifacts" / reference_run
    for filename, field in (("data_splits.json", "reference_split_sha256"),
                            ("country_classifier.pt", "reference_model_sha256")):
        if hashlib.sha256((reference / filename).read_bytes()).hexdigest() != plan.get(field):
            raise ValueError("The protected reference changed; rebuild the selection plan.")
    selected = plan.get("selected", [])
    if len({r["panoid"] for r in selected}) != len(selected):
        raise ValueError("Selection plan contains duplicate panorama IDs.")
    if any(r["country_code"] not in plan["countries"] for r in selected):
        raise ValueError("Selection plan contains an unexpected country.")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", default=["JO", "LU", "KR", "IE"])
    parser.add_argument("--all-targets", action="store_true", help="Use the broad Explorer reference list instead of --countries")
    parser.add_argument("--min-source-locations", type=int, default=20, help="For --all-targets, skip codes with fewer source locations")
    parser.add_argument("--plan-only", action="store_true", help="Preview the collection plan without downloading photos")
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--max-new", type=int, default=800)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--request-interval", type=float, default=4.0, help="Minimum gap in seconds between all row and image requests")
    parser.add_argument("--refresh-plan", action="store_true", help="Rebuild a completed metadata selection")
    parser.add_argument("--selection-plan", type=Path, help="Use a protected plan from plan_expansion.py in its balanced order")
    args = parser.parse_args()
    if args.selection_plan:
        if args.all_targets or args.refresh_plan:
            parser.error("A protected selection plan cannot be combined with --all-targets or --refresh-plan.")
        plan = load_selection_plan(args.selection_plan)
        args.countries, args.target = plan["countries"], plan["target"]
    if args.all_targets:
        reference = json.loads((ROOT / "geoguessr_targets.json").read_text())
        args.countries = [entry["code"] for entry in reference["countries"]]
        # Start with unsupported countries and low-count classes for broad coverage.
        directory = ROOT / "data" / "world_sample"
        _, counts = load_saved(directory / "manifest.jsonl", directory)
        inventories = []
        for path in directory.glob("full_inventory_target*.json"):
            inventory = json.loads(path.read_text())
            if inventory.get("complete") and set(args.countries).issubset(inventory.get("countries", [])):
                inventories.append(inventory)
        if not inventories:
            parser.error("Run audit_coverage.py before collecting the broad reference list.")
        inventory = max(inventories, key=lambda item: item["target"])
        available = inventory["source_locations"]
        excluded = [code for code in args.countries if available.get(code, 0) < args.min_source_locations]
        args.countries = [code for code in args.countries if code not in excluded]
        print(f"Broad collection: {len(args.countries)} codes have at least {args.min_source_locations} source locations.", flush=True)
        print(f"Skipping {len(excluded)} sparse/missing source codes for this pass; they remain on our coverage gap list.", flush=True)
        if not args.countries:
            parser.error("No target country meets the source-location threshold.")
        model_path = ROOT / "artifacts" / "clip_country_classifier.pt"
        trained = set()
        if model_path.exists():
            import torch
            trained = set(torch.load(model_path, map_location="cpu", weights_only=True)["countries"])
        args.countries.sort(key=lambda code: (code in trained, counts[code], code))
    if min(args.target, args.max_new, args.workers, args.min_source_locations) < 1 or args.workers > 8 or args.request_interval < 1:
        parser.error("Use positive limits and between one and eight workers.")
    return collect(args)


if __name__ == "__main__":
    sys.exit(main())
