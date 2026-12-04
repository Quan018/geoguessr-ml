"""Add images for specific countries without replaying the full image stream.

Example: python collect_targeted.py --countries JO LU KR IE --target 200
Uses the public Hugging Face dataset-viewer /filter API and downloads selected images.
Existing models and saved data splits are not modified.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

from collect_data import ROOT, SOURCE, load_saved

API = "https://datasets-server.huggingface.co/filter"


def fetch_bytes(url, limit):
    """Retry short-lived failures; do not print temporary signed image URLs."""
    for attempt in range(4):
        request = urllib.request.Request(url, headers={"User-Agent": "GeoGuessr-ML-Educational-Project/0.2"})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = response.read(limit + 1)
            if len(payload) > limit:
                raise ValueError("Response exceeded the expected size limit.")
            return payload
        except urllib.error.HTTPError as error:
            if error.code in {429, 500, 502, 503, 504} and attempt < 3:
                delay = min(20, 2 ** (attempt + 1))
                print(f"Service returned HTTP {error.code}; retrying in {delay}s...", flush=True)
                time.sleep(delay)
                continue
            detail = ""
            try:
                body = json.loads(error.read(4096))
                if isinstance(body, dict):
                    detail = str(body.get("error", body.get("error_code", "")))[:350]
            except (OSError, ValueError):
                pass
            raise RuntimeError(f"HTTP {error.code} from the dataset service" + (": " + detail if detail else "")) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError("Could not connect to the dataset service. Check the connection and rerun.") from None


def fetch_page(country, offset):
    parameters = {
        "dataset": SOURCE, "config": "default", "split": "train",
        "where": f'"country_code"=\'{country}\'',
        "offset": offset, "length": 100,
    }
    url = API + "?" + urllib.parse.urlencode(parameters)
    result = json.loads(fetch_bytes(url, 8 * 1024 * 1024))
    if "rows" not in result:
        raise ValueError("The service did not return dataset rows. Please share this error before continuing.")
    if result.get("partial"):
        print("Note: the service reports a partial index; results may not cover the full source.", flush=True)
    return result


def image_url(row):
    """The viewer represents an image as one or more downloadable image assets."""
    assets = row["image"]
    if isinstance(assets, dict):
        assets = [assets]
    if not isinstance(assets, list):
        raise ValueError("Unexpected image metadata format.")
    assets = [item for item in assets if isinstance(item, dict) and item.get("src")]
    if not assets:
        raise ValueError("No downloadable image asset in this row.")
    asset = max(assets, key=lambda item: (item.get("width") or 0) * (item.get("height") or 0))
    url = asset["src"]
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS image asset.")
    return url


def check_full_access():
    """Check row access beyond the partial search index, without downloading photos."""
    print("Checking individual row access beyond the partial country-search index...", flush=True)
    print("This requests two small metadata responses, not the full dataset or any images.", flush=True)
    passed = True
    for offset in (100000, 1000000):
        parameters = {"dataset": SOURCE, "config": "default", "split": "train", "offset": offset, "length": 1}
        url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(parameters)
        try:
            result = json.loads(fetch_bytes(url, 8 * 1024 * 1024))
            entries = result.get("rows", [])
            if len(entries) != 1 or entries[0].get("row_idx") != offset:
                raise ValueError("The service did not return the requested row.")
            row = entries[0]["row"]
            image_url(row)
            print(f"Row {offset:,}: available | country {row['country_code']} | image link present", flush=True)
        except (RuntimeError, ValueError, KeyError) as error:
            passed = False
            print(f"Row {offset:,}: unavailable | {error}", flush=True)
    print("No dataset files, images, models, or evaluation splits were changed.", flush=True)
    return 0 if passed else 1


def prepare_image(row):
    payload = fetch_bytes(image_url(row), 10 * 1024 * 1024)
    with Image.open(io.BytesIO(payload)) as photo:
        photo.verify()
        image_format = photo.format
    suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image_format, ".img")
    filename = hashlib.sha256(str(row["panoid"]).encode()).hexdigest() + suffix
    record = {
        "file": filename,
        "country_code": row["country_code"],
        "panoid": row["panoid"],
        "image_id": row["image_id"],
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "source": SOURCE,
        "source_split": "train",
        "collection_method": "dataset_viewer_filter",
    }
    return record, payload


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def collect(args):
    directory = ROOT / "data" / "world_sample"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    state_path = directory / "targeted_progress.json"
    report_path = directory / "targeted_collection_report.json"
    seen, counts = load_saved(manifest, directory)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    requested = args.countries or sorted(counts, key=lambda code: (counts[code], code))
    requested = list(dict.fromkeys(code.upper() for code in requested))
    if not requested:
        raise ValueError("No country codes found. Supply --countries JO LU KR IE, for example.")
    if any(len(code) != 2 or not code.isascii() or not code.isalpha() for code in requested):
        raise ValueError("Use two-letter codes such as JO, LU, KR, or IE.")
    report = {"source": SOURCE, "target": args.target, "countries": {}, "new_images": 0}
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        print("\nStop requested. Finishing the current page of downloads...", flush=True)

    original_handler = signal.signal(signal.SIGINT, request_stop)
    print(f"Target: {args.target} images per requested country, including images already saved.", flush=True)
    print(f"At most {args.max_new} new images this run; models and data splits remain unchanged.", flush=True)
    try:
        with manifest.open("a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
            for country in requested:
                if stop or report["new_images"] >= args.max_new:
                    break
                before = counts[country]
                detail = {"before": before, "after": before, "status": "already at target"}
                report["countries"][country] = detail
                if before >= args.target:
                    print(f"{country}: already has {before}; skipping.", flush=True)
                    continue
                offset = int(state.get(country, {}).get("offset", 0))
                detail["status"] = "page limit reached; rerun to continue"
                print(f"\n{country}: {before}/{args.target}. Requesting this country directly...", flush=True)
                try:
                    for page_number in range(args.max_pages):
                        if stop or report["new_images"] >= args.max_new:
                            detail["status"] = "stopped before target"
                            break
                        result = fetch_page(country, offset)
                        entries = result["rows"]
                        if not entries:
                            detail["status"] = "no more matching rows in the service index"
                            break
                        candidates = []
                        page_seen = set()
                        available = min(args.target - counts[country], args.max_new - report["new_images"])
                        for entry in entries:
                            row = entry["row"]
                            if row["country_code"] != country:
                                raise ValueError("The service returned a country that does not match the filter.")
                            panorama = row.get("panoid")
                            if not panorama or panorama in seen or panorama in page_seen:
                                continue
                            page_seen.add(panorama)
                            candidates.append(row)
                            if len(candidates) >= available:
                                break
                        futures = [pool.submit(prepare_image, row) for row in candidates]
                        failures = 0
                        for future in futures:
                            try:
                                record, payload = future.result()
                            except Exception as error:
                                failures += 1
                                print(f"  Image download skipped: {type(error).__name__}: {error}", flush=True)
                                continue
                            destination = directory / record["file"]
                            temporary = destination.with_suffix(destination.suffix + ".part")
                            temporary.write_bytes(payload)
                            temporary.replace(destination)
                            log.write(json.dumps(record) + "\n")
                            log.flush()
                            seen.add(record["panoid"])
                            counts[country] += 1
                            report["new_images"] += 1
                        detail["after"] = counts[country]
                        print(f"  {country}: {counts[country]}/{args.target} | New this run: {report['new_images']}", flush=True)
                        # Retain this page if the quota cut it short or a download failed.
                        # Completed panoramas will be skipped when this page is revisited.
                        if not failures and counts[country] < args.target and report["new_images"] < args.max_new:
                            offset += len(entries)
                        state[country] = {"offset": offset}
                        save_json(state_path, state)
                        save_json(report_path, report)
                        if counts[country] >= args.target:
                            detail["status"] = "target reached"
                            break
                        if failures:
                            detail["status"] = "download failures; rerun to retry this page"
                            break
                        if len(entries) < 100:
                            detail["status"] = "no more matching rows in the service index"
                            break
                        time.sleep(0.5)
                except (RuntimeError, ValueError, KeyError) as error:
                    detail["status"] = "service error: " + str(error)
                    print(f"  {country}: {detail['status']}", flush=True)
                detail["after"] = counts[country]
                save_json(report_path, report)
    finally:
        signal.signal(signal.SIGINT, original_handler)
        save_json(report_path, report)
        print(f"\nNew images saved: {report['new_images']}")
        for country, detail in report["countries"].items():
            print(f"{country}: {detail['before']} -> {detail['after']} | {detail['status']}")
        print(f"Report: {report_path}")
        print("These new images have not been used for training yet. Do not rerun the old trainer until we set up the expanded experiment.")
    if stop:
        return 130
    return 1 if any("error" in d["status"] or "failures" in d["status"] for d in report["countries"].values()) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", help="Country codes; default: existing codes, smallest counts first")
    parser.add_argument("--target", type=int, default=200, help="Desired TOTAL images per country, including existing ones")
    parser.add_argument("--max-new", type=int, default=2000, help="Maximum new image downloads per run")
    parser.add_argument("--max-pages", type=int, default=40, help="Maximum 100-row API pages per country per run")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent image downloads")
    parser.add_argument("--check-full-access", action="store_true", help="Probe row access beyond the partial filter index, without downloading images")
    args = parser.parse_args()
    if args.check_full_access:
        return check_full_access()
    if min(args.target, args.max_new, args.max_pages, args.workers) < 1:
        parser.error("All limits must be positive.")
    if args.workers > 8:
        parser.error("Use at most eight concurrent image downloads.")
    return collect(args)


if __name__ == "__main__":
    sys.exit(main())
