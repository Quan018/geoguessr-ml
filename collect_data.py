"""Collect a bounded, broad-country sample for our first training experiment.

Run inside the project's virtual environment: python collect_data.py
No model is trained here. We preserve coordinates to make location-aware splits later.
"""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = "josefbednar/world-streetview-500k"


def load_saved(manifest, directory):
    """Count completed files so rerunning does not duplicate saved examples."""
    seen = set()
    counts = Counter()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError("The manifest has an incomplete line. Ask for help before rerunning.")
            if row["panoid"] in seen:
                raise ValueError("Duplicate panorama in manifest; ask for help before rerunning.")
            if not (directory / row["file"]).is_file():
                raise ValueError("A recorded image is missing. Ask for help before rerunning.")
            seen.add(row["panoid"])
            counts[row["country_code"]] += 1
    return seen, counts


def print_summary(counts):
    print(f"\nSaved {sum(counts.values()):,} unique panoramas across {len(counts)} country codes.")
    print("Images per country:")
    for country, count in sorted(counts.items()):
        print(f"  {country}: {count}")
    print("\nCoverage is limited to these saved codes; this is not a trained model yet.")


def collect(args):
    from datasets import Image as DatasetImage, load_dataset
    from PIL import Image as PILImage

    directory = ROOT / "data" / "world_sample"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    seen, counts = load_saved(manifest, directory)
    print(f"Already saved: {len(seen):,} images.", flush=True)
    print(f"Reading at most {args.max_rows:,} source rows; keeping at most {args.per_country} per country.", flush=True)
    print("This may transfer several GB. Ctrl+C stops safely between examples.", flush=True)

    dataset = load_dataset(SOURCE, split="train", streaming=True)
    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    scanned = 0
    skipped_images = 0
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("\nStop requested; finishing the current read/write...", flush=True)

    original_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with manifest.open("a", encoding="utf-8") as log:
            # take() bounds source rows, including skipped views/countries.
            for row in dataset.take(args.max_rows):
                if interrupted:
                    break
                scanned += 1
                if scanned % 1000 == 0:
                    print(f"Read {scanned:,} rows | Saved {sum(counts.values()):,} images | {len(counts)} countries", flush=True)

                country = str(row["country_code"] or "").strip().upper()
                panorama = str(row["panoid"] or "").strip()
                if not panorama or len(country) != 2 or not country.isalpha():
                    continue
                if panorama in seen or counts[country] >= args.per_country:
                    continue

                payload = row["image"].get("bytes")
                if not payload:
                    raise ValueError("Expected inline image bytes; the dataset format may have changed.")
                try:
                    with PILImage.open(io.BytesIO(payload)) as photo:
                        photo.verify()
                        image_format = photo.format
                except (OSError, ValueError, SyntaxError):
                    skipped_images += 1
                    continue
                suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image_format, ".img")
                filename = hashlib.sha256(panorama.encode()).hexdigest() + suffix
                record = {
                    "file": filename,
                    "country_code": country,
                    "panoid": panorama,
                    "image_id": row["image_id"],
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "source": SOURCE,
                    "source_split": "train",
                }
                # Finish each image + manifest write before handling Ctrl+C.
                # A restarted run can safely overwrite an unrecorded image.
                (directory / filename).write_bytes(payload)
                log.write(json.dumps(record) + "\n")
                log.flush()
                seen.add(panorama)
                counts[country] += 1
                if interrupted:
                    break
    finally:
        signal.signal(signal.SIGINT, original_handler)
        print_summary(counts)
        print(f"Unreadable images skipped: {skipped_images}")
        print(f"Manifest: {manifest}")
        print("Rerunning replays the source stream and skips recorded images; network reads may repeat.")
    return 130 if interrupted else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rows", type=int, default=40000)
    parser.add_argument("--per-country", type=int, default=200)
    parser.add_argument("--summary", action="store_true", help="Show existing counts without network access")
    args = parser.parse_args()
    if args.max_rows < 1 or args.per_country < 1:
        parser.error("Limits must be positive.")
    if args.summary:
        directory = ROOT / "data" / "world_sample"
        _, counts = load_saved(directory / "manifest.jsonl", directory)
        print_summary(counts)
        return 0
    return collect(args)


if __name__ == "__main__":
    sys.exit(main())
