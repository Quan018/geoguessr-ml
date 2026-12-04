"""Lesson 1: load image/label pairs and inspect the images. No ML yet."""

import argparse
import csv
import html
from pathlib import Path
import sys
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent


def load_samples():
    # Each row pairs an image with the answer we eventually want to predict.
    with (ROOT / "samples.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def download_image(sample):
    destination = ROOT / "data" / (sample["image_id"] + ".jpg")
    if destination.exists() and destination.read_bytes().startswith(b"\xff\xd8"):
        return destination
    print("Downloading example:", sample["image_id"])
    request = urllib.request.Request(sample["url"], headers={"User-Agent": "ML-Learning-Project/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        image = response.read(10_000_001)
    if len(image) > 10_000_000 or not image.startswith(b"\xff\xd8"):
        raise ValueError("The server did not return an expected JPEG image.")
    destination.parent.mkdir(exist_ok=True)
    destination.write_bytes(image)
    return destination


def make_gallery(samples):
    cards = []
    for index, sample in enumerate(samples, start=1):
        image_path = "data/" + sample["image_id"] + ".jpg"
        cards.append(f'''<article><h2>Scene {index}</h2>
        <img src="{html.escape(image_path)}" alt="Street scene {index}">
        <details><summary>Reveal country label</summary>
        <p><strong>{html.escape(sample['country'])}</strong></p></details>
        <p class="credit">Photo: {html.escape(sample['creator'])}, via OpenStreetView-5M.
        <a href="{html.escape(sample['url'])}">Original image</a></p></article>''')
    return '''<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>GeoGuessr ML: First Images</title><style>
    body{font:18px system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;background:#f5f7fa;color:#17202a}
    article{background:white;padding:20px;margin:24px 0;border-radius:12px}
    img{width:100%;height:auto;border-radius:8px}summary{cursor:pointer;padding:16px 0}
    .credit{font-size:13px;color:#526070}a{color:#2458a6}</style>
    <h1>Our first labeled images</h1>
    <p>Look at each scene and guess the country before revealing its label.</p>
    <p>This is a data viewer. No model has been trained and no prediction is being made.</p>
    ''' + "".join(cards) + '''<footer><p>Examples and labels from the
    <a href="https://osv5m.github.io/">OpenStreetView-5M project page</a>.
    These three examples are for inspection only, not training or evaluation.
    Mapillary contributor images: <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.
    See README.md for research attribution.</p></footer></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="Generate the gallery without opening a browser")
    parser.add_argument("--check", action="store_true", help="Check labels without downloading images")
    args = parser.parse_args()
    samples = load_samples()
    if args.check:
        print(f"Loaded {len(samples)} labeled examples: " + ", ".join(s["country"] for s in samples))
        return 0
    try:
        for sample in samples:
            download_image(sample)
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"Could not prepare the images: {error}", file=sys.stderr)
        print("Check your connection and run the same command again. Completed images are reused.", file=sys.stderr)
        return 1
    gallery = ROOT / "gallery.html"
    gallery.write_text(make_gallery(samples), encoding="utf-8")
    print(f"Ready: {len(samples)} image/label pairs.")
    print(f"Gallery: {gallery}")
    if not args.no_open:
        webbrowser.open(gallery.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
