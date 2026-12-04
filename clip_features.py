"""A second frozen image encoder to compare against the ResNet18 baseline."""

import hashlib

from PIL import Image
import torch
from torch import nn

from train_classifier import DATA, OUTPUT

MODEL_ID = "openai/clip-vit-base-patch32"


def load_encoder(device):
    try:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    except ImportError as error:
        raise ImportError("Install the new dependency: python -m pip install transformers") from error

    processor = CLIPImageProcessor.from_pretrained(MODEL_ID)
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_ID)

    class Encoder(nn.Module):
        def __init__(self, vision_model):
            super().__init__()
            self.vision_model = vision_model

        def forward(self, pixels):
            return self.vision_model(pixel_values=pixels).image_embeds

    encoder = Encoder(model).requires_grad_(False).eval().to(device)

    def transform(image):
        return processor(images=image, return_tensors="pt")["pixel_values"][0]

    return encoder, transform


def extract_clip_features(records, batch_size, output_directory=None):
    signature = hashlib.sha256((MODEL_ID + "/default-processor/v1").encode())
    for row in records:
        signature.update(row["file"].encode())
        signature.update(hashlib.sha256((DATA / row["file"]).read_bytes()).digest())
    cache_directory = output_directory if output_directory is not None else OUTPUT
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache = cache_directory / f"clip_features_{signature.hexdigest()[:20]}.pt"
    if cache.exists():
        print("Loading cached CLIP image features.", flush=True)
        return torch.load(cache, map_location="cpu", weights_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Loading CLIP. The first run downloads new pretrained weights.", flush=True)
    encoder, transform = load_encoder(device)
    print(f"Extracting frozen CLIP features on {device}.", flush=True)
    chunks = []
    for start in range(0, len(records), batch_size):
        images = []
        for row in records[start:start + batch_size]:
            with Image.open(DATA / row["file"]) as image:
                images.append(transform(image.convert("RGB")))
        with torch.no_grad():
            chunks.append(encoder(torch.stack(images).to(device)).cpu())
        completed = min(start + batch_size, len(records))
        if start == 0 or completed % (batch_size * 16) == 0 or completed == len(records):
            print(f"CLIP features: {completed:,}/{len(records):,}", flush=True)
    features = torch.cat(chunks)
    if features.ndim != 2 or features.shape[1] != 512:
        raise ValueError("Expected 512-dimensional CLIP features.")
    torch.save(features, cache)
    return features
