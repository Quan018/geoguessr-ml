"""Pinned, frozen StreetCLIP image features; no game or location metadata."""

from pathlib import Path
import torch
from torch import nn
from torch.nn.functional import normalize

MODEL_ID='geolocal/StreetCLIP'
REVISION='e3561ba2ad9bf14c9efd6b0092607b8497efbfea'
CACHE=Path(__file__).resolve().parent/'.local-demo/models'


def load_encoder(device):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    options={'revision':REVISION,'cache_dir':CACHE,'token':False}
    processor=CLIPImageProcessor.from_pretrained(MODEL_ID,**options)
    model=CLIPVisionModelWithProjection.from_pretrained(
        MODEL_ID,**options,trust_remote_code=False,use_safetensors=False,weights_only=True)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__();self.vision_model=model

        def forward(self,pixels):
            return normalize(self.vision_model(pixel_values=pixels).image_embeds,dim=-1)

    encoder=Encoder().requires_grad_(False).eval().to(device)
    def transform(image):
        return processor(images=image,return_tensors='pt')['pixel_values'][0]
    return encoder,transform
