"""Predict with the trained StreetCLIP head: python predict.py, or add --image photo.jpg."""

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import webbrowser

from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
COUNTRY_NAMES = {
    "AR": "Argentina", "AT": "Austria", "AU": "Australia", "BD": "Bangladesh",
    "BG": "Bulgaria", "BR": "Brazil", "CA": "Canada", "CL": "Chile",
    "CO": "Colombia", "CZ": "Czechia", "DE": "Germany", "DK": "Denmark",
    "ES": "Spain", "FI": "Finland", "FR": "France", "GB": "United Kingdom",
    "GR": "Greece", "HR": "Croatia", "HU": "Hungary", "ID": "Indonesia",
    "IE": "Ireland", "IN": "India", "IT": "Italy", "JP": "Japan",
    "KE": "Kenya", "KH": "Cambodia", "KR": "South Korea", "KZ": "Kazakhstan",
    "LK": "Sri Lanka", "LT": "Lithuania", "LV": "Latvia", "MX": "Mexico",
    "MY": "Malaysia", "NG": "Nigeria", "NL": "Netherlands", "NO": "Norway",
    "NP": "Nepal", "NZ": "New Zealand", "OM": "Oman", "PE": "Peru",
    "PH": "Philippines", "PL": "Poland", "PT": "Portugal", "RO": "Romania",
    "RU": "Russia", "SE": "Sweden", "TH": "Thailand", "TR": "Turkey",
    "UA": "Ukraine", "US": "United States", "VN": "Vietnam", "ZA": "South Africa",
}

reference_names = ROOT / "geoguessr_targets.json"
if reference_names.exists():
    COUNTRY_NAMES.update({entry["code"]: entry["name"]
                          for entry in json.loads(reference_names.read_text())["countries"]})


class Predictor:
    def __init__(self, encoder="resnet18"):
        paths = {
            "resnet18": ROOT / "artifacts" / "country_classifier.pt",
            "clip": ROOT / "artifacts" / "clip_country_classifier.pt",
            "expanded": ROOT / "artifacts" / "expanded_clip" / "country_classifier.pt",
            "expanded200": ROOT / "artifacts" / "expanded_clip_200" / "country_classifier.pt",
            "finetuned": ROOT / "artifacts" / "clip_small_updates_lr1e6_w1" / "country_classifier.pt",
            "streetclip": ROOT / "artifacts" / "streetclip_head" / "country_classifier.pt",
        }
        if encoder not in paths:
            raise ValueError("Choose resnet18, clip, expanded, expanded200, finetuned, or streetclip.")
        checkpoint = paths[encoder]
        if not checkpoint.exists():
            script = {"resnet18": "train_classifier.py", "clip": "train_clip.py", "expanded": "train_expanded.py",
                      "expanded200": "train_expanded.py --run-name expanded_clip_200 --reference-run expanded_clip",
                      "finetuned": "run_finetune_trials.py", "streetclip": "train_streetclip.py"}[encoder]
            raise FileNotFoundError(f"No saved classifier was found. Run python download_model.py for released models, or train locally with {script}.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model_id = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        anchor_path = ROOT / 'artifacts' / 'country_anchors.json'
        self.anchors = json.loads(anchor_path.read_text()) if anchor_path.exists() else {}
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.countries = saved["countries"]
        if encoder == "streetclip":
            from streetclip_features import MODEL_ID, REVISION, load_encoder
            if (saved['encoder'] != 'streetclip-vit-large-patch14-336' or
                    saved['encoder_weights'] != MODEL_ID or saved.get('encoder_revision') != REVISION or
                    saved.get('feature_dimension') != 768):
                raise ValueError('The saved head does not match the pinned StreetCLIP encoder.')
            self.encoder, self.transform = load_encoder(self.device)
            self.encoder_name = 'StreetCLIP ViT-L/14 · Project-trained country head'
        elif encoder in {"clip", "expanded", "expanded200", "finetuned"}:
            from clip_features import MODEL_ID, load_encoder
            expected_encoder = "clip-vit-base-patch32-finetuned" if encoder == "finetuned" else "clip-vit-base-patch32"
            if saved["encoder"] != expected_encoder or saved["encoder_weights"] != MODEL_ID:
                raise ValueError("The saved checkpoint does not match this CLIP encoder.")
            self.encoder, self.transform = load_encoder(self.device)
            if encoder == "finetuned":
                from train_finetune import configure_encoder
                configure_encoder(self.encoder)
                expected_keys = {name for name, parameter in self.encoder.named_parameters() if parameter.requires_grad}
                state = saved.get("encoder_trainable_state", {})
                if set(state) != expected_keys:
                    raise ValueError("Fine-tuned checkpoint is missing expected encoder parameters or has unexpected ones.")
                self.encoder.load_state_dict(state, strict=False)
                self.encoder.requires_grad_(False).eval()
            self.encoder_name = {"clip": "CLIP ViT-B/32 · Frozen", "expanded": "CLIP ViT-B/32 · Expanded baseline",
                                 "expanded200": "CLIP ViT-B/32 · Frozen baseline",
                                 "finetuned": "CLIP ViT-B/32 · Fine-tuned"}[encoder]
        else:
            if saved["encoder"] != "resnet18" or saved["encoder_weights"] != "IMAGENET1K_V1":
                raise ValueError("This checkpoint does not match the ResNet18 encoder.")
            weights = ResNet18_Weights.IMAGENET1K_V1
            self.encoder = resnet18(weights=weights)
            self.encoder.fc = nn.Identity()
            self.encoder.requires_grad_(False)
            self.encoder.eval().to(self.device)
            self.transform = weights.transforms()
            self.encoder_name = "ResNet18"
        self.classifier = nn.Linear(768 if encoder == 'streetclip' else 512, len(self.countries))
        self.classifier.load_state_dict(saved["classifier_state"])
        self.classifier.eval().to(self.device)
        self.mean = saved["feature_mean"].to(self.device)
        self.std = saved["feature_std"].to(self.device)
        self.validation_metrics = saved["validation_metrics"]
        self.lock = threading.Lock()

    def view_logits(self, images):
        """Internal batch scores; caller holds the predictor lock and inference mode."""
        pixels = torch.stack([self.transform(im.convert('RGB')) for im in images]).to(self.device)
        return self.classifier((self.encoder(pixels) - self.mean) / self.std)

    def predict_views(self, images):
        """Fuse different camera views. Never read a game answer or location metadata."""
        if not 1 <= len(images) <= 4:
            raise ValueError('Provide between one and four street views.')
        with self.lock, torch.inference_mode():
            pixels = torch.stack([self.transform(im.convert('RGB')) for im in images]).to(self.device)
            features = self.encoder(pixels)
            logits = self.classifier((features - self.mean) / self.std)
            probabilities = logits.mean(0).softmax(0).cpu()
            predictions = [{'code': self.countries[i], 'country': COUNTRY_NAMES.get(self.countries[i], self.countries[i]),
                            'probability': float(probabilities[i])}
                           for i in probabilities.argsort(descending=True).tolist()]
            individual = logits.softmax(1).cpu()
            views = [{'code': self.countries[int(row.argmax())], 'probability': float(row.max())} for row in individual]
            first_view_predictions = [{'code': self.countries[i], 'country': COUNTRY_NAMES.get(self.countries[i], self.countries[i]),
                                       'probability': float(individual[0, i])}
                                      for i in individual[0].argsort(descending=True).tolist()]
        return {'predictions': predictions, 'views': views, 'view_count': len(images),
                'first_view_predictions': first_view_predictions,
                'model_id': self.model_id, 'image_sha256': [hashlib.sha256(im.convert('RGB').tobytes()).hexdigest() for im in images],
                'coordinate_guess': self.anchors.get(predictions[0]['code']),
                'coordinate_method': 'country training-location anchor; not a learned coordinate prediction'}

    def predict(self, image):
        with self.lock, torch.inference_mode():
            tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
            features = self.encoder(tensor)
            features = (features - self.mean) / self.std
            probabilities = self.classifier(features).softmax(dim=1)[0].cpu()
            return [
                {"code": self.countries[i],
                 "country": COUNTRY_NAMES.get(self.countries[i], self.countries[i]),
                 "probability": float(probabilities[i])}
                for i in probabilities.argsort(descending=True).tolist()
            ]

    def compare_crops(self, image):
        """Compare the original center prediction with mean logits over three views."""
        center = self.predict(image)
        regions = screenshot_regions(image.width, image.height)
        with self.lock, torch.inference_mode():
            tensors = []
            for region in regions:
                # Keep the center's exact original preprocessing path.
                view = image if region["label"] == "center" else image.crop(region["box"])
                tensors.append(self.transform(view.convert("RGB")))
            features = self.encoder(torch.stack(tensors).to(self.device))
            logits = self.classifier((features - self.mean) / self.std)
            probabilities = logits.mean(dim=0).softmax(dim=0).cpu()
            individual = logits.softmax(dim=1).cpu()
            combined = [
                {"code": self.countries[i], "country": COUNTRY_NAMES.get(self.countries[i], self.countries[i]),
                 "probability": float(probabilities[i])}
                for i in probabilities.argsort(descending=True).tolist()
            ]
            views = []
            for index, region in enumerate(regions):
                best = individual[index].argmax().item()
                code = self.countries[best]
                views.append({**region, "country": COUNTRY_NAMES.get(code, code),
                              "probability": float(individual[index, best])})
        return {"center": center, "combined": combined, "views": views}


def screenshot_regions(width, height):
    """Source regions for previews and side views; square inputs use center only."""
    side = min(width, height)
    if width == height:
        return [{"label": "center", "box": [0, 0, width, height]}]
    if width > height:
        return [{"label": label, "box": [x, 0, x + side, height]}
                for label, x in [("left", 0), ("center", (width - side) // 2), ("right", width - side)]]
    return [{"label": label, "box": [0, y, width, y + side]}
            for label, y in [("top", 0), ("center", (height - side) // 2), ("bottom", height - side)]]



def make_handler(predictor):
    from companion_api import authorized, predict_frame, check_frame
    companion_lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, payload):
            self.send_bytes(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            if self.path == '/companion/info':
                if not authorized(getattr(predictor,'companion_token',None),self.headers.get('X-Companion-Token')):
                    self.send_json(403, {'error':'Companion is not paired. Start Python with --companion and copy its token into the extension.'})
                    return
                self.send_json(200, {'encoder':predictor.encoder_name,'country_count':len(predictor.countries),'model_id':predictor.model_id})
            elif self.path == "/":
                self.send_bytes(200, (ROOT / 'web' / 'index.html').read_bytes(), "text/html; charset=utf-8")
            elif self.path in {'/app.js', '/style.css'}:
                self.send_bytes(200, (ROOT / 'web' / self.path[1:]).read_bytes(),
                                'application/javascript' if self.path.endswith('.js') else 'text/css')
            elif self.path == "/info":
                self.send_json(200, {
                    "encoder": predictor.encoder_name,
                    "countries": [{"code": c, "country": COUNTRY_NAMES.get(c, c)} for c in predictor.countries],
                    "metrics": predictor.validation_metrics,
                    "model_id": predictor.model_id,
                    "coordinate_anchors_available": bool(predictor.anchors),
                })
            else:
                self.send_json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path in {'/companion/predict', '/companion/check-frame'}:
                if not authorized(getattr(predictor,'companion_token',None),self.headers.get('X-Companion-Token')):
                    self.send_json(403, {'error':'Companion pairing token is missing or incorrect.'})
                    return
                try:
                    length=int(self.headers.get('Content-Length','0'))
                    if not 0<length<=40*1024*1024:
                        raise ValueError('Invalid captured frame length.')
                    data=json.loads(self.rfile.read(length))
                    with companion_lock:
                        result=(check_frame(data) if self.path == '/companion/check-frame'
                                else predict_frame(predictor,data))
                    self.send_json(200,result)
                except (ValueError,OSError,Image.DecompressionBombError) as error:
                    self.send_json(400,{'error':str(error)})
                except RuntimeError:
                    self.send_json(500,{'error':'Model inference failed. Check the local terminal.'})
                return
            if self.path not in {"/predict", "/compare", "/scene"}:
                self.send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_json(400, {"error": "Invalid upload length"})
                return
            limit = 40 * 1024 * 1024 if self.path == '/scene' else 15 * 1024 * 1024
            if not 0 < length <= limit:
                self.send_json(413, {"error": "Choose an image smaller than 15 MB."})
                return
            try:
                payload = self.rfile.read(length)
                if self.path == '/scene':
                    data = json.loads(payload)
                    encoded = data.get('images') if isinstance(data, dict) else None
                    if not isinstance(encoded, list) or not 1 <= len(encoded) <= 4 or not all(isinstance(v, str) for v in encoded):
                        raise ValueError('images must contain one to four base64 images.')
                    images = []
                    try:
                        for value in encoded:
                            raw = base64.b64decode(value, validate=True)
                            if len(raw) > 15 * 1024 * 1024:
                                raise ValueError('Each image must be smaller than 15 MB.')
                            with Image.open(io.BytesIO(raw)) as source:
                                if source.width * source.height > 40_000_000:
                                    raise ValueError('Each image must be smaller than 40 megapixels.')
                                images.append(source.convert('RGB'))
                        result = predictor.predict_views(images)
                    finally:
                        for image in images:
                            image.close()
                    self.send_json(200, result)
                    return
                with Image.open(io.BytesIO(payload)) as image:
                    if image.width * image.height > 40_000_000:
                        raise ValueError("Choose an image smaller than 40 megapixels.")
                    if self.path == "/compare":
                        result = predictor.compare_crops(image)
                    else:
                        result = {"predictions": predictor.predict(image)}
                self.send_json(200, result)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
                self.send_json(400, {"error": "Could not read the image: " + str(error)})
            except RuntimeError:
                self.send_json(500, {"error": "The model could not process this image. Check Terminal for details."})
                import traceback
                traceback.print_exc()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Predict a file in Terminal instead of opening the browser")
    parser.add_argument("--encoder", choices=["resnet18", "clip", "expanded", "expanded200", "finetuned", "streetclip", "fusion"], default="streetclip", help="Default: trained StreetCLIP head; choose finetuned or fusion for earlier models")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument('--companion', action='store_true', help='Enable token-protected local browser-companion inference')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Loading the saved country classifier...", flush=True)
    if args.encoder == 'fusion':
        from fusion_predictor import FusionPredictor
        predictor = FusionPredictor()
    else:
        predictor = Predictor(args.encoder)
    if args.companion:
        from companion_api import pairing_token
        predictor.companion_token=pairing_token(ROOT)
        print(f'Companion pairing token (keep private): {predictor.companion_token}', flush=True)
    print(f"Ready: {predictor.encoder_name}, {len(predictor.countries)} countries, running on {predictor.device}.", flush=True)
    if args.image:
        with Image.open(args.image) as image:
            guesses = predictor.predict(image)
        for guess in guesses[:5]:
            print(f"{guess['country']}: {guess['probability']:.1%}")
        return
    address = f"http://127.0.0.1:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(predictor))
    print(f"Open {address} | Keep this Terminal running. Ctrl+C stops the tool.", flush=True)
    if not args.no_open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPrediction tool stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
