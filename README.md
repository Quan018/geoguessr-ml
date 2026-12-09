# GeoGuessr ML

A visual geolocation project by Jerry Pan for the Michigan Hackers Machine Learning subteam. It predicts a country from street-level imagery using CLIP ViT-B/32 and a trained classification head, with partial fine-tuning of the vision encoder.

The project includes a local prediction interface, protected geographic evaluation splits, reproducible training experiments, and an experimental dedicated-browser player for private group-game demonstrations. It is independent of GeoGuessr.

## Current results

| Model                                      | Countries / territories | Validation first guess | Validation top three | Average country recall |
| ------------------------------------------ | ----------------------: | ---------------------: | -------------------: | ---------------------: |
| Frozen CLIP, expanded training data        |                      96 |                  58.7% |                79.4% |                  58.2% |
| Partial fine-tuning, smaller updates       |                      96 |              **59.4%** |            **80.2%** |                  59.5% |
| Partial fine-tuning with crop augmentation |                      96 |                  58.6% |                79.9% |              **60.5%** |

These runs use the same 14,247 training and 1,098 validation images. Checkpoints are selected by validation average country recall; the demo currently uses the fine-tuned model with higher first-guess accuracy. The 1,104 reserved test images have not been evaluated. These are development validation results, not independent test or live-gameplay accuracy claims.

Geographic cells of 0.1 degrees, a one-kilometre cross-split buffer, panorama deduplication, and duplicate-image filtering reduce train/evaluation overlap. This does not eliminate all source or geographic bias. Some countries have very small validation samples.

## Local prediction

The existing development environment uses Python 3.14, PyTorch, Torchvision, Pillow, and Transformers. Apple Silicon uses MPS when available; CPU is the fallback. Training is performed on the Mac. Inference can run on another machine once weights and dependencies are installed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python predict.py --encoder finetuned
```

Windows activation: `.venv\Scripts\activate`. The interface runs at `http://127.0.0.1:8765` and accepts one to four JPEG, PNG, or WebP views of the same location. First use downloads the public CLIP weights if they are not cached. The trained checkpoint is downloaded separately by `download_model.py`, which verifies its size and SHA-256 checksum before installation.

The selected checkpoint is `artifacts/clip_small_updates_lr1e6_w1/country_classifier.pt`. The previous frozen model remains available with `--encoder expanded200`. CLI inference: `python predict.py --encoder finetuned --image scene.jpg`.

Multiple-view inference averages logits across actual camera views before softmax. It is experimental and has not yet been benchmarked on a fixed multi-direction gameplay set. It is distinct from cropping one screenshot or augmenting training images.

## Private group-game player — experimental

The [browser companion](companion/README.md) connects active-tab screenshots, element-relative scene crops, and public guessing-map click events to the local Python model. Search/OpenGuessr has completed eight single-view and six four-view live automatic submissions, including bounded five-round practice runs. Single-view play also succeeded after resizing the window. Optional camera comparison rotates through public controls and combines four captured views; an accuracy gain has not yet been measured. It uses scoped game-site/loopback permissions and token-protected inference. GeoGuessr private-group controls and other browsers still require rehearsal; see the [evidence and limitations](docs/companion-rehearsal.md).

Ordinary manual login in the user's default browser succeeds. A separate, browser-independent capture adapter now supports a manually selected street-scene rectangle with Retina scaling. `python desktop_capture.py --setup` calibrates capture; `--predict` captures one scene and predicts locally. This adapter is capture-only: it does not log in, interact with verification, place pins, or submit guesses. Screen-capture permission and a live preview check are required before use. Install its optional dependencies with `python -m pip install -r requirements-desktop.txt`.

`desktop_play.py` adds an experimental controller for the existing browser window on macOS. It loads the model once, captures scenes automatically, checks a calibrated world map and Guess control, places a country anchor, and attempts submission. Optional result-button calibration enables bounded repeated rounds. Site profiles are separate (`--site openguessr` or `--site geoguessr`). Neither site has completed a live end-to-end rehearsal with this controller yet; the flags identify calibration profiles, not verified compatibility. See the existing-window rehearsal instructions in [DEMO_DAY.md](DEMO_DAY.md).

The dedicated browser currently encounters a human-verification failure during manual login. Authenticated GeoGuessr gameplay is blocked pending a supported access path; the adapter is not demo-ready. See the observed blocker in [DEMO_DAY.md](DEMO_DAY.md). The local prediction interface is independent of this login issue.

See [DEMO_DAY.md](DEMO_DAY.md) for setup and current limitations. The player opens its own visible browser window, so the participant's default browser does not need to change. Chromium, Firefox, and WebKit are selectable automation backends; live GeoGuessr compatibility is not yet verified for all three.

The player captures pixels, optionally rotates the camera, calls the local model, and uses calibrated visible map clicks. It does not query hidden game coordinates, page application state, or answer APIs. Map pins currently use a coarse training-location anchor for the predicted country, **not a learned coordinate prediction**. Large within-country distance errors are expected.

A live group-round calibration and verification is required before presenting the adapter as an autonomous working game player. Automatic result extraction and comparative gameplay scoring are not implemented yet. Browser sessions, screenshots, and logs stay local and are excluded from Git.

## Reproducing experiments

Training requires the locally collected images and exact recorded split manifests; raw imagery is not distributed in this repository. Existing run names refuse to overwrite earlier work. Do not change the dataset while a training run is active.

```sh
# Initial frozen CLIP expansion; preserve earlier held-out locations.
python train_expanded.py --run-name expanded_clip_200 --reference-run expanded_clip

# Classifier loss/regularization comparison on cached features.
python train_head_sweep.py

# Smaller-update fine-tuning comparison.
python run_finetune_trials.py

# Matched center-only and crop-augmentation continuation experiments.
python run_crop_experiment.py
```

Collection and coverage tooling: `audit_coverage.py`, `collect_full.py`, and `download_client.py`. Metadata scanning selects source rows before photographs are requested. Downloads resume conservatively and honor service cooldowns.

The dated coverage reference contains 117 countries and territories; the source matched 107 by code, and 96 passed minimum data and geographic split checks. The minimum 20-source-location threshold is a split eligibility check, not evidence of adequate representation. Coverage is limited to the dataset, not a universal list of playable GeoGuessr locations.

## Repository contents

- `predict.py`, `web/`: local inference API and interface.
- `play_game.py`, `game_geometry.py`, `prepare_demo.py`: experimental visible-browser demonstration adapter and coarse country anchors.
- `train_classifier.py`, `train_clip.py`, `train_expanded.py`: frozen-feature baselines and protected splits.
- `train_finetune.py`, `run_finetune_trials.py`, `run_crop_experiment.py`: partial fine-tuning and crop experiments.
- `train_head_sweep.py`: controlled classifier comparison.
- `geoguessr_targets.json`: dated coverage reference.
- `tests/`: targeted inference protocol and map-calibration checks.

Model binaries, image data, exact local split manifests, caches, browser profiles, and gameplay captures are not committed. A versioned demo checkpoint is distributed separately through GitHub Releases; raw training data and exact local collection plans are not bundled. See [MODEL_CARD.md](MODEL_CARD.md).

## Attribution and usage

Training source: [World StreetView 500k](https://huggingface.co/datasets/josefbednar/world-streetview-500k), Josef Bednar. The dataset publisher describes non-commercial educational/academic use under CC BY-NC 4.0; underlying imagery rights remain with the original providers. Consult the dataset card before obtaining or redistributing imagery or derived data. Do not apply a source-code license to third-party data or model weights by implication.

Pretrained encoder: [OpenAI CLIP](https://github.com/openai/CLIP), loaded through Hugging Face Transformers. Browser automation uses [Playwright](https://playwright.dev/python/). Each upstream dependency, pretrained model, and dataset retains its own terms. No GeoGuessr credentials or game sessions are required or stored in source control.
