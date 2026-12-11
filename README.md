# GeoGuessr ML

A visual geolocation project by Jerry Pan for the Michigan Hackers Machine Learning subteam. It predicts a country from street-level imagery using the published StreetCLIP vision encoder and a country classifier trained for this project. Earlier CLIP baselines and a fixed model ensemble remain available for comparison.

The project includes a local prediction interface, protected geographic evaluation splits, reproducible training experiments, and a browser companion for automatic capture and guessing-map input. It is independent of GeoGuessr.

## Current results

| Model                                      | Countries / territories | Validation first guess | Validation top three | Average country recall |
| ------------------------------------------ | ----------------------: | ---------------------: | -------------------: | ---------------------: |
| Frozen CLIP, expanded training data        |                      96 |                  58.7% |                79.4% |                  58.2% |
| Partial fine-tuning, smaller updates       |                      96 |              59.4% |            80.2% |                  59.5% |
| Partial fine-tuning with crop augmentation |                      96 |                  58.6% |                79.9% |                  60.5% |
| Project classifier + published StreetCLIP, equal fusion | 96 | 68.1% | 87.4% | 67.7% |
| Frozen StreetCLIP + project-trained country head | 96 | **78.4%** | **94.2%** | **77.1%** |

These runs use the same 14,247 training and 1,098 validation images. Checkpoints are selected by validation average country recall. The default is now the frozen StreetCLIP encoder with a new project-trained country head, selected at epoch 18. The original CLIP classifier and earlier fusion remain available as fallbacks. StreetCLIP pretraining imagery is unreleased, so upstream overlap with this validation source cannot be excluded. See the [fixed comparison and attribution](docs/streetclip-comparison.md). After freezing the selected checkpoint, a one-time evaluation on the 1,104 reserved project test images reached **78.9% first guess, 94.6% top three, and 77.0% average country recall**. These images were not used for project training or selection; upstream pretraining overlap remains unknown. See [the frozen-release test report](docs/frozen-release-test.md). These are development validation results, not independent test or live-gameplay accuracy claims.

Geographic cells of 0.1 degrees, a one-kilometre cross-split buffer, panorama deduplication, and duplicate-image filtering reduce train/evaluation overlap. This does not eliminate all source or geographic bias. Some countries have very small validation samples.

## Local prediction

The existing development environment uses Python 3.14, PyTorch, Torchvision, Pillow, and Transformers. Apple Silicon uses MPS when available; CPU is the fallback. Training is performed on the Mac. Inference can run on another machine once weights and dependencies are installed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python predict.py --encoder streetclip
```

Windows activation: `.venv\Scripts\activate`. The interface runs at `http://127.0.0.1:8765` and accepts one to four JPEG, PNG, or WebP views of the same location. First use downloads approximately 1.71 GB of published StreetCLIP weights if they are not cached. Cache them before an offline rehearsal; gameplay itself requires the game service and Street View. The trained checkpoint is downloaded separately by `download_model.py`, which verifies its size and SHA-256 checksum before installation.

The selected checkpoint is `artifacts/streetclip_head/country_classifier.pt`. The original fine-tuned CLIP model remains available with `--encoder finetuned`; the earlier frozen CLIP model uses `--encoder expanded200`. CLI inference: `python predict.py --encoder streetclip --image scene.jpg`.

Project-only multiple-view inference averages logits across actual camera views before softmax. The fusion applies this rule within each member and then averages their probabilities. It is experimental; the small, partially labeled [live pilot](docs/live-camera-pilot.md) does not establish an accuracy advantage. It is distinct from cropping one screenshot or augmenting training images.

## Automatic gameplay companion

The [browser companion](companion/README.md) captures the active game tab, crops the street scene, runs the local model, places a training-location country anchor, and clicks the visible Guess control. Capture uses current element bounds and Retina scaling, without fixed screen coordinates. The model receives street pixels; the controller does not inspect panorama URLs, hidden answer coordinates, game stores, or intercepted responses.

```sh
python predict.py --encoder streetclip --companion --no-open
```

`streetclip` is also the command-line default when `--encoder` is omitted. The public downloader installs the trained StreetCLIP head, original CLIP checkpoint, and shared country anchors. Optional `--encoder fusion` requires the local comparison artifacts produced by `evaluate_ensemble.py` and `evaluate_streetclip.py`. Restart with `--encoder finetuned` to restore the original CLIP model.

Install the unpacked `companion` folder, pair it with the local server, and open the game controls. **Play one round** submits one prediction. **Start five rounds** is bounded to five submissions; shared games wait for host transitions. Singleplayer practice can optionally advance its own result screens. **Stop** cancels pending capture and placement. The panel hides during capture, and street-only previews make the model input inspectable.

Search/OpenGuessr has been rehearsed with automatic submissions, bounded practice runs, window/layout changes, and the laptop display. Optional four-view mode rotates through public camera controls and averages raw model scores. A [20-round paired live pilot](docs/live-camera-pilot.md) had 16 verified labels: first-view accuracy was 7/16, four-view accuracy was 8/16, and four-view top-three accuracy was lower. Four labels remained unresolved. This small pilot does not establish an advantage for either mode; single-view remains the default.

A three-round, two-seat OpenGuessr room rehearsal also verified shared-round submissions and waiting for host advancement. A December 11 GeoGuessr Live Challenge rehearsal in Search also confirmed single-view submission and host-controlled continuation against a human phone player. Other GeoGuessr modes, its camera rotation, and other browsers remain **unverified**. The companion detects some blank loading frames and retries; it does not guarantee fully rendered imagery. See [rehearsal evidence](docs/companion-rehearsal.md) and [DEMO_DAY.md](DEMO_DAY.md) for setup, failure handling, and current limits.

A correct country can still produce a large distance error: the pin is a coarse medoid derived from training locations, **not a learned scene coordinate**. The model does not recognize unsupported countries or provide calibrated certainty. Browser tokens, screenshots, and event exports remain local and are excluded from Git.

Earlier calibrated desktop and managed-browser prototypes (`desktop_capture.py`, `desktop_play.py`, `play_game.py`) are retained for reference. The companion is the rehearsed workflow. Its local inference service also supports manual image upload as a fallback.

## Showcase

Open [the one-page project display](docs/showcase.html) in a browser, or print it to PDF. The [presenter's guide](docs/showcase-guide.md) includes a short explanation, visitor flow, honest result wording, and recovery steps.

## Reproducing experiments

Training requires the locally collected images and exact recorded split manifests; raw imagery is not distributed in this repository. Existing run names refuse to overwrite earlier work. Do not change the dataset while a training run is active.

```sh
# Latest: frozen StreetCLIP features and a new country head.
python train_streetclip.py
python evaluate_streetclip_head.py --verify-runtime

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
- `companion/`, `companion_api.py`: active-tab capture, public map input, local pairing, and capture guards.
- `evaluate_live.py`: paired first-view/four-view evaluation with manually verified result labels.
- `play_game.py`, `game_geometry.py`, `prepare_demo.py`: earlier browser prototype and coarse country anchors.
- `train_classifier.py`, `train_clip.py`, `train_expanded.py`: frozen-feature baselines and protected splits.
- `train_finetune.py`, `run_finetune_trials.py`, `run_crop_experiment.py`: partial fine-tuning and crop experiments.
- `train_head_sweep.py`: controlled classifier comparison.
- `geoguessr_targets.json`: dated coverage reference.
- `tests/`: targeted inference protocol and map-calibration checks.

Model binaries, image data, exact local split manifests, caches, browser profiles, and gameplay captures are not committed. A versioned demo checkpoint is distributed separately through GitHub Releases; raw training data and exact local collection plans are not bundled. See [MODEL_CARD.md](MODEL_CARD.md).

## Attribution and usage

Training source: [World StreetView 500k](https://huggingface.co/datasets/josefbednar/world-streetview-500k), Josef Bednar. The dataset publisher describes non-commercial educational/academic use under CC BY-NC 4.0; underlying imagery rights remain with the original providers. Consult the dataset card before obtaining or redistributing imagery or derived data. Do not apply a source-code license to third-party data or model weights by implication.

Default pretrained vision encoder: [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP), by Lukas Haas, Silas Alberti, and Michal Skreta, pinned to revision `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`, licensed CC BY-NC 4.0 by its authors. Its vision encoder stays frozen while this project trains a new 96-country head. The published encoder was not trained by this project. A separate optional fusion uses its zero-shot country-name scores.

Pretrained encoder: [OpenAI CLIP](https://github.com/openai/CLIP), loaded through Hugging Face Transformers. Browser automation uses [Playwright](https://playwright.dev/python/). Each upstream dependency, pretrained model, and dataset retains its own terms. No GeoGuessr credentials or game sessions are required or stored in source control.
