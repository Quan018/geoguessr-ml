# Private group-game demo

The AI joins one group-game seat in a dedicated browser on the model laptop. A visitor joins another seat from a separate laptop. The model remains the source of the AI's country choice; an LLM is not asked to identify the scene.

## Status

**Current next rehearsal:** normal manual login in Search succeeds. The next integration step is browser-independent, capture-only calibration with `python desktop_capture.py --setup`. This freezes one display screenshot, then opens a local-only visual rectangle picker, with display-scale conversion for Retina screens. The pointer no longer needs to be held at two timed corners. The temporary full-screen capture remains in memory; only the selected region is saved locally. It does not log in, send mouse/keyboard input, interact with human verification, or submit game guesses. macOS may require Screen Recording permission for the app running Python. Confirm the saved preview before running `python desktop_capture.py --predict`. Automated desktop controls and reliable round recognition remain future work, not implemented by this capture-only adapter.

**Observed login blocker:** a manual login attempt in the dedicated Playwright browser failed at the site's human-verification widget. Cloudflare documents that production challenges do not support browser-automation frameworks. The current adapter is therefore not ready for an authenticated GeoGuessr demo. Do not repeatedly retry verification, add stealth flags, or copy challenge/session tokens. First confirm that ordinary manual login works in a supported, normally launched browser. The group-game integration needs an authorized, workable access path before its capture/map-placement rehearsal can proceed.

References: [Cloudflare browser support](https://developers.cloudflare.com/cloudflare-challenges/reference/supported-browsers/) and [Turnstile testing guidance](https://developers.cloudflare.com/turnstile/troubleshooting/testing/).

The polished inference interface and multi-view API are implemented. The dedicated-browser adapter, visible map calibration, round guards, and local prediction-before-submission logs are implemented but **have not been verified end to end against a live GeoGuessr group game**. This is the next integration milestone; it must succeed in rehearsal before demo day.

Default browser choice is separate from the AI's browser backend. Search can remain the user's default browser. The AI opens a managed Playwright browser. The driver offers Chromium, Firefox, and WebKit, but support for live game controls must be tested individually. Do not claim full browser compatibility from the existence of a command-line option.

## Installation on the model Mac

Run from the project directory with the existing virtual environment active:

```sh
python -m pip install -r requirements-demo.txt
python play_game.py --install-browser
python prepare_demo.py
```

For another engine, install its matching Playwright browser and use `--browser firefox` or `--browser webkit` consistently in setup and play. Python dependencies are portable; `caffeinate` is optional and macOS-specific. The training scripts and their data remain on the Mac.

## One-time calibration and rehearsal

Start the predictor in one terminal:

```sh
python predict.py --encoder finetuned
```

In another terminal:

```sh
python play_game.py --setup
```

The dedicated window opens GeoGuessr. Sign in yourself and join a private group or matching practice round. The private browser profile stays under `.local-demo/` and is excluded from Git. Do not upload it.

Follow the terminal and on-screen instructions to identify:

1. A street-scene rectangle excluding map, round information, and scores.
2. The control that opens the guessing map.
3. A fixed, unrotated world-map view, with visible New York and Sydney landmark positions for calibration.
4. The final Guess button position.

The landmark calibration is approximate. It fits standard Web Mercator geometry from two visible points; it is not game-coordinate access. The map must retain the same pan/zoom/layout. The driver compares its rendered map with a calibration image and stops if they differ substantially; this is a guard, not a guarantee that every UI change can be detected. It also stops for points outside the calibrated map.

Rehearse **one automatic round** first:

```sh
python play_game.py --once --views 1
```

Confirm visually that the scene was captured correctly, the chosen country matches the classifier, the pin lands in the intended country, and the final guess registers in the game. A `submission_clicked` log entry proves a mouse click was attempted, not that the service accepted a guess. Do not enable a full game until this rehearsal succeeds.

The current round detector expects visible English text equivalent to `Round 1 / 5` and a visible Guess control. If the actual group interface differs, the adapter stops rather than trying to infer hidden state. A live screenshot/inspection is needed to adjust this boundary. Popups, overlays, map resizing, changed zoom, or game-layout changes require recalibration.

## Full game and camera-view experiment

After a successful one-round rehearsal:

```sh
python play_game.py --views 1
```

A separate experimental mode captures four views with horizontal camera drags before choosing a country:

```sh
python play_game.py --views 4
```

Use a game mode that allows panning. Drag distance does not guarantee exact 90-degree turns. Every image must come from the same round, and the driver checks the visible round before map placement and again before submission. Identical captures stop the multi-view attempt. It does not move along the road.

Keep the dedicated window visible; avoid touching its camera or map during automatic play. Ctrl+C stops the process. Closing the window stops play. It waits up to five minutes for a new recognized round before stopping. Calibration is stored separately for each browser backend at a fixed 1440-by-900 viewport.

## What is and is not measured

Single-view validation accuracy of the current model is 59.4% first guess and 80.2% top three across 96 supported countries and territories. It is not a live-game accuracy guarantee. Camera scanning may help or hurt and needs a matched comparison set.

The pin is a **coarse country anchor**: a medoid of that country's training locations. It is not an estimate of where the particular scene lies within the country. Country choice and coordinate placement must be described separately in a presentation. A retrieval-based location estimator is a future experiment.

Each local run records captured scenes, a checkpoint hash, image hashes, model predictions before any map clicks, and submission-attempt events. It does not yet read actual answers or produce a gameplay accuracy report. Future result extraction must happen only after answer reveal. Screenshots and logs are development data; they must not silently enter training or the reserved test set.

## Rehearsal checklist

- Dedicated browser signs in and joins the same private group as the human laptop.
- One-view capture excludes labels and the minimap.
- Map calibration places a test pick in the intended country.
- Guess visibly registers; the next round is recognized once, with no duplicate submissions.
- Camera mode captures distinct, fully loaded views without moving along the road.
- Stop-on-map-change and Ctrl+C are rehearsed.
- A one-view manual-upload fallback remains available if game UI integration fails.
