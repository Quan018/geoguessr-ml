# Private group-game demo

**Current development path:** use the [browser companion rehearsal](companion/README.md) instead of continuing fixed desktop calibration. The companion derives capture bounds from the current page and sends the model's anchor through the guessing map's public click interface. A live round is still required to verify compatibility. The desktop instructions below are retained as prototype history/fallback, not the preferred final workflow.

The AI joins one group-game seat on the model laptop. A visitor joins another seat from a separate laptop. The model remains the source of the AI's country choice; an LLM is not asked to identify the scene.

## Existing-window controller: current rehearsal

`desktop_play.py` operates an existing, manually signed-in browser on macOS. It does not launch an automated browser or handle login. OpenGuessr and GeoGuessr use separate calibration profiles. **Live automatic submission has not yet been verified on either site.** The synthetic controller checks pass, but are not a gameplay demonstration.

Keep the game on the primary display at a fixed size. Set a world map view containing New York and Sydney, and place a temporary pin to enable Guess without submitting it. The map may shrink when the pointer leaves; that is expected. Use the browser activation option below for hover-map setup:

```sh
python desktop_play.py --site openguessr --browser-app com.officecommun.search --setup
```

For Search on macOS, setup can activate the existing game window automatically:

```sh
python desktop_play.py --site openguessr --browser-app com.officecommun.search --setup
```

The selected browser must already contain an identifiable OpenGuessr window. Activation uses its focused game window, or restores a single matching game window when the temporary picker has focus; it refuses ambiguity or an unrelated window. The bundle ID is saved with calibration and reused on later runs; other browsers can supply their own bundle IDs. This avoids a visible game sitting behind ChatGPT or Rex while the foreground guard waits. To diagnose focus without screenshots or clicks, use `--diagnose`; it prints only the foreground app name, accessibility error codes, and whether the game title matches, never the unrelated window title.

Press Enter in Rex. Setup activates the selected game browser and moves the pointer away from the minimap. The first frozen-image picker asks for the street scene excluding the SMALL minimap, and the small minimap's hover area. Setup then returns to the game, hovers over that area itself, waits for expansion, and takes a second frozen screenshot before opening the next picker. That second picker asks for the EXPANDED map, New York, Sydney, and the enabled Guess button. There is no requirement to hold a hover while switching to Rex or the picker. Pacific-centered map views are supported through longitude wrapping. Setup stores selected control templates, not full desktop screenshots. The older capture-only calibration remains separate. Native browsers with blank or stale WindowServer titles use their accessibility window titles instead; this requires Accessibility permission for Rex.

Rehearse capture and map checks without placing a pin:

```sh
python desktop_play.py --site openguessr --preview
```

Then attempt one complete round:

```sh
python desktop_play.py --site openguessr --play
```

The model loads once, collapses the hover map, captures the selected scene, saves its prediction, and checks scene stability while the map is still collapsed. It then hovers inside the SMALL map's recorded area, checks the EXPANDED map, places the country anchor, checks the enabled Guess button, and clicks it. Expanding a map over the street image is expected and is not treated as a changed scene. Without a calibrated result control it stops after that single submission attempt. Inspect the actual result; a click log is not proof of acceptance.

After a successful rehearsal, calibrate the Next / Play again button while the result screen is visible:

```sh
python desktop_play.py --site openguessr --setup-result
python desktop_play.py --site openguessr --play --rounds 5
```

Repeated play waits for the result control, clicks it, checks that the result screen disappeared and the map matches again, and rejects an identical completed scene. The foreground game title, display dimensions, map template, scene stability during inference, and submission control are checked. A changed title or layout stops input; these checks reduce mistakes but do not prove game state in every situation. Ctrl+C or moving the mouse to the primary display's upper-left corner stops the player. macOS may request Screen Recording and Accessibility permissions for the app hosting Python.

Use `--site geoguessr` for a separate GeoGuessr rehearsal after OpenGuessr succeeds. The controller currently captures one view and uses approximate Web Mercator map calibration. It does not rotate the camera, parse scores, or estimate precise scene coordinates. Browser-independent input here means it uses desktop pixels and mouse input; this controller's foreground check currently requires macOS, and other operating systems are not supported by it yet.

## Status

**Current next rehearsal:** normal manual login in Search succeeds. The existing-window controller above is ready for control calibration and a one-round rehearsal. The earlier `desktop_capture.py` remains available as a separate capture-only tool. It never places pins or submits guesses. Reliable live round transitions still require verification; neither desktop setup should be presented as a proven autonomous player yet.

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
