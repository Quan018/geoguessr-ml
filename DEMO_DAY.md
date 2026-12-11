# Private group-game demo

The AI joins one game seat on the model laptop. A visitor plays from a second laptop. The trained vision model chooses the country; a country anchor derived from training locations supplies the map pin.

## Current working setup

Use the [browser companion](companion/README.md) in Search with OpenGuessr. A live rehearsal completed eight automatic submissions, including a five-round practice run and another submission after resizing the browser. No desktop rectangle selection or map calibration was needed. See [rehearsal evidence](docs/companion-rehearsal.md).

The December 10 laptop-display rehearsal also completed a four-view submission and five automatic single-view practice rounds after a loading-frame guard update. Captured street crops were 1701 × 1266 pixels, with no calibration. Both optional checkboxes were reset to off and the controller was stopped afterward. This verifies that configuration; it is not a new accuracy benchmark.

A December 11 rehearsal also used a paid Basic account to host GeoGuessr’s private-party Live Challenge (World, No Move) in Search, with a human player on a phone. Single-view capture, country-anchor placement, submission, and host-controlled continuation worked. See the [observed scope and failures](docs/companion-rehearsal.md#geoguessr-live-challenge--december-11-2026). Other GeoGuessr modes, GeoGuessr camera rotation, and other browsers remain unverified.

## Start the model

From the project directory with the virtual environment active:

```sh
python predict.py --encoder streetclip --companion --no-open
```

The default is now frozen StreetCLIP with a new project-trained country head. `--encoder finetuned` restores the original CLIP model; `--encoder fusion` retains the earlier combination when its comparison artifacts are present. The public downloader installs both released classifiers.

Keep Rex running. The model stays on the Mac and uses MPS when available. Copy the private pairing token into the companion popup and press Enter. Open the game controls from the extension toolbar. Installation and pairing steps are in [the companion guide](companion/README.md).

## Rehearsal and table workflow

1. Open a private/practice street round. Keep the game tab active and foregrounded.
2. Choose **Predict** to check inference without placing a pin.
3. Choose **Play one round** to capture, predict, place the country anchor, and submit. Inspect the game's result screen.
4. For repeated play, choose **Start five rounds**. Leave **Advance singleplayer practice rounds** unchecked in a shared game: the controller waits for the host/game to advance. OpenGuessr and GeoGuessr Live Challenge rehearsals verified this waiting behavior.
5. **Tools and settings** contains camera comparison, four-view play, practice advancement, and log export. For singleplayer practice only, enable **Advance singleplayer practice rounds** to advance result screens automatically.
6. Choose **Stop** before changing tabs, windows, or modes. Export the run log after a rehearsal.

Window movement does not change tab capture coordinates. The controller recalculates scene and map bounds for each capture. A layout change during inference stops placement; retry once the layout settles. The companion hides itself during capture and excludes the guessing map from the crop.

## What the results mean

The selected StreetCLIP country head has 78.4% first-guess development validation accuracy and 94.2% top-three accuracy across 96 countries/territories. The earlier fusion reached 68.1% and 87.4%. The original project classifier has 59.4% and 80.2%. These are development results, not a live-game guarantee. Unknown overlap with published StreetCLIP pretraining imagery limits their interpretation; the frozen checkpoint subsequently reached 78.9% first guess and 94.6% top three on a one-time project test of 1,104 images, without using those results for selection. See [the test report](docs/frozen-release-test.md). See [the comparison](docs/streetclip-comparison.md).

A correct country can still produce a large distance error: the pin is a country medoid, not a learned scene location. Softmax outputs are not calibrated confidence scores. Opt-in four-view capture and score aggregation are implemented and rehearsed in Search/OpenGuessr. Use **Compare camera views** first, inspect its thumbnails, and then enable four-view play if desired. This requires the optional Google.com camera permission; the single-view model remains the default. A [20-round live pilot](docs/live-camera-pilot.md) had 16 verified country labels: first-view accuracy was 7/16 and four-view accuracy was 8/16, with lower four-view top-three accuracy. This small, partially labeled pilot does not establish an accuracy improvement.

Run logs record the checkpoint identifier, predictions before map input, crop dimensions, cropped-image hashes, and attempted controls. They omit tokens and raw screenshots. A logged result transition is not a parsed score or verified actual-country label.

Use the [paired live-evaluation protocol](docs/live-evaluation.md) to compare first-view and four-view country accuracy on fresh rounds. `evaluate_live.py` joins locked predictions to manually verified post-round country labels, reports missing labels and controller errors, and prevents overlapping exports from inflating the scene count.

The companion retries near-black and dark blue loading frames before prediction, up to five captures per orientation. If the street remains blank, it stops before placing or submitting a guess. This guard addresses observed loading-frame failures; it does not establish whether four-view mode is more accurate. Captured thumbnails are available for both single-view and four-view predictions. Check them during rehearsal.

## Fallback and earlier prototypes

If automation stops, the upload interface remains available:

```sh
python predict.py --encoder streetclip
```

`desktop_capture.py`, `desktop_play.py`, and the managed-browser `play_game.py` are earlier prototypes. The desktop path depends on calibration; the managed-browser path encountered human-verification problems. They are retained for reference, and are not the preferred demo workflow. Do not bypass verification or transfer browser sessions to make them work.

## Checks

```sh
node --test tests/companion/*.test.cjs
python -m unittest discover -s tests -v
```

The opt-in synthetic browser tests require a runnable local Chromium. They were skipped in the restricted development environment and do not replace live service rehearsal. Unit tests cover capture geometry, pairing, public map events, one-use predictions, Stop races, and failed controller injection.
