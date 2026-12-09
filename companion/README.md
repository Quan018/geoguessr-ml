# Browser companion — development build

This replaces fixed desktop coordinates with tab capture, live element bounds, and the guessing map's public click API. Moving the browser window or changing display resolution does not require desktop calibration. Captures are checked against the current viewport; a layout or round change during inference stops placement.

**Live rehearsal:** Search/OpenGuessr completed eight model-driven submissions, including a five-round automatic practice run and a submission after changing the browser window size. The game displayed result screens. See [rehearsal evidence](../docs/companion-rehearsal.md). GeoGuessr private-group controls and other browsers remain unverified. Headless integration fixtures are included, but test Chromium could not launch from the restricted development shell; those fixtures were not counted as passing.

## Install and pair

1. Run `python predict.py --encoder finetuned --companion --no-open` from the project venv. Keep it running. The existing model and reserved test set are unchanged.
2. In Search, open Settings → Extensions → Load an unpacked extension, and choose this `companion` folder. Chromium browsers can use their extension developer page → Load unpacked. Other browsers are unverified.
3. Review the permissions. This build requests only GeoGuessr/OpenGuessr hosts, the active-tab/scripting/storage APIs, and `http://127.0.0.1:8765/`. It has no cookies, history, all-sites, debugger, or remote-model permissions. It does not sign in or handle verification.
4. Refresh the game once after enabling the extension. The map bridge must initialize before the guessing map is constructed.
5. Click the extension toolbar button. Copy the private pairing token printed in Rex into the popup and press **Enter** (or choose **Connect local model**). The token stays in local extension storage and `.local-demo/companion-token`; neither belongs in Git.
6. Open a private/practice street round, then use the toolbar popup's **Open game controls**. This toolbar invocation grants active-tab capture permission. The popup confirms that the page controller loaded before closing. In Search, if Tab skips popup buttons, Option-Tab moves through them; Space activates the focused button.

## Rehearse in order

- **Predict**: verify a sensible street crop and model output without map input.
- **Play one round**: verify that a pin appears at the model's country anchor and the game accepts submission. A `map_click_requested` event means an event was sent to the guessing map; it does not independently prove pin registration.
- Resize/move the browser and repeat. Keep the game tab active during capture and input.
- **Start five rounds**: the default waits for game/host transitions. Enable **Advance singleplayer practice rounds** only for individual practice, not a shared group host seat.
- **Stop**: test during inference. Pending predictions must not place a pin afterward. The panel returns immediately after capture so Stop remains available while the model runs.

**Export run log** records model predictions before map input, the checkpoint hash, crop bounds, cropped-image hashes, and attempted controls. It contains no pairing token or raw tab screenshot. Result transitions are observed through controls/round labels; actual countries and scores are not extracted yet.

## Data boundary

The extension captures the active supported game tab. Its background worker sends the frame and a street-only crop rectangle to the loopback model server. The server validates Retina/viewport scaling, crops in memory, and passes only the street pixels into the classifier. Full tab images are not saved. A map overlay is excluded using its current DOM bounds; no timed hovering or desktop rectangle picker is used.

The map bridge runs only in the top game frame. It observes public Google Maps `Map`, Leaflet `map`, and MapLibre/Mapbox `Map` creation, registers their DOM containers, and later triggers their public guessing-map click event using the **model's** anchor. It never reads `StreetViewPanorama`, iframe URLs, game stores, intercepted requests/responses, or answer coordinates. It does not call game submission APIs. Submit and next actions use visible page controls.

The bridge changes map constructor references while retaining their prototypes and static inheritance. This needs live compatibility testing; games can alter their initialization or UI. Unrecognized or ambiguous maps stop the controller. Disable the extension and refresh to remove the hooks. No hidden-state fallback is implemented.

The model predicts one of 96 countries/territories. Its coordinate choice is still a training-location country medoid, not scene-specific localization. It may pick the correct country and still have a large distance error. Camera rotation and multi-direction aggregation are not implemented in this companion build.

## Checks

```sh
node --test tests/companion/*.test.cjs
python -m unittest discover -s tests -p test_companion_api.py -v
# Requires a runnable local Playwright Chromium; uses a synthetic game only.
GEOML_BROWSER_TESTS=1 python -m unittest discover -s tests -p test_companion_browser.py -v
```

The synthetic browser tests cover resized viewports, a complete fake round, prediction-only behavior, and Stop during inference. They do not establish compatibility with a live service or benchmark model accuracy.

Search extension instructions: https://searchbrowser.app/extensions
Chrome tab capture: https://developer.chrome.com/docs/extensions/reference/api/tabs
Extension-to-local-server requests: https://developer.chrome.com/docs/extensions/develop/concepts/network-requests
