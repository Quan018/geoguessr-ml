# Browser companion — experimental player

This replaces fixed desktop coordinates with tab capture, live element bounds, and the guessing map's public click API. Moving the browser window or changing display resolution does not require desktop calibration. Captures are checked against the current viewport; a layout or round change during inference stops placement.

**Live rehearsal:** Search/OpenGuessr completed eight single-view submissions and six four-view submissions, including a five-round automatic practice run in each mode. A live Stop check interrupted camera capture without a subsequent prediction or map action. See [rehearsal evidence](../docs/companion-rehearsal.md). A three-round, two-seat OpenGuessr rehearsal also verified host-controlled shared transitions. GeoGuessr Live Challenge single-view submission and host-controlled continuation were also rehearsed in Search with a human phone player on December 11. Other GeoGuessr modes, camera rotation, and other browsers remain unverified. The three opt-in headless integration fixtures were skipped because test Chromium could not launch from the restricted development shell.

## Install and pair

1. Run `python predict.py --encoder streetclip --companion --no-open` from the project venv. Keep it running. StreetCLIP with the project-trained country head is the default; its one-time project test is documented in the model card.
2. In Search, open Settings → Extensions → Load an unpacked extension, and choose this `companion` folder. Chromium browsers can use their extension developer page → Load unpacked. Other browsers are unverified.
3. Review the permissions. Single-view mode requests GeoGuessr/OpenGuessr hosts, the active-tab/scripting/storage APIs, and `http://127.0.0.1:8765/`. It has no cookies, history, all-sites, debugger, or remote-model permissions. It does not sign in or handle verification.
4. Refresh the game once after enabling the extension. The map bridge must initialize before the guessing map is constructed.
5. Click the extension toolbar button. Copy the private pairing token printed in Rex into the popup and press **Enter** (or choose **Connect local model**). The token stays in local extension storage and `.local-demo/companion-token`; neither belongs in Git.
6. Open a private/practice street round, then use the toolbar popup's **Open game controls**. This toolbar invocation grants active-tab capture permission. The popup confirms that the page controller loaded before closing. In Search, if Tab skips popup buttons, Option-Tab moves through them; Space activates the focused button.

## Four-view camera comparison

The default is single-view play. For camera comparison, choose **Enable camera comparison** in the extension popup and review the additional browser permission. OpenGuessr embeds its camera on Google.com, so the optional permission covers `google.com` and `www.google.com`. This is a host-wide permission; the camera code limits actions to supported game pages or `/maps/embed` frames and only clicks the named public rotation buttons. It does not access Google search, account data, cookies, panorama queries, or answer coordinates. Declining this permission leaves single-view mode available.

After updating the companion, reload the extension, restart the Python server, and refresh the game. Then:

1. Open **Tools and settings**, then use **Compare camera views**. It captures the initial view and three successive camera orientations, then requests matching counterclockwise turns. The result compares the first captured view alone against the four-view combination. This button does not place or submit a guess.
2. Inspect the four street-only thumbnails. A fixed settling interval gives rotation time to complete, but is not a tile-loading guarantee on a slow connection. Exact duplicate crops stop the request; different hashes alone do not prove four fully loaded or equally informative views.
3. Enable **Use four camera views for play** only when ready to test submission. **Play one round** and **Start five rounds** then use the combined prediction. The checkbox starts unchecked on a fresh page.

The model averages raw country scores before softmax, using the same checkpoint for every view. This adds visual evidence, not training. It can help or hurt; the live rehearsal verifies capture and submission, not an accuracy improvement. The reported first-view baseline comes from the same captured batch. Published validation figures still describe the original single-view preprocessing.

**Stop** cancels remaining camera turns, captures, and placement after the current in-flight operation. A stopped or failed attempt may leave the camera at a different orientation. Rotation uses English-labeled public controls; absent or ambiguous controls stop comparison.

## Rehearse in order

- **Predict**: verify a sensible street crop and model output without map input.
- **Play one round**: verify that a pin appears at the model's country anchor and the game accepts submission. A `map_click_requested` event means an event was sent to the guessing map; it does not independently prove pin registration.
- Resize/move the browser and repeat. Keep the game tab active during capture and input.
- **Start five rounds**: the default waits for game/host transitions. Enable **Advance singleplayer practice rounds** only for individual practice, not a shared group host seat.
- **Stop**: test during inference. Pending predictions must not place a pin afterward. The panel returns immediately after capture so Stop remains available while the model runs.

**Export run log** records model predictions before map input, the checkpoint hash, crop bounds, cropped-image hashes, view counts, the first-view comparison, and attempted controls. It contains no pairing token or raw tab screenshot. Result transitions are observed through controls/round labels; actual countries and scores are not extracted yet.

## Data boundary

The extension captures the active supported game tab. Its background worker sends the frame and a street-only crop rectangle to the loopback model server. The server validates Retina/viewport scaling, crops in memory, and passes only the street pixels into the classifier. Full tab images are not saved. Single-view and four-view responses include small street-crop previews in memory for inspection; previews are not included in exported run logs. A map overlay is excluded using its current DOM bounds; no timed hovering or desktop rectangle picker is used.

The map bridge runs only in the top game frame. It observes public Google Maps `Map`, Leaflet `map`, and MapLibre/Mapbox `Map` creation, registers their DOM containers, and later triggers their public guessing-map click event using the **model's** anchor. It never reads `StreetViewPanorama`, iframe URLs, game stores, intercepted requests/responses, or answer coordinates. It does not call game submission APIs. Submit and next actions use visible page controls.

The bridge changes map constructor references while retaining their prototypes and static inheritance. This needs live compatibility testing; games can alter their initialization or UI. Unrecognized or ambiguous maps stop the controller. Disable the extension and refresh to remove the hooks. No hidden-state fallback is implemented.

The model predicts one of 96 countries/territories. Its coordinate choice is still a training-location country medoid, not scene-specific localization. It may pick the correct country and still have a large distance error. Four-view play is opt-in and has been rehearsed in Search/OpenGuessr. OpenGuessr shared rounds have been rehearsed. GeoGuessr Live Challenge single-view play was rehearsed; its camera rotation and other modes remain unverified.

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
