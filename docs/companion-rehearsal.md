# Search/OpenGuessr companion rehearsal

Observed December 8, 2026, America/Detroit. This is an integration check, not an accuracy benchmark.

## Observed behavior

- Installed the unpacked companion in Search and paired it with the local fine-tuned CLIP model on MPS.
- **Predict** returned model output without sending a map action.
- Completed **8** automatic submissions. The exported log contains **8** map requests and **8** observed result transitions.
- One **Start five rounds** run completed five submissions with four automatic practice advances.
- Changed browser zoom before a submission, then changed the native window size before another submission. Both reached game result screens without calibration.
- Captured scene dimensions changed from **1579 × 1129** pixels to **1604 × 1129**, then **2088 × 1718**. Each capture used recalculated page bounds.
- Visible game results included 675.9 km, 1,584.5 km, 521.5 km, and 1,641.2 km. These are examples of accepted submissions, not a measure of overall model quality.
- Stopped the controller and disabled practice advancement after testing.

The local export contains 9 locked predictions: one prediction-only check plus eight predictions followed by submission. No actual-country labels were collected, so no live accuracy is reported. Raw exports and screenshots remain local.

## Boundaries

The country and anchor came from the local trained model. The controller used street pixels and the public guessing-map click interface. It did not read answer coordinates, panorama URLs, hidden game state, or intercepted responses.

Checkpoint identifier: `d9b10c2e601115f7ef6853a083c4583650ccc7f355f5dda90f9853cf2c2f5f6f`.

## Still unverified

- GeoGuessr private-group controls and shared-game round transitions.
- Other browsers, external displays, and a separate change of macOS display resolution.
- Camera rotation and multiple directions per round.
- End-to-end live Stop during a slow prediction; the cancellation race is covered by unit checks.

The native resize and zoom checks establish those observed cases, not universal layout compatibility. Headless integration fixtures were not run because test Chromium could not launch in the restricted shell.
