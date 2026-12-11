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

- Other GeoGuessr modes and camera rotation. The later Live Challenge single-view check is recorded below.
- Other browsers and arbitrary display configurations. The specific laptop-display check is recorded below.
- End-to-end live Stop during a slow model inference; live Stop during camera capture was subsequently verified, and the inference cancellation race is covered by unit checks.

The native resize and zoom checks establish those observed cases, not universal layout compatibility. Headless integration fixtures were not run because test Chromium could not launch in the restricted shell.

## Four-view rehearsal — December 8–9, 2026

The same fine-tuned checkpoint was used; no model training or reserved-test evaluation occurred.

- A comparison captured four visibly different orientations through the embedded camera's public rotate buttons. Street-only thumbnails contained no companion panel or guessing map. The first view alone and the combined result were displayed together, without map input.
- A live Stop check interrupted a second comparison. Its export records a user stop and no additional prediction or map action for that interrupted attempt.
- One complete four-view round reached an OpenGuessr result screen showing **442.4 km**.
- A bounded five-round run then completed five additional four-view submissions and four automatic practice advances. The combined export contains **six predictions, six map requests, six submission clicks, and six observed result transitions**. Every prediction has four distinct cropped-image hashes.
- The first-view and combined first guesses agreed on five of these six scenes. They differed on one. No actual-country labels were collected, so this is not an accuracy comparison.
- The Mac locked after the bounded run had finished. Further browser actions stopped at that boundary. The current tab's experimental-mode and practice-advance selections could not be reset while locked; a fresh page defaults both to off. Before a shared-game rehearsal, confirm practice advancement is unchecked.

Search did not reliably return replies to worker-to-page messages in this configuration. Opening controls, preparing later captures, and revealing the panel therefore have explicit top-frame isolated-world script paths. Map placement still uses the top-frame public guessing-map bridge. Camera control runs only in supported game documents or Google Maps embed paths, reads no URL query values, and does not use panorama APIs.

Checks after this change: **20 JavaScript checks and 38 Python checks passed**. Three optional synthetic browser fixtures were skipped; live Search/OpenGuessr rehearsal supplies the integration evidence above. Other browsers, actual GeoGuessr group rounds, and the laptop display configuration still need rehearsal. Exported logs and screenshots stay local.

## Loading-frame investigation — December 9, 2026

A prospective paired comparison completed seven consecutive World practice submissions with the same checkpoint. Ground-truth country codes were manually read from the public result map after each submission. The local pilot retains every completed round and its labels.

The first thumbnail on round seven was black except for navigation arrows, while later orientations showed a rendered street. The first-view classifier still produced a strong country score from that loading frame. The comparison was stopped at this point; the seven-round diagnostic pilot is not the planned completed accuracy benchmark and does not establish a preferred camera mode.

Companion 0.3.1 adds a token-protected street-crop readiness check before accepting each frame. It samples the crop and rejects frames with at least 98% near-black pixels (each RGB channel at most 12), including black frames containing small white navigation arrows. It retries the same orientation up to five times, waiting one second between rejected captures. Stop is revealed during these waits and invalidates pending work. Persistent failure stops before model inference or map input. Prediction also checks every crop independently before inference. Accepted capture-attempt counts are included in local run logs.

This is a narrow guard for the observed black loading frame. It does not detect all partially loaded tiles, blur, or poor scene quality, and a nearly black real scene may also be rejected. No camera heading, location metadata, or game answers are inspected for readiness.

Checks: **23 JavaScript checks and 44 Python checks passed**, with three optional browser fixtures skipped. New checks cover black frames with navigation arrows, a readiness request without inference, bounded retry, persistent failure, and Stop during retry. Live verification of the updated build and a fresh paired benchmark are separate steps; the trained checkpoint remains unchanged.

The updated capture checks were subsequently exercised in a [20-round paired live pilot](live-camera-pilot.md), followed by a canceled camera capture and five automatic single-view rounds. The report records the measured country results, four unresolved labels, observed crop dimensions, and remaining display/shared-game verification limits. The current model and single-view default were retained.

## Laptop-display rehearsal — December 10, 2026

The user switched from an external-monitor setup to the laptop display. Search/OpenGuessr automatically recalculated the street crop to **1701 × 1266 pixels**, without rectangle selection or map calibration.

An initial single-view submission completed, but a subsequent four-view comparison exposed another loading-frame variant: a dark blue canvas with a small compass in the first thumbnail. The other three thumbnails showed the street. The earlier threshold did not reject that dark blue frame. These diagnostic predictions are retained locally and are not an accuracy benchmark.

The local service's readiness guard now rejects crops when at least 98% of sampled pixels have every RGB channel at most **40**, broadening the earlier threshold of 12. Bounded retries and Stop behavior are unchanged. Single-view predictions now include a street-only thumbnail as well. A real scene that is almost entirely dark can also be rejected; this guard does not detect every partially rendered or blurred image.

After restarting the local MPS service with the same checkpoint:

- A prediction-only check showed a rendered street crop with no companion panel or guessing map.
- One four-view automatic submission completed with four rendered street thumbnails and an observed result transition.
- Five automatic single-view practice rounds completed with **five locked predictions, five map requests, five submissions, five observed result transitions, and four practice advances**.
- All accepted captures in that post-update run passed on their first attempt. Dark blue rejection is covered by a synthetic JPEG regression case; a live retry was not needed in that run.
- The controller was stopped, and both four-view play and practice advancement were unchecked afterward.

Checks: **46 Python tests passed**, with three optional synthetic browser fixtures skipped. Regression checks cover the dark blue loading canvas with a compass, a dark scene containing visible content, and a single-view preview containing only the validated crop. No trained weights, validation metrics, or reserved test photographs changed. Raw event exports remain local. GeoGuessr private-group controls and transitions still need rehearsal.

## Shared-room and showcase controls — December 10, 2026

An OpenGuessr Standard/World room was created with three 60-second rounds. The AI host seat ran in Search; a separate anonymous visitor seat joined in an independent in-app browser session. Both seats were operated for integration testing, not a human-versus-model accuracy comparison. The visitor timed out in the first round and submitted visible map selections in the later rounds.

The AI completed **three predictions, three map requests, three submission clicks, and three observed transitions** in the shared room. Practice advancement stayed unchecked. The controller waited after submitting, and continued automatically after the host manually advanced the result screen. The final scoreboard was reached. Its winner is not a performance measurement: the visitor inputs were control tests, and no prospective accuracy comparison was conducted.

The rehearsal exposed a finish-state issue: the five-round controller kept waiting after a shorter room ended. Companion **0.3.3** recognizes the visible Play again and Leave controls together, records `game_finished`, and stops without launching a rematch. The branch was checked on the live final scoreboard. Synthetic controller tests also verify ending after a submitted round, no capture when started on a final scoreboard, and clearing old answers while a new prediction is pending; a stopped request cannot repopulate them.

The panel now prioritizes Play one round and Stop. Camera tools, experimental options, and log export are grouped under Tools and settings. Street previews are expandable, and completed five-round runs have an explicit finished status. The updated panel completed a prediction-only check and an automatic submission before the shared-room test. The trained checkpoint remains unchanged.

After loading 0.3.3, a further five-round singleplayer run completed and displayed **Finished 5 rounds**. Its export contains five predictions, map requests, submissions, and observed transitions, plus four practice advances. Controls were stopped and both optional modes were reset to off afterward. **26 JavaScript tests passed**, including the new finish-state and stale-output regression checks. Python inference code was unchanged from the preceding 46-test pass. The project display page was visually reviewed in Search.

The user subsequently reported playing against the AI from a phone in the prepared OpenGuessr room and confirmed that the AI played its own game. This adds a real visitor-device rehearsal to the two-browser integration check. It does not supply a measured country-accuracy rate or establish GeoGuessr.com compatibility.

### December 10: fusion runtime integration

After the user-reported phone-versus-laptop game, the local inference service was explicitly restarted with `--encoder fusion`. A single-view OpenGuessr attempt recorded model ID `37b19e754fbe5c8407b9cb7671c75adcda3077735cd59634d9c2b0ed39554e74`, captured a 1701 × 1266 street crop, predicted Italy at 24.0%, requested its training-location country anchor, clicked Guess, and observed a result transition. The public result screen exposed Continue. This confirms integration, not accuracy; no verified country label is assigned to that attempt here. Four-view and practice advancement remained off.

The same runtime matched cached fixed-fusion probabilities on all 32 checked validation images (maximum error 0.00000048). Median inference was 0.443 seconds; 95th percentile was 0.479 seconds on MPS, excluding capture/network overhead, with a concurrent frozen-feature extraction job. See [the model comparison](streetclip-comparison.md) for attribution and the upstream-overlap limitation.

### December 10: trained StreetCLIP head

The frozen StreetCLIP encoder with the newly trained country head passed its 32-image runtime check and was started explicitly with `--encoder streetclip`. Three fresh single-view OpenGuessr practice attempts recorded checkpoint ID `36b4b42e19138a40422996a894d28b1e1050652b0059cb10167b4666473a4d47`. Each completed capture, prediction, country-anchor placement, Guess, and a result transition. Predictions were Germany (99.8%), South Africa (91.4%), and Italy (80.3%). Those are predictions, not verified actual-country labels; this rehearsal is not an accuracy benchmark.

The game initially displayed “Error loading locations.” One page reload restored the menu and World practice loaded normally. This illustrates the game-service dependency despite local inference. Four-view and practice advancement remained off; the controller was stopped after exporting the log. The local inference service remains running with the trained head.

## GeoGuessr Live Challenge — December 11, 2026

A paid Basic club account successfully hosted a private party and a World / No Move Live Challenge in Search. A human visitor joined from a phone. The local StreetCLIP country head was unchanged (checkpoint `36b4b42e19138a40422996a894d28b1e1050652b0059cb10167b4666473a4d47`). Single-view capture and host-controlled advancement were used.

The first round expired during adapter setup and supplied no AI submission; it is an integration failure, not a model-accuracy observation. GeoGuessr initially labels its disabled guessing button **PLACE YOUR PIN ON THE MAP**. The companion now recognizes that prompt for capture, but still requires an enabled **Guess** control after placement before submitting. It also recognizes **START NEXT ROUND** so a result screen cannot be mistaken for a fresh street round. Companion version 0.3.6 includes these changes, with regression coverage.

Round 2 completed capture, prediction, map placement, and submission. The game awarded 1,017 points. The model predicted New Zealand; the public result map showed the actual location in Australia, so this was a country error. Round 3 was submitted for 4,970 points. A bounded run waited for the phone player and continued into round 4 after the host advanced the result screen. These observations confirm this specific integration, not a measured live accuracy rate. Predictions are locked before guessing-map input; no hidden answer data is used.

Rounds 3–5 ran without another Play click: the host advanced each result screen while practice advancement remained off. Their local export contains **three locked predictions, three map requests, three submission clicks, and three observed transitions**. The three crops were **2116 × 949 pixels**, accepted on the first capture attempt. Round 2 was observed separately before the extension reload and is not duplicated in that export. In total, **four automatic submissions** were accepted in this five-round game.

The AI seat finished with **11,408 points**, versus **5,004** for the human phone seat. Per-round AI scores were 0 (setup timeout), 1,017, 4,970, 2,582, and 2,839. This one game is an integration rehearsal, not an accuracy benchmark; no full set of verified country labels was recorded. The final podium showed the AI seat first.

The original controller kept waiting on GeoGuessr’s final podium, which exposes **GAME SUMMARY** and **CONTINUE** rather than OpenGuessr’s Play again / Leave pair. The controller was manually stopped there. Version 0.3.6 now recognizes the two GeoGuessr podium controls together and stops without clicking Continue. Regression checks cover both arriving at a podium after submission and starting there, including the case where practice advancement was enabled. Continue alone does not count as a final podium. All **31 JavaScript tests passed**. The updated extension was reloaded and its installed version verified; refreshing returned the ended party to its lobby, so the new finish branch was not rechecked on a live podium after that reload.

GeoGuessr camera rotation, other game modes, and other browsers are not established by this single-view check. Raw logs and screenshots remain local; party codes and account data are excluded from the public report. Trained weights and reserved test photographs were unchanged.
