# Paired camera evaluation

The demo checkpoint stays fixed during this evaluation. The question is whether averaging scores from four camera directions improves country prediction over the first camera view alone. Both outputs come from the same inference batch, before map placement. A larger softmax percentage does not count as an accuracy improvement.

## Protocol

1. Record a session start time with a timezone. Use 20 consecutive fresh World practice rounds, excluding previously inspected scenes. Do not select scenes because a method appears likely to win.
2. Enable four camera views. Keep automatic practice advancement off so each result can be inspected and labeled before the next round. Use **Play one round** once per fresh scene.
3. Confirm four distinct street orientations, then inspect the public game result after submission. Record the actual country's two-letter code. If the result is unclear, leave the country unlabeled and report it as missing. Do not read hidden game state, embed URLs, or network responses for answers.
4. Export the run log in batches, preserving errors and failed attempts. Keep raw exports and annotations local. Do not use these scenes for training during the comparison.
5. Finish all 20 rounds before deciding which camera mode to use. Treat such a small sample as a pilot. Report first-guess accuracy, top-three accuracy, the number of four-view gains and losses, missing labels, and controller errors. Country accuracy and geographic distance are separate measures; this model places a country anchor.

## Score exported logs

```sh
python evaluate_live.py --logs run.json \
  --since 2026-12-09T13:00:00-05:00 \
  --prepare-labels labels.csv
```

Replace the example timestamp with the actual prospective session start. Fill `actual_code` and `label_source` in the generated CSV, using `visible_game_result` as the source for country labels verified on the public result screen. Each row is tied to the model identifier, first-view image hash, and prediction timestamp. The script does not retrieve answers or infer labels from model guesses. Leave unresolved rows blank.

```sh
python evaluate_live.py --logs run.json \
  --since 2026-12-09T13:00:00-05:00 \
  --labels labels.csv --output summary.json
```

The output paths must not already exist. Multiple overlapping exports can be supplied after `--logs`; repeated events do not increase the scene count. Repeated predictions for an identical scene with conflicting outputs are rejected. Predictions without a submission and observed result transition do not enter the accuracy denominator. Controller errors are reported separately. Unknown ground truth is excluded from labeled accuracy and shown explicitly as missing. Different image hashes cannot establish that two scenes came from distinct panoramas, so the consecutive-round protocol is still necessary.

The current rehearsal logs have no verified country labels. They establish integration behavior, not single-view or four-view accuracy. Neither camera mode has yet won a measured live comparison.

## Demo rehearsal after mode selection

Check prediction, pin placement, submission, Stop, and host-driven round advancement in the intended shared game. Repeat at a smaller browser window size, then on the actual laptop display. Resizing a window simulates some layout changes but does not verify display scaling or Retina behavior on different hardware. Keep singleplayer auto-advance off in shared games. Retain the upload interface as a fallback.
