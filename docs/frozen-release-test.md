# Frozen v0.2.0 project test

December 10, 2026. The `streetclip_head` epoch-18 checkpoint was selected using development validation, then frozen at SHA-256 `36b4b42e19138a40422996a894d28b1e1050652b0059cb10167b4666473a4d47`. The selected model and default were committed in `b3bc18e7b003bcb82bf893864edd5504eb283537` before opening test photographs. This measurement did not change the model or selected epoch.

| One-time test, 1,104 images across 96 country/territory labels | Result |
| --- | ---: |
| First-choice accuracy | **78.89% (871/1,104)** |
| Correct country in top three | **94.57% (1,044/1,104)** |
| Average country recall | **77.01%** |

The same frozen model's development validation results were 78.42%, 94.17%, and 77.09%, respectively, on a separate 1,098-image split. Validation was used for model selection; the project test was not.

## Fixed protocol

- Only the selected StreetCLIP country-head model was measured. Earlier candidates were not scored on the reserved test for another selection round.
- Single image with the original center preprocessing, frozen pinned StreetCLIP encoder, training-only feature scaling, and the saved head. No camera/crop ensemble, prompt selection, calibration fitting, or weight tuning.
- Exact model and split checksums were required before evaluation. Country ordering and panorama separation were checked against the saved split manifest.
- The protocol was recorded before opening test images. The tool refuses a second attempt under the same release-test output directory. Results, prediction scores, and ordered test-image fingerprint remain associated with the same checkpoint.
- No test images, labels, or results were used for project training, checkpoint selection, or changing this release.

**Important limit:** “project-held-out” refers to this project's training and selection. StreetCLIP's original pretraining images are unreleased, so upstream overlap with the evaluation source cannot be excluded. This test does not establish independence from that pretraining corpus. Geographic/source bias, small per-country samples, and differences between dataset photographs and live screenshots also remain. These numbers are not a live-game success guarantee.

The test itself took approximately 190 seconds on MPS, excluding initial model loading. This is an evaluation throughput observation, not end-to-end game latency.

See [machine-readable results](frozen-release-test-results.json), [per-country test recall](frozen-release-test-country-recall.csv), and [the model card](../MODEL_CARD.md).

## Reproduction boundary

`evaluate_release.py` records the fixed checkpoint hash, split hash, selection decision, and single-view protocol. It requires the exact local split manifest and source images, which are not distributed in the repository. Do not bypass its repeat-attempt guard to tune against the release test. Future model experiments should use development data and a new, separately planned evaluation set.
