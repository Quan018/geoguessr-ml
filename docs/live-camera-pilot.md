# Guarded live camera pilot — December 9, 2026

Twenty consecutive fresh OpenGuessr World practice rounds were submitted using the unchanged fine-tuned CLIP checkpoint. Each four-view request also retained the first view alone, so both methods saw the same initial screenshot. Predictions were locked before map placement. Ground-truth country codes were read manually from the public result map after submission.

Checkpoint: `d9b10c2e601115f7ef6853a083c4583650ccc7f355f5dda90f9853cf2c2f5f6f`. No training or reserved-test evaluation occurred. Raw exports and annotation files stay local.

## Results

There are 16 verified country labels and four unresolved labels. The accuracy denominator below is 16, not 20.

| Method | First guess | Top three |
| --- | ---: | ---: |
| First view alone | 7/16 (43.75%) | 11/16 (68.75%) |
| Four views, mean logits | 8/16 (50.00%) | 9/16 (56.25%) |

Four views corrected three first-view errors and introduced two errors on scenes that the first view got right. Both were correct on five scenes and both wrong on six. A net difference of one scene in this small pilot, with four unresolved labels, does not establish a preferred method. The unresolved scenes could change the ordering.

One verified scene was Malta (MT), outside the model’s 96 supported choices; both methods necessarily missed it. Among the remaining 15 verified supported-country scenes, first-view accuracy was 7/15 and four-view accuracy was 8/15. These are descriptive pilot results, not a replacement for the dataset validation metrics or a general live-game accuracy estimate.

## Per-round record

| Round | Verified country | First-view guess | Four-view guess |
| --- | --- | --- | --- |
| 1 | CL | CL | MX |
| 2 | Unlabeled | PA | PH |
| 3 | KH | KR | ID |
| 4 | CO | IT | ID |
| 5 | JP | JP | JP |
| 6 | US | US | US |
| 7 | CO | IT | MX |
| 8 | SN | AE | IT |
| 9 | MT | ES | ES |
| 10 | LT | DK | RU |
| 11 | Unlabeled | IT | ID |
| 12 | KZ | TR | KZ |
| 13 | US | US | US |
| 14 | Unlabeled | IT | IL |
| 15 | CY | MX | CY |
| 16 | US | US | US |
| 17 | Unlabeled | PE | PE |
| 18 | CO | CO | MX |
| 19 | LT | US | LT |
| 20 | IT | IT | IT |

Unresolved labels: round 2’s result screenshot was not retained after a desktop-control error; rounds 11 and 17 had result flags too close to borders at the available map zoom; round 14 was in the Jerusalem area and the public result map did not establish an unambiguous country/territory code. No label was filled in from a model guess or hidden game metadata.

## Integration evidence

- All 20 paired requests reached map placement, submission, and an observed result transition; no controller errors were logged.
- All 80 accepted street captures passed readiness on their first attempt. No black-frame retry was required in this run. Bounded retry and persistent-failure behavior are covered by synthetic checks; the earlier seven-round diagnostic pilot is where a black loading frame was observed.
- A subsequent live Stop interrupted four-view capture without an additional locked prediction, map request, or submission.
- Five automatic single-view practice rounds completed with five submissions, five observed result transitions, and four automatic practice advances.
- Recorded crop sizes changed from 1579 × 1129 to 2088 × 1672 pixels in the later layout rehearsal without rectangle calibration. This establishes those observed capture cases; a specific laptop-sized native window and the physical laptop display have not been verified.
- Controls were left stopped, with four-view play and automatic practice advancement unchecked.

## Demo decision

Keep the existing model and single-view default. Four-view mode remains an optional experiment and demonstration of camera control. It has not shown a dependable accuracy advantage, and it requires additional captures and camera turns. Rehearse the actual laptop display and intended shared-game interface before the showcase; current integration evidence is Search/OpenGuessr practice.
