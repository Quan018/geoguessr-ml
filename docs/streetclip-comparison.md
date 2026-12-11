# StreetCLIP comparison

December 10, 2026. These experiments preserve the same 96 country/territory choices and 1,098 development validation photographs. The comparisons below used validation only. After the selected checkpoint was frozen, the separate one-time [project test](frozen-release-test.md) was conducted; test results were not used for these comparisons or selection. The pretrained specialist is attributed separately from the project-trained classifier.

## Model and fixed protocol

[StreetCLIP](https://huggingface.co/geolocal/StreetCLIP), by Lukas Haas, Silas Alberti, and Michal Skreta, is a published geolocation model based on CLIP ViT-L/14 at 336-pixel resolution. Its model card describes pretraining on 1.1 million street-level images and licenses the model under CC BY-NC 4.0. This project pins revision `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`. See the [paper](https://arxiv.org/abs/2302.00275).

The zero-shot evaluation uses one bare country/territory name for each existing label, following the published model card's direct-use pattern. There is no prompt search or local training. Image and text embeddings are normalized and compared with the model's learned similarity scale.

| Method | First guess | Top three | Average country recall |
| --- | ---: | ---: | ---: |
| Project-trained CLIP classifier | 59.38% | 80.24% | 59.46% |
| Published StreetCLIP, zero-shot | 57.01% | 83.70% | 55.85% |
| Equal probability fusion of both | **68.12%** | **87.43%** | **67.67%** |

The specialist alone did not improve first-choice accuracy. The fixed equal-weight combination improved it by **8.74 percentage points**, or 96 additional correct predictions on these validation photographs. Relative to the project model, it corrected 132 errors and introduced 36. The two members were both wrong on 253 images, compared with 416 shared errors in the earlier project/crop-model pair.

This demonstrates complementary predictions on this development sample. It is not an independent test or a guarantee of better live gameplay. The authors' StreetCLIP pretraining imagery is unreleased, so overlap with the validation source cannot be excluded. The model card also describes geographic biases and omissions in pretraining. The ordinary project geographic split checks do not remove unknown upstream overlap.

## Runtime rule

For one image, the system averages the two members' softmax country distributions with weights 0.5 each. In optional multi-view mode, each member first averages its raw scores across camera views and applies softmax; those two distributions are then averaged. The first-view comparison uses only the first image from the same capture batch. No camera-angle or fusion-weight optimization was performed.

Both members receive the same validated street crop, with their own published preprocessing resolutions. The browser controller and representative training-location country anchors are unchanged. Scores remain uncalibrated, and coordinates remain coarse country anchors.

## Reproduce

```sh
python evaluate_ensemble.py
python evaluate_streetclip.py
python verify_fusion_runtime.py
python predict.py --encoder fusion --companion --no-open
```

The first command creates the original project reference logits as well as the separate crop-model comparison. The StreetCLIP evaluator verifies reference checkpoint, split, ordered image hashes, and targets before comparing. Existing experiment directories are not overwritten. The first StreetCLIP download is approximately 1.71 GB; inference stays on the local machine.

`verify_fusion_runtime.py` checks actual prediction code against the measured score fusion on 32 spread-out validation images and measures local inference latency. It does not open test photographs or change the active demo. The runtime check passed all 32 images: maximum probability error 0.00000048, matching first choices, median local inference 0.443 seconds and 95th percentile 0.479 seconds on MPS while feature extraction ran concurrently. This excludes capture and network overhead.

The local server was then explicitly restarted in fusion mode. A live OpenGuessr round captured street pixels, recorded fusion model ID `37b19e754fbe5c8407b9cb7671c75adcda3077735cd59634d9c2b0ed39554e74`, placed a training-location anchor, submitted, and observed a result transition. This is a functional integration check, not an accuracy benchmark.

## Project-trained StreetCLIP head

`train_streetclip.py` is a separate experiment: keep the published StreetCLIP vision encoder frozen, extract 768-dimensional normalized image features from the original 14,247 training and 1,098 validation photographs, and train a project-specific country head. Standardization is fitted on training features only. The original split manifest is copied unchanged, and the pretrained model revision is recorded in the saved head. The following section records the completed evaluation and rehearsal; architecture alone was not treated as evidence of improvement.

```sh
python train_streetclip.py --prepare-only
python train_streetclip.py
# After an interruption during feature extraction, resume without changing settings:
python train_streetclip.py --resume-features
```

Feature extraction is checkpointed every 1,024 images. A completed classifier is not overwritten by resume. The `streetclip` inference option requires the completed local head; `fusion` instead uses the existing project model plus the published zero-shot specialist.

## Completed trained-head result

The `streetclip_head` experiment completed on December 10, 2026. The encoder remained frozen; only the new country classifier trained. Epoch 18 was selected by validation average country recall, and early stopping ended training after epoch 28.

| Trained head, same split and choices | Result |
| --- | ---: |
| First-choice validation accuracy | 78.42% |
| Top-three validation accuracy | 94.17% |
| Average country recall | 77.09% |
| Additional correct images versus original CLIP | 209 of 1,098 |
| Additional correct images versus earlier fusion | 113 of 1,098 |

The trained head exceeds both earlier candidates and is now the default. It corrects 270 original-model errors and introduces 61; compared with the earlier fusion, it corrects 175 and introduces 62. The same upstream-overlap and reused-validation limitations apply. The result cannot establish whether improvement comes from street-image pretraining, the larger architecture, higher image resolution, or their combination: these changed together.

`evaluate_streetclip_head.py` verifies the full feature fingerprint against training/validation image bytes, exact split and checkpoint identities, label ordering, training-only standardization, and reproduction of saved metrics. `--verify-runtime` additionally opens 32 validation images to compare the actual prediction path with cached probabilities. All 32 passed, with maximum error 0.00000191. Median MPS inference was 0.180 seconds and the 95th percentile 0.187 seconds, excluding capture/network overhead. No test photograph was opened.

Three subsequent single-view OpenGuessr practice attempts captured street pixels, recorded the new checkpoint ID, placed a country anchor, submitted, and observed a result transition. This verifies controller integration; verified country labels were not recorded for those attempts. Single-view remains the default. The original CLIP and fusion modes remain available as fallbacks.

```sh
python evaluate_streetclip_head.py --verify-runtime
python predict.py --encoder streetclip --companion --no-open
# The same selected model is now the command-line default:
python predict.py --companion --no-open
```

See [the machine-readable results](streetclip-head-results.json), [per-country recall](streetclip-head-country-recall.csv), and [the model card](../MODEL_CARD.md).
