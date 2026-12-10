# Demo model card

## Purpose and scope

Educational visual geolocation for a Michigan Hackers project. Predicts one of 96 country/territory labels from street imagery. It does not detect unsupported countries, provide calibrated certainty, or learn a scene's exact coordinates.

## Architecture

OpenAI CLIP ViT-B/32 vision encoder with 512-dimensional projected image features, training-only feature standardization, and a linear country classifier. Partial fine-tuning updates the final vision transformer block, final vision normalization, projection, and classifier. Earlier vision layers remain frozen.

The selected experiment is `clip_small_updates_lr1e6_w1`, epoch 5, initialized from the expanded frozen-feature model. Encoder learning rate: 0.000001; classifier: 0.00001; batch size: 16; inverse-frequency class-weighted cross entropy; AdamW weight decay: 0.01; seed: 42. Epochs are selected by validation average country recall, including the starting checkpoint as a candidate.

## Data and evaluation

Training images were selectively collected from Josef Bednar's World StreetView 500k dataset. One image per panorama is retained. Evaluation uses geographic cells, a one-kilometre buffer, and panorama/image deduplication. The current training split has 14,247 images; validation has 1,098; a further 1,104 test images remain reserved and unevaluated.

Selected model validation: 59.38% first-guess accuracy, 80.24% top-three accuracy, 59.46% average country recall. These results have been used repeatedly during development and must not be described as independent test performance. Class coverage and sampling are uneven. Some validation countries have only three or four examples.

Live screenshots differ from the source dataset. Source-camera artifacts, geographical bias, screenshot framing, and unseen capture conditions can affect performance. High softmax scores can accompany incorrect guesses. A 20-round OpenGuessr camera pilot has 16 manually verified country labels and four unresolved labels: first-view accuracy was 7/16 and four-view accuracy was 8/16. Four-view top-three accuracy was lower. This small, partially labeled sample does not establish an accuracy advantage. See [the pilot report](docs/live-camera-pilot.md); successful automatic submission is reported separately from country accuracy.

## Optional showcase fusion

The December 10 local showcase combines the original project classifier above with published [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP), a CLIP ViT-L/14 336-pixel geolocation model by Lukas Haas, Silas Alberti, and Michal Skreta. It uses fixed bare country-name prompts over the same 96 labels. The two softmax distributions are averaged with equal weights; no fusion-weight or prompt search was performed. The published specialist was not trained by this project.

On the same development validation set, the fusion reached 68.12% first-guess accuracy, 87.43% top-three accuracy, and 67.67% average country recall. It corrected 132 baseline errors and introduced 36. This is not independent test performance. StreetCLIP’s pretraining imagery is unreleased, so upstream overlap with the validation source cannot be excluded. The original geographic split protections do not resolve unknown upstream overlap.

The pinned StreetCLIP revision is `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`; its authors license the model under CC BY-NC 4.0. The original released project checkpoint and its metrics remain unchanged. See [the reproducible comparison](docs/streetclip-comparison.md) for the rule, limitations, and separate frozen-encoder country-head experiment.

## Distribution

The release contains changed vision parameters, classifier parameters, scaling, label mapping, and evaluation metadata. The original pretrained CLIP weights are obtained separately from OpenAI's Hugging Face repository by Transformers. The checksum manifest identifies the exact project checkpoint.

Country-anchor coordinates are a separate coarse heuristic derived only from training locations. They are not model-produced coordinate estimates. The dataset is distributed by its publisher for non-commercial educational/academic use under CC BY-NC 4.0, with original imagery-provider rights retained. The project is intended for educational, non-commercial research; consult the upstream dataset and model terms before reusing or redistributing assets. This card does not relicense third-party material.

## References

- Dataset: https://huggingface.co/datasets/josefbednar/world-streetview-500k
- CLIP: https://github.com/openai/CLIP
- Pretrained weights: https://huggingface.co/openai/clip-vit-base-patch32
