# Demo model card

## Purpose and scope

Educational visual geolocation for a Michigan Hackers project by Jerry Pan. Predicts one of 96 country/territory labels from street imagery. It does not detect unsupported countries, provide calibrated certainty, or learn a scene's exact coordinates.

## Selected architecture

The default `streetclip` model uses the published StreetCLIP CLIP ViT-L/14 vision encoder at 336-pixel resolution. Its 768-dimensional projected image features are L2-normalized, standardized using training-only statistics, and passed through a new linear country classifier trained for this project. The pretrained vision encoder stays frozen; the head is trained from scratch.

StreetCLIP is by Lukas Haas, Silas Alberti, and Michal Skreta. The pinned Hugging Face revision is `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`. Its authors license the model under CC BY-NC 4.0. This project does not claim authorship of the pretrained encoder.

The selected experiment is `streetclip_head`, epoch 18. Head training uses AdamW, learning rate 0.001, weight decay 0.01, batch size 128, inverse-frequency class-weighted cross entropy, and seed 42. Validation average country recall selects the checkpoint, with early stopping after 10 epochs without improvement. Training stopped after epoch 28.

## Data and evaluation

Training images were selectively collected from Josef Bednar's World StreetView 500k dataset. One image per panorama is retained. Evaluation uses geographic cells, a one-kilometre buffer, and panorama/image deduplication. The unchanged split contains 14,247 training images, 1,098 validation images, and 1,104 reserved test images. After freezing the checkpoint, the 1,104 reserved images were evaluated once; they were not used for project training or model selection.

| Method, same 96 labels | Validation first guess | Validation top three | Average country recall |
| --- | ---: | ---: | ---: |
| Original partially fine-tuned CLIP classifier | 59.38% | 80.24% | 59.46% |
| Original classifier + published zero-shot StreetCLIP, equal fusion | 68.12% | 87.43% | 67.67% |
| Frozen StreetCLIP + project-trained head | **78.42%** | **94.17%** | **77.09%** |

Relative to the original model, the new head corrects 270 validation errors and introduces 61. Relative to the fusion, it corrects 175 and introduces 62. These results have been used during development and selection; they are not independent test performance. Class coverage and sampling are uneven, and some validation countries have only three or four examples.

The frozen release's one-time project test result was **78.89% first guess (871/1,104), 94.57% top three (1,044/1,104), and 77.01% average country recall**. The checkpoint was fixed before opening test photographs. These results did not change model selection. See [the protocol and report](docs/frozen-release-test.md). This is a project-held-out measurement, not proof of independence from upstream pretraining or a live-game accuracy guarantee.

**Unknown upstream overlap:** StreetCLIP's original pretraining imagery is unreleased. Overlap with this validation source cannot be excluded. The project's geographic split protections do not resolve unknown upstream overlap, and the project-held-out test result does not resolve it either.

Live screenshots differ from the source dataset. Geographic bias, screenshot framing, camera artifacts, and unseen capture conditions can affect performance. High softmax scores can accompany incorrect guesses. The earlier 20-round camera pilot used the original CLIP classifier, with 16 verified country labels and four unresolved labels. It is not a live accuracy estimate for the new head. Three automatic submissions verified the new model's controller integration, without assigning verified country labels.

## Runtime and distribution

Checkpoint SHA-256: `36b4b42e19138a40422996a894d28b1e1050652b0059cb10167b4666473a4d47`.

The release contains the new classifier, training-only feature scaling, label mapping, pinned encoder identity, and evaluation metadata. It does not bundle the approximately 1.71 GB pretrained StreetCLIP weights; Transformers downloads those separately from the authors' repository. The original CLIP checkpoint remains available with `--encoder finetuned`. The earlier ensemble uses `--encoder fusion` and requires local comparison artifacts.

On the Mac's MPS backend, runtime predictions matched cached evaluation probabilities on all 32 checked validation images, with maximum probability error 0.00000191. Median single-image inference was 0.180 seconds and the 95th percentile 0.187 seconds, excluding capture and network overhead. This timing is specific to the tested machine and conditions.

Country-anchor coordinates are a separate coarse heuristic derived only from training locations. They are not model-produced coordinate estimates. The dataset publisher describes non-commercial educational/academic use under CC BY-NC 4.0, with underlying imagery-provider rights retained. Consult the upstream dataset and model terms before reuse or redistribution; this card does not relicense third-party material.

## Reproduction and references

- [Comparison protocol and results](docs/streetclip-comparison.md)
- [Machine-readable head results](docs/streetclip-head-results.json)
- [Per-country validation recall](docs/streetclip-head-country-recall.csv)
- [Frozen-release test results](docs/frozen-release-test.md)
- Dataset: https://huggingface.co/datasets/josefbednar/world-streetview-500k
- StreetCLIP: https://huggingface.co/geolocal/StreetCLIP
- StreetCLIP paper: https://arxiv.org/abs/2302.00275
- Earlier CLIP encoder: https://huggingface.co/openai/clip-vit-base-patch32
