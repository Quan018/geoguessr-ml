# Equal-weight classifier ensemble

Evaluated December 10, 2026 on the same 1,098 development validation images and 96 country/territory choices. No training or reserved-test inference occurred. The demo stayed on its existing checkpoint.

The experiment combined the current small-update fine-tuned classifier with the crop-augmentation classifier. The two complete models were evaluated independently, then their softmax distributions were averaged with fixed weights of 0.5 each. There was no mixture-weight search.

| Model | First guess | Top three | Average country recall |
| --- | ---: | ---: | ---: |
| Current project model | 59.38% | 80.24% | 59.46% |
| Crop-trained model | 58.56% | 79.87% | 60.48% |
| Equal probability ensemble | 59.02% | 80.60% | 59.64% |

Both members were correct on 613 images. The current model alone was correct on 39; the crop-trained model alone was correct on 30. Both were wrong on 416. Relative to the current model, fusion recovered 12 first-choice errors but introduced 16, for four fewer correct predictions overall.

This experiment does not justify replacing the current model for first-choice gameplay. Top-three accuracy and average recall rose slightly, while first-choice accuracy declined. A paired image bootstrap put the first-choice change between approximately −1.37 and +0.55 percentage points at its 95% interval. This interval is conditional on a repeatedly used development sample and does not account for geographic clustering or model-selection bias.

The heavily overlapping errors suggest these two related checkpoints provide limited complementary evidence. This is evidence about this particular pair and fusion rule, not a limit on ensembles or achievable model quality.

## Reproduce

```sh
python evaluate_ensemble.py --prepare-only
python evaluate_ensemble.py --run-name clip_equal_ensemble
```

Choose a new run name after the first execution. The script checks matching country order, identical validation and test metadata, and panorama separation. It hashes the checkpoint, split file, and ordered validation image bytes, reproduces both saved validation baselines, and saves validation logits and the comparison under the experiment directory. It never opens reserved test photographs.
