# Bounded data expansion

This experiment increases training coverage for weak supported countries while keeping the current demo checkpoint and all reference validation/test locations unchanged. It is not an accuracy improvement until the candidate has been trained and compared.

## Selection

The reference is `clip_small_updates_lr1e6_w1`: validation first guess 59.38%, top three 80.24%, average country recall 59.46%. The audit evaluates validation photographs only. Test metadata is used to exclude nearby training candidates; test photographs are not opened.

Countries need at least ten validation examples and unused source locations. Priority uses smoothed validation error `(correct + 1) / (count + 2)`, then allocates the budget round-robin among the eight weakest eligible countries. Small validation counts still make these priorities uncertain.

The initial plan requests 250 new locations each for FR, US, SE, PL, ES, DE, PT, and IT: at most 2,000 additions. The per-country collection ceiling is 500; this pilot brings most selected countries to 450, not 500. Countries whose source inventory is exhausted are not included.

The planner scans the pinned source's metadata columns, chooses one candidate per 0.1-degree cell, favors cells less represented in the existing collection, and uses a deterministic panorama hash to choose within cells. It excludes reference held-out cells globally and locations within one kilometre of any validation/test location, including across borders. This improves geographic spread without claiming a globally representative sample.

## Run

From the activated project environment:

```sh
# Runs the validation audit, then scans metadata and saves a protected plan.
python plan_expansion.py
# Downloads the exact planned locations, preserving the interleaved country order.
python run_data_expansion.py
```

For an unattended Mac download, run it in a dedicated Rex tab so it remains independent of a temporary development command session:

```sh
caffeinate -i python -u run_data_expansion.py
```

The command prevents idle system sleep while this job runs, while allowing the displays to sleep. Keep the Mac on power and connected; this does not override shutdown, power loss, or forced sleep. Progress records both the runner PID and the collector PID. A previous temporary command session ended before saving photos; it was resumed in Rex using the same plan and manifest.

To start the collector while the planner is still running, use `python run_data_expansion.py --wait-for-plan`. Keep the computer awake and connected. Download progress is in `.local-demo/expansion/collection.log`; the state is in `job.json` in the same directory. Request spacing alone is about 4.4 hours for 2,000 photos, plus metadata scanning, network transfer, and service cooldowns. The job does not train a model automatically.

The planner needs metadata access through `huggingface_hub` and PyArrow. It does not request the image column. `HF_HUB_CACHE` can point to a writable project cache when the normal user cache is read-only. A cached validation audit is reused only when both checkpoint and split hashes match. Environments using a SOCKS proxy also need `socksio`.

Only one collector should run at a time. `job.lock` prevents two copies of the expansion runner; a normal interruption releases it. If the process is forcibly killed, check that it has stopped before removing a stale lock. Completed photographs remain recorded in the collection manifest. Resume the same job rather than creating a different plan mid-download.

## Train after collection finishes

On the model Mac, from Rex with the venv active:

```sh
python train_finetune.py --prepare-only \
  --reference-run clip_small_updates_lr1e6_w1 \
  --expansion-plan .local-demo/expansion/selection.json \
  --run-name clip_data_expansion_2000

python train_finetune.py \
  --reference-run clip_small_updates_lr1e6_w1 \
  --expansion-plan .local-demo/expansion/selection.json \
  --run-name clip_data_expansion_2000 \
  --encoder-lr 1e-6 --head-lr 1e-5 --epochs 6
```

The preparation check refuses incomplete collection, changed reference labels/coordinates, duplicate panoramas, and protected geographic overlap. It adds only the plan's completed locations to training; unrelated new collection rows do not enter this experiment. The candidate restores the current fine-tuned reference, reproduces its validation result before updating, and saves to a new directory. Normalization remains the reference normalization for a controlled warm-start experiment.

Adding data changes class balance; weighted loss is recalculated from the expanded training counts. Compare first guess, top three, average recall, and the eight targeted countries on the same validation locations before choosing a demo model. Reserved test performance is not used to select this candidate. The collection and training scripts never change the demo's checkpoint selection.

After training finishes, save the overall and country-level comparison:

```sh
python compare_validation.py \
  --reference-run clip_small_updates_lr1e6_w1 \
  --candidate-run clip_data_expansion_2000 \
  --target-countries FR US SE PL ES DE PT IT
```

This refuses changed country choices or held-out locations, reproduces each saved checkpoint's validation metrics, and writes `validation_comparison.json` in the candidate directory. Each run has its own hash-checked validation audit cache. Test photographs are not opened. Per-country counts are small, so report correct counts alongside percentages and treat these as development results.

## Pilot result, December 9, 2026

All 2,000 planned photographs downloaded successfully. Preparation checks passed with 16,247 training images, the same 1,098 validation images, and the same 1,104 reserved test locations. Training ran on the Mac's MPS device with the parameters above.

| Epoch | First guess | Top three | Average country recall |
| --- | ---: | ---: | ---: |
| 0, retained reference | 59.38% | 80.24% | 59.46% |
| 1 | 58.11% | 80.24% | 56.19% |
| 2 | 58.01% | 80.97% | 57.58% |
| 3 | 58.01% | 80.97% | 57.88% |

Early stopping triggered after three epochs without improvement in average country recall. The saved candidate retained epoch zero, so it contains the reference model's learned parameters. The current demo selection stayed unchanged. The modest top-three gain during training did not accompany an improvement in first-guess accuracy or average country recall.

This controlled warm-start attempt did not produce a better replacement. It does not isolate data quantity from the changed class balance, learning rates, or early-stopping schedule. Further experiments should distinguish classifier adaptation from encoder updates before committing to a larger collection. Validation has been reused for development and model selection; these results are not final test estimates. Reserved test photographs remain unevaluated.

## Fixed-encoder classifier adaptation

```sh
python train_frozen_head.py \
  --expansion-plan .local-demo/expansion/selection.json \
  --run-name clip_frozen_head_expansion_2000

python compare_validation.py \
  --reference-run clip_small_updates_lr1e6_w1 \
  --candidate-run clip_frozen_head_expansion_2000 \
  --target-countries FR US SE PL ES DE PT IT
```

This restores the current fine-tuned vision encoder and freezes every vision parameter. It extracts only training and validation features, fingerprints the exact input bytes and reference checkpoint, and verifies that the original classifier reproduces the saved validation baseline. The classifier starts from its reference weights with unchanged feature normalization. AdamW uses learning rate `1e-4`, weight decay `0.1`, batch size 128, inverse-frequency class weights, and seed 42. Training runs for at most 40 epochs with eight-epoch patience on validation average country recall; epoch zero competes as the fallback. The saved checkpoint is checked for unchanged encoder tensors and the reference files are checked for changes. No demo selection is changed automatically.

The December 9 run completed eight classifier epochs after extracting 17,345 training/validation feature vectors on MPS. The baseline reproduced successfully and the saved encoder tensors remained unchanged.

| Epoch | First guess | Top three | Average country recall |
| --- | ---: | ---: | ---: |
| 0, retained reference | 59.38% | 80.24% | 59.46% |
| 1 | 58.93% | 80.87% | 58.36% |
| 2 | 59.11% | 80.78% | 58.05% |
| 3 | 59.11% | 80.60% | 58.09% |
| 4 | 59.11% | 80.78% | 57.60% |
| 5 | 59.11% | 80.60% | 57.52% |
| 6 | 59.38% | 81.06% | 58.13% |
| 7 | 59.47% | 80.60% | 58.21% |
| 8 | 59.47% | 80.42% | 58.08% |

No updated epoch beat the reference on the preselected average-recall criterion, so the saved model retained epoch zero. The highest first-guess result represents one additional correct validation image out of 1,098, accompanied by lower average country recall. These reused validation results do not establish a generalization improvement. The current demo selection stayed unchanged, and reserved test photographs remained unevaluated. Only the selected checkpoint is saved; intermediate epoch metrics do not imply that those epoch weights are available for deployment.
