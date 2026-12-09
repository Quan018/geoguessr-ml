"""Fine-tune CLIP's final vision block from a protected existing experiment.

python train_finetune.py --prepare-only
python train_finetune.py --smoke-test
python train_finetune.py
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time

from PIL import Image
import torch
from torch import nn

from clip_features import MODEL_ID, load_encoder
from train_classifier import DATA, OUTPUT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_encoder(encoder):
    encoder.requires_grad_(False)
    vision = encoder.vision_model
    for module in (vision.vision_model.encoder.layers[-1],
                   vision.vision_model.post_layernorm, vision.visual_projection):
        module.requires_grad_(True)
    return [p for p in encoder.parameters() if p.requires_grad]


def restore_encoder_state(encoder, saved):
    """A fine-tuned reference must restore its vision weights as well as its head."""
    if saved['encoder'] == 'clip-vit-base-patch32-finetuned':
        expected = {name for name, p in encoder.named_parameters() if p.requires_grad}
        state = saved.get('encoder_trainable_state', {})
        if set(state) != expected:
            raise ValueError('Reference checkpoint does not contain all expected fine-tuned vision weights.')
        encoder.load_state_dict(state, strict=False)
    elif saved['encoder'] != 'clip-vit-base-patch32' or saved.get('encoder_trainable_state'):
        raise ValueError('Expected a frozen or compatible fine-tuned CLIP reference.')


def training_transform(center_transform, augmentation):
    if augmentation == 'none':
        return center_transform
    from torchvision.transforms import InterpolationMode, RandomResizedCrop
    crop = RandomResizedCrop(224, scale=(0.65, 1.), ratio=(1., 1.),
                             interpolation=InterpolationMode.BICUBIC)

    def transform(image):
        # Keep half the training views on the original preprocessing path.
        # No reflection: signs and traffic direction carry geographic information.
        return center_transform(crop(image) if torch.rand(()).item() < 0.5 else image)

    return transform


def batches(rows, transform, labels, batch_size, device, shuffle=False, generator=None):
    order = torch.randperm(len(rows), generator=generator).tolist() if shuffle else range(len(rows))
    order = list(order)
    for start in range(0, len(order), batch_size):
        chosen = [rows[i] for i in order[start:start + batch_size]]
        pixels = []
        for row in chosen:
            with Image.open(DATA / row['file']) as image:
                pixels.append(transform(image.convert('RGB')))
        yield torch.stack(pixels).to(device), torch.tensor(
            [labels[r['country_code']] for r in chosen], device=device)


@torch.no_grad()
def evaluate(encoder, head, mean, std, rows, transform, labels, batch_size, device):
    encoder.eval()
    head.eval()
    correct = torch.zeros(len(labels), dtype=torch.long)
    counts = torch.zeros_like(correct)
    top3 = 0
    for pixels, target in batches(rows, transform, labels, batch_size, device):
        logits = head((encoder(pixels) - mean) / std).cpu()
        target = target.cpu()
        predicted = logits.argmax(1)
        counts += torch.bincount(target, minlength=len(labels))
        correct += torch.bincount(target[predicted == target], minlength=len(labels))
        top3 += (logits.topk(min(3, len(labels)), dim=1).indices == target[:, None]).any(1).sum().item()
    if (counts == 0).any():
        raise ValueError('Validation must represent every country.')
    return {'top1': correct.sum().item() / len(rows), 'top3': top3 / len(rows),
            'macro_recall': (correct.double() / counts).mean().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--run-name', default='finetuned_clip_200')
    parser.add_argument('--reference-run', default='expanded_clip_200')
    parser.add_argument('--augmentation', choices=['none', 'crop'], default='none')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--encoder-lr', type=float, default=1e-5)
    parser.add_argument('--head-lr', type=float, default=1e-4)
    parser.add_argument('--class-weight-power', type=float, default=1.)
    parser.add_argument('--expansion-plan', type=Path, help='Add only completed, geographically protected selections to training')
    args = parser.parse_args()
    if (not all(re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in (args.run_name, args.reference_run))
            or args.batch_size < 1 or args.epochs < 1):
        parser.error('Use a simple run name and positive batch size / epochs.')
    if (not all(math.isfinite(v) and v > 0 for v in (args.encoder_lr, args.head_lr))
            or not math.isfinite(args.class_weight_power) or not 0 <= args.class_weight_power <= 1):
        parser.error('Learning rates must be positive and finite; class weight power must be between zero and one.')
    reference = OUTPUT / args.reference_run
    destination = OUTPUT / args.run_name
    if destination.resolve() == reference.resolve():
        parser.error('Choose a separate run name.')
    split_path = reference / 'data_splits.json'
    model_path = reference / 'country_classifier.pt'
    saved = torch.load(model_path, map_location='cpu', weights_only=True)
    report = json.loads(split_path.read_text())
    if saved['split_sha256'] != sha(split_path) or saved['countries'] != report['countries']:
        raise ValueError('Baseline checkpoint and split do not match.')
    if saved['encoder_weights'] != MODEL_ID or saved['encoder'] not in {'clip-vit-base-patch32', 'clip-vit-base-patch32-finetuned'}:
        raise ValueError('Expected the CLIP baseline.')
    if args.expansion_plan:
        from collect_full import load_selection_plan
        from plan_expansion import expanded_training_report
        plan = load_selection_plan(args.expansion_plan)
        if plan['reference_run'] != args.reference_run:
            raise ValueError('Expansion plan must use the selected fine-tuned reference.')
        rows = [json.loads(line) for line in (DATA / 'manifest.jsonl').read_text().splitlines()]
        report = expanded_training_report(report, rows, plan['selected'])
        report['reference_split_sha256'] = sha(split_path)
        report['manifest_sha256'] = sha(DATA / 'manifest.jsonl')
        report['expansion_plan_sha256'] = sha(args.expansion_plan)
    elif report['manifest_sha256'] != sha(DATA / 'manifest.jsonl'):
        raise ValueError('Dataset changed since the baseline. Review before fine-tuning.')
    train_rows, val_rows = report['splits']['train'], report['splits']['validation']
    id_sets = [{r['panoid'] for r in report['splits'][name]} for name in ('train', 'validation', 'test')]
    if any(id_sets[i] & id_sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Overlapping split IDs.')
    print(f"Same {len(saved['countries'])} countries | Train {len(train_rows):,} | Validation {len(val_rows):,}", flush=True)
    print(f'Reference: {args.reference_run} | Training augmentation: {args.augmentation} | Validation: original center crop', flush=True)
    print('Reserved test photographs will not be opened. Baseline files stay intact.', flush=True)
    if args.prepare_only:
        print('Preparation checks passed. No model trained or files changed.')
        return
    if not args.smoke_test and destination.exists():
        raise FileExistsError('Run directory exists. Choose a new --run-name; existing work will not be overwritten.')
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Loading CLIP on {device}. Training final vision block, final normalization, projection, and classifier.', flush=True)
    encoder, transform = load_encoder(device)
    encoder_parameters = configure_encoder(encoder)
    restore_encoder_state(encoder, saved)
    train_transform = training_transform(transform, args.augmentation)
    # Separate RNG for ordering: crop draws must not change batch membership.
    order_generator = torch.Generator().manual_seed(42)
    head = nn.Linear(512, len(saved['countries'])).to(device)
    head.load_state_dict(saved['classifier_state'])
    mean, std = (saved[k].to(device) for k in ('feature_mean', 'feature_std'))
    labels = {c: i for i, c in enumerate(saved['countries'])}
    counts = Counter(r['country_code'] for r in train_rows)
    weights = torch.tensor([len(train_rows) / (len(labels) * counts[c]) for c in saved['countries']], device=device).pow(args.class_weight_power)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([{'params': encoder_parameters, 'lr': args.encoder_lr},
                                   {'params': head.parameters(), 'lr': args.head_lr}], weight_decay=0.01)
    print(f'Trainable encoder parameters: {sum(p.numel() for p in encoder_parameters):,}', flush=True)
    if args.smoke_test:
        # Real images and a real backward/update, without creating a training run.
        encoder.eval()
        parameter = encoder.vision_model.visual_projection.weight
        before = parameter.detach().clone()
        pixels, target = next(batches(train_rows[:2], train_transform, labels, 2, device))
        loss = criterion(head((encoder(pixels) - mean) / std), target)
        loss.backward()
        if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder_parameters):
            raise RuntimeError('Missing or invalid gradients in trainable encoder.')
        if any(p.grad is not None for p in encoder.parameters() if not p.requires_grad):
            raise RuntimeError('A frozen parameter received a gradient.')
        optimizer.step()
        if torch.equal(before, parameter):
            raise RuntimeError('Encoder weights did not change.')
        delta = {n: p.detach().cpu().clone() for n, p in encoder.named_parameters() if p.requires_grad}
        restored, _ = load_encoder(device)
        configure_encoder(restored)
        missing, unexpected = restored.load_state_dict(delta, strict=False)
        if unexpected or any(n in missing for n in delta):
            raise RuntimeError('Partial encoder checkpoint could not be restored.')
        with torch.no_grad():
            torch.testing.assert_close(encoder(pixels), restored(pixels))
        print('Smoke test passed: finite backward pass, encoder update, frozen layers protected, checkpoint restoration matches. No files saved.')
        return
    print('Checking initial model against the saved validation baseline...', flush=True)
    baseline = evaluate(encoder, head, mean, std, val_rows, transform, labels, args.batch_size, device)
    if any(abs(baseline[k] - saved['validation_metrics'][k]) > 0.002 for k in baseline):
        raise ValueError(f'Initial validation does not reproduce baseline: {baseline}. Review before training.')
    destination.mkdir()
    if args.expansion_plan:
        (destination / 'data_splits.json').write_text(json.dumps(report, indent=2))
    else:
        (destination / 'data_splits.json').write_bytes(split_path.read_bytes())
    config = {'reference_run': args.reference_run, 'reference_model_sha256': sha(model_path),
              'encoder_lr': args.encoder_lr, 'head_lr': args.head_lr,
              'class_weight_power': args.class_weight_power, 'batch_size': args.batch_size,
              'epochs': args.epochs, 'patience': 3, 'seed': 42,
              'augmentation': args.augmentation,
              'crop_settings': {'probability': 0.5, 'area_scale': [0.65, 1.0], 'aspect_ratio': [1., 1.],
                                'output_size': 224, 'horizontal_flip': False} if args.augmentation == 'crop' else None,
              'validation_preprocessing': 'unchanged original center crop',
              'batch_order_rng': 'independent seed 42', 'baseline': baseline,
              'expansion_plan_sha256': sha(args.expansion_plan) if args.expansion_plan else None,
              'training_images': len(train_rows), 'validation_images': len(val_rows)}
    (destination / 'experiment.json').write_text(json.dumps(config, indent=2))
    history = [{'epoch': 0, **baseline}]
    best, stale = baseline['macro_recall'], 0

    def checkpoint(epoch, metrics):
        payload = dict(saved)
        payload.update(encoder='clip-vit-base-patch32-finetuned', best_epoch=epoch,
                       split_sha256=sha(destination / 'data_splits.json'),
                       validation_metrics=metrics,
                       classifier_state={n: p.detach().cpu().clone() for n, p in head.state_dict().items()},
                       encoder_trainable_state={n: p.detach().cpu().clone() for n, p in encoder.named_parameters() if p.requires_grad})
        temporary = destination / 'checkpoint.tmp'
        torch.save(payload, temporary)
        temporary.replace(destination / 'country_classifier.pt')

    # Epoch zero is the reference checkpoint, which may itself be fine-tuned.
    checkpoint(0, baseline)
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        encoder.train()
        head.train()
        loss_sum, seen = 0., 0
        for pixels, target in batches(train_rows, train_transform, labels, args.batch_size, device,
                                     shuffle=True, generator=order_generator):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head((encoder(pixels) - mean) / std), target)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; best checkpoint remains saved.')
            loss.backward()
            nn.utils.clip_grad_norm_(encoder_parameters + list(head.parameters()), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(target)
            seen += len(target)
            if seen % (args.batch_size * 50) == 0 or seen == len(train_rows):
                print(f'Epoch {epoch:02d} training: {seen:,}/{len(train_rows):,}', flush=True)
        metrics = evaluate(encoder, head, mean, std, val_rows, transform, labels, args.batch_size, device)
        history.append({'epoch': epoch, 'loss': loss_sum / seen, 'seconds': time.monotonic() - started, **metrics})
        (destination / 'training_history.json').write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch:02d} | Validation {metrics['top1']:.1%} | Top 3 {metrics['top3']:.1%} | Average country recall {metrics['macro_recall']:.1%} | {history[-1]['seconds']/60:.1f} min", flush=True)
        if metrics['macro_recall'] > best:
            best, stale = metrics['macro_recall'], 0
            checkpoint(epoch, metrics)
        else:
            stale += 1
        if stale >= 3:
            break
    result = torch.load(destination / 'country_classifier.pt', map_location='cpu', weights_only=True)
    print(f"Best epoch: {result['best_epoch']} | Validation: {result['validation_metrics']}")
    print(f'Saved: {destination / "country_classifier.pt"}')
    print('Share these results before changing the demo. Test photographs remain unused.')


if __name__ == '__main__':
    main()
