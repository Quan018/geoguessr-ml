"""Adapt a classifier to expanded data while preserving its fine-tuned encoder."""

import argparse
import json
import math
from pathlib import Path
import re

import torch
from torch import nn

from clip_features import MODEL_ID, load_encoder
from collect_full import load_selection_plan
from plan_expansion import DATA, ROOT, digest, expanded_training_report
from train_classifier import evaluate
from train_finetune import batches, configure_encoder, restore_encoder_state


def extract_fixed_features(rows, labels, saved, signature, destination, batch_size):
    import hashlib

    fingerprint = hashlib.sha256((signature + '/default-processor/v1').encode())
    for row in rows:
        fingerprint.update(json.dumps([row['panoid'], row['country_code'], row['file']]).encode())
        fingerprint.update(bytes.fromhex(digest(DATA / row['file'])))
    key = fingerprint.hexdigest()
    cache = destination / f'fixed_features_{key[:20]}.pt'
    targets = torch.tensor([labels[r['country_code']] for r in rows])
    if cache.exists():
        features = torch.load(cache, map_location='cpu', weights_only=True)
    else:
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        encoder, transform = load_encoder(device)
        configure_encoder(encoder)
        restore_encoder_state(encoder, saved)
        encoder.requires_grad_(False).eval()
        if any(p.requires_grad for p in encoder.parameters()):
            raise RuntimeError('The feature encoder must be completely frozen.')
        print(f'Extracting fixed reference-encoder features on {device}; no test photographs.', flush=True)
        chunks, completed = [], 0
        with torch.inference_mode():
            for pixels, _ in batches(rows, transform, labels, batch_size, device):
                chunks.append(encoder(pixels).cpu())
                completed += len(pixels)
                if completed % (batch_size * 32) == 0 or completed == len(rows):
                    print(f'Fixed features: {completed:,}/{len(rows):,}', flush=True)
        features = torch.cat(chunks)
        if features.shape != (len(rows), 512) or not torch.isfinite(features).all():
            raise ValueError('Invalid extracted feature vectors.')
        temporary = cache.with_suffix('.tmp')
        torch.save(features, temporary)
        temporary.replace(cache)
    if features.shape != (len(rows), 512) or not torch.isfinite(features).all():
        raise ValueError('Invalid cached feature vectors.')
    return features, targets, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', default='clip_small_updates_lr1e6_w1')
    parser.add_argument('--run-name', default='clip_frozen_head_expansion_2000')
    parser.add_argument('--expansion-plan', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    args = parser.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+', n) for n in (args.reference_run, args.run_name)):
        parser.error('Use simple run names.')
    if (not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or min(args.epochs, args.patience) < 1):
        parser.error('Use finite positive learning rate, nonnegative decay, and positive epoch limits.')
    source = ROOT / 'artifacts' / args.reference_run
    destination = ROOT / 'artifacts' / args.run_name
    if destination.exists() or source == destination:
        raise FileExistsError('Choose a new run name; existing experiments will not be overwritten.')
    model_path, split_path = source / 'country_classifier.pt', source / 'data_splits.json'
    model_sha, split_sha = digest(model_path), digest(split_path)
    saved = torch.load(model_path, map_location='cpu', weights_only=True)
    report = json.loads(split_path.read_text())
    if saved['split_sha256'] != split_sha or saved['countries'] != report['countries']:
        raise ValueError('Reference checkpoint does not match its protected splits.')
    if saved['encoder_weights'] != MODEL_ID or saved['encoder'] != 'clip-vit-base-patch32-finetuned':
        raise ValueError('This experiment requires the current fine-tuned CLIP reference.')
    plan = load_selection_plan(args.expansion_plan)
    if plan['reference_run'] != args.reference_run:
        raise ValueError('Expansion plan uses a different reference.')
    manifest = DATA / 'manifest.jsonl'
    report = expanded_training_report(report, [json.loads(s) for s in manifest.read_text().splitlines()], plan['selected'])
    report.update(reference_split_sha256=split_sha, manifest_sha256=digest(manifest),
                  expansion_plan_sha256=digest(args.expansion_plan))
    training, validation = report['splits']['train'], report['splits']['validation']
    print(f'Same {len(saved["countries"])} choices | Train {len(training):,} | Validation {len(validation):,}', flush=True)
    print('Vision weights and feature normalization stay fixed. Reserved test photographs will not be opened.', flush=True)
    if args.prepare_only:
        print('Preparation passed; no files written or training performed.')
        return
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    destination.mkdir()
    (destination / 'data_splits.json').write_text(json.dumps(report, indent=2))
    labels = {c: i for i, c in enumerate(saved['countries'])}
    features, targets, feature_key = extract_fixed_features(
        training + validation, labels, saved, model_sha, destination, 16)
    mean, std = saved['feature_mean'], saved['feature_std']
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid reference feature normalization.')
    features = (features - mean) / std
    n = len(training)
    x_train, x_val = features[:n], features[n:]
    y_train, y_val = targets[:n], targets[n:]
    head = nn.Linear(512, len(labels))
    head.load_state_dict(saved['classifier_state'])
    baseline = evaluate(head, x_val, y_val, len(labels))
    if any(abs(baseline[k] - saved['validation_metrics'][k]) > 0.002 for k in baseline):
        raise ValueError(f'Fixed features do not reproduce the reference: {baseline}')
    config = {'reference_run': args.reference_run, 'reference_model_sha256': model_sha,
              'expansion_plan_sha256': digest(args.expansion_plan), 'feature_signature': feature_key,
              'training_images': n, 'validation_images': len(validation), 'baseline': baseline,
              'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
              'epochs': args.epochs, 'patience': args.patience, 'batch_size': 128, 'seed': 42,
              'class_weight_power': 1.0, 'initialization': 'reference classifier',
              'encoder_updates': False, 'normalization': 'unchanged reference',
              'selection': 'highest validation macro_recall; reference competes at epoch zero'}
    (destination / 'experiment.json').write_text(json.dumps(config, indent=2))
    counts = torch.bincount(y_train, minlength=len(labels)).float()
    if (counts == 0).any():
        raise ValueError('Training must represent every supported country.')
    criterion = nn.CrossEntropyLoss(weight=n / (len(labels) * counts))
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    order = torch.Generator().manual_seed(42)
    history, best, stale = [{'epoch': 0, **baseline}], baseline['macro_recall'], 0

    def checkpoint(epoch, metrics):
        payload = dict(saved)
        payload.update(classifier_state={k: v.detach().clone() for k, v in head.state_dict().items()},
                       split_sha256=digest(destination / 'data_splits.json'),
                       best_epoch=epoch, validation_metrics=metrics, experiment=config)
        temporary = destination / 'checkpoint.tmp'
        torch.save(payload, temporary)
        temporary.replace(destination / 'country_classifier.pt')

    checkpoint(0, baseline)
    print(f'Reference reproduced: {baseline}. Training the classifier on cached features.', flush=True)
    for epoch in range(1, args.epochs + 1):
        head.train()
        for index in torch.randperm(n, generator=order).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x_train[index]), y_train[index])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; best saved checkpoint remains intact.')
            loss.backward()
            optimizer.step()
        metrics = evaluate(head, x_val, y_val, len(labels))
        history.append({'epoch': epoch, **metrics})
        (destination / 'training_history.json').write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch:02d} | First {metrics['top1']:.1%} | Top three {metrics['top3']:.1%} | Average recall {metrics['macro_recall']:.1%}", flush=True)
        if metrics['macro_recall'] > best:
            best, stale = metrics['macro_recall'], 0
            checkpoint(epoch, metrics)
        else:
            stale += 1
        if stale >= args.patience:
            break
    selected = torch.load(destination / 'country_classifier.pt', map_location='cpu', weights_only=True)
    for name, value in saved['encoder_trainable_state'].items():
        if not torch.equal(value, selected['encoder_trainable_state'][name]):
            raise RuntimeError('Saved encoder changed unexpectedly.')
    if digest(model_path) != model_sha or digest(split_path) != split_sha:
        raise RuntimeError('Reference files changed during training.')
    print(f"Best epoch: {selected['best_epoch']} | Validation: {selected['validation_metrics']}", flush=True)
    print('Verified saved encoder tensors are unchanged. Current demo and reserved test photographs remain untouched.', flush=True)


if __name__ == '__main__':
    main()
