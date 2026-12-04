"""Compare nine classifier settings on the existing frozen CLIP features.

Run: python train_head_sweep.py
Uses the same protected splits; never extracts features for reserved test images.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import re

import torch
from torch import nn

from clip_features import extract_clip_features
from train_classifier import OUTPUT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='clip_head_sweep')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name):
        parser.error('Use a simple run name.')
    source = OUTPUT / 'expanded_clip_200'
    destination = OUTPUT / args.run_name
    if destination.exists():
        raise FileExistsError('Choose a new --run-name; existing experiments will not be overwritten.')
    split_bytes = (source / 'data_splits.json').read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    report = json.loads(split_bytes)
    baseline = torch.load(source / 'country_classifier.pt', map_location='cpu', weights_only=True)
    if baseline['split_sha256'] != split_sha or baseline['countries'] != report['countries']:
        raise ValueError('Baseline and evaluation splits do not match.')
    if baseline['encoder'] != 'clip-vit-base-patch32':
        raise ValueError('This experiment requires the frozen CLIP baseline.')
    countries = report['countries']
    labels = {c: i for i, c in enumerate(countries)}
    train_rows, val_rows = report['splits']['train'], report['splits']['validation']
    rows = train_rows + val_rows
    # This helper fingerprints the exact image bytes before accepting its cache.
    features = extract_clip_features(rows, 16, output_directory=source)
    targets = torch.tensor([labels[r['country_code']] for r in rows])
    n = len(train_rows)
    mean, std = baseline['feature_mean'], baseline['feature_std']
    torch.testing.assert_close(mean, features[:n].mean(0))
    torch.testing.assert_close(std, features[:n].std(0).clamp_min(1e-6))
    features = (features - mean) / std
    x_train, x_val = features[:n], features[n:]
    y_train, y_val = targets[:n], targets[n:]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    head = nn.Linear(512, len(countries))
    head.load_state_dict(baseline['classifier_state'])
    original_metrics = evaluate(head, x_val, y_val, len(countries))
    for key, value in original_metrics.items():
        if abs(value - baseline['validation_metrics'][key]) > 1e-6:
            raise ValueError('Cached features do not reproduce the baseline.')
    counts = torch.bincount(y_train, minlength=len(countries)).float()
    inverse = n / (len(countries) * counts)
    destination.mkdir()
    (destination / 'data_splits.json').write_bytes(split_bytes)
    results = []
    winner = dict(baseline)
    winner_name = 'original_baseline'
    configuration = {'reference': 'expanded_clip_200', 'baseline': original_metrics,
                     'seed': 42, 'learning_rate': 0.001, 'epochs': 60, 'patience': 10,
                     'selection': 'highest validation macro_recall, original baseline also competes',
                     'weight_powers': [0., 0.5, 1.], 'weight_decays': [0.01, 0.1, 1.],
                     'note': 'Validation-selected development results; test set remains unused.'}
    (destination / 'experiment.json').write_text(json.dumps(configuration, indent=2))
    print(f'Same {len(countries)} countries | Train {n:,} | Validation {len(val_rows):,}', flush=True)
    print('Nine controlled trials on CPU. No reserved test features or images are used.', flush=True)
    for power in configuration['weight_powers']:
        for decay in configuration['weight_decays']:
            name = f'weight{power:g}_decay{decay:g}'
            # Identical initialization and batch orders isolate the settings.
            torch.manual_seed(42)
            head = nn.Linear(512, len(countries))
            criterion = nn.CrossEntropyLoss(weight=inverse.pow(power))
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=decay)
            best, stale, history = None, 0, []
            for epoch in range(1, 61):
                head.train()
                for index in torch.randperm(n).split(128):
                    optimizer.zero_grad()
                    loss = criterion(head(x_train[index]), y_train[index])
                    loss.backward()
                    optimizer.step()
                metrics = evaluate(head, x_val, y_val, len(countries))
                history.append({'epoch': epoch, **metrics})
                if best is None or metrics['macro_recall'] > best['validation_metrics']['macro_recall']:
                    best = dict(baseline)
                    best.update(classifier_state={k: v.detach().clone() for k, v in head.state_dict().items()},
                                best_epoch=epoch, validation_metrics=metrics,
                                experiment={'class_weight_power': power, 'weight_decay': decay, 'learning_rate': 0.001, 'seed': 42})
                    stale = 0
                else:
                    stale += 1
                if stale >= 10:
                    break
            torch.save(best, destination / f'{name}.pt')
            results.append({'trial': name, 'class_weight_power': power, 'weight_decay': decay,
                            'best_epoch': best['best_epoch'], **best['validation_metrics'], 'history': history})
            if best['validation_metrics']['macro_recall'] > winner['validation_metrics']['macro_recall']:
                winner, winner_name = best, name
            # Persist completed trials and selection even if a later trial is interrupted.
            torch.save(winner, destination / 'country_classifier.pt')
            (destination / 'results.json').write_text(json.dumps({'baseline': original_metrics, 'winner': winner_name, 'trials': results}, indent=2))
            m = best['validation_metrics']
            print(f"{name}: epoch {best['best_epoch']} | first {m['top1']:.1%} | top three {m['top3']:.1%} | average recall {m['macro_recall']:.1%}", flush=True)
    head.load_state_dict(winner['classifier_state'])
    with torch.no_grad():
        predictions = head(x_val).argmax(1)
        original = nn.Linear(512, len(countries))
        original.load_state_dict(baseline['classifier_state'])
        baseline_predictions = original(x_val).argmax(1)
    with (destination / 'country_validation.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['code', 'training_images', 'validation_images', 'baseline_correct', 'selected_correct'])
        for i, country in enumerate(countries):
            mask = y_val == i
            writer.writerow([country, int(counts[i]), int(mask.sum()), int((baseline_predictions[mask] == i).sum()), int((predictions[mask] == i).sum())])
    confusion = Counter((countries[a], countries[b]) for a, b in zip(y_val.tolist(), predictions.tolist()) if a != b)
    (destination / 'confusions.json').write_text(json.dumps([{'actual': a, 'predicted': b, 'count': count} for (a, b), count in confusion.most_common()], indent=2))
    print(f"Selected: {winner_name} | {winner['validation_metrics']}", flush=True)
    print(f'Results: {destination}. Existing demo and baseline are unchanged.')


if __name__ == '__main__':
    main()
