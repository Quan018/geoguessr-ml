"""Compare continuation with center-only training against varied training crops.

caffeinate -i python run_crop_experiment.py
Preview: python run_crop_experiment.py --plan-only
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parent
REFERENCE = 'clip_small_updates_lr1e6_w1'


def plan(prefix, batch_size):
    return [(f'{prefix}_{mode}', [sys.executable, str(ROOT / 'train_finetune.py'),
             '--reference-run', REFERENCE, '--run-name', f'{prefix}_{mode}',
             '--augmentation', mode, '--encoder-lr', '1e-6', '--head-lr', '1e-5',
             '--class-weight-power', '1', '--epochs', '6', '--batch-size', str(batch_size)])
            for mode in ('none', 'crop')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--prefix', default='clip_crop_comparison')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.prefix) or args.batch_size < 1:
        parser.error('Use a simple prefix and positive batch size.')
    jobs = plan(args.prefix, args.batch_size)
    for _, command in jobs:
        print(' '.join(command), flush=True)
    if args.plan_only:
        print('Preview only. No training or file changes.')
        return
    summary_path = ROOT / 'artifacts' / f'{args.prefix}.json'
    if summary_path.exists() or any((ROOT / 'artifacts' / name).exists() for name, _ in jobs):
        raise FileExistsError('Experiment exists. Use a new --prefix; existing work will not be overwritten.')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Run this experiment in your Mac Terminal with MPS available.')
    # Validate reference settings before starting either job; this reads no photographs.
    subprocess.run(jobs[0][1] + ['--prepare-only'], cwd=ROOT, check=True)
    reference = torch.load(ROOT / 'artifacts' / REFERENCE / 'country_classifier.pt', map_location='cpu', weights_only=True)
    results = {'reference': REFERENCE, 'reference_metrics': reference['validation_metrics'], 'trials': []}
    for index, (name, command) in enumerate(jobs, 1):
        print(f'\nStarting {index}/2: {name}', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        saved = torch.load(ROOT / 'artifacts' / name / 'country_classifier.pt', map_location='cpu', weights_only=True)
        results['trials'].append({'run': name, 'best_epoch': saved['best_epoch'], **saved['validation_metrics']})
        summary_path.write_text(json.dumps(results, indent=2))
    m = results['reference_metrics']
    print(f"\nReference | first {m['top1']:.1%} | top three {m['top3']:.1%} | average recall {m['macro_recall']:.1%}", flush=True)
    for trial in results['trials']:
        print(f"{trial['run']} | epoch {trial['best_epoch']} | first {trial['top1']:.1%} | top three {trial['top3']:.1%} | average recall {trial['macro_recall']:.1%}", flush=True)
    print(f'Summary: {summary_path}. Epoch zero means the 59.4% reference was retained. Demo unchanged; reserved test images unused.')


if __name__ == '__main__':
    main()
