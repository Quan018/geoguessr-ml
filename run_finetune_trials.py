"""Run four smaller-update fine-tuning trials sequentially on your Mac.

python run_finetune_trials.py --plan-only
caffeinate -i python run_finetune_trials.py
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parent


def plan(prefix, batch_size):
    jobs = []
    for rate, label in [(1e-6, '1e6'), (3e-6, '3e6')]:
        for power in (0, 1):
            name = f'{prefix}_lr{label}_w{power}'
            command = [sys.executable, str(ROOT / 'train_finetune.py'), '--run-name', name,
                       '--encoder-lr', str(rate), '--head-lr', '1e-5',
                       '--class-weight-power', str(power), '--epochs', '6',
                       '--batch-size', str(batch_size)]
            jobs.append((name, command))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--prefix', default='clip_small_updates')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.prefix) or args.batch_size < 1:
        parser.error('Use a simple prefix and a positive batch size.')
    jobs = plan(args.prefix, args.batch_size)
    for name, command in jobs:
        print(' '.join(command), flush=True)
    if args.plan_only:
        print('Preview only. No training or file changes.')
        return
    existing = [name for name, _ in jobs if (ROOT / 'artifacts' / name).exists()]
    if existing:
        raise FileExistsError(f'Existing trials: {existing}. Use a new --prefix; no trials were started.')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Run this batch in your Mac Terminal with MPS available.')
    summary_path = ROOT / 'artifacts' / f'{args.prefix}_comparison.json'
    if summary_path.exists():
        raise FileExistsError('Comparison file already exists. Use a new --prefix.')
    results = []
    for number, (name, command) in enumerate(jobs, 1):
        print(f'\nStarting trial {number}/{len(jobs)}: {name}', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        saved = torch.load(ROOT / 'artifacts' / name / 'country_classifier.pt', map_location='cpu', weights_only=True)
        results.append({'run': name, 'best_epoch': saved['best_epoch'], **saved['validation_metrics']})
        summary_path.write_text(json.dumps(results, indent=2))
    print('\nAll four trials finished. Best epochs (zero means original baseline retained):', flush=True)
    for result in results:
        print(f"{result['run']} | epoch {result['best_epoch']} | first {result['top1']:.1%} | top three {result['top3']:.1%} | average recall {result['macro_recall']:.1%}", flush=True)
    print(f'Summary: {summary_path}. Current demo remains unchanged. Reserved test photographs were not evaluated.')


if __name__ == '__main__':
    main()
