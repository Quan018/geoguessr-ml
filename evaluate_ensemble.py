"""One fixed 50:50 model ensemble on existing validation photographs only.

No training, test-image inference, weight search, or demo selection changes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from torch import nn

from clip_features import load_encoder
from plan_expansion import DATA, ROOT, digest
from train_finetune import batches, configure_encoder, restore_encoder_state


def validate_reports(reports):
    first, second = reports
    if first['countries'] != second['countries']:
        raise ValueError('Country choices or their order differ.')
    for split in ('validation', 'test'):
        if first['splits'][split] != second['splits'][split]:
            raise ValueError(f'Protected {split} rows or order differ.')
    for report in reports:
        groups = [{row['panoid'] for row in report['splits'][name]}
                  for name in ('train', 'validation', 'test')]
        if any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
            raise ValueError('A panorama appears in more than one split.')


def metrics(scores, targets):
    pred = scores.argmax(1)
    counts = torch.bincount(targets, minlength=scores.shape[1])
    if (counts == 0).any():
        raise ValueError('Validation must represent every country.')
    correct = torch.bincount(targets[pred == targets], minlength=scores.shape[1])
    return {
        'top1': float((pred == targets).float().mean()),
        'top3': float((scores.topk(min(3, scores.shape[1]), dim=1).indices == targets[:, None]).any(1).float().mean()),
        'macro_recall': float((correct.double() / counts).mean()),
    }


def equal_probability_ensemble(first, second):
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError('Aligned two-dimensional logits are required.')
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ValueError('Non-finite model outputs.')
    return (first.softmax(1) + second.softmax(1)) / 2


def paired_summary(first, second, fused, targets):
    a, b, c = (scores.argmax(1) == targets for scores in (first, second, fused))
    delta = c.float() - a.float()
    generator = torch.Generator().manual_seed(42)
    samples = torch.randint(len(targets), (2000, len(targets)), generator=generator)
    interval = torch.quantile(delta[samples].mean(1), torch.tensor([.025, .975]))
    return {
        'both_members_correct': int((a & b).sum()),
        'reference_only_correct': int((a & ~b).sum()),
        'candidate_only_correct': int((~a & b).sum()),
        'both_members_wrong': int((~a & ~b).sum()),
        'ensemble_gains_over_reference': int((~a & c).sum()),
        'ensemble_losses_against_reference': int((a & ~c).sum()),
        'top1_change': float(delta.mean()),
        'paired_bootstrap_95_percent_interval': interval.tolist(),
        'interval_note': 'Conditional on this reused validation sample; not an independent test or geographic-cluster confidence interval.',
    }


def validation_logits(run, report, destination, batch_size):
    model_path, split_path = run / 'country_classifier.pt', run / 'data_splits.json'
    signature = {'model_sha256': digest(model_path), 'split_sha256': digest(split_path)}
    saved = torch.load(model_path, map_location='cpu', weights_only=True)
    if saved['split_sha256'] != signature['split_sha256'] or saved['countries'] != report['countries']:
        raise ValueError('Checkpoint does not match its recorded split and country choices.')
    rows = report['splits']['validation']
    image_hash = hashlib.sha256()
    for row in rows:
        image_hash.update(json.dumps([row['panoid'], row['country_code'], row['file']]).encode())
        image_hash.update(bytes.fromhex(digest(DATA / row['file'])))
    signature['ordered_validation_images_sha256'] = image_hash.hexdigest()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    encoder, transform = load_encoder(device)
    configure_encoder(encoder)
    restore_encoder_state(encoder, saved)
    encoder.requires_grad_(False).eval()
    head = nn.Linear(512, len(saved['countries'])).to(device)
    head.load_state_dict(saved['classifier_state']); head.eval()
    mean, std = (saved[key].to(device) for key in ('feature_mean', 'feature_std'))
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid saved feature normalization.')
    labels = {c: i for i, c in enumerate(saved['countries'])}
    chunks, targets, completed = [], [], 0
    print(f'{run.name}: {len(rows):,} validation images on {device}; test photographs will not be opened.', flush=True)
    with torch.inference_mode():
        for pixels, target in batches(rows, transform, labels, batch_size, device):
            chunks.append(head((encoder(pixels) - mean) / std).cpu())
            targets.append(target.cpu()); completed += len(pixels)
            if completed % 256 == 0 or completed == len(rows):
                print(f'Validation: {completed:,}/{len(rows):,}', flush=True)
    scores, truth = torch.cat(chunks), torch.cat(targets)
    observed = metrics(scores, truth)
    if any(abs(observed[key] - value) > .002 for key, value in saved['validation_metrics'].items()):
        raise ValueError(f'Saved validation baseline was not reproduced: {observed}')
    torch.save({'logits': scores, 'targets': truth, 'signature': signature}, destination / f'{run.name}_validation_logits.pt')
    del encoder, head
    if device.type == 'mps': torch.mps.empty_cache()
    return scores, truth, observed, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', default='clip_small_updates_lr1e6_w1')
    parser.add_argument('--candidate-run', default='clip_crop_comparison_crop')
    parser.add_argument('--run-name', default='clip_equal_ensemble')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in (args.reference_run, args.candidate_run, args.run_name)):
        parser.error('Use simple experiment directory names.')
    runs = [ROOT / 'artifacts' / name for name in (args.reference_run, args.candidate_run)]
    reports = [json.loads((run / 'data_splits.json').read_text()) for run in runs]
    validate_reports(reports)
    output = ROOT / 'artifacts' / args.run_name
    if output.exists() or output in runs:
        raise FileExistsError('Choose a new run name; earlier work is not overwritten.')
    print('Fixed experiment: equal average of the two softmax distributions. No weight search.', flush=True)
    print('Current demo and checkpoints remain unchanged; only validation photographs are evaluated.', flush=True)
    if args.prepare_only:
        print('Protected split alignment passed. No files written.'); return
    torch.set_num_threads(4); output.mkdir()
    values = [validation_logits(run, report, output, 16) for run, report in zip(runs, reports)]
    if not torch.equal(values[0][1], values[1][1]): raise ValueError('Validation targets differ.')
    first, targets, before, first_signature = values[0]
    second, _, candidate, second_signature = values[1]
    fused = equal_probability_ensemble(first, second)
    result = {
        'reference_run': args.reference_run, 'candidate_run': args.candidate_run,
        'member_signatures': [first_signature, second_signature],
        'countries': reports[0]['countries'], 'validation_images': len(targets),
        'method': 'equal_probability_mean', 'weights': [.5, .5],
        'reference_metrics': before, 'candidate_metrics': candidate,
        'ensemble_metrics': metrics(fused, targets),
        'paired_comparison': paired_summary(first, second, fused, targets),
        'test_photographs_evaluated': False, 'demo_changed': False,
        'note': 'Development validation reused for selection. No independent generalization claim.',
    }
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    for name, m in [('Reference', before), ('Crop-trained member', candidate), ('Equal ensemble', result['ensemble_metrics'])]:
        print(f"{name}: first {m['top1']:.2%} | top three {m['top3']:.2%} | average recall {m['macro_recall']:.2%}", flush=True)
    print('Paired comparison:', json.dumps(result['paired_comparison']), flush=True)
    print(f'Saved {output / "comparison.json"}. Demo unchanged; test photographs unused.', flush=True)


if __name__ == '__main__':
    main()
