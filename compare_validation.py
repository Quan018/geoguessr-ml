"""Compare checkpoints on identical validation locations, without opening test photos."""

import argparse
import json
from pathlib import Path

from plan_expansion import ROOT, audit_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', required=True)
    parser.add_argument('--candidate-run', required=True)
    parser.add_argument('--target-countries', nargs='*', default=[])
    args = parser.parse_args()
    for name in (args.reference_run, args.candidate_run):
        if Path(name).name != name or name in ('.', '..'):
            parser.error('Use simple experiment directory names.')
    reference = ROOT / 'artifacts' / args.reference_run
    candidate = ROOT / 'artifacts' / args.candidate_run
    reports = [json.loads((p / 'data_splits.json').read_text()) for p in (reference, candidate)]
    if reports[0]['countries'] != reports[1]['countries']:
        raise ValueError('Country choices differ; this comparison requires identical choices.')
    for split in ('validation', 'test'):
        if reports[0]['splits'][split] != reports[1]['splits'][split]:
            raise ValueError(f'Reserved {split} locations changed; refuse comparison.')
    if set(args.target_countries) - set(reports[0]['countries']):
        parser.error('A target country is outside the supported country choices.')
    audits = [audit_validation(p, p)[0] for p in (reference, candidate)]
    countries = []
    for before, after in zip(audits[0]['countries'], audits[1]['countries']):
        if (before['code'], before['validation_count']) != (after['code'], after['validation_count']):
            raise ValueError('Country validation counts differ.')
        countries.append({
            'code': before['code'], 'validation_count': before['validation_count'],
            'reference_correct': before['correct'], 'candidate_correct': after['correct'],
            'reference_recall': before['recall'], 'candidate_recall': after['recall'],
            'recall_change': after['recall'] - before['recall'],
        })
    result = {
        'reference_run': args.reference_run, 'candidate_run': args.candidate_run,
        'reference_signature': audits[0]['signature'], 'candidate_signature': audits[1]['signature'],
        'validation_images': len(reports[0]['splits']['validation']),
        'reference_metrics': audits[0]['metrics'], 'candidate_metrics': audits[1]['metrics'],
        'metric_changes': {k: audits[1]['metrics'][k] - v for k, v in audits[0]['metrics'].items()},
        'target_countries': args.target_countries, 'countries': countries,
        'test_photographs_evaluated': False,
        'note': 'Validation has been used for model selection. These are development results.',
    }
    path = candidate / 'validation_comparison.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    for label, audit in zip(('Reference', 'Candidate'), audits):
        m = audit['metrics']
        print(f"{label}: first {m['top1']:.1%} | top three {m['top3']:.1%} | average recall {m['macro_recall']:.1%}")
    for row in countries:
        if row['code'] in args.target_countries:
            print(f"{row['code']}: {row['reference_correct']} -> {row['candidate_correct']} correct / {row['validation_count']}")
    print(f'Comparison saved: {path}. No test photographs evaluated; demo selection unchanged.')


if __name__ == '__main__':
    main()
