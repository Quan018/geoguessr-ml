"""Score paired first-view/four-view predictions using post-round human labels.

Prepare labels: python evaluate_live.py --logs run.json --prepare-labels labels.csv
Score: python evaluate_live.py --logs run.json --labels labels.csv --output summary.json
Only public result screens should supply actual_code; no game state is queried.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re


FIELDS = ['model_id', 'scene_sha256', 'prediction_time', 'actual_code', 'label_source']


def parse_time(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('Timestamps must include a timezone.')
    return stamp


def submitted_pairs(logs, since=None):
    pairs = {}
    for events in logs:
        pending = None
        submitted = False
        for event in events:
            kind = event.get('event')
            if kind == 'prediction_locked':
                pending, submitted = event, False
            elif kind == 'submission_clicked':
                submitted = pending is not None
            elif kind in ('stopped', 'user_stopped'):
                pending, submitted = None, False
            elif kind == 'result_transition_observed' and pending is not None and submitted:
                item = pending
                pending, submitted = None, False
                if item.get('view_count') != 4:
                    continue
                if since and parse_time(item['time']) < since:
                    continue
                hashes = item.get('image_sha256', [])
                if len(hashes) != 4 or len(set(hashes)) != 4:
                    raise ValueError('Each paired result needs four distinct image hashes.')
                if not item.get('first_view_predictions') or not item.get('predictions'):
                    raise ValueError('A submitted four-view result is missing paired predictions.')
                if parse_time(event['time']) < parse_time(item['time']):
                    raise ValueError('Result transition precedes its prediction.')
                key = (item['model_id'], hashes[0])
                if key in pairs and pairs[key] != item:
                    raise ValueError('A scene was predicted repeatedly; use one prospective prediction per round.')
                pairs[key] = item
    return pairs


def score_pairs(pairs, labels):
    annotations = {}
    for row in labels:
        if not row['actual_code'].strip():
            continue
        key = (row['model_id'], row['scene_sha256'])
        if key not in pairs:
            raise ValueError('Label does not match a submitted prediction in these logs.')
        if key in annotations:
            raise ValueError('Duplicate scene labels.')
        if row['prediction_time'] != pairs[key]['time']:
            raise ValueError('Label timestamp does not match the locked prediction.')
        code = row['actual_code'].strip().upper()
        if not re.fullmatch('[A-Z]{2}', code) or row['label_source'].strip() != 'visible_game_result':
            raise ValueError('Use a two-letter actual country code and label_source=visible_game_result.')
        annotations[key] = code
    rows = []
    for key, truth in annotations.items():
        item = pairs[key]
        first = [p['code'] for p in item['first_view_predictions']]
        combined = [p['code'] for p in item['predictions']]
        rows.append({'model_id': key[0], 'scene_sha256': key[1], 'actual_code': truth,
                     'first_guess': first[0], 'combined_guess': combined[0],
                     'first_correct': first[0] == truth, 'combined_correct': combined[0] == truth,
                     'first_top3': truth in first[:3], 'combined_top3': truth in combined[:3]})
    total = len(rows)
    gains = sum(not r['first_correct'] and r['combined_correct'] for r in rows)
    losses = sum(r['first_correct'] and not r['combined_correct'] for r in rows)
    metrics = {}
    for method in ('first', 'combined'):
        correct = sum(r[f'{method}_correct'] for r in rows)
        top3 = sum(r[f'{method}_top3'] for r in rows)
        metrics[method] = {'correct': correct, 'top1': correct / total if total else None,
                           'top3_correct': top3, 'top3': top3 / total if total else None}
    return {'submitted_paired_scenes': len(pairs), 'labeled_scenes': total,
            'unlabeled_scenes': len(pairs) - total, 'metrics': metrics,
            'four_view_gains': gains, 'four_view_losses': losses,
            'both_correct': sum(r['first_correct'] and r['combined_correct'] for r in rows),
            'both_wrong': sum(not r['first_correct'] and not r['combined_correct'] for r in rows),
            'model_ids': sorted({k[0] for k in pairs}), 'scenes': rows,
            'note': 'Manual country labels from visible game results. This measures country accuracy, not map distance.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, nargs='+', required=True)
    parser.add_argument('--since', help='Prospective session start, with timezone')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-labels', type=Path)
    mode.add_argument('--labels', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    logs = [json.loads(p.read_text()) for p in args.logs]
    since = parse_time(args.since) if args.since else None
    pairs = submitted_pairs(logs, since)
    if len({k[0] for k in pairs}) > 1:
        raise ValueError('Use one checkpoint per evaluation session.')
    if args.prepare_labels:
        with args.prepare_labels.open('x', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for (model, scene), item in pairs.items():
                writer.writerow(dict(zip(FIELDS, [model, scene, item['time'], '', ''])))
        print(f'Prepared {len(pairs)} label rows. Fill actual_code and label_source after inspecting public results.')
        return
    with args.labels.open(newline='') as file:
        result = score_pairs(pairs, list(csv.DictReader(file)))
    failures = {json.dumps(e, sort_keys=True) for events in logs for e in events
                if e.get('event') == 'stopped' and (not since or parse_time(e['time']) >= since)}
    result['controller_errors'] = len(failures)
    result['session_start'] = args.since
    if args.output:
        with args.output.open('x') as file:
            file.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'scenes'}, indent=2))


if __name__ == '__main__':
    main()
