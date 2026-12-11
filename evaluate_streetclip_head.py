"""Verify the trained StreetCLIP head on the unchanged development validation set.

Checks frozen-feature provenance, training-only scaling, and saved metrics before
comparing with the two existing baselines. Reserved test photographs are unused.
"""

import argparse
import csv
import hashlib
import json
import time

from PIL import Image
import torch
from torch.nn import functional as F

from evaluate_ensemble import equal_probability_ensemble, metrics, paired_summary, validate_reports
from plan_expansion import DATA, ROOT, digest
from predict import COUNTRY_NAMES, Predictor
from streetclip_features import MODEL_ID, REVISION


def cached_head_logits(saved, features, training_count):
    """Require normalization fitted exclusively to the recorded training prefix."""
    if (features.ndim != 2 or features.shape[1] != 768 or
            not 1 < training_count < len(features) or not torch.isfinite(features).all()):
        raise ValueError('Invalid frozen StreetCLIP feature matrix or training prefix.')
    training = features[:training_count]
    mean, std = saved['feature_mean'], saved['feature_std']
    if (not torch.allclose(mean, training.mean(0), atol=1e-6, rtol=1e-5) or
            not torch.allclose(std, training.std(0).clamp_min(1e-6), atol=1e-6, rtol=1e-5)):
        raise ValueError('Saved scaling does not match training-only features.')
    state = saved['classifier_state']
    with torch.inference_mode():
        scores = F.linear((features[training_count:] - mean) / std, state['weight'], state['bias'])
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite head predictions.')
    return scores


def runtime_parity(rows, scores, countries):
    predictor = Predictor('streetclip')
    if predictor.countries != countries:
        raise ValueError('Runtime label order differs from the cached comparison.')
    indices = torch.linspace(0, len(rows) - 1, min(32, len(rows))).round().long().tolist()
    timings, worst = [], 0.
    for i, index in enumerate(indices):
        with Image.open(DATA / rows[index]['file']) as image:
            started = time.monotonic()
            result = predictor.predict_views([image])
            timings.append(time.monotonic() - started)
        values = {r['code']: r['probability'] for r in result['predictions']}
        observed = torch.tensor([values[c] for c in countries])
        expected = scores[index].softmax(0)
        error = float((observed - expected).abs().max())
        worst = max(worst, error)
        if error > .002 or int(observed.argmax()) != int(expected.argmax()):
            raise ValueError(f'Runtime differs from cached validation at row {index}: {error}')
        if result['predictions'] != result['first_view_predictions'] or result['view_count'] != 1:
            raise ValueError('Single-view prediction semantics changed.')
        if (i + 1) % 8 == 0:
            print(f'Runtime parity: {i+1}/{len(indices)} | maximum error {worst:.8f}', flush=True)
    values = torch.tensor(timings)
    return {'model_id': predictor.model_id, 'validation_images_checked': len(indices),
            'max_probability_error': worst, 'device': str(predictor.device),
            'median_inference_seconds': float(values.median()),
            'p95_inference_seconds': float(torch.quantile(values, .95)),
            'timing_note': 'Single-image inference; excludes capture and network overhead.',
            'test_photographs_evaluated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-runtime', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = ROOT / 'artifacts/streetclip_head'
    split_path, model_path = output / 'data_splits.json', output / 'country_classifier.pt'
    report = json.loads(split_path.read_text())
    experiment = json.loads((output / 'experiment.json').read_text())
    saved = torch.load(model_path, map_location='cpu', weights_only=True)
    reference_run = ROOT / 'artifacts' / experiment['reference_run']
    reference_report = json.loads((reference_run / 'data_splits.json').read_text())
    validate_reports([reference_report, report])
    if (digest(split_path) != experiment['reference_split_sha256'] or
            saved['split_sha256'] != digest(split_path) or
            digest(reference_run / 'country_classifier.pt') != experiment['reference_model_sha256'] or
            saved['countries'] != report['countries'] or
            saved['encoder_weights'] != MODEL_ID or saved['encoder_revision'] != REVISION or
            saved['encoder'] != 'streetclip-vit-large-patch14-336' or saved['feature_dimension'] != 768):
        raise ValueError('Checkpoint, reference, labels, or pinned encoder changed.')
    rows = report['splits']['train'] + report['splits']['validation']
    fingerprint = hashlib.sha256((MODEL_ID + '@' + REVISION + '/unit-image-features/v1').encode())
    validation_hash = hashlib.sha256()
    for index, row in enumerate(rows):
        metadata = json.dumps([row['panoid'], row['country_code'], row['file']]).encode()
        image_hash = bytes.fromhex(digest(DATA / row['file']))
        fingerprint.update(metadata); fingerprint.update(image_hash)
        if index >= len(report['splits']['train']):
            validation_hash.update(metadata); validation_hash.update(image_hash)
    cache = torch.load(output / 'streetclip_features.pt', map_location='cpu', weights_only=True)
    if cache['signature'] != fingerprint.hexdigest() or len(cache['features']) != len(rows):
        raise ValueError('Frozen feature provenance or row count changed.')
    scores = cached_head_logits(saved, cache['features'], len(report['splits']['train']))
    countries = report['countries']; labels = {c: i for i, c in enumerate(countries)}
    targets = torch.tensor([labels[r['country_code']] for r in report['splits']['validation']])
    observed = metrics(scores, targets)
    if any(abs(observed[k] - v) > 1e-6 for k, v in saved['validation_metrics'].items()):
        raise ValueError('Saved checkpoint metrics were not reproduced.')
    original = torch.load(ROOT / 'artifacts/clip_equal_ensemble/clip_small_updates_lr1e6_w1_validation_logits.pt', map_location='cpu', weights_only=True)
    zero_shot = torch.load(ROOT / 'artifacts/streetclip_zero_shot/validation_logits.pt', map_location='cpu', weights_only=True)
    if (original['signature']['model_sha256'] != experiment['reference_model_sha256'] or
            original['signature']['split_sha256'] != digest(split_path) or
            zero_shot['signature']['reference_split_sha256'] != digest(split_path) or
            zero_shot['signature']['model_id'] != MODEL_ID or zero_shot['signature']['revision'] != REVISION):
        raise ValueError('Comparison models or splits changed.')
    for candidate in (original, zero_shot):
        if (candidate['signature']['ordered_validation_images_sha256'] != validation_hash.hexdigest() or
                not torch.equal(candidate['targets'], targets)):
            raise ValueError('Comparison validation images or target ordering changed.')
    fusion = equal_probability_ensemble(original['logits'], zero_shot['logits'])
    result = {'countries': len(countries), 'training_images': len(report['splits']['train']),
              'validation_images': len(targets), 'best_epoch': saved['best_epoch'],
              'model_sha256': digest(model_path), 'split_sha256': digest(split_path),
              'original_metrics': metrics(original['logits'], targets),
              'fusion_metrics': metrics(fusion, targets), 'streetclip_head_metrics': observed,
              'against_original': paired_summary(original['logits'], scores, scores, targets),
              'against_fusion': paired_summary(fusion, scores, scores, targets),
              'encoder_revision': REVISION, 'test_photographs_evaluated': False,
              'note': 'Development validation reused for selection; upstream pretraining overlap is unknown.'}
    signature = {'model_sha256': digest(model_path), 'split_sha256': digest(split_path),
                 'ordered_validation_images_sha256': validation_hash.hexdigest()}
    torch.save({'logits': scores, 'targets': targets, 'signature': signature}, output / 'validation_logits.pt')
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'validation_country_recall.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['code', 'country', 'validation_images', 'original_recall', 'fusion_recall', 'streetclip_head_recall'])
        for i, code in enumerate(countries):
            mask = targets == i
            writer.writerow([code, COUNTRY_NAMES[code], int(mask.sum()),
                             *[float((v.argmax(1)[mask] == i).float().mean()) for v in (original['logits'], fusion, scores)]])
    for name, key in [('Original project', 'original_metrics'), ('Existing fusion', 'fusion_metrics'), ('StreetCLIP project head', 'streetclip_head_metrics')]:
        m = result[key]
        print(f"{name}: first {m['top1']:.2%} | top three {m['top3']:.2%} | average recall {m['macro_recall']:.2%}", flush=True)
    if args.verify_runtime:
        runtime = runtime_parity(report['splits']['validation'], scores, countries)
        (output / 'runtime_verification.json').write_text(json.dumps(runtime, indent=2) + '\n')
        print(json.dumps(runtime), flush=True)
    print('Reserved test photographs remain unused. No active demo changes.', flush=True)


if __name__ == '__main__':
    main()
