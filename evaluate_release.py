"""One-time reserved-test evaluation of the already frozen v0.2.0 checkpoint.

This report must not be used to choose epochs, prompts, fusion weights, or models.
It measures the fixed release; unknown upstream pretraining overlap still applies.
"""

import csv
import hashlib
import json
import time

from PIL import Image
import torch

from evaluate_ensemble import metrics, validate_reports
from plan_expansion import DATA, ROOT, digest
from predict import COUNTRY_NAMES, Predictor

FROZEN_MODEL = '36b4b42e19138a40422996a894d28b1e1050652b0059cb10167b4666473a4d47'
FROZEN_SPLIT = '5efde867fe89c75d24ee0669f20998b3c8900e1fafcec9566c6f7139dfcece54'
FROZEN_CODE = 'b3bc18e'


def main():
    torch.set_num_threads(4)
    run = ROOT / 'artifacts/streetclip_head'
    output = run / 'release_test_v0_2'
    if output.exists():
        raise FileExistsError('The reserved-test attempt is already recorded. Do not repeatedly evaluate or tune against it.')
    if digest(run / 'country_classifier.pt') != FROZEN_MODEL or digest(run / 'data_splits.json') != FROZEN_SPLIT:
        raise ValueError('This evaluator is only for the frozen v0.2.0 checkpoint and split.')
    report = json.loads((run / 'data_splits.json').read_text())
    validate_reports([report, report])
    predictor = Predictor('streetclip')
    if predictor.model_id != FROZEN_MODEL or predictor.countries != report['countries']:
        raise ValueError('Runtime does not match the frozen release.')
    protocol = {'version': 'v0.2.0-streetclip', 'frozen_code_revision': FROZEN_CODE,
                'model_id': FROZEN_MODEL, 'split_sha256': FROZEN_SPLIT,
                'selection_before_test': 'streetclip_head epoch 18, selected by validation macro recall',
                'evaluation_split': 'test', 'images': len(report['splits']['test']),
                'countries': len(predictor.countries), 'mode': 'original single center view',
                'intended_use': 'Measure the frozen release once; no model selection or tuning from this report.',
                'upstream_overlap': 'StreetCLIP pretraining imagery is unreleased; overlap cannot be excluded.'}
    output.mkdir()
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(f"Frozen release test: {protocol['images']:,} reserved images on {predictor.device}.", flush=True)
    print('Checkpoint and epoch were fixed before opening these images. No training or model selection.', flush=True)
    rows = report['splits']['test']; chunks = []; fingerprint = hashlib.sha256()
    labels = {c: i for i, c in enumerate(predictor.countries)}
    targets = torch.tensor([labels[r['country_code']] for r in rows])
    started = time.monotonic()
    with predictor.lock, torch.inference_mode():
        for start in range(0, len(rows), 8):
            images = []
            try:
                for row in rows[start:start+8]:
                    fingerprint.update(json.dumps([row['panoid'], row['country_code'], row['file']]).encode())
                    fingerprint.update(bytes.fromhex(digest(DATA / row['file'])))
                    with Image.open(DATA / row['file']) as image:
                        images.append(image.convert('RGB'))
                chunks.append(predictor.view_logits(images).cpu())
            finally:
                for image in images:
                    image.close()
            completed = min(start + 8, len(rows))
            if completed % 128 == 0 or completed == len(rows):
                print(f'Reserved test: {completed:,}/{len(rows):,} | {time.monotonic()-started:.1f}s', flush=True)
    scores = torch.cat(chunks)
    if scores.shape != (len(rows), len(predictor.countries)) or not torch.isfinite(scores).all():
        raise ValueError('Invalid reserved-test predictions.')
    result = {**protocol, 'metrics': metrics(scores, targets),
              'ordered_test_images_sha256': fingerprint.hexdigest(), 'device': str(predictor.device),
              'inference_seconds': time.monotonic() - started, 'test_used_for_training_or_selection': False,
              'limitation': 'Held out from project training and selection, but not guaranteed independent of upstream pretraining.'}
    torch.save({'logits': scores, 'targets': targets, 'model_id': FROZEN_MODEL,
                'ordered_test_images_sha256': fingerprint.hexdigest()}, output / 'predictions.pt')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'country_recall.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['code', 'country', 'test_images', 'correct', 'recall'])
        for index, code in enumerate(predictor.countries):
            mask = targets == index
            correct = int((scores.argmax(1)[mask] == index).sum())
            writer.writerow([code, COUNTRY_NAMES[code], int(mask.sum()), correct, correct / int(mask.sum())])
    print(json.dumps(result['metrics']), flush=True)
    print('Frozen model unchanged. Do not tune against these test results.', flush=True)


if __name__ == '__main__':
    main()
