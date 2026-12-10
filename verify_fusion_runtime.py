"""Check deployed fusion inference against measured validation scores; no test images."""

import json
import time
from PIL import Image
import torch

from evaluate_ensemble import equal_probability_ensemble
from fusion_predictor import FusionPredictor
from plan_expansion import ROOT, DATA, digest


def main():
    torch.set_num_threads(4)
    a=torch.load(ROOT/'artifacts/clip_equal_ensemble/clip_small_updates_lr1e6_w1_validation_logits.pt',weights_only=True)
    b=torch.load(ROOT/'artifacts/streetclip_zero_shot/validation_logits.pt',weights_only=True)
    split_path=ROOT/'artifacts/clip_small_updates_lr1e6_w1/data_splits.json'
    if digest(split_path)!=a['signature']['split_sha256'] or not torch.equal(a['targets'],b['targets']):
        raise ValueError('Reference validation cache no longer matches.')
    expected=equal_probability_ensemble(a['logits'],b['logits'])
    rows=json.loads(split_path.read_text())['splits']['validation']
    indices=torch.linspace(0,len(rows)-1,32).round().long().tolist()
    predictor=FusionPredictor();timings=[];worst=0.
    for i,index in enumerate(indices):
        with Image.open(DATA/rows[index]['file']) as image:
            started=time.monotonic();result=predictor.predict_views([image]);timings.append(time.monotonic()-started)
        by_code={r['code']:r['probability'] for r in result['predictions']}
        scores=torch.tensor([by_code[c] for c in predictor.countries])
        error=float((scores-expected[index]).abs().max());worst=max(worst,error)
        if error>0.002 or int(scores.argmax())!=int(expected[index].argmax()):
            raise ValueError(f'Runtime fusion differs from validation at row {index}: {error}')
        if result['first_view_predictions']!=result['predictions'] or result['view_count']!=1:
            raise ValueError('Single-view comparison semantics changed.')
        if (i+1)%8==0:print(f'Runtime parity: {i+1}/32 | largest probability difference {worst:.6f}',flush=True)
    values=torch.tensor(timings)
    result={'model_id':predictor.model_id,'validation_images_checked':32,'max_probability_error':worst,
            'median_inference_seconds':float(values.median()),'p95_inference_seconds':float(torch.quantile(values,.95)),
            'device':str(predictor.device),'test_photographs_evaluated':False,
            'timing_note':'Single-image inference with a concurrent frozen-feature extraction job; excludes capture and network overhead.'}
    (ROOT/'artifacts/streetclip_zero_shot/runtime_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
