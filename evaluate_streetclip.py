"""Evaluate a pinned third-party StreetCLIP zero-shot baseline on validation only.

This is a pretrained comparison, not a locally trained project classifier.
Country-name prompts and country choices are fixed before evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from PIL import Image
import torch
from torch.nn.functional import normalize

from evaluate_ensemble import equal_probability_ensemble, metrics, paired_summary, validate_reports
from plan_expansion import ROOT, DATA, digest
from predict import COUNTRY_NAMES
from streetclip_features import MODEL_ID, REVISION


def projected(value):
    # Transformers 5 returns a model output; earlier versions return a tensor.
    return value if isinstance(value, torch.Tensor) else value.pooler_output


def similarity_logits(images, text, scale):
    if images.ndim != 2 or text.ndim != 2 or images.shape[1] != text.shape[1]:
        raise ValueError('Aligned image and text feature dimensions are required.')
    if not torch.isfinite(images).all() or not torch.isfinite(text).all():
        raise ValueError('Non-finite projected features.')
    return scale * normalize(images, dim=-1) @ normalize(text, dim=-1).T


def project_fusion_report(reference, logits, targets, signature, reference_run):
    """Record the same fixed probability rule used by the optional runtime."""
    if not torch.equal(reference['targets'], targets):
        raise ValueError('Fusion targets must match the reference ordering.')
    probabilities = equal_probability_ensemble(reference['logits'], logits)
    return {
        'method': 'equal_probability_mean', 'weights': [.5, .5],
        'members': [reference_run, 'published StreetCLIP zero-shot'],
        'signatures': [reference['signature'], signature],
        'metrics': metrics(probabilities, targets),
        'paired_comparison': paired_summary(reference['logits'], logits, probabilities, targets),
        'test_photographs_evaluated': False, 'demo_changed': False,
        'note': 'A separate fixed equal-weight fusion with the geolocation-specialized pretrained model. '
                'Development validation; upstream pretraining overlap cannot be excluded.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', default='clip_small_updates_lr1e6_w1')
    parser.add_argument('--run-name', default='streetclip_zero_shot')
    parser.add_argument('--reference-logits', type=Path, default=ROOT / 'artifacts/clip_equal_ensemble/clip_small_updates_lr1e6_w1_validation_logits.pt')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in (args.reference_run,args.run_name)) or args.batch_size < 1:
        parser.error('Use simple run names and a positive batch size.')
    source=ROOT / 'artifacts' / args.reference_run
    output=ROOT / 'artifacts' / args.run_name
    if output.exists(): raise FileExistsError('An existing experiment will not be overwritten.')
    split_path=source / 'data_splits.json'
    report=json.loads(split_path.read_text())
    validate_reports([report,report])
    countries=report['countries']; rows=report['splits']['validation']
    prompts=[COUNTRY_NAMES[c] for c in countries]
    labels={c:i for i,c in enumerate(countries)}
    targets=torch.tensor([labels[row['country_code']] for row in rows])
    signature={'model_id':MODEL_ID,'revision':REVISION,'reference_split_sha256':digest(split_path)}
    fingerprint=hashlib.sha256()
    for row in rows:
        fingerprint.update(json.dumps([row['panoid'],row['country_code'],row['file']]).encode())
        fingerprint.update(bytes.fromhex(digest(DATA / row['file'])))
    signature['ordered_validation_images_sha256']=fingerprint.hexdigest()
    reference=torch.load(args.reference_logits,map_location='cpu',weights_only=True)
    if (reference['signature']['model_sha256'] != digest(source/'country_classifier.pt') or
            reference['signature']['split_sha256'] != signature['reference_split_sha256'] or
            reference['signature']['ordered_validation_images_sha256'] != signature['ordered_validation_images_sha256'] or
            not torch.equal(reference['targets'],targets)):
        raise ValueError('Reference logits are not aligned with this checkpoint and validation sample.')
    output.mkdir()
    experiment={**signature,'countries':countries,'prompts':prompts,'prompt_method':'bare country names, following published direct-use example',
                'validation_images':len(rows),'local_training':False,'test_photographs_evaluated':False,'demo_changed':False,
                'attribution':'StreetCLIP, Lukas Haas, Silas Alberti, Michal Skreta. CC BY-NC 4.0.',
                'pretraining_overlap':'Upstream pretraining images are unreleased; overlap with this validation source cannot be excluded.'}
    (output/'experiment.json').write_text(json.dumps(experiment,indent=2)+'\n')
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');torch.set_num_threads(4)
    print(f'Loading published {MODEL_ID} at {REVISION} on {device}. First download is approximately 1.71 GB.',flush=True)
    print('Only validation images will be opened. Fixed country-name prompts; no prompt search or training.',flush=True)
    from transformers import CLIPModel, CLIPProcessor
    cache=ROOT/'.local-demo/models'
    model=CLIPModel.from_pretrained(MODEL_ID,revision=REVISION,cache_dir=cache,token=False,
                                    trust_remote_code=False,use_safetensors=False,weights_only=True).requires_grad_(False).eval().to(device)
    processor=CLIPProcessor.from_pretrained(MODEL_ID,revision=REVISION,cache_dir=cache,token=False)
    chunks=[];started=time.monotonic()
    with torch.inference_mode():
        tokens=processor(text=prompts,return_tensors='pt',padding=True)
        text=projected(model.get_text_features(**{k:v.to(device) for k,v in tokens.items()}))
        for start in range(0,len(rows),args.batch_size):
            images=[]
            try:
                for row in rows[start:start+args.batch_size]:
                    with Image.open(DATA/row['file']) as image: images.append(image.convert('RGB'))
                pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
                features=projected(model.get_image_features(pixel_values=pixels))
                chunks.append(similarity_logits(features,text,model.logit_scale.exp()).cpu())
            finally:
                for image in images:image.close()
            completed=min(start+args.batch_size,len(rows))
            if start==0 or completed%128==0 or completed==len(rows):
                print(f'StreetCLIP validation: {completed:,}/{len(rows):,} | {time.monotonic()-started:.1f}s',flush=True)
    logits=torch.cat(chunks)
    if not torch.isfinite(logits).all():raise ValueError('Invalid zero-shot scores.')
    result={**experiment,'reference_metrics':metrics(reference['logits'],targets),'streetclip_metrics':metrics(logits,targets),
            'paired_comparison':paired_summary(reference['logits'],logits,logits,targets),
            'inference_seconds':time.monotonic()-started,
            'note':'Reused development validation, with unknown upstream pretraining overlap. Not independent test performance.'}
    torch.save({'logits':logits,'targets':targets,'signature':signature},output/'validation_logits.pt')
    (output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    fusion = project_fusion_report(reference, logits, targets, signature, args.reference_run)
    (output/'project_fusion.json').write_text(json.dumps(fusion,indent=2)+'\n')
    for label,key in [('Project model','reference_metrics'),('Published StreetCLIP zero-shot','streetclip_metrics')]:
        m=result[key];print(f"{label}: first {m['top1']:.2%} | top three {m['top3']:.2%} | average recall {m['macro_recall']:.2%}",flush=True)
    m = fusion['metrics']
    print(f"Equal project/StreetCLIP fusion: first {m['top1']:.2%} | top three {m['top3']:.2%} | average recall {m['macro_recall']:.2%}", flush=True)
    print(f'Saved {output/"comparison.json"}. Demo unchanged; reserved test photographs unused.',flush=True)


if __name__=='__main__':main()
