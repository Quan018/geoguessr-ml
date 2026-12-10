"""Train a country head on frozen StreetCLIP features, preserving all splits."""

import argparse
import hashlib
import json
import re
import time

from PIL import Image
import torch

import train_classifier as training
from evaluate_ensemble import validate_reports
from plan_expansion import ROOT, DATA, digest
from streetclip_features import MODEL_ID, REVISION, load_encoder


def extract_features(records,batch_size,output):
    signature=hashlib.sha256((MODEL_ID+'@'+REVISION+'/unit-image-features/v1').encode())
    for row in records:
        signature.update(json.dumps([row['panoid'],row['country_code'],row['file']]).encode())
        signature.update(bytes.fromhex(digest(DATA/row['file'])))
    key=signature.hexdigest();cache=output/'streetclip_features.pt'
    chunks=[];completed=0
    if cache.exists():
        saved=torch.load(cache,map_location='cpu',weights_only=True)
        if saved['signature']!=key:raise ValueError('Cached feature provenance changed.')
        features=saved['features']
        if features.ndim!=2 or features.shape[1]!=768 or not torch.isfinite(features).all():
            raise ValueError('Invalid cached StreetCLIP features.')
        completed=len(features);chunks=[features]
        if completed==len(records):return features
        if completed>len(records):raise ValueError('Cached row count exceeds the experiment.')
        print(f'Resuming after {completed:,} frozen features.',flush=True)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    encoder,transform=load_encoder(device)
    started=time.monotonic();initial=completed
    print(f'Frozen StreetCLIP feature extraction on {device}. Only train and validation images; no test photographs.',flush=True)
    with torch.inference_mode():
        for start in range(completed,len(records),batch_size):
            pixels=[]
            for row in records[start:start+batch_size]:
                with Image.open(DATA/row['file']) as image:pixels.append(transform(image.convert('RGB')))
            chunk=encoder(torch.stack(pixels).to(device)).cpu()
            if chunk.shape!=(len(pixels),768) or not torch.isfinite(chunk).all():raise ValueError('Invalid extracted features.')
            chunks.append(chunk);completed+=len(pixels)
            if completed%256==0 or completed==len(records):
                seconds=time.monotonic()-started
                eta=seconds*(len(records)-completed)/max(1,completed-initial)/60
                print(f'StreetCLIP features: {completed:,}/{len(records):,} | elapsed {seconds/60:.1f} min | estimated remaining {eta:.1f} min',flush=True)
            if completed%1024==0 or completed==len(records):
                temporary=cache.with_suffix('.tmp')
                torch.save({'signature':key,'features':torch.cat(chunks)},temporary);temporary.replace(cache)
    features=torch.cat(chunks)
    del encoder
    if device.type=='mps':torch.mps.empty_cache()
    return features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',default='clip_small_updates_lr1e6_w1')
    parser.add_argument('--run-name',default='streetclip_head')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--resume-features',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+',v) for v in (args.reference_run,args.run_name)) or min(args.batch_size,args.epochs)<1:
        parser.error('Use simple experiment names and positive batch size and epoch count.')
    source=ROOT/'artifacts'/args.reference_run;output=ROOT/'artifacts'/args.run_name
    split_path=source/'data_splits.json';report=json.loads(split_path.read_text())
    saved=torch.load(source/'country_classifier.pt',map_location='cpu',weights_only=True)
    if saved['split_sha256']!=digest(split_path) or saved['countries']!=report['countries']:
        raise ValueError('Reference split or country labels do not match the checkpoint.')
    validate_reports([report,report])
    if output.exists() and (not args.resume_features or (output/'country_classifier.pt').exists()):
        raise FileExistsError('Existing models are not overwritten. Resume is only for unfinished feature extraction.')
    configuration={'reference_run':args.reference_run,'reference_model_sha256':digest(source/'country_classifier.pt'),
                   'reference_split_sha256':digest(split_path),'model_id':MODEL_ID,'revision':REVISION,
                   'feature_normalization':'L2-normalized projected image features; standardization fitted on training only',
                   'batch_size':args.batch_size,'epochs':args.epochs,'seed':args.seed,
                   'head_optimizer':'AdamW, lr 0.001, weight decay 0.01, inverse-frequency class weights',
                   'model_selection':'validation macro recall; patience 10',
                   'test_photographs_evaluated':False,'demo_changed':False,
                   'pretraining_overlap':'Upstream pretraining data are unreleased; validation-source overlap cannot be excluded.'}
    print(f"Same {len(report['countries'])} choices | Train {len(report['splits']['train']):,} | Validation {len(report['splits']['validation']):,}",flush=True)
    print('Only the country head will train. The pretrained StreetCLIP vision encoder stays frozen. Demo unchanged.',flush=True)
    if args.prepare_only:print('Preparation passed. No files written.');return
    if output.exists():
        if json.loads((output/'experiment.json').read_text())!=configuration or digest(output/'data_splits.json')!=digest(split_path):
            raise ValueError('The interrupted experiment has different provenance or settings.')
    else:
        output.mkdir();(output/'experiment.json').write_text(json.dumps(configuration,indent=2)+'\n')
        (output/'data_splits.json').write_bytes(split_path.read_bytes())
    torch.set_num_threads(4);training.OUTPUT=output
    training.train(args,report,feature_extractor=lambda records,batch:extract_features(records,batch,output),
                   encoder_name='streetclip-vit-large-patch14-336',encoder_weights=MODEL_ID,encoder_revision=REVISION)


if __name__=='__main__':main()
