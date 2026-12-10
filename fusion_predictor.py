"""Equal-probability project/StreetCLIP inference, matching its validation rule."""

import hashlib
import json
import threading

import torch
from torch import nn
from torch.nn.functional import normalize

from predict import ROOT, COUNTRY_NAMES, Predictor, screenshot_regions
from streetclip_features import MODEL_ID, REVISION, CACHE


def fusion_distributions(member_logits):
    """Average members' probabilities; each member first averages camera logits."""
    if len(member_logits) != 2 or member_logits[0].shape != member_logits[1].shape:
        raise ValueError('Two aligned model score matrices are required.')
    if any(v.ndim != 2 or not torch.isfinite(v).all() for v in member_logits):
        raise ValueError('Invalid model scores.')
    stack=torch.stack(member_logits)
    individual=stack.softmax(-1).mean(0)
    scene=stack.mean(1).softmax(-1).mean(0)
    return scene,individual


class PublishedStreetClip(Predictor):
    def __init__(self,countries,device):
        from transformers import CLIPModel, CLIPProcessor
        self.countries=list(countries);self.device=device
        options={'revision':REVISION,'cache_dir':CACHE,'token':False}
        model=CLIPModel.from_pretrained(MODEL_ID,**options,trust_remote_code=False,
                                        use_safetensors=False,weights_only=True).requires_grad_(False).eval().to(device)
        processor=CLIPProcessor.from_pretrained(MODEL_ID,**options)
        prompts=[COUNTRY_NAMES[c] for c in countries]
        with torch.inference_mode():
            tokens=processor(text=prompts,return_tensors='pt',padding=True)
            features=model.get_text_features(**{k:v.to(device) for k,v in tokens.items()})
            text=features if isinstance(features,torch.Tensor) else features.pooler_output
            self.classifier=nn.Linear(text.shape[1],len(countries),bias=False).to(device)
            self.classifier.weight.copy_(normalize(text,dim=-1)*model.logit_scale.exp())
        self.classifier.requires_grad_(False).eval()
        class Encoder(nn.Module):
            def __init__(self,vision,projection):
                super().__init__();self.vision=vision;self.projection=projection
            def forward(self,pixels):
                return normalize(self.projection(self.vision(pixel_values=pixels).pooler_output),dim=-1)
        self.encoder=Encoder(model.vision_model,model.visual_projection).requires_grad_(False).eval()
        self.transform=lambda image:processor(images=image,return_tensors='pt')['pixel_values'][0]
        self.mean=torch.zeros(text.shape[1],device=device);self.std=torch.ones_like(self.mean)
        self.model_id=hashlib.sha256(json.dumps({'model_id':MODEL_ID,'revision':REVISION,'prompts':prompts},sort_keys=True).encode()).hexdigest()
        self.lock=threading.Lock();self.anchors={};self.validation_metrics={}
        self.encoder_name='Published StreetCLIP · Zero-shot country names'


class FusionPredictor(Predictor):
    def __init__(self):
        report_path=ROOT/'artifacts/streetclip_zero_shot/project_fusion.json'
        report=json.loads(report_path.read_text())
        if report['method']!='equal_probability_mean' or report['weights']!=[.5,.5]:
            raise ValueError('Unsupported validation fusion rule.')
        reference=Predictor('finetuned')
        signature=report['signatures'][1]
        if (report['signatures'][0]['model_sha256']!=reference.model_id or
                signature['model_id']!=MODEL_ID or signature['revision']!=REVISION):
            raise ValueError('Fusion members differ from the measured comparison.')
        experiment=json.loads((report_path.parent/'experiment.json').read_text())
        if experiment['countries']!=reference.countries or experiment['prompts']!=[COUNTRY_NAMES[c] for c in reference.countries]:
            raise ValueError('Fusion country choices or prompts differ from validation.')
        self.members=[reference,PublishedStreetClip(reference.countries,reference.device)]
        self.countries=reference.countries;self.device=reference.device;self.anchors=reference.anchors
        self.validation_metrics=report['metrics'];self.lock=threading.Lock()
        self.encoder_name='Project classifier + published StreetCLIP · Equal fusion'
        self.model_id=hashlib.sha256(json.dumps({'members':[p.model_id for p in self.members],
                                               'method':'equal_probability_mean','weights':[.5,.5]},sort_keys=True).encode()).hexdigest()

    def predict_views(self,images):
        if not 1<=len(images)<=4:raise ValueError('Provide between one and four street views.')
        with self.lock,torch.inference_mode():
            scores=[member.view_logits(images).cpu() for member in self.members]
            probabilities,individual=fusion_distributions(scores)
            def predictions(row):
                return [{'code':self.countries[i],'country':COUNTRY_NAMES.get(self.countries[i],self.countries[i]),
                         'probability':float(row[i])} for i in row.argsort(descending=True).tolist()]
            combined=predictions(probabilities)
            views=[{'code':self.countries[int(row.argmax())],'probability':float(row.max())} for row in individual]
            return {'predictions':combined,'views':views,'view_count':len(images),
                    'first_view_predictions':predictions(individual[0]),'model_id':self.model_id,
                    'image_sha256':[hashlib.sha256(image.convert('RGB').tobytes()).hexdigest() for image in images],
                    'coordinate_guess':self.anchors.get(combined[0]['code']),
                    'coordinate_method':'country training-location anchor; not a learned coordinate prediction'}

    def predict(self,image):return self.predict_views([image])['predictions']

    def compare_crops(self,image):
        regions=screenshot_regions(image.width,image.height);views=[];owned=[]
        try:
            for region in regions:
                view=image if region['label']=='center' else image.crop(region['box'])
                views.append(view)
                if view is not image:owned.append(view)
            result=self.predict_views(views)
            return {'center':self.predict(image),'combined':result['predictions'],
                    'views':[{**region,'country':COUNTRY_NAMES.get(value['code'],value['code']),
                              'probability':value['probability']} for region,value in zip(regions,result['views'])]}
        finally:
            for view in owned:view.close()
