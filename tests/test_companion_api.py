import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from companion_api import authorized, pairing_token, predict_frame
from test_demo import FakePredictor
from predict import make_handler


class CompanionProtocolTests(unittest.TestCase):
    def frame(self, **changes):
        # Red outside, green inside: confirms the model receives only the crop.
        with Image.new('RGB',(800,600),'red') as frame:
            frame.paste('green',(200,100,600,500))
            raw=io.BytesIO();frame.save(raw,format='PNG')
        value={'frame':base64.b64encode(raw.getvalue()).decode(),
               'viewport':{'width':400,'height':300},
               'crop':{'x':100,'y':50,'width':200,'height':200}}
        value.update(changes);return value

    def test_retina_crop_is_the_only_model_input(self):
        class Model:
            def predict_views(self, images):
                self.size=images[0].size;self.colors=images[0].getcolors()
                return {'predictions':[]}
        model=Model();result=predict_frame(model,self.frame())
        self.assertEqual(model.size,(400,400))
        self.assertEqual(model.colors,[(160000,(0,128,0))])
        self.assertEqual(result['capture']['crop_pixels'],[200,100,600,500])
        self.assertEqual(len(result['view_previews']),1)
        preview=Image.open(io.BytesIO(base64.b64decode(result['view_previews'][0].split(',')[1])))
        self.assertEqual(preview.size,(160,160))
        self.assertAlmostEqual(preview.getpixel((80,80))[1],128,delta=2)

    def test_dark_blue_loading_frame_with_compass_never_reaches_model(self):
        from companion_api import check_frame
        from PIL import ImageDraw
        # Laptop rehearsal showed a dark blue canvas and a small compass,
        # rather than an RGB-black frame. JPEG adds small color variations.
        with Image.new('RGB',(800,600),(15,18,31)) as image:
            ImageDraw.Draw(image).ellipse((475,350,500,375),outline=(145,145,150),width=2)
            raw=io.BytesIO();image.save(raw,format='JPEG',quality=90)
        data=self.frame(frame=base64.b64encode(raw.getvalue()).decode())
        self.assertFalse(check_frame(data)['ready'])
        model=FakePredictor()
        with self.assertRaisesRegex(ValueError,'still loading'):
            predict_frame(model,data)
        self.assertEqual(model.count,0)

    def test_dark_scene_with_visible_content_is_not_a_blank_frame(self):
        from companion_api import check_frame
        with Image.new('RGB',(800,600),(15,18,31)) as image:
            image.paste((65,70,80),(250,150,550,450))
            raw=io.BytesIO();image.save(raw,format='PNG')
        self.assertTrue(check_frame(self.frame(frame=base64.b64encode(raw.getvalue()).decode()))['ready'])

    def test_black_loading_frame_with_navigation_arrows_never_reaches_model(self):
        from companion_api import check_frame
        from PIL import ImageDraw
        with Image.new('RGB',(800,600),'black') as image:
            ImageDraw.Draw(image).polygon([(390,430),(400,420),(410,430)],fill='white')
            raw=io.BytesIO();image.save(raw,format='PNG')
        data=self.frame(frame=base64.b64encode(raw.getvalue()).decode())
        self.assertFalse(check_frame(data)['ready'])
        model=FakePredictor()
        with self.assertRaisesRegex(ValueError,'still loading'):
            predict_frame(model,data)
        self.assertEqual(model.count,0)

    def test_paired_quality_check_does_not_run_inference(self):
        predictor=FakePredictor();predictor.companion_token='a'*32
        handler=object.__new__(make_handler(predictor));handler.path='/companion/check-frame'
        payload=json.dumps(self.frame()).encode()
        handler.headers={'Content-Length':str(len(payload)),'X-Companion-Token':'a'*32}
        handler.rfile=io.BytesIO(payload);replies=[];handler.send_json=lambda code,data:replies.append((code,data))
        handler.do_POST()
        self.assertEqual(replies[0][0],200)
        self.assertTrue(replies[0][1]['ready'])
        self.assertEqual(predictor.count,0)

    def test_malformed_or_outside_crops_never_reach_model(self):
        for bad in [{'x':-1,'y':0,'width':200,'height':200},
                    {'x':200,'y':0,'width':400,'height':200},
                    {'x':True,'y':0,'width':200,'height':200},
                    {'x':0,'y':float('nan'),'width':200,'height':200}]:
            model=FakePredictor()
            with self.assertRaises(ValueError):predict_frame(model,self.frame(crop=bad))
            self.assertEqual(model.count,0)

    def test_changed_capture_aspect_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'dimensions differ'):
            predict_frame(FakePredictor(),self.frame(viewport={'width':800,'height':300}))

    def test_multiple_crops_reach_one_fused_inference(self):
        class Model:
            def predict_views(self, images):
                self.colors=[image.getpixel((0,0)) for image in images]
                return {'view_count':len(images),'predictions':[]}
        first=self.frame()
        with Image.new('RGB',(800,600),'blue') as image:
            raw=io.BytesIO();image.save(raw,format='PNG')
        second=self.frame(frame=base64.b64encode(raw.getvalue()).decode())
        model=Model();result=predict_frame(model,{'frames':[first,second]})
        self.assertEqual(model.colors,[(0,128,0),(0,0,255)])
        self.assertEqual(len(result['captures']),2)
        self.assertEqual(len(result['view_previews']),2)

    def test_bad_later_view_or_unchanged_camera_never_reaches_model(self):
        model=FakePredictor()
        for frames in [[self.frame(),self.frame(crop={'x':-1,'y':0,'width':200,'height':200})],
                       [self.frame(),self.frame()], [self.frame()]*5, [{'frame':123}]]:
            with self.assertRaises(ValueError):predict_frame(model,{'frames':frames})
        self.assertEqual(model.count,0)

    def test_fusion_preserves_first_view_result_for_a_matched_comparison(self):
        import threading
        import torch
        from predict import Predictor
        model=object.__new__(Predictor)
        model.lock=threading.Lock();model.device=torch.device('cpu')
        model.transform=lambda image:torch.zeros(1)
        model.encoder=lambda pixels:torch.zeros((len(pixels),512))
        model.mean=torch.zeros(512);model.std=torch.ones(512)
        model.classifier=lambda features:torch.tensor([[2.,0.],[0.,4.]])
        model.countries=['US','JP'];model.anchors={'JP':{'latitude':35.,'longitude':139.}}
        model.model_id='fixture'
        with Image.new('RGB',(100,100),'red') as a, Image.new('RGB',(100,100),'blue') as b:
            result=model.predict_views([a,b])
        self.assertEqual(result['first_view_predictions'][0]['code'],'US')
        self.assertEqual(result['predictions'][0]['code'],'JP')
        self.assertAlmostEqual(result['predictions'][0]['probability'],.7310586,places=5)
        self.assertEqual(result['view_count'],2)

    def test_pairing_token_is_local_and_stable(self):
        with tempfile.TemporaryDirectory() as root:
            token=pairing_token(root)
            self.assertEqual(token,pairing_token(root))
            self.assertTrue(authorized(token,token));self.assertFalse(authorized(token,'wrong'))
            self.assertFalse(authorized(None,None))
            self.assertEqual((Path(root)/'.local-demo/companion-token').stat().st_mode&0o777,0o600)

    def test_unpaired_request_is_denied_before_body_read(self):
        predictor=FakePredictor();predictor.companion_token='a'*32
        for path in ('/companion/predict', '/companion/check-frame'):
            with self.subTest(path=path):
                handler=object.__new__(make_handler(predictor));handler.path=path
                handler.headers={'Content-Length':'999999999','X-Companion-Token':'wrong'}
                handler.rfile=None;replies=[];handler.send_json=lambda code,data:replies.append(code)
                handler.do_POST()
                self.assertEqual(replies,[403]);self.assertEqual(predictor.count,0)

    def test_paired_handler_reaches_model(self):
        predictor=FakePredictor();predictor.companion_token='a'*32
        handler=object.__new__(make_handler(predictor));handler.path='/companion/predict'
        payload=json.dumps(self.frame()).encode()
        handler.headers={'Content-Length':str(len(payload)),'X-Companion-Token':'a'*32}
        handler.rfile=io.BytesIO(payload);replies=[];handler.send_json=lambda code,data:replies.append(code)
        handler.do_POST();self.assertEqual(replies,[200]);self.assertEqual(predictor.count,1)
