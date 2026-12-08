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

    def test_pairing_token_is_local_and_stable(self):
        with tempfile.TemporaryDirectory() as root:
            token=pairing_token(root)
            self.assertEqual(token,pairing_token(root))
            self.assertTrue(authorized(token,token));self.assertFalse(authorized(token,'wrong'))
            self.assertFalse(authorized(None,None))
            self.assertEqual((Path(root)/'.local-demo/companion-token').stat().st_mode&0o777,0o600)

    def test_unpaired_request_is_denied_before_body_read(self):
        predictor=FakePredictor();predictor.companion_token='a'*32
        handler=object.__new__(make_handler(predictor));handler.path='/companion/predict'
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
