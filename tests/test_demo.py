"""Protocol and map-placement guards; no trained model or game account required."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from game_geometry import map_pixel, mercator
from play_game import changed_map
from predict import make_handler
import play_game
import download_model


def image_bytes(color='green'):
    data = io.BytesIO()
    Image.new('RGB', (32, 32), color).save(data, format='PNG')
    return data.getvalue()


class FakePredictor:
    def __init__(self):
        self.count = 0

    def predict_views(self, images):
        self.count = len(images)
        return {'view_count': len(images), 'predictions': [{'code': 'US'}]}


class ProtocolTests(unittest.TestCase):
    def request(self, payload):
        predictor = FakePredictor()
        handler = object.__new__(make_handler(predictor))
        handler.path = '/scene'
        handler.headers = {'Content-Length': str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        results = []
        handler.send_json = lambda status, data: results.append((status, data))
        handler.do_POST()
        return results[0], predictor

    def test_four_views_reach_model(self):
        encoded = base64.b64encode(image_bytes()).decode()
        (status, result), predictor = self.request(json.dumps({'images': [encoded]*4}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(result['view_count'], 4)
        self.assertEqual(predictor.count, 4)

    def test_bad_input_never_reaches_model(self):
        for payload in (b'{}', b'[]', b'{', b'{"images":["not base64!"]}', b'{"images":[]}', b'{"images":[1]}', json.dumps({'images':['x']*5}).encode()):
            (status, _), predictor = self.request(payload)
            self.assertEqual(status, 400)
            self.assertEqual(predictor.count, 0)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        def landmark(lat, lon):
            x, y = mercator(lat, lon)
            return {'latitude':lat, 'longitude':lon, 'x':100+x*600, 'y':50+y*600}
        self.calibration = {'map':{'x':100,'y':50,'width':600,'height':600},
                            'landmarks':[landmark(40.7128,-74.006), landmark(-33.8688,151.2093)]}

    def test_known_equator_and_dateline(self):
        x, y = map_pixel(0, 0, self.calibration)
        self.assertAlmostEqual(x, 400)
        self.assertAlmostEqual(y, 350)
        self.assertAlmostEqual(map_pixel(0, -180, self.calibration)[0], 100)
        self.assertAlmostEqual(map_pixel(0, 180, self.calibration)[0], 700)

    def test_bad_or_offscreen_coordinates_rejected(self):
        for lat, lon in [(float('nan'), 0), (91, 0), (0, 181)]:
            with self.assertRaises(ValueError):
                map_pixel(lat, lon, self.calibration)
        self.calibration['map']['width'] = 100
        with self.assertRaises(ValueError):
            map_pixel(0, 0, self.calibration)

    def test_reversed_calibration_rejected(self):
        self.calibration['landmarks'][1]['x'] = 0
        with self.assertRaises(ValueError):
            map_pixel(0, 0, self.calibration)

    def test_changed_map_detected(self):
        self.assertEqual(changed_map(image_bytes(), image_bytes()), 0)
        self.assertGreater(changed_map(image_bytes('black'), image_bytes('white')), .9)


class PlayerGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_round_change_stops_before_click(self):
        page = SimpleNamespace(is_closed=lambda:False, screenshot=AsyncMock(return_value=image_bytes()),
                               mouse=SimpleNamespace(click=AsyncMock()))
        config = {'scene':{}, 'map_reference':'map.png'}
        result = {'coordinate_guess':{'latitude':0, 'longitude':0}, 'predictions':[{'country':'Example'}]}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'map.png').write_bytes(image_bytes()); session=root/'run';session.mkdir()
            with patch.object(play_game, 'PRIVATE', root), patch.object(play_game, 'request_prediction', return_value=result), patch.object(play_game, 'status', new=AsyncMock(side_effect=[{'key':'1/5','ready':True},{'key':'2/5','ready':True}])):
                with self.assertRaisesRegex(RuntimeError, 'Round changed'):
                    await play_game.play(page,config,SimpleNamespace(views=1,api='http://localhost:1',once=True),session)
            page.mouse.click.assert_not_awaited()
            events=[json.loads(line)['event'] for line in (session/'events.jsonl').read_text().splitlines()]
            self.assertEqual(events,['prediction_locked'])


class DownloadTests(unittest.TestCase):
    def test_checksum_failure_leaves_no_checkpoint(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            asset={'destination':'artifacts/model.pt','url':'https://example.test/model.pt','size_bytes':3,
                   'sha256':hashlib.sha256(b'abc').hexdigest()}
            (root/'model_manifest.json').write_text(json.dumps({'assets':[asset]}))
            with patch.object(download_model,'ROOT',root), patch.object(download_model.urllib.request,'urlopen',return_value=io.BytesIO(b'bad')):
                with self.assertRaisesRegex(ValueError,'checksum'):
                    download_model.main()
            self.assertFalse((root/'artifacts/model.pt').exists())
            self.assertEqual(list((root/'artifacts').iterdir()),[])


if __name__ == '__main__':
    unittest.main()
