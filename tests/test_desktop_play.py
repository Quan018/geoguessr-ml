import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

from PIL import Image
from desktop_play import DesktopPlayer, crop, foreground_game, wait_for_game, activate_game, setup
from game_geometry import mercator, map_pixel


class FakeGUI:
    def __init__(self, screen):
        self.image = screen
        self.clicks = []
        self.moves = []

    def size(self):
        return self.image.size

    def screenshot(self):
        return self.image.copy()

    def moveTo(self, *args, **kwargs):
        self.moves.append(args)

    def click(self, *point):
        self.clicks.append(point)


class DesktopPlayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.image = Image.new('RGB', (1000,700), 'white')
        # Nonblank synthetic street region; no dataset photographs needed.
        for x in range(400):
            for y in range(400):
                self.image.putpixel((x,y), (x%256,y%256,(x+y)%256))
        self.gui = FakeGUI(self.image)
        self.config = {'logical_display':[1000,700], 'pixel_display':[1000,700],
                       'scene':{'x':0,'y':0,'width':400,'height':400},
                       'map':{'x':500,'y':0,'width':400,'height':400},
                       'guess':{'x':600,'y':450,'width':100,'height':40}}
        self.config['landmarks'] = []
        for lat,lon in [(40.7128,-74.0060),(-33.8688,151.2093)]:
            x,y = mercator(lat,lon)
            self.config['landmarks'].append({'latitude':lat,'longitude':lon,'x':500+400*x,'y':400*y})
        for key in ('map','guess'):
            crop(self.image,self.config[key],self.config).save(self.folder/f'{key}.png')
        self.player = DesktopPlayer(self.gui,self.config,self.folder,'openguessr',guard=lambda _:True)

    def predictor(self):
        test = self
        class Predictor:
            def predict_views(self, images):
                test.assertEqual(test.gui.clicks, [])
                return {'predictions':[{'country':'Example'}],
                        'coordinate_guess':{'latitude':0,'longitude':0}}
        return Predictor()

    def test_wrong_foreground_stops_before_capture_or_input(self):
        self.player.guard = lambda _:False
        with self.assertRaisesRegex(RuntimeError,'foreground'):
            self.player.round(self.predictor(),self.folder)
        self.assertEqual(self.gui.clicks,[])

    @patch('desktop_play.time.sleep')
    def test_changed_map_stops_before_pin(self, _sleep):
        self.gui.image.paste((0,0,0),(500,0,900,400))
        with self.assertRaisesRegex(RuntimeError,'Map does not match'):
            self.player.round(self.predictor(),self.folder)
        self.assertEqual(self.gui.clicks,[])

    @patch('desktop_play.time.sleep')
    def test_preview_never_clicks_and_locks_prediction(self, _sleep):
        self.player.round(self.predictor(),self.folder,preview=True)
        self.assertEqual(self.gui.clicks,[])
        events = [json.loads(x)['event'] for x in (self.folder/'events.jsonl').read_text().splitlines()]
        self.assertEqual(events,['prediction_locked','preview_complete'])

    @patch('desktop_play.time.sleep')
    def test_one_round_places_model_anchor_then_submits_once(self, _sleep):
        self.player.round(self.predictor(),self.folder)
        self.assertEqual(self.gui.clicks,[(700,200),(650,470)])
        events = [json.loads(x)['event'] for x in (self.folder/'events.jsonl').read_text().splitlines()]
        self.assertEqual(events,['prediction_locked','submission_clicked'])

    @patch('desktop_play.time.sleep')
    def test_scene_change_after_prediction_prevents_pin(self, _sleep):
        original = self.predictor()
        def predict_then_change(images):
            from PIL import ImageChops
            result = original.predict_views(images)
            self.gui.image.paste(ImageChops.invert(self.gui.image.crop((0,0,400,400))), (0,0))
            return result
        with self.assertRaisesRegex(RuntimeError,'Street scene changed'):
            self.player.round(SimpleNamespace(predict_views=predict_then_change),self.folder)
        self.assertEqual(self.gui.clicks,[])

    @patch('desktop_play.time.sleep')
    def test_expanded_overlay_is_not_mistaken_for_changed_scene(self, _sleep):
        original = self.player.open_map
        def expand_overlay():
            original()
            self.gui.image.paste((0,0,0),(0,0,400,400))
        self.player.open_map = expand_overlay
        self.player.round(self.predictor(),self.folder)
        self.assertEqual(len(self.gui.clicks),2)

    @patch('desktop_play.time.sleep')
    def test_hover_uses_small_map_position_not_expanded_map_center(self, _sleep):
        self.config['map_hover'] = {'x':850,'y':300,'width':30,'height':30}
        self.player.open_map()
        self.assertEqual(self.gui.moves[-1],(865,315))

    def test_pacific_centered_world_map_wraps_longitudes(self):
        landmarks = []
        for lat,lon in [(40.7128,-74.006),(-33.8688,151.2093)]:
            u,v = mercator(lat,lon)
            landmarks.append({'latitude':lat,'longitude':lon,'x':1000*(u+(lon<0)),'y':1000*v})
        config = {'landmarks':landmarks,'map':{'x':0,'y':0,'width':1800,'height':1000}}
        for landmark in landmarks:
            x,y = map_pixel(landmark['latitude'],landmark['longitude'],config)
            self.assertAlmostEqual(x,landmark['x'])
            self.assertAlmostEqual(y,landmark['y'])

    @patch('desktop_play.time.sleep')
    @patch('desktop_play.foreground_game', return_value=True)
    @patch('desktop_play.wait_for_game')
    @patch('desktop_play.activate_game')
    @patch('builtins.input', return_value='')
    def test_setup_hovers_before_second_frozen_capture(self, *_mocks):
        hover = {'x':850,'y':300,'width':30,'height':30}
        def picker(image, logical_size, **kwargs):
            if kwargs['steps'][0]['key'] == 'scene':
                return {'scene':self.config['scene'],'map_hover':hover}
            self.assertEqual(self.gui.moves[-1],(865,315))
            a,b = self.config['landmarks']
            def around(p):
                return {'x':p['x']-2,'y':p['y']-2,'width':4,'height':4}
            return {'map':self.config['map'],'new_york':around(a),'sydney':around(b),'guess':self.config['guess']}
        with patch('desktop_play.choose_region',side_effect=picker) as choose:
            setup(self.gui,'openguessr',self.folder,browser_app='test.browser')
        self.assertEqual(choose.call_count,2)
        self.assertEqual(self.gui.clicks,[])
        saved = json.loads((self.folder/'controls.json').read_text())
        self.assertEqual(saved['map_hover'],hover)
        self.assertEqual(saved['hover_setup_version'],2)


class FocusedWindowTests(unittest.TestCase):
    def test_browser_activation_requires_matching_focused_game(self):
        for title, allowed in [('OpenGuessr - Free GeoGuessr Alternative',True),('Unrelated tab',False)]:
            app = Mock()
            running = SimpleNamespace(runningApplicationsWithBundleIdentifier_=lambda _: [app])
            ax = SimpleNamespace(AXUIElementCreateApplication=lambda _:object(),
                                 AXUIElementCopyAttributeValue=Mock(side_effect=[(0,object()),(0,title),(0,[])]),
                                 AXUIElementPerformAction=Mock())
            with patch.dict('sys.modules', {'AppKit':SimpleNamespace(NSRunningApplication=running,NSApplicationActivateIgnoringOtherApps=2),
                                           'ApplicationServices':ax}):
                if allowed:
                    activate_game('openguessr','test.browser')
                    app.activateWithOptions_.assert_called_once_with(2)
                else:
                    with self.assertRaisesRegex(RuntimeError,'one game window'):
                        activate_game('openguessr','test.browser')
                    app.activateWithOptions_.assert_not_called()
                    ax.AXUIElementPerformAction.assert_not_called()

    def test_focused_title_overrides_stale_windowserver_title(self):
        for title, expected in [('OpenGuessr - Free GeoGuessr Alternative', True),
                                ('An unrelated browser tab', False)]:
            app = SimpleNamespace(processIdentifier=lambda:123)
            workspace = SimpleNamespace(sharedWorkspace=lambda:SimpleNamespace(frontmostApplication=lambda:app))
            ax = SimpleNamespace(AXUIElementCreateApplication=lambda _:object(),
                                 AXUIElementCopyAttributeValue=Mock(side_effect=[(0,object()), (0,title)]))
            quartz = SimpleNamespace(CGWindowListCopyWindowInfo=Mock(side_effect=AssertionError('Should use focused title')))
            with patch.dict('sys.modules', {'AppKit':SimpleNamespace(NSWorkspace=workspace),
                                           'ApplicationServices':ax, 'Quartz':quartz}):
                self.assertEqual(foreground_game('openguessr'),expected)

    @patch('desktop_play.time.sleep')
    def test_setup_waits_for_game_instead_of_fixed_deadline(self, _sleep):
        guard = Mock(side_effect=[False,False,True,True])
        wait_for_game('openguessr',guard=guard)
        self.assertEqual(guard.call_count,4)
