"""Headless tests of the project's own controller against a synthetic game.

The fake game uses a guessing-map public API and responsive DOM; no live game
account, answer metadata, dataset images, or trained checkpoint is opened.
"""
import asyncio
import base64
import hashlib
import os
from pathlib import Path
import unittest
from playwright.async_api import async_playwright
from companion_api import predict_frame

ROOT=Path(__file__).resolve().parents[1]
FIXTURE='''<!doctype html><style>
body{margin:0;background:#263426;font:16px system-ui}.game-panorama{position:absolute;inset:0;background:linear-gradient(35deg,#38702b,#bac982)}
#map{position:absolute;right:16px;bottom:80px;width:28vw;height:24vh;background:#2233aa}#guess,#next{position:absolute;right:16px;bottom:20px;width:180px;height:42px}.round-counter{position:absolute;right:20px;top:10px}
</style><div class="game-panorama"></div><div id="map">Guessing map</div><span class="round-counter">Round 1 / 5</span><button id="guess" disabled>Guess</button><button id="next" style="display:none">Next round</button>
<script>
window.google={maps:{}};
google.maps.Map=class {constructor(element){this.element=element}panTo(point){}};
google.maps.LatLng=class {constructor(lat,lng){this.lat=lat;this.lng=lng}};
google.maps.event={trigger(map,type,payload){window.fixturePin={latitude:payload.latLng.lat,longitude:payload.latLng.lng};document.getElementById('guess').disabled=false;}};
new google.maps.Map(document.getElementById('map'));
window.submissions=0;
document.getElementById('guess').onclick=()=>{window.submissions++;document.getElementById('guess').style.display='none';document.getElementById('next').style.display='block';};
document.getElementById('next').onclick=()=>{document.getElementById('next').style.display='none';document.getElementById('guess').style.display='block';document.getElementById('guess').disabled=true;document.querySelector('.round-counter').textContent='Round 2 / 5';document.querySelector('.game-panorama').style.background='#48a04f';};
</script>'''
MOCK_RUNTIME='''() => {
 const listeners=[];
 window.chrome={runtime:{onMessage:{addListener(fn){listeners.push(fn)}},async sendMessage(message){
  try {
   if(message.type==='map-info')return {ok:true,value:window.__geoMlMapBridge.info()};
   if(message.type==='predict'){
    const result=await window.fixturePredict(message);
    return {ok:true,value:{id:'fixture-prediction',...result}};
   }
   if(message.type==='place')return {ok:true,value:window.__geoMlMapBridge.place(-1,36)};
   return {ok:true,value:{}};
  }catch(error){return {ok:false,error:error.message}}}
 }};
 window.fixtureShow=()=>listeners.forEach(fn=>fn({type:'show'}));
 window.fixtureCaptured=()=>listeners.forEach(fn=>fn({type:'capture-complete'}));
}'''


class Model:
    def predict_views(self,images):
        self.size=images[0].size
        return {'predictions':[{'country':'Kenya','code':'KE','probability':.8}],
                'coordinate_guess':{'latitude':-1,'longitude':36},'model_id':'fixture-only',
                'image_sha256':[hashlib.sha256(images[0].tobytes()).hexdigest()]}


@unittest.skipUnless(os.environ.get('GEOML_BROWSER_TESTS')=='1', 'Opt-in browser integration: set GEOML_BROWSER_TESTS=1 in a session that can launch Chromium')
class CompanionBrowserTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.playwright=await async_playwright().start()
        candidates=list((ROOT/'.local-demo/browsers').glob('chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*'))
        if not candidates:
            await self.playwright.stop();self.skipTest('Project test Chromium is not installed')
        self.browser=await self.playwright.chromium.launch(executable_path=str(candidates[0]),headless=True)
        self.addAsyncCleanup(self.playwright.stop)
        self.addAsyncCleanup(self.browser.close)

    async def page(self,width,height,slow=False):
        page=await self.browser.new_page(viewport={'width':width,'height':height})
        await page.add_init_script(path=ROOT/'companion/map-bridge.js')
        # set_content doesn't create a new document; install bridge before fixture scripts.
        await page.evaluate((ROOT/'companion/map-bridge.js').read_text())
        await page.set_content(FIXTURE)
        await page.evaluate(MOCK_RUNTIME)
        model=Model();self.pending=asyncio.Event()
        async def predict(message):
            raw=await page.screenshot()
            await page.evaluate('window.fixtureCaptured()')
            if slow:await self.pending.wait()
            return predict_frame(model,{'frame':base64.b64encode(raw).decode(),
                                        'crop':message['crop'],'viewport':message['viewport']})
        await page.expose_function('fixturePredict',predict)
        await page.add_script_tag(path=ROOT/'companion/core.js')
        await page.add_script_tag(path=ROOT/'companion/content.js')
        await page.evaluate('window.fixtureShow()')
        return page,model

    async def test_complete_round_after_resize(self):
        for width,height in [(900,700),(1440,900),(1920,1080)]:
            page,model=await self.page(1200,800)
            await page.set_viewport_size({'width':width,'height':height})
            await page.get_by_role('button',name='Play one round',exact=True).click()
            await page.wait_for_function('window.submissions===1')
            self.assertEqual(await page.evaluate('window.fixturePin'),{'latitude':-1,'longitude':36})
            self.assertGreater(model.size[0],100);self.assertGreater(model.size[1],100)
            await page.close()

    async def test_stop_during_inference_prevents_map_and_submission(self):
        page,_=await self.page(1200,800,slow=True)
        await page.get_by_role('button',name='Play one round',exact=True).click()
        # Panel returns as soon as capture completes, before inference returns.
        await page.get_by_role('button',name='Stop',exact=True).click()
        self.pending.set()
        await page.wait_for_timeout(800)
        self.assertEqual(await page.evaluate('window.submissions'),0)
        self.assertIsNone(await page.evaluate('window.fixturePin||null'))

    async def test_predict_only_never_places_a_pin(self):
        page,_=await self.page(1200,800)
        await page.get_by_role('button',name='Predict',exact=True).click()
        await page.get_by_text('Prediction ready. No map action sent.',exact=True).wait_for()
        self.assertIsNone(await page.evaluate('window.fixturePin||null'))
        self.assertEqual(await page.evaluate('window.submissions'),0)
