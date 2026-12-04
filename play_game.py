"""Dedicated, visible browser player for a private GeoGuessr group-game demo.

Setup: python play_game.py --setup
Run, with predict.py already running: python play_game.py --views 1
Camera experiment: python play_game.py --views 4

This adapter uses visible UI, screenshots, and calibrated mouse input only.
Live GeoGuessr calibration is required; no hidden location or game APIs are read.
"""

import argparse
import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlparse

from PIL import Image, ImageChops, ImageStat
from game_geometry import map_pixel

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / '.local-demo'
VIEWPORT = {'width': 1440, 'height': 900}
URL = 'https://www.geoguessr.com/'

# The overlay collects explicit user calibration; it never queries game internals.
CALIBRATE = """({kind,label}) => new Promise(resolve => {
 const overlay=document.createElement('div');Object.assign(overlay.style,{position:'fixed',inset:'0',zIndex:'2147483647',cursor:'crosshair',background:'rgba(0,0,0,.12)'});
 const banner=document.createElement('div');banner.textContent=label+' · Escape cancels';Object.assign(banner.style,{position:'absolute',top:'12px',left:'12px',background:'#172335',color:'white',padding:'12px',font:'16px system-ui',pointerEvents:'none'});overlay.append(banner);
 let start=null,box=null;const finish=value=>{document.removeEventListener('keydown',cancel);overlay.remove();resolve(value);};const cancel=e=>{if(e.key==='Escape')finish(null);};document.addEventListener('keydown',cancel);
 overlay.onpointerdown=e=>{start={x:e.clientX,y:e.clientY};if(kind==='point'){finish(start);return;}box=document.createElement('div');Object.assign(box.style,{position:'absolute',border:'3px solid #d8ef8c',pointerEvents:'none'});overlay.append(box);overlay.setPointerCapture(e.pointerId);};
 overlay.onpointermove=e=>{if(!start||!box)return;Object.assign(box.style,{left:Math.min(start.x,e.clientX)+'px',top:Math.min(start.y,e.clientY)+'px',width:Math.abs(e.clientX-start.x)+'px',height:Math.abs(e.clientY-start.y)+'px'});};
 overlay.onpointerup=e=>{if(!start||kind!=='box')return;const rect={x:Math.min(start.x,e.clientX),y:Math.min(start.y,e.clientY),width:Math.abs(e.clientX-start.x),height:Math.abs(e.clientY-start.y)};if(rect.width<30||rect.height<30){start=null;if(box)box.remove();return;}finish(rect);};document.body.append(overlay);
})"""


async def collect(page, kind, label):
    result = await page.evaluate(CALIBRATE, {'kind': kind, 'label': label})
    if result is None:
        raise RuntimeError('Calibration cancelled. No guess was placed.')
    return result


def changed_map(reference, current):
    with Image.open(io.BytesIO(reference)) as a, Image.open(io.BytesIO(current)) as b:
        a = a.convert('RGB').resize((96, 96)); b = b.convert('RGB').resize((96, 96))
        return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / (3*255)


async def status(page):
    if urlparse(page.url).hostname not in {'geoguessr.com', 'www.geoguessr.com'}:
        return None
    # Only text rendered to the player is inspected. No network, storage, or app state.
    body = await page.locator('body').inner_text()
    match = re.search(r'\bround\s*(\d+)\s*(?:/|of)\s*(\d+)\b', body, re.I)
    if not match:
        return None
    buttons = page.locator('button, [role="button"], input[type="submit"]')
    texts = await buttons.evaluate_all("els=>els.filter(e=>e.getBoundingClientRect().width&&e.getBoundingClientRect().height).map(e=>(e.innerText||e.value||e.getAttribute('aria-label')||'').trim().toLowerCase())")
    ready = any(text in {'guess', 'make a guess', 'submit guess'} for text in texts)
    game = hashlib.sha256(urlparse(page.url).path.encode()).hexdigest()[:12]
    return {'key': f'{game}:{match[1]}/{match[2]}', 'ready': ready}


async def setup(page, path):
    print('Join a private group game or matching practice round in the dedicated window. Leave the street scene visible.', flush=True)
    await asyncio.to_thread(input, 'Press Enter here when the round is ready: ')
    scene = await collect(page, 'box', 'Drag a rectangle around ONLY the street scene; exclude maps, timers, and scores')
    open_map = await collect(page, 'point', 'Click the minimap control that opens the guessing map')
    await page.mouse.click(**open_map)
    await asyncio.to_thread(input, 'Set the guessing map to a fixed world view showing New York and Sydney. Do not pan/zoom it afterward. Press Enter: ')
    map_box = await collect(page, 'box', 'Drag around the visible guessing map only')
    a = await collect(page, 'point', 'Click New York City on this world map (calibration only)')
    b = await collect(page, 'point', 'Click Sydney on this SAME world map (calibration only)')
    submit = await collect(page, 'point', 'Click the final GUESS button position (calibration only; it will not be pressed)')
    config = {'viewport': VIEWPORT, 'scene': scene, 'map_open': open_map, 'map': map_box,
              'submit': submit, 'landmarks': [dict(a, latitude=40.7128, longitude=-74.0060),
                                            dict(b, latitude=-33.8688, longitude=151.2093)]}
    # Confirm calibration math immediately, without placing any guess.
    map_pixel(40.7128, -74.0060, config)
    map_pixel(-33.8688, 151.2093, config)
    (PRIVATE / f'{path.stem}-map.png').write_bytes(await page.screenshot(clip=map_box))
    config['map_reference'] = f'{path.stem}-map.png'
    path.write_text(json.dumps(config, indent=2))
    current = await status(page)
    if not current:
        print('Calibration saved, but a visible English "Round 1 / 5" counter was not recognized. The group UI adapter needs a live adjustment before autonomous play.', flush=True)
    else:
        print(f'Calibration saved. Recognized round {current["key"]}. Setup did not place or submit a guess.', flush=True)


def request_prediction(api, images):
    payload = json.dumps({'images': [base64.b64encode(image).decode() for image in images]}).encode()
    request = urllib.request.Request(api+'/scene', data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


async def play(page, config, args, session):
    reference_map = (PRIVATE / config['map_reference']).read_bytes()
    completed = set()
    event_path = session / 'events.jsonl'
    def record(event, **data):
        with event_path.open('a') as file:
            file.write(json.dumps({'event': event, 'timestamp': datetime.now(timezone.utc).isoformat(), **data})+'\n')
    print('Autonomous player armed. Keep the game window visible. Ctrl+C stops it. Waiting for a recognized group round…', flush=True)
    waiting_since = time.monotonic()
    while not page.is_closed():
        state = await status(page)
        if not state or not state['ready'] or state['key'] in completed:
            if time.monotonic()-waiting_since > 300:
                raise RuntimeError('No new recognized round for five minutes. Stopped without another guess; check the visible round counter and controls.')
            await asyncio.sleep(1)
            continue
        key = state['key']; images = []
        for index in range(args.views):
            if index:
                r = config['scene']; y = r['y']+r['height']*.5
                await page.mouse.move(r['x']+r['width']*.7, y)
                await page.mouse.down()
                await page.mouse.move(r['x']+r['width']*.25, y, steps=24)
                await page.mouse.up()
                await asyncio.sleep(1)
            shot = await page.screenshot(clip=config['scene'], type='jpeg', quality=90)
            images.append(shot)
            (session / f'{key.replace(":", "_").replace("/", "-")}-view{index+1}.jpg').write_bytes(shot)
        if args.views > 1 and len({hashlib.sha256(v).hexdigest() for v in images}) == 1:
            raise RuntimeError('Camera views did not change. Check panning rules and scene calibration; no guess submitted.')
        result = await asyncio.to_thread(request_prediction, args.api, images)
        record('prediction_locked', round=key, prediction=result)
        anchor = result.get('coordinate_guess')
        if not anchor:
            raise RuntimeError('No country map anchors. Run prepare_demo.py and restart predict.py.')
        latest = await status(page)
        if not latest or latest['key'] != key or not latest['ready']:
            raise RuntimeError('Round changed during prediction. No map click submitted.')
        x, y = map_pixel(anchor['latitude'], anchor['longitude'], config)
        await page.mouse.click(**config['map_open'])
        await asyncio.sleep(1.5)
        visible_map = await page.screenshot(clip=config['map'])
        difference = changed_map(reference_map, visible_map)
        if difference > .06:
            record('stopped_map_changed', round=key, difference=difference)
            raise RuntimeError('Guessing map no longer matches its calibrated world view. Stopped before placing a pin; recalibrate instead of clicking blindly.')
        latest = await status(page)
        if not latest or latest['key'] != key:
            raise RuntimeError('Round changed before map placement. No guess submitted.')
        await page.mouse.click(x, y)
        await asyncio.sleep(.3)
        # Repeat the round guard immediately before the irreversible game submission.
        latest = await status(page)
        if not latest or latest['key'] != key:
            raise RuntimeError('Round changed before submission. Stopped.')
        await page.mouse.click(**config['submit'])
        completed.add(key)
        record('submission_clicked', round=key, latitude=anchor['latitude'], longitude=anchor['longitude'])
        print(f"{key}: selected {result['predictions'][0]['country']} from {args.views} view(s); submission clicked.", flush=True)
        await asyncio.sleep(2)
        await page.screenshot(path=str(session / f'{len(completed):02d}-after-submit.png'))
        # A click is logged as a click, not an asserted successful game submission.
        waiting_since = time.monotonic()
        if args.once:
            return


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup', action='store_true')
    parser.add_argument('--install-browser', action='store_true', help='Install the selected browser in the private project folder')
    parser.add_argument('--browser', choices=['chromium', 'firefox', 'webkit'], default='chromium')
    parser.add_argument('--views', type=int, choices=[1, 4], default=1)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--api', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    api = urlparse(args.api)
    if api.scheme != 'http' or api.hostname not in {'127.0.0.1', 'localhost'} or api.port is None or api.path not in {'', '/'}:
        parser.error('Use a local prediction server URL with an explicit port.')
    args.api = args.api.rstrip('/')
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(PRIVATE / 'browsers'))
    try:
        from playwright.async_api import async_playwright
    except ImportError as error:
        raise SystemExit('Install automation first: python -m pip install -r requirements-demo.txt; then python -m playwright install chromium') from error
    PRIVATE.mkdir(exist_ok=True)
    if args.install_browser:
        subprocess.run([sys.executable, '-m', 'playwright', 'install', args.browser], check=True)
        return
    config_path = PRIVATE / f'{args.browser}-calibration.json'
    if not args.setup and not config_path.exists():
        raise SystemExit('First run: python play_game.py --setup --browser '+args.browser)
    async with async_playwright() as manager:
        browser = getattr(manager, args.browser)
        context = await browser.launch_persistent_context(str(PRIVATE / f'{args.browser}-profile'), headless=False, viewport=VIEWPORT)
        page = await context.new_page()
        try:
            await page.goto(URL)
            if args.setup:
                print('If human verification fails in this managed browser, stop setup. Production challenges may reject automation browsers; do not loop verification attempts. Confirm manual login in a normally launched browser first.', flush=True)
                await setup(page, config_path)
                await asyncio.to_thread(input, 'Setup finished. Press Enter to close the dedicated browser: ')
            else:
                await asyncio.to_thread(input, 'Join the private group game in this window. Keep the scene/map layout used during setup. Press Enter here to arm automatic play: ')
                config = json.loads(config_path.read_text())
                if config['viewport'] != VIEWPORT:
                    raise RuntimeError('Viewport changed. Repeat setup.')
                session = PRIVATE / ('run-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
                session.mkdir()
                await play(page, config, args, session)
        finally:
            await context.close()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('Player stopped.')
