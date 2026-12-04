"""Experimental player for an existing, manually signed-in browser on macOS.

Setup once per site/layout: --site openguessr --setup
Rehearse without submission: --site openguessr --preview
Submit one round: --site openguessr --play
Optional result control setup: --site openguessr --setup-result
Repeated rounds require result calibration: --play --rounds 5

Only screenshot pixels enter the model. Window titles are used solely to stop
input outside the selected game. No browser sessions or location APIs are read.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from PIL import Image, ImageChops, ImageStat
from capture_picker import choose_region
from desktop_capture import capture, countdown, pixel_box
from game_geometry import map_pixel

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / '.local-demo'


def foreground_game(site, diagnostics=None):
    """Read the focused window title, never page contents or child elements.

    Native browsers can expose a blank/stale WindowServer name while their
    focused accessibility window has the current tab title.
    """
    from AppKit import NSWorkspace
    import ApplicationServices as AX
    import Quartz
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if diagnostics is not None:
        diagnostics['front_app'] = str(app.localizedName())
    pid = app.processIdentifier()
    element = AX.AXUIElementCreateApplication(pid)
    error, window = AX.AXUIElementCopyAttributeValue(element, 'AXFocusedWindow', None)
    if diagnostics is not None:
        diagnostics['focused_window_error'] = error
    if error == 0 and window is not None:
        error, title = AX.AXUIElementCopyAttributeValue(window, 'AXTitle', None)
        if diagnostics is not None:
            diagnostics['title_error'] = error
            diagnostics['title_available'] = bool(title)
            diagnostics['game_title_matches'] = bool(title and site in str(title).lower())
        if error == 0 and title:
            return site in str(title).lower()
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID)
    front = next((w for w in windows if w.get('kCGWindowOwnerPID') == pid
                  and w.get('kCGWindowLayer') == 0), None)
    return bool(front and site in str(front.get('kCGWindowName', '')).lower())


def wait_for_game(site, guard=foreground_game, timeout=30):
    print('Switch to the game. Waiting up to 30 seconds for its focused window…', flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if guard(site):
            time.sleep(1)
            if guard(site):
                return
        time.sleep(.25)
    raise RuntimeError('Could not verify the focused game window. No capture or click occurred. Check that the game is active and Rex has Accessibility permission in System Settings > Privacy & Security.')


def activate_game(site, browser_app):
    """Activate only the requested browser, and only with a matching focused tab."""
    from AppKit import NSRunningApplication, NSApplicationActivateIgnoringOtherApps
    import ApplicationServices as AX
    apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(browser_app)
    for app in apps:
        element = AX.AXUIElementCreateApplication(app.processIdentifier())
        error, window = AX.AXUIElementCopyAttributeValue(element, 'AXFocusedWindow', None)
        candidates = []
        if not error and window is not None:
            title_error, title = AX.AXUIElementCopyAttributeValue(window, 'AXTitle', None)
            if not title_error and title and site in str(title).lower():
                candidates = [window]
        if not candidates:
            # The temporary picker can be the focused window. Inspect only the
            # requested browser's top-level window titles to restore the game.
            error, windows = AX.AXUIElementCopyAttributeValue(element, 'AXWindows', None)
            if not error and windows:
                for other in windows:
                    title_error, title = AX.AXUIElementCopyAttributeValue(other, 'AXTitle', None)
                    if not title_error and title and site in str(title).lower():
                        candidates.append(other)
        if len(candidates) != 1:
            continue
        app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
        AX.AXUIElementPerformAction(candidates[0], 'AXRaise')
        return
    raise RuntimeError('Could not identify one game window in the selected browser. Open the game there first. No capture or click occurred.')


def difference(a, b):
    a = a.convert('RGB').resize((128, 96))
    b = b.convert('RGB').resize((128, 96))
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / (3 * 255)


def crop(screen, area, config):
    return screen.crop(pixel_box(area, config['logical_display'], screen.size)).convert('RGB')


def center(area):
    return area['x'] + area['width']/2, area['y'] + area['height']/2


class DesktopPlayer:
    def __init__(self, gui, config, folder, site, guard=foreground_game):
        self.gui, self.config, self.folder = gui, config, folder
        self.site, self.guard = site, guard
        self.completed_scenes = set()

    def check(self):
        if not self.guard(self.site):
            raise RuntimeError('The selected game is not the foreground window. Stopped before further input.')
        if list(self.gui.size()) != self.config['logical_display']:
            raise RuntimeError('Display dimensions changed. Repeat control setup.')

    def screen(self):
        self.check()
        screen = self.gui.screenshot()
        if list(screen.size) != self.config['pixel_display']:
            screen.close()
            raise RuntimeError('Display scaling changed. Repeat control setup.')
        return screen

    def matches(self, key, threshold=.055):
        with self.screen() as screen, crop(screen, self.config[key], self.config) as current:
            with Image.open(self.folder / f'{key}.png') as reference:
                return difference(reference, current) <= threshold

    def click(self, area):
        self.check()
        self.gui.click(*center(area))

    def open_map(self):
        # Hover supports expanding minimaps without toggling a persistent map.
        self.check()
        self.gui.moveTo(*center(self.config.get('map_hover', self.config['map'])), duration=.2)
        time.sleep(1.2)
        if not self.matches('map'):
            raise RuntimeError('Map does not match the calibrated world view. No pin placed; expand/reset the map and repeat setup.')

    def hide_map(self):
        self.check()
        scene = self.config['scene']
        self.gui.moveTo(scene['x']+8, scene['y']+8, duration=.2)
        time.sleep(1.2)

    def round(self, predictor, session, preview=False):
        self.check()
        # Collapse the hover map before image capture. Its expanded overlay may
        # cover this same scene later, which is expected rather than a new round.
        self.hide_map()
        with capture(self.gui, self.config) as scene:
            scene.save(session / 'scene.png')
            fingerprint = hashlib.sha256(scene.tobytes()).hexdigest()
            if fingerprint in self.completed_scenes:
                raise RuntimeError('The previous scene is still visible. Stopped to avoid a duplicate submission.')
            result = predictor.predict_views([scene])
        self.record(session, 'prediction_locked', prediction=result, scene_hash=fingerprint)
        anchor = result.get('coordinate_guess')
        if not anchor:
            raise RuntimeError('No country anchor available. No map input sent.')
        point = map_pixel(anchor['latitude'], anchor['longitude'], self.config)
        print(f"Model chose {result['predictions'][0]['country']}; country anchor {anchor['latitude']:.2f}, {anchor['longitude']:.2f}.", flush=True)
        # Compare while BOTH scene captures have the map collapsed.
        with capture(self.gui, self.config) as current, Image.open(session / 'scene.png') as before:
            if difference(before, current) > .035:
                raise RuntimeError('Street scene changed during prediction. Stopped before placing a pin.')
        self.open_map()
        if preview:
            self.record(session, 'preview_complete', intended_map_point=point)
            print('Preview passed map/control checks. No pin placed or guess submitted.', flush=True)
            return
        self.check()
        self.gui.click(*point)
        time.sleep(.4)
        # A pin may enable/restyle the button. Setup must use an enabled Guess button.
        if not self.matches('guess'):
            raise RuntimeError('Guess control no longer matches. Pin may be placed, but no guess submitted.')
        self.click(self.config['guess'])
        self.completed_scenes.add(fingerprint)
        self.record(session, 'submission_clicked', intended_map_point=point)
        print('Submission clicked. Waiting for the calibrated result control…', flush=True)
        if 'next' not in self.config:
            print('Result control is not calibrated. Stopped after one submission attempt; inspect the game.', flush=True)
            return
        self.wait_for('next', timeout=30)
        self.record(session, 'result_control_observed')
        print('Result control observed.', flush=True)

    def wait_for(self, key, timeout=30):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if self.matches(key):
                return
            time.sleep(.5)
        raise RuntimeError(f'Timed out waiting for {key}. No further input sent.')

    @staticmethod
    def record(session, event, **data):
        with (session / 'events.jsonl').open('a') as file:
            file.write(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'event': event, **data}) + '\n')


def setup(gui, site, folder, result_only=False, browser_app=None):
    path = folder / 'controls.json'
    if result_only and not path.exists():
        raise RuntimeError('Complete --setup before --setup-result.')
    input('Show the game in its fixed window position. Press Enter to begin setup: ')
    if browser_app:
        activate_game(site, browser_app)
    wait_for_game(site)
    if not browser_app and not result_only:
        raise RuntimeError('Hover-map setup needs --browser-app so it can return to the game between the two picker stages.')
    config = json.loads(path.read_text()) if result_only else {
        'logical_display': list(gui.size()), 'site': site, 'browser_app': browser_app}
    if not result_only:
        # Move away from the bottom-right hover map, without clicking anywhere.
        gui.moveTo(12, 12, duration=.2)
        time.sleep(1.5)
    with gui.screenshot() as screen:
        if result_only:
            if config['logical_display'] != list(gui.size()) or config['pixel_display'] != list(screen.size):
                raise RuntimeError('Display changed. Repeat --setup first.')
            areas = choose_region(screen, list(gui.size()), steps=[
                {'key':'next', 'label':'The Next / Play again button on the result screen', 'minimum':10}])
            config.update(areas)
            with crop(screen, config['next'], config) as image:
                image.save(folder / 'next.png')
        else:
            config['pixel_display'] = list(screen.size)
            areas = choose_region(screen, list(gui.size()), steps=[
                {'key':'scene', 'label':'Street scene only, excluding the small minimap and other controls', 'minimum':100},
                {'key':'map_hover', 'label':'The SMALL minimap: where the pointer should hover to expand it', 'minimum':20}])
            config.update(areas)
    if not result_only:
        activate_game(site, browser_app)
        wait_for_game(site)
        # The pointer must remain inside the collapsed minimap while capturing
        # its expanded state. Opening the picker happens AFTER this screenshot.
        gui.moveTo(*center(config['map_hover']), duration=.25)
        time.sleep(1.5)
        if not foreground_game(site):
            raise RuntimeError('Game focus changed before expanded-map capture. Setup stopped.')
        with gui.screenshot() as expanded:
            if list(expanded.size) != config['pixel_display']:
                raise RuntimeError('Display scaling changed during setup.')
            areas = choose_region(expanded, list(gui.size()), steps=[
                {'key':'map', 'label':'The EXPANDED map: map tiles only, excluding controls', 'minimum':100},
                {'key':'new_york', 'label':'A small box centered on New York City on this expanded map', 'minimum':2},
                {'key':'sydney', 'label':'A small box centered on Sydney on this same expanded map', 'minimum':2},
                {'key':'guess', 'label':'The enabled Guess button below the expanded map', 'minimum':10}])
            config.update({k:v for k,v in areas.items() if k not in {'new_york','sydney'}})
            config['landmarks'] = [dict(zip(('x','y'),center(areas[k])), latitude=lat, longitude=lon)
                                   for k,lat,lon in [('new_york',40.7128,-74.0060),('sydney',-33.8688,151.2093)]]
            map_pixel(40.7128,-74.0060,config)
            map_pixel(-33.8688,151.2093,config)
            for key in ('map','guess'):
                with crop(expanded,config[key],config) as image:
                    image.save(folder / f'{key}.png')
        config['hover_setup_version'] = 2
    path.write_text(json.dumps(config, indent=2))
    print('Controls saved. Setup sent no game clicks. Close the picker and return to the game.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', choices=['openguessr','geoguessr'], required=True)
    parser.add_argument('--browser-app', help='macOS bundle ID of an existing browser; activate only if its focused tab matches the game')
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('setup','setup-result','preview','play','diagnose'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--rounds', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 20:
        parser.error('--rounds must be between 1 and 20')
    import ApplicationServices as AX
    if not AX.AXIsProcessTrusted():
        raise RuntimeError('Accessibility permission is missing for the terminal running Python. Enable Rex (or your terminal app) in System Settings > Privacy & Security > Accessibility, then rerun this command. Screen Recording permission alone is not enough.')
    if args.diagnose:
        print('Switch to the game. Checking only foreground app and window-title match for 15 seconds; no screenshots or clicks.', flush=True)
        for _ in range(15):
            status = {}
            status['matched'] = foreground_game(args.site, diagnostics=status)
            print(json.dumps(status), flush=True)
            time.sleep(1)
        return
    import pyautogui as gui
    gui.FAILSAFE = True
    gui.PAUSE = .15
    folder = PRIVATE / ('desktop-'+args.site)
    folder.mkdir(parents=True, exist_ok=True)
    if args.setup or args.setup_result:
        setup(gui, args.site, folder, args.setup_result, args.browser_app)
        return
    path = folder / 'controls.json'
    if not path.exists():
        raise RuntimeError('Run --setup first for this site and window layout.')
    config = json.loads(path.read_text())
    if args.rounds > 1 and 'next' not in config:
        raise RuntimeError('Repeated rounds require --setup-result after a successful one-round rehearsal.')
    from predict import Predictor
    predictor = Predictor('finetuned')
    player = DesktopPlayer(gui, config, folder, args.site)
    run = folder / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir()
    browser_app = args.browser_app or config.get('browser_app')
    if browser_app:
        activate_game(args.site, browser_app)
        wait_for_game(args.site)
    else:
        countdown('Switch to the game. Move the pointer to the upper-left display corner to stop; Ctrl+C also stops.')
    for number in range(args.rounds):
        session = run / f'round-{number+1:02d}'
        session.mkdir()
        player.round(predictor, session, preview=args.preview)
        if args.preview or number == args.rounds-1:
            break
        player.click(config['next'])
        time.sleep(2)
        # Guess is normally disabled until a pin is placed. Do not compare it
        # with the enabled-button template before placement.
        if player.matches('next'):
            raise RuntimeError('Result screen is still visible. Stopped before another prediction.')
        player.open_map()
    print(f'Local run log: {run}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nPlayer stopped.')
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error))
