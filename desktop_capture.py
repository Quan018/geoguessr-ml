"""Capture a calibrated street scene from a manually operated desktop browser.

python desktop_capture.py --setup
python desktop_capture.py --predict

This first desktop adapter captures pixels only. It never clicks, logs in,
solves verification, reads browser sessions, or submits guesses.
"""
import argparse
import json
import math
from pathlib import Path
import time

from PIL import ImageStat

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / '.local-demo'
CONFIG = PRIVATE / 'desktop-capture.json'


def pixel_box(region, logical_size, pixel_size):
    """Convert logical mouse coordinates to screenshot pixels, including Retina."""
    lw, lh = logical_size
    pw, ph = pixel_size
    x, y, width, height = [region[k] for k in ('x', 'y', 'width', 'height')]
    if not all(math.isfinite(v) for v in (lw, lh, pw, ph, x, y, width, height)) or min(lw, lh, pw, ph, width, height) <= 0:
        raise ValueError('Invalid display or capture dimensions.')
    if x < 0 or y < 0 or x+width > lw or y+height > lh:
        raise ValueError('Capture region is outside the primary display.')
    return (round(x*pw/lw), round(y*ph/lh), round((x+width)*pw/lw), round((y+height)*ph/lh))


def countdown(message, seconds=5):
    print(message, flush=True)
    for remaining in range(seconds, 0, -1):
        print(f'{remaining}…', end=' ', flush=True)
        time.sleep(1)
    print('\a', flush=True)


def capture(gui, config):
    logical_size = tuple(gui.size())
    if list(logical_size) != config['logical_display']:
        raise ValueError('Display resolution changed. Repeat setup before capturing.')
    # The temporary full-screen image stays in memory; only the selected scene is saved.
    screen = gui.screenshot()
    try:
        if list(screen.size) != config['pixel_display']:
            raise ValueError('Screenshot scaling changed. Repeat setup.')
        scene = screen.crop(pixel_box(config['scene'], logical_size, screen.size)).convert('RGB')
    finally:
        screen.close()
    if max(ImageStat.Stat(scene).stddev) < 1:
        scene.close()
        raise RuntimeError('Capture is blank. Check screen-recording permission and the selected game region.')
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--setup', action='store_true')
    mode.add_argument('--predict', action='store_true')
    mode.add_argument('--preview', action='store_true', help='Capture without loading a model')
    args = parser.parse_args()
    try:
        import pyautogui as gui
    except ImportError as error:
        raise SystemExit('Install desktop capture: python -m pip install -r requirements-desktop.txt') from error
    PRIVATE.mkdir(exist_ok=True)
    print('Use the primary display. Keep the game window position and size fixed.', flush=True)
    if args.setup:
        print('Sign in manually and show a street scene before proceeding. Setup captures pixels only; it does not click.', flush=True)
        print('After the countdown, select the scene visually on a frozen screenshot. No timed corner hovering is needed.', flush=True)
        input('Press Enter when the game window is ready: ')
        countdown('Switch to the visible game window. A single screenshot will be captured in five seconds.')
        from capture_picker import choose_region
        screen = gui.screenshot()
        try:
            logical = list(gui.size())
            region = choose_region(screen,logical)
            config = {'logical_display':logical, 'pixel_display':list(screen.size),'scene':region}
            # Save the selected region from the frozen image, not the new picker window.
            scene = screen.crop(pixel_box(region,logical,screen.size)).convert('RGB')
            if max(ImageStat.Stat(scene).stddev) < 1:
                scene.close()
                raise RuntimeError('Selected capture is blank. Check Screen Recording permission and the game window.')
            scene.save(PRIVATE / 'desktop-preview.png'); scene.close()
        finally:
            screen.close()
        CONFIG.write_text(json.dumps(config, indent=2))
        print(f'Saved scene-only preview: {PRIVATE / "desktop-preview.png"}', flush=True)
        print('Check that preview before prediction. No mouse or keyboard actions were sent.')
        return
    if not CONFIG.exists():
        raise SystemExit('Run python desktop_capture.py --setup first.')
    config = json.loads(CONFIG.read_text())
    predictor = None
    if args.predict:
        from predict import Predictor
        predictor = Predictor('finetuned')
    countdown('Switch to the visible street scene. Capture starts in five seconds.')
    scene = capture(gui, config)
    try:
        scene.save(PRIVATE / 'desktop-preview.png')
        if predictor:
            result = predictor.predict_views([scene])
            (PRIVATE / 'desktop-prediction.json').write_text(json.dumps(result, indent=2))
            for guess in result['predictions'][:5]:
                print(f"{guess['country']}: {guess['probability']:.1%}")
        print(f'Scene preview: {PRIVATE / "desktop-preview.png"}')
        print('No map pin was placed and no guess was submitted.')
    finally:
        scene.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCapture cancelled.')
    except (ValueError, RuntimeError) as error:
        print(f'Capture setup: {error}')
