"""Token-protected browser-companion protocol. Full tab frames remain in memory.

Only the validated street crop is passed to the image model. Browser screenshot
pixels, not page metadata, determine the country. No game answer APIs are used.
"""
import base64
import hmac
import hashlib
import io
import math
import os
from pathlib import Path
import secrets

from PIL import Image


def pairing_token(root):
    path = Path(root) / '.local-demo' / 'companion-token'
    path.parent.mkdir(exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        token = path.read_text().strip()
        if len(token) < 20:
            raise RuntimeError('Invalid local companion token. Remove .local-demo/companion-token and restart.')
        return token
    token = secrets.token_urlsafe(32)
    with os.fdopen(fd, 'w') as file:
        file.write(token+'\n')
    return token


def authorized(expected, supplied):
    return bool(expected and isinstance(supplied,str) and hmac.compare_digest(expected.encode(),supplied.encode()))


def crop_frame(data):
    if not isinstance(data,dict) or not isinstance(data.get('frame'),str):
        raise ValueError('A captured tab frame is required.')
    viewport, region = data.get('viewport'), data.get('crop')
    if not isinstance(viewport,dict) or not isinstance(region,dict):
        raise ValueError('Viewport and street crop are required.')
    try:
        values = [viewport[k] for k in ('width','height')] + [region[k] for k in ('x','y','width','height')]
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in values):
            raise ValueError()
        vw,vh,x,y,w,h = values
        if min(vw,vh,w,h)<=0 or x<0 or y<0 or x+w>vw+.01 or y+h>vh+.01:
            raise ValueError()
    except (KeyError,ValueError):
        raise ValueError('Street crop is outside the captured viewport.') from None
    raw = base64.b64decode(data['frame'],validate=True)
    if len(raw)>30*1024*1024:
        raise ValueError('Captured frame exceeds 30 MB.')
    with Image.open(io.BytesIO(raw)) as frame:
        if frame.width*frame.height>40_000_000:
            raise ValueError('Captured frame exceeds 40 megapixels.')
        sx,sy=frame.width/vw,frame.height/vh
        if abs(sx/sy-1)>.03:
            raise ValueError('Capture and viewport dimensions differ. Capture again after resizing.')
        box=(round(x*sx),round(y*sy),round((x+w)*sx),round((y+h)*sy))
        if box[2]-box[0]<100 or box[3]-box[1]<100:
            raise ValueError('Street crop is too small.')
        scene = frame.crop(box).convert('RGB')
        return scene, {'crop_pixels':list(box),'image_size':list(scene.size)}


def predict_frame(predictor, data):
    """Validate every view before one fused inference; full tab frames are discarded."""
    if not isinstance(data, dict):
        raise ValueError('Captured views are required.')
    frames = data.get('frames', [data])
    if not isinstance(frames, list) or not 1 <= len(frames) <= 4:
        raise ValueError('Provide between one and four captured views.')
    if any(not isinstance(frame,dict) or not isinstance(frame.get('frame'),str) for frame in frames):
        raise ValueError('Every captured view needs encoded image pixels.')
    if sum(len(frame['frame']) for frame in frames) > 40*1024*1024:
        raise ValueError('Combined captured frames exceed 40 MB encoded.')
    scenes, captures = [], []
    try:
        for frame in frames:
            scene, capture = crop_frame(frame)
            scenes.append(scene); captures.append(capture)
            if not scene_readiness(scene)['ready']:
                raise ValueError('Street image is still loading or blank. Stopped before prediction or map input.')
        hashes = [hashlib.sha256(scene.tobytes()).hexdigest() for scene in scenes]
        if len(set(hashes)) != len(hashes):
            raise ValueError('Camera views did not change. Stopped before prediction or map input.')
        result = predictor.predict_views(scenes)
        result['capture'] = captures[0]
        result['captures'] = captures
        if len(scenes) > 1:
            result['view_previews'] = []
            for scene in scenes:
                with scene.copy() as preview:
                    preview.thumbnail((256,160))
                    payload = io.BytesIO(); preview.save(payload,format='JPEG',quality=75)
                    result['view_previews'].append('data:image/jpeg;base64,'+base64.b64encode(payload.getvalue()).decode())
        return result
    finally:
        for scene in scenes: scene.close()


def scene_readiness(scene):
    """Catch observed black loading frames, including frames with white arrows."""
    with scene.resize((128, 128)) as sample:
        pixels = sample.tobytes()
        black = sum(max(pixels[i:i+3]) <= 12 for i in range(0, len(pixels), 3)) / (128 * 128)
    return {'ready': black < 0.98, 'near_black_fraction': black}


def check_frame(data):
    """Check street pixels without running the model or retaining the screenshot."""
    scene, capture = crop_frame(data)
    try:
        return {**scene_readiness(scene), 'capture': capture}
    finally:
        scene.close()
