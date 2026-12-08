"""Token-protected browser-companion protocol. Full tab frames remain in memory.

Only the validated street crop is passed to the image model. Browser screenshot
pixels, not page metadata, determine the country. No game answer APIs are used.
"""
import base64
import hmac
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


def predict_frame(predictor, data):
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
        with frame.crop(box).convert('RGB') as scene:
            result=predictor.predict_views([scene])
            result['capture']={'crop_pixels':list(box),'image_size':list(scene.size)}
            return result
