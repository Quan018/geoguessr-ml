"""Local-only rectangle picker for a frozen screenshot; never serves it externally."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import secrets
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent


def logical_region(selection, logical_size, pixel_size, *, minimum=100):
    """Validate screenshot-pixel selection and convert to logical display coordinates."""
    if not isinstance(selection, dict):
        raise ValueError('Draw a rectangle on the image first.')
    try:
        x, y, width, height = [float(selection[k]) for k in ('x','y','width','height')]
    except (KeyError, TypeError, ValueError):
        raise ValueError('Invalid rectangle.') from None
    pw, ph = pixel_size; lw, lh = logical_size
    if not all(math.isfinite(v) for v in (x,y,width,height)) or x < 0 or y < 0 or width <= 0 or height <= 0 or x+width > pw+.01 or y+height > ph+.01:
        raise ValueError('Keep the rectangle inside the screenshot.')
    region = {'x':x*lw/pw, 'y':y*lh/ph, 'width':width*lw/pw, 'height':height*lh/ph}
    if region['width'] < minimum or region['height'] < minimum:
        raise ValueError(f'Select an area at least {minimum} by {minimum} display points.')
    return region


def choose_region(image, logical_size, *, title=None, minimum=100, steps=None):
    buffer = io.BytesIO(); image.save(buffer, format='PNG'); png = buffer.getvalue()
    prefix = '/' + secrets.token_urlsafe(24) + '/'
    outcome = {}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload, content_type):
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.end_headers(); self.wfile.write(payload)

        def do_GET(self):
            if self.path == prefix:
                page = (ROOT/'web'/'capture_setup.html').read_text()
                if title:
                    import html
                    page = page.replace('Select the street scene', html.escape(title))
                    page = page.replace('Drag a rectangle on this frozen screenshot. Exclude the browser toolbar,\n        minimap, scores, and account controls. Either drag direction works.',
                                        'Drag around the requested area on this frozen screenshot. Either drag direction works.')
                self.reply(200,page.encode(),'text/html; charset=utf-8')
            elif self.path == prefix+'screen.png':
                self.reply(200,png,'image/png')
            elif self.path == prefix+'steps':
                self.reply(200,json.dumps(steps or []).encode(),'application/json')
            else:
                self.reply(404,b'Not found','text/plain')

        def do_POST(self):
            if self.path != prefix+'selection':
                self.reply(404,b'Not found','text/plain'); return
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 4096:
                    raise ValueError('Invalid selection length.')
                selection = json.loads(self.rfile.read(length))
                if isinstance(selection, dict) and selection.get('cancel') is True:
                    outcome['cancelled'] = True
                else:
                    # The existing validator enforces bounds; control buttons may be smaller than scenes.
                    if steps:
                        if not isinstance(selection,dict) or set(selection) != {s['key'] for s in steps}:
                            raise ValueError('Complete each setup area.')
                        outcome['region'] = {s['key']:logical_region(selection[s['key']],logical_size,image.size,minimum=s.get('minimum',10)) for s in steps}
                    else:
                        outcome['region'] = logical_region(selection,logical_size,image.size,minimum=minimum)
                self.reply(200,b'{"ok":true}','application/json')
                threading.Thread(target=server.shutdown,daemon=True).start()
            except (ValueError, TypeError) as error:
                self.reply(400,json.dumps({'error':str(error)}).encode(),'application/json')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    address = f'http://127.0.0.1:{server.server_port}{prefix}'
    print(title or 'Select the street scene',flush=True)
    print('A local picker is opening. Drag over the requested area, then select Save capture area.',flush=True)
    print(f'If the page does not open automatically: {address}',flush=True)
    try:
        webbrowser.open(address)
        server.serve_forever()
    finally:
        server.server_close()
    if outcome.get('cancelled') or 'region' not in outcome:
        raise RuntimeError('Capture selection cancelled. Previous calibration was preserved.')
    return outcome['region']
