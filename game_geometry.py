"""Visible map calibration and projection; independent of any browser or game API."""
import math


def mercator(latitude, longitude):
    if not math.isfinite(latitude) or not math.isfinite(longitude) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError('Invalid map coordinates.')
    latitude = max(-85.05112878, min(85.05112878, latitude))
    return (longitude + 180) / 360, (1 - math.asinh(math.tan(math.radians(latitude))) / math.pi) / 2


def map_pixel(latitude, longitude, calibration):
    """Fit an unrotated Web Mercator world map to two visible landmark clicks."""
    a, b = calibration['landmarks']
    box = calibration['map']
    for landmark in (a,b):
        if not (box['x'] <= landmark['x'] <= box['x']+box['width']
                and box['y'] <= landmark['y'] <= box['y']+box['height']):
            raise ValueError('Calibration landmarks must be inside the selected map.')
    ax, ay = mercator(a['latitude'], a['longitude'])
    bx, by = mercator(b['latitude'], b['longitude'])
    if abs(bx-ax) < .05 or abs(by-ay) < .05:
        raise ValueError('Calibration landmarks must be far apart in both directions.')
    sy = (b['y']-a['y'])/(by-ay)
    # A Pacific-centered map shows Sydney to the LEFT of New York. Fit the
    # appropriate wrapped world copy instead of treating it as reversed input.
    scales = [(b['x']-a['x'])/(bx-ax+wrap) for wrap in (-1,0,1)]
    valid = [scale for scale in scales if scale > 0 and sy > 0 and .6 < scale/sy < 1.4]
    if not valid:
        raise ValueError('Map landmark calibration is inconsistent. Use the same unrotated world map.')
    sx = min(valid, key=lambda scale:abs(scale/sy-1))
    x, y = mercator(latitude, longitude)
    epsilon = 1e-7  # Allow floating-point roundoff at the antimeridian/map edges.
    candidates = [a['x'] + sx*(x-ax+wrap) for wrap in (-2,-1,0,1,2)]
    visible = [v for v in candidates if box['x']-epsilon <= v <= box['x']+box['width']+epsilon]
    px = min(visible, key=lambda v:abs(v-candidates[2])) if visible else candidates[2]
    py = a['y'] + sy*(y-ay)
    if not (box['x']-epsilon <= px <= box['x']+box['width']+epsilon and box['y']-epsilon <= py <= box['y']+box['height']+epsilon):
        raise ValueError('Predicted map point lies outside the calibrated visible map. Recalibrate at world zoom.')
    return max(box['x'], min(box['x']+box['width'], px)), max(box['y'], min(box['y']+box['height'], py))
