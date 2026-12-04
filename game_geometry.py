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
    ax, ay = mercator(a['latitude'], a['longitude'])
    bx, by = mercator(b['latitude'], b['longitude'])
    if abs(bx-ax) < .05 or abs(by-ay) < .05:
        raise ValueError('Calibration landmarks must be far apart in both directions.')
    sx, sy = (b['x']-a['x'])/(bx-ax), (b['y']-a['y'])/(by-ay)
    if sx <= 0 or sy <= 0 or not .6 < sx/sy < 1.4:
        raise ValueError('Map landmark calibration is inconsistent. Use the same unrotated world map.')
    x, y = mercator(latitude, longitude)
    px, py = a['x'] + sx*(x-ax), a['y'] + sy*(y-ay)
    box = calibration['map']
    epsilon = 1e-7  # Allow floating-point roundoff at the antimeridian/map edges.
    if not (box['x']-epsilon <= px <= box['x']+box['width']+epsilon and box['y']-epsilon <= py <= box['y']+box['height']+epsilon):
        raise ValueError('Predicted map point lies outside the calibrated visible map. Recalibrate at world zoom.')
    return max(box['x'], min(box['x']+box['width'], px)), max(box['y'], min(box['y']+box['height'], py))
