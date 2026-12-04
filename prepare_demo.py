"""Build coarse country map anchors from training locations only; no images opened."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main():
    reference = ROOT / 'artifacts' / 'clip_small_updates_lr1e6_w1'
    split_path = reference / 'data_splits.json'
    saved = torch.load(reference / 'country_classifier.pt', map_location='cpu', weights_only=True)
    if saved['split_sha256'] != hashlib.sha256(split_path.read_bytes()).hexdigest():
        raise ValueError('Reference model and split do not match.')
    report = json.loads(split_path.read_text())
    groups = defaultdict(list)
    for row in report['splits']['train']:
        groups[row['country_code']].append(row)
    anchors = {}
    for code in saved['countries']:
        rows = groups[code]
        lat = torch.deg2rad(torch.tensor([r['latitude'] for r in rows], dtype=torch.float64))
        lon = torch.deg2rad(torch.tensor([r['longitude'] for r in rows], dtype=torch.float64))
        hav = torch.sin((lat[:, None]-lat[None, :])/2).square()
        hav += torch.cos(lat[:, None])*torch.cos(lat[None, :])*torch.sin((lon[:, None]-lon[None, :])/2).square()
        distance = 2 * torch.asin(hav.clamp(0, 1).sqrt())
        row = rows[int(distance.sum(1).argmin())]
        anchors[code] = {'latitude': row['latitude'], 'longitude': row['longitude'],
                         'method': 'training_location_medoid', 'training_locations': len(rows)}
    path = ROOT / 'artifacts' / 'country_anchors.json'
    path.write_text(json.dumps(anchors, indent=2))
    print(f'Prepared {len(anchors)} coarse country anchors. Validation and test locations were not used.')
    print('These are fallback map pins, not learned coordinate predictions. Country-size distance errors remain possible.')


if __name__ == '__main__':
    main()
