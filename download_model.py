"""Download the versioned demo checkpoint and verify every file before installation."""
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / 'model_manifest.json').read_text())
    for asset in manifest['assets']:
        relative = Path(asset['destination'])
        if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] != 'artifacts':
            raise ValueError('Invalid model destination in manifest.')
        destination = ROOT / relative
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != asset['sha256']:
                raise FileExistsError(f'{relative} already exists with different contents. Preserve it before installing a different model.')
            print(f'Already verified: {relative}')
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                temporary = Path(output.name)
                signature = hashlib.sha256(); size = 0
                request = urllib.request.Request(asset['url'], headers={'User-Agent': 'geoguessr-ml-model-downloader'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    while chunk := response.read(1024*1024):
                        size += len(chunk)
                        if size > asset['size_bytes']:
                            raise ValueError('Model download exceeded expected size.')
                        signature.update(chunk); output.write(chunk)
            if size != asset['size_bytes'] or signature.hexdigest() != asset['sha256']:
                raise ValueError('Model download did not match its published checksum.')
            temporary.replace(destination); temporary = None
            print(f'Installed and verified: {relative}')
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(f"Ready: python predict.py --encoder {manifest.get('default_encoder', 'finetuned')}")


if __name__ == '__main__':
    main()
