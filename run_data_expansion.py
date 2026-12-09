"""Wait for the reviewed selection, then collect at most 2,000 new locations.

python run_data_expansion.py --wait-for-plan
Writes progress to .local-demo/expansion/job.json and collection.log.
Does not start training or change the active demo checkpoint.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT / '.local-demo/expansion'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-plan', action='store_true')
    args = parser.parse_args()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    plan = DIRECTORY / 'selection.json'
    status = DIRECTORY / 'job.json'
    lock = DIRECTORY / 'job.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise SystemExit('An expansion job lock already exists. Check the running job before starting another.')
    os.close(fd)
    def update(state, **details):
        temporary = status.with_suffix('.tmp')
        temporary.write_text(json.dumps({'state':state, 'pid':os.getpid(), **details}, indent=2))
        temporary.replace(status)
        print(state, flush=True)
    try:
        if not plan.exists() and not args.wait_for_plan:
            raise ValueError('Run plan_expansion.py first, or use --wait-for-plan.')
        update('waiting_for_selection_plan')
        deadline = time.monotonic() + 3*3600
        while not plan.exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Metadata planning did not finish within three hours. No images downloaded.')
            time.sleep(5)
        from collect_full import load_selection_plan
        selection = load_selection_plan(plan)
        if not 0 < len(selection['selected']) <= 2000:
            raise ValueError('This job accepts a plan of at most 2,000 new locations.')
        update('downloading', planned=len(selection['selected']))
        with (DIRECTORY / 'collection.log').open('a') as log:
            command = [sys.executable, '-u', str(ROOT/'collect_full.py'), '--selection-plan', str(plan), '--max-new', '2000']
            collector = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update('downloading', planned=len(selection['selected']), collector_pid=collector.pid)
            returncode = collector.wait()
        if returncode:
            raise RuntimeError(f'Collector exited with code {returncode}; completed images remain saved. Inspect collection.log.')
        manifest = {json.loads(line)['panoid'] for line in (ROOT/'data/world_sample/manifest.jsonl').read_text().splitlines()}
        missing = [r for r in selection['selected'] if r['panoid'] not in manifest]
        if missing:
            raise RuntimeError(f'{len(missing)} planned downloads are still missing. Resume this same job after inspecting the log.')
        update('download_complete', planned=len(selection['selected']), training_started=False)
    except BaseException as error:
        update('stopped', error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__': main()
