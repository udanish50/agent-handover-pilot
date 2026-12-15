"""Fetch public, revision-pinned sources with byte-level integrity checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get('PILOT_HOME', ROOT / '.cache'))
LOCK = ROOT / 'sources.json'


def fetch(item):
    path = HOME / item['path']
    path.parent.mkdir(exist_ok=True, parents=True)
    sha = item['sha256']

    def digest(p):
        obj = hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                obj.update(block)
        return obj.hexdigest()

    if not path.exists() or digest(path) != sha:
        tmp = path.with_suffix(path.suffix + '.part')
        subprocess.run(['curl', '-fLsS', '--retry', '4', '--connect-timeout', '30',
                        item['url'], '-o', str(tmp)], check=True)
        if digest(tmp) != sha:
            raise ValueError(f'Checksum mismatch for {path.name}')
        tmp.replace(path)
    print('Verified', item['path'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', nargs='+', choices=['data', 'qwen', 'gemma'])
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text())
    files = [item for group in args.groups for item in lock[group]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, files))
