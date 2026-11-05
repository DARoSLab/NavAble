#!/usr/bin/env python3
"""Download selected, revision-pinned NavAble weights and verify SHA-256 checksums."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', nargs='+', choices=['deeplabv3plus', 'encnet', 'mask2former', 'segformer', 'san', 'segman', 'sam3'])
    p.add_argument('--recipe', nargs='+', choices=['real', 'real_cur', 'real_syn', 'real_cur_syn'])
    p.add_argument('--pattern', default='*', help='Optional glob over published filenames')
    p.add_argument('--out-dir', type=Path, default=Path('checkpoints'))
    p.add_argument('--list', action='store_true', help='Show selection without downloading')
    p.add_argument('--verify-only', action='store_true', help='Verify files already present without network access')
    args = p.parse_args()
    manifest = json.loads((ROOT / 'checkpoints.json').read_text())
    rows = [r for r in manifest['checkpoints'] if
            (not args.model or r['model'] in args.model) and
            (not args.recipe or r['recipe'] in args.recipe) and fnmatch.fnmatchcase(r['filename'], args.pattern)]
    if not rows:
        p.error('No checkpoints match the selection')
    for row in rows:
        print(f"{row['filename']}  {row['bytes']/1e9:.2f} GB  sha256:{row['sha256']}")
    print(f"Total: {len(rows)} files, {sum(r['bytes'] for r in rows)/1e9:.2f} GB; revision {manifest['revision']}")
    if args.list:
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = args.out_dir / row['filename']
        if not path.is_file():
            if args.verify_only:
                raise FileNotFoundError(path)
            from huggingface_hub import hf_hub_download
            hf_hub_download(manifest['repo_id'], filename=row['filename'], repo_type=manifest['repo_type'],
                            revision=manifest['revision'], local_dir=args.out_dir)
        if path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            raise RuntimeError(f'Checksum mismatch: {path}. Move the damaged file aside and download it again.')
        print(f'Verified {path}', flush=True)


if __name__ == '__main__':
    main()
