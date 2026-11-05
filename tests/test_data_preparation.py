"""Regression for mixing public Hugging Face exports with legacy MMSeg data."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('metadata_name', ['classes.json', 'meta.json'])
def test_segman_merge_preserves_export_metadata_and_real_eval_splits(tmp_path, metadata_name):
    for source, splits in [('real', ['train', 'val', 'test']), ('cur', ['train'])]:
        for split in splits:
            for kind in ['img_dir', 'ann_dir']:
                directory = tmp_path / source / kind / split
                directory.mkdir(parents=True)
                Image.new('L', (2, 2), 1).save(directory / 'same-name.png')
    metadata = dict(label_order='checkpoint', classes=['background', 'elevator'])
    (tmp_path / 'real' / metadata_name).write_text(json.dumps(metadata))
    output = tmp_path / 'merged'
    subprocess.run([
        sys.executable, str(ROOT / 'evaluation-code/segman/tools/merge_mmseg_datasets.py'),
        '--out', str(output), '--sources', 'real', 'cur',
        '--real', str(tmp_path / 'real'), '--cur', str(tmp_path / 'cur'),
    ], check=True, capture_output=True, text=True)
    assert sorted(p.name for p in (output / 'img_dir/train').iterdir()) == [
        'cur__same-name.png', 'real__same-name.png']
    for kind in ['img_dir', 'ann_dir']:
        for split in ['val', 'test']:
            assert (output / kind / split).resolve() == (tmp_path / 'real' / kind / split).resolve()
    assert json.loads((output / metadata_name).read_text()) == metadata
