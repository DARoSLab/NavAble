import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_has_every_model_recipe_once():
    manifest = json.loads((ROOT / 'checkpoints.json').read_text())
    assert re.fullmatch('[a-f0-9]{40}', manifest['revision'])
    rows = manifest['checkpoints']
    assert len(rows) == 28
    models = ['deeplabv3plus', 'encnet', 'mask2former', 'segformer', 'san', 'segman', 'sam3']
    recipes = ['real', 'real_cur', 'real_syn', 'real_cur_syn']
    assert {(r['model'], r['recipe']) for r in rows} == {(m, r) for m in models for r in recipes}
    for row in rows:
        assert re.fullmatch('[a-f0-9]{64}', row['sha256'])
        assert row['bytes'] > 0
        assert '/' not in row['filename']
