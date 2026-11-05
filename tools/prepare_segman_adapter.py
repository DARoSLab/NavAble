"""Port only registry/import interfaces to MMSeg 1.x; keep forward code unchanged."""
from pathlib import Path
import ast
import hashlib
import json

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--segman-root', type=Path, required=True)
parser.add_argument('--out-dir', type=Path, default=Path('third_party/segman_compat'))
args=parser.parse_args()
src=args.segman_root.resolve()/'segmentation/mmseg/models'
dst=args.out_dir.resolve()
if dst.name != 'segman_compat': parser.error('--out-dir must end with segman_compat')
dst.mkdir(parents=True,exist_ok=True)
import shutil
for license_file in args.segman_root.glob('LICENSE*'):
    if license_file.is_file(): shutil.copyfile(license_file, dst / ('UPSTREAM_' + license_file.name))
(dst/'__init__.py').write_text('')
(dst/'decode_head.py').write_text('''from mmseg.models.decode_heads.decode_head import BaseDecodeHead as ModernBaseDecodeHead
class BaseDecodeHead(ModernBaseDecodeHead):
    def __init__(self, *args, feat_proj_dim=None, decoder_params=None, **kwargs):
        # Original MMSeg 0.30 base accepts/discards these via **kwargs.
        super().__init__(*args, **kwargs)
''')
record={}
for filename,folder in [('segman_encoder.py','backbones'),('segman_decoder.py','decode_heads')]:
    original=(src/folder/filename).read_text();text=original
    replacements={
        'from mmcv.runner import load_state_dict':'from mmengine.runner import load_state_dict',
        'from mmcv.runner import load_checkpoint':'from mmengine.runner import load_checkpoint',
        'from mmseg.models.builder import BACKBONES':'from mmseg.registry import MODELS as BACKBONES',
        'from mmseg.utils import get_root_logger':'from mmengine.logging import MMLogger\ndef get_root_logger(): return MMLogger.get_current_instance()',
        'from mmseg.ops import resize':'from mmseg.models.utils import resize',
        'from ..builder import HEADS':'from mmseg.registry import MODELS as HEADS',
    }
    applied={old:new for old,new in replacements.items() if old in text}
    for old,new in applied.items():text=text.replace(old,new)
    (dst/filename).write_text(text)
    record[filename]=dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),adapted_sha256=hashlib.sha256(text.encode()).hexdigest(),replacements=applied)
triton=(src/'backbones/csm_triton.py').read_text()
assert ast.dump(ast.parse(triton))==ast.dump(ast.parse((src/'decode_heads/csm_triton.py').read_text()))
(dst/'csm_triton.py').write_text(triton)
(dst/'compatibility.json').write_text(json.dumps(record,indent=2)+'\n')
print('Created SegMAN import/registry adapter; model forward functions unchanged')
