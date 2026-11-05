"""Load release configs without copying project modules into MMSegmentation."""
import ast
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MMSEG_MODELS = ROOT / 'evaluation-code' / 'deeplabv3-encnet-mask2former-segformer'
SAN = ROOT / 'evaluation-code' / 'san'


def parse_config(text):
    from mmengine.config import Config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py') as stream:
        stream.write(text)
        stream.flush()
        return Config.fromfile(stream.name, import_custom_modules=False)


def load_config(model, recipe, mmseg_root):
    """Resolve upstream base configs from an explicitly chosen MMSeg checkout."""
    if model == 'san':
        source = SAN / 'configs' / f'san_{recipe}.py'
    else:
        source = MMSEG_MODELS / 'configs' / recipe / f'{model}.py'
    text = source.read_text()
    lines = text.splitlines(keepends=True)
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_base_' for t in node.targets):
            bases = ast.literal_eval(node.value)
            resolved = [Path(mmseg_root).resolve() / 'configs' / model / Path(base).name for base in bases]
            for base in resolved:
                if not base.is_file():
                    raise FileNotFoundError(f'Missing upstream base config: {base}')
            lines[node.lineno-1:node.end_lineno] = [f'_base_ = {[str(p) for p in resolved]!r}\n']
            break
    cfg = parse_config(''.join(lines))
    cfg.pop('custom_imports', None)
    return cfg


def register_plugins(model):
    if model == 'san':
        sys.path.insert(0, str(SAN))
        import blv_pipeline.mmseg_plugins.datasets.blv_dataset  # noqa: F401
        import blv_pipeline.mmseg_plugins.evaluation.blv_metric  # noqa: F401
        import blv_pipeline.mmseg_plugins.decode_heads.blv_san_head  # noqa: F401
    else:
        # Keep the custom dataset and metric local to this project.
        sys.path.insert(0, str(MMSEG_MODELS))
        from mmseg.registry import DATASETS, METRICS
        if DATASETS.get('MyMMSegDataset') is None:
            import my_mmseg_dataset  # noqa: F401
        if METRICS.get('FgIoUMetric') is None:
            import fg_iou_metric  # noqa: F401
