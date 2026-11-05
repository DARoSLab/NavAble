"""Canonical labels, dataset-level pixel metrics, and portable checkpoint loading."""
from pathlib import Path
import hashlib
import pickle
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLASSES = (
    "background", "elevator", "elevator_button", "door_button", "crosswalk",
    "pedestrian_signal", "aps_button", "bus_stop", "bus_stop_sign", "handrail",
    "escalator", "revolving_door",
)
PROMPTS = (
    "elevator", "elevator button", "door button", "crosswalk", "pedestrian signal",
    "accessible pedestrian signal button", "bus stop", "bus stop sign", "handrail",
    "escalator", "turnstile",
)
PALETTE = np.array([
    [0, 0, 0], [30, 144, 255], [0, 255, 255], [255, 0, 255], [255, 165, 0],
    [186, 85, 211], [50, 205, 50], [220, 20, 60], [255, 255, 0], [255, 105, 180],
    [0, 191, 255], [124, 252, 0],
], dtype=np.uint8)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confusion_matrix(prediction, target):
    """Rows are GT, columns are predictions. Only GT label 255 is ignored."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape or target.ndim != 2:
        raise ValueError(f"Expected matching HxW masks: {prediction.shape}, {target.shape}")
    valid = target != 255
    if np.any((target[valid] < 0) | (target[valid] >= len(CLASSES))):
        raise ValueError("GT mask must contain checkpoint-order IDs 0..11 or ignore ID 255")
    if np.any((prediction < 0) | (prediction >= len(CLASSES))):
        raise ValueError("Prediction contains invalid class IDs")
    return np.bincount(
        target[valid].astype(np.int64) * len(CLASSES) + prediction[valid],
        minlength=len(CLASSES) ** 2,
    ).reshape(len(CLASSES), len(CLASSES))


def summarize(matrix, class_ids):
    """Metrics from pooled pixels, with an explicit, fixed foreground denominator."""
    matrix = np.asarray(matrix, dtype=np.int64)
    tp = matrix.diagonal()
    gt, pred = matrix.sum(1), matrix.sum(0)
    union = gt + pred - tp
    def ratio(num, den):
        return float(100 * num / den) if den else None
    rows = [dict(id=i, name=name, tp=int(tp[i]), fp=int(pred[i]-tp[i]),
                 fn=int(gt[i]-tp[i]), gt_pixels=int(gt[i]), predicted_pixels=int(pred[i]),
                 iou=ratio(tp[i], union[i]), precision=ratio(tp[i], pred[i]),
                 recall=ratio(tp[i], gt[i])) for i, name in enumerate(CLASSES)]
    if not class_ids or len(set(class_ids)) != len(class_ids):
        raise ValueError("Choose a nonempty list of distinct foreground class IDs")
    if any(i < 1 or i >= len(CLASSES) for i in class_ids):
        raise ValueError("Foreground class IDs must be in 1..11")
    # Fixed denominator: undefined precision (no prediction) contributes zero.
    # A zero-union IoU is left undefined and blocks a misleading aggregate mean.
    mean_iou = None if any(rows[i]['iou'] is None for i in class_ids) else float(
        np.mean([rows[i]['iou'] for i in class_ids]))
    fg = dict(iou=mean_iou,
              precision=float(np.mean([rows[i]['precision'] or 0.0 for i in class_ids])),
              recall=float(np.mean([rows[i]['recall'] or 0.0 for i in class_ids])))
    return dict(units="percent", foreground_class_ids=list(class_ids), foreground=fg,
                background_iou=rows[0]['iou'], per_class=rows,
                confusion_matrix=matrix.tolist())


class _UnusedTrainingObject:
    """Some released weights serialize training-only config functions as globals."""
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        pass


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split('.')[0] in ('torch', 'collections', 'builtins', '_codecs'):
            return super().find_class(module, name)
        return _UnusedTrainingObject


def read_checkpoint(path):
    """Read trusted release checkpoints without importing historical training paths.

    This is compatibility loading, not a sandbox. Verify downloads with the release
    manifest and do not load untrusted PyTorch checkpoints.
    """
    import torch
    module = types.ModuleType('navable_checkpoint_pickle')
    module.Unpickler = _CheckpointUnpickler
    module.load = pickle.load
    return torch.load(path, map_location='cpu', weights_only=False,
                      pickle_module=module, mmap=True)


def clear_pretraining(value):
    """Avoid fetching initialization weights when loading a complete checkpoint."""
    if isinstance(value, dict):
        for key, item in list(value.items()):
            if key == 'pretrained':
                value[key] = None
            elif key == 'init_cfg' and isinstance(item, dict) and item.get('type') == 'Pretrained':
                value[key] = None
            else:
                clear_pretraining(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            clear_pretraining(item)
