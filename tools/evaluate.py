#!/usr/bin/env python3
"""Evaluate a checkpoint or predict masks for unlabelled images. No training runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=['deeplabv3plus', 'encnet', 'mask2former', 'segformer', 'san', 'segman', 'sam3', 'catseg', 'sed', 'yoloe'])
    p.add_argument('--checkpoint', type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--data-root', type=Path, help='MMSeg data with img_dir and ann_dir')
    inputs.add_argument('--images', type=Path, help='One image or a directory; inference without ground truth')
    p.add_argument('--split', default='test')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, help='Optional resolved model config; released MMSeg weights embed theirs')
    p.add_argument('--mmseg-root', type=Path, help='Upstream checkout, needed for SAN zero-shot')
    p.add_argument('--segman-root', type=Path)
    p.add_argument('--segman-adapter', type=Path, help='Optional segman_compat directory generated for MMSeg 1.x')
    p.add_argument('--upstream-root', type=Path, help='CAT-Seg, SED or YOLOE upstream checkout')
    p.add_argument('--zero-shot', action='store_true', help='Use official pretrained SAN/SAM3 weights and zero-shot thresholds')
    p.add_argument('--door-prompt', default='turnstile', help='Original prompt; use "revolving door" for the supplemental door protocol')
    p.add_argument('--confidence', type=float, help='SAM3/YOLOE confidence override; recorded in run.json')
    p.add_argument('--class-ids', nargs='+', type=int, default=list(range(1, 11)), help='Explicit FG denominator: default 1..10 for the original real test; use 11 for doors')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int, default=0, help='First N sorted images for a smoke test; 0 means all')
    p.add_argument('--save-masks', action='store_true')
    p.add_argument('--save-overlays', type=int, default=0, help='Save this many RGB/prediction overlays')
    args = p.parse_args()
    if args.limit < 0 or args.save_overlays < 0:
        p.error('Limits must be nonnegative')
    if len(set(args.class_ids)) != len(args.class_ids) or any(i < 1 or i > 11 for i in args.class_ids):
        p.error('--class-ids must be distinct foreground IDs in 1..11')
    if args.zero_shot and args.model not in ('san', 'sam3', 'catseg', 'sed', 'yoloe'):
        p.error('This closed-vocabulary model has no NavAble zero-shot protocol')
    if args.confidence is not None and (args.model not in ('sam3', 'yoloe') or not 0 <= args.confidence <= 1):
        p.error('--confidence must be in [0,1] and is only used by SAM3/YOLOE')
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if not args.checkpoint.is_file():
        p.error(f'Checkpoint not found: {args.checkpoint}')
    directory = args.data_root / 'img_dir' / args.split if args.data_root else args.images
    paths = [directory] if directory.is_file() else sorted(x for x in directory.glob('*') if x.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        p.error(f'No images in {directory}')
    if len({path.stem for path in paths}) != len(paths):
        p.error('Input image stems must be unique to avoid overwriting predictions')
    if args.data_root:
        for path in paths:
            target = args.data_root / 'ann_dir' / args.split / f'{path.stem}.png'
            if not target.is_file():
                p.error(f'Missing ground truth: {target}')
    if (args.out_dir / 'run.json').exists():
        p.error('Output already contains a run; choose a new --out-dir')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from PIL import Image
    from navable.common import CLASSES, PALETTE, confusion_matrix, sha256, summarize
    from navable.predictors import build_predictor
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    info.update(checkpoint_sha256=sha256(args.checkpoint), images=len(paths), completed=False,
                torch_version=torch.__version__, precision='FP32', classes=CLASSES)
    info['cuda_version'] = torch.version.cuda
    info['device_name'] = torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else args.device
    if args.model in ('sam3', 'yoloe'):
        default_confidence = 0.05 if args.model == 'yoloe' else (0.25 if args.zero_shot else 0.5)
        info['effective_confidence'] = args.confidence if args.confidence is not None else default_confidence
        info['overlap_rule'] = 'confidence_times_probability' if args.model == 'sam3' and not args.zero_shot else 'maximum_confidence'
    (args.out_dir / 'run.json').write_text(json.dumps(info, indent=2) + '\n')
    predict = build_predictor(args)
    totals = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    manifests = []
    start = time.monotonic()
    with torch.inference_mode():
        for index, path in enumerate(paths):
            pred = predict(path)
            record = dict(image=path.name, image_sha256=sha256(path))
            image = Image.open(path).convert('RGB')
            if pred.shape != (image.height, image.width):
                raise ValueError(f'Prediction size mismatch for {path}')
            if args.data_root:
                gt = args.data_root / 'ann_dir' / args.split / f'{path.stem}.png'
                totals += confusion_matrix(pred, np.asarray(Image.open(gt)))
                record['gt_sha256'] = sha256(gt)
            if args.save_masks or args.images:
                (args.out_dir / 'masks').mkdir(exist_ok=True)
                Image.fromarray(pred.astype(np.uint8)).save(args.out_dir / 'masks' / f'{path.stem}.png')
            if index < args.save_overlays:
                (args.out_dir / 'overlays').mkdir(exist_ok=True)
                rgb = np.asarray(image).copy()
                fg = pred != 0
                rgb[fg] = (0.6*rgb[fg] + 0.4*PALETTE[pred[fg]]).astype(np.uint8)
                Image.fromarray(rgb).save(args.out_dir / 'overlays' / f'{path.stem}.jpg')
            manifests.append(record)
            if index % 20 == 0 or index == len(paths)-1:
                print(f'{index+1}/{len(paths)} images, {time.monotonic()-start:.1f}s', flush=True)
    (args.out_dir / 'inputs.json').write_text(json.dumps(manifests, indent=2) + '\n')
    if args.data_root:
        metrics = summarize(totals, args.class_ids)
        metrics.update(images=len(paths), smoke_test=bool(args.limit))
        (args.out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
        with (args.out_dir / 'per_class.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics['per_class'][0]))
            writer.writeheader()
            writer.writerows(metrics['per_class'])
        print(json.dumps(metrics['foreground'], indent=2))
    info.update(completed=True, inference_seconds=time.monotonic()-start)
    (args.out_dir / 'run.json').write_text(json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    main()
