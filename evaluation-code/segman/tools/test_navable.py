"""Test a SegMAN checkpoint on the NavAble real split.

Run from SegMAN/segmentation so that the SegMAN backbone and decoder are registered:

    cd SegMAN/segmentation
    python /path/to/NavAble/evaluation-code/segman/tools/test_navable.py \
        /path/to/NavAble/evaluation-code/segman/configs/segman_b_real.py segman_real.pth \
        --data-root /path/to/real/mmseg_dataset --split test --out-dir results/segman_real

Whole-image FP32 inference following the config's test pipeline: the image is rescaled
to fit 2048x512 (aspect ratio kept) and resized to a multiple of 32; logits are resized
to that input size and then to the original size (bilinear) before the argmax.
Metrics follow MMSegmentation (ignore label 255, NaN classes skipped in means);
fg_* means exclude background.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.cnn.utils import revert_sync_batchnorm
from mmcv.runner import load_checkpoint
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from mmseg.models import build_segmentor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import sufficient_statistics, summarize_counts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("--data-root", type=Path, required=True, help="MMSeg-format real dataset (img_dir/, ann_dir/)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--save-masks", action="store_true", help="write predicted label PNGs to <out-dir>/masks")
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.backbone.pretrained = None
    cfg.model.train_cfg = None
    model = build_segmentor(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
    model = revert_sync_batchnorm(model).cuda().eval()
    align_corners = cfg.model.decode_head.align_corners
    mean = np.array(cfg.img_norm_cfg["mean"], dtype=np.float32)
    std = np.array(cfg.img_norm_cfg["std"], dtype=np.float32)

    images = sorted((args.data_root / "img_dir" / args.split).glob("*.png"))
    assert images, f"no images in {args.data_root / 'img_dir' / args.split}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_masks:
        (args.out_dir / "masks").mkdir(exist_ok=True)

    totals = np.zeros((4, 12), dtype=np.int64)
    gt_manifest = hashlib.sha256()
    with torch.no_grad():
        for index, path in enumerate(images, 1):
            gt_path = args.data_root / "ann_dir" / args.split / path.name
            target = np.asarray(Image.open(gt_path))
            image = cv2.imread(str(path))
            original_size = image.shape[:2]
            assert target.shape == original_size, path.name
            resized = mmcv.imrescale(image, (2048, 512))
            h, w = resized.shape[:2]
            resized = mmcv.imresize(resized, (math.ceil(w / 32) * 32, math.ceil(h / 32) * 32), interpolation="bilinear")
            normalized = (resized[..., ::-1].astype(np.float32) - mean) / std
            tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0).cuda()

            logits = model.decode_head(model.extract_feat(tensor))
            logits = F.interpolate(logits, size=tensor.shape[-2:], mode="bilinear", align_corners=align_corners)
            logits = F.interpolate(logits, size=original_size, mode="bilinear", align_corners=align_corners)
            prediction = logits.argmax(1)[0].byte().cpu().numpy()

            if args.save_masks:
                Image.fromarray(prediction).save(args.out_dir / "masks" / path.name)
            totals += sufficient_statistics(prediction, target)
            gt_manifest.update(path.name.encode() + b"\0" + hashlib.sha256(gt_path.read_bytes()).digest())
            if index % 100 == 0 or index == len(images):
                print(f"{index}/{len(images)} images", flush=True)

    result = dict(checkpoint=str(args.checkpoint), split=args.split, images=len(images),
                  gt_manifest_sha256=gt_manifest.hexdigest(), **summarize_counts(totals))
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    for row in result["per_class"]:
        print(f"{row['Class']:18s} IoU {row['IoU']}")


if __name__ == "__main__":
    main()
