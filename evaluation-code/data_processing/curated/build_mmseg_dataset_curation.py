#!/usr/bin/env python3
"""
Build MMSeg dataset from YOLO segmentation dataset.

Expected input structure:
<yolo-root>/
  images/train|val|test/*
  labels/train|val|test/*.txt

Example:
python build_mmseg_dataset_curation.py \
  --src-root curation/YOLO_seg_dataset \
  --out-root curation/mmseg_dataset_yolo_splits \
  --clean
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np


CLASS_NAME_TO_ID: Dict[str, int] = {
    "background": 0,
    "elevator": 1,
    "elevator_button": 2,
    "door_button": 3,
    "crosswalk": 4,
    "pedestrian_signal": 5,
    "aps_button": 6,
    "bus_stop": 7,
    "bus_stop_sign": 8,
    "handrail": 9,
    "escalator": 10,
    "turnstile": 11,
}
ID_TO_CLASS_NAME = {v: k for k, v in CLASS_NAME_TO_ID.items()}
BACKGROUND_ID = 0
IGNORE_LABEL = 255


def ensure_dirs(out_root: Path):
    for split in ["train", "val", "test"]:
        (out_root / "img_dir" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "ann_dir" / split).mkdir(parents=True, exist_ok=True)
    (out_root / "splits").mkdir(parents=True, exist_ok=True)


def find_image_for_label(image_dir: Path, stem: str) -> Optional[Path]:
    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        cand = image_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    matches = sorted(image_dir.glob(f"{stem}.*"))
    return matches[0] if matches else None


def parse_yolo_seg_polygons(line: str, w: int, h: int) -> Optional[tuple[int, np.ndarray]]:
    parts = line.strip().split()
    if len(parts) < 7:
        return None

    try:
        cls_id = int(parts[0])
        coords = [float(x) for x in parts[1:]]
    except ValueError:
        return None

    if cls_id <= 0 or cls_id >= len(CLASS_NAME_TO_ID):
        return None
    if len(coords) < 6 or len(coords) % 2 != 0:
        return None

    poly: List[List[int]] = []
    for i in range(0, len(coords), 2):
        x = min(max(coords[i], 0.0), 1.0) * w
        y = min(max(coords[i + 1], 0.0), 1.0) * h
        x = int(round(min(max(x, 0.0), w - 1.0)))
        y = int(round(min(max(y, 0.0), h - 1.0)))
        poly.append([x, y])

    pts = np.array(poly, dtype=np.int32)
    if pts.shape[0] < 3:
        return None
    return cls_id, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True, help="YOLO segmentation dataset root")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()

    src_root = Path(args.src_root).expanduser()
    out_root = Path(args.out_root).expanduser()

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)

    ensure_dirs(out_root)

    image_counts = Counter()
    pixel_counts = Counter()
    split_names = {"train": [], "val": [], "test": []}

    for split in ["train", "val", "test"]:
        label_dir = src_root / "labels" / split
        image_dir = src_root / "images" / split
        if not label_dir.exists() or not image_dir.exists():
            print(f"[SKIP] missing split dir: {split}")
            continue

        label_files = sorted(label_dir.glob("*.txt"))
        print(f"[{split}] label files={len(label_files)}")

        for idx, label_path in enumerate(label_files, 1):
            image_path = find_image_for_label(image_dir, label_path.stem)
            if image_path is None:
                continue

            rgb = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if rgb is None:
                continue
            h, w = rgb.shape[:2]

            mask = np.full((h, w), BACKGROUND_ID, dtype=np.uint8)
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parsed = parse_yolo_seg_polygons(line, w, h)
                if parsed is None:
                    continue
                cls_id, pts = parsed
                cv2.fillPoly(mask, [pts], int(cls_id))

            out_img = out_root / "img_dir" / split / f"{label_path.stem}.png"
            out_ann = out_root / "ann_dir" / split / f"{label_path.stem}.png"
            cv2.imwrite(str(out_img), rgb)
            cv2.imwrite(str(out_ann), mask)

            split_names[split].append(label_path.stem)
            image_counts[split] += 1

            uniq, counts = np.unique(mask, return_counts=True)
            for cid, cnt in zip(uniq.tolist(), counts.tolist()):
                pixel_counts[int(cid)] += int(cnt)

            if idx % max(1, args.log_every) == 0 or idx == len(label_files):
                print(f"[{split}] [{idx}/{len(label_files)}] images={image_counts[split]}")

    for split in ["train", "val", "test"]:
        with (out_root / "splits" / f"{split}.txt").open("w", encoding="utf-8") as f:
            for name in split_names[split]:
                f.write(name + "\n")

    classes = [ID_TO_CLASS_NAME[cid] for cid in range(len(CLASS_NAME_TO_ID))]
    meta = {
        "classes": classes,
        "class_name_to_id": CLASS_NAME_TO_ID,
        "background_id": BACKGROUND_ID,
        "ignore_label": IGNORE_LABEL,
    }
    with (out_root / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== Done ===")
    print(f"out_root: {out_root}")
    print(
        f"split image counts: train={image_counts['train']} "
        f"val={image_counts['val']} test={image_counts['test']}"
    )
    print("pixel counts by class:")
    for cid in range(len(CLASS_NAME_TO_ID)):
        print(f"  {cid:2d} {ID_TO_CLASS_NAME[cid]}: {pixel_counts[cid]}")


if __name__ == "__main__":
    main()
