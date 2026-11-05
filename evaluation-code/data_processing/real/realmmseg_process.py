#!/usr/bin/env python3
"""
COCO dataset from realsamdata_generate.py -> MMSeg dataset (label PNGs).
Polygons are filled in annotation order; a later annotation overwrites an earlier one.

python realmmseg_process.py \
  --sam-root sam_dataset \
  --out-root mmseg_dataset \
  --clean
"""
import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


# Fixed NavAble class ids
CLASS_NAME_TO_ID = {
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
TARGET_CATEGORIES = [
    {"id": cid, "name": name} for name, cid in sorted(CLASS_NAME_TO_ID.items(), key=lambda x: x[1])
]

BACKGROUND_ID = CLASS_NAME_TO_ID["background"]
IGNORE_LABEL = 255


def draw_polygon_mask(h: int, w: int, anns: List[dict]) -> np.ndarray:
    """
    Single-channel MMSeg label mask
    - pixel value = class_id
    - default = background(0)
    """
    mask = np.full((h, w), BACKGROUND_ID, dtype=np.uint8)

    for ann in anns:
        cid = ann.get("category_id")
        segs = ann.get("segmentation", [])
        if cid is None or not isinstance(segs, list):
            continue

        cid = int(cid)
        if cid < 0 or cid > 255:
            continue

        for seg in segs:
            if not isinstance(seg, list) or len(seg) < 6:
                continue
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2).astype(np.int32)
            if len(pts) < 3:
                continue
            cv2.fillPoly(mask, [pts], color=cid)

    return mask


def build_split(
    sam_root: Path,
    out_root: Path,
    split: str,
) -> Tuple[int, int]:
    # Either file name is accepted
    ann_path = sam_root / split / "_annotations.coco.json"
    if not ann_path.exists():
        ann_path = sam_root / split / "annotations.json"

    img_root = sam_root / split / "images"

    if not ann_path.exists():
        print(f"[SKIP] {split}: no annotations file")
        return 0, 0

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    by_image: Dict[int, List[dict]] = {}
    for ann in annotations:
        img_id = ann.get("image_id")
        if img_id is None:
            continue
        by_image.setdefault(int(img_id), []).append(ann)

    out_img_dir = out_root / "img_dir" / split
    out_ann_dir = out_root / "ann_dir" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_ann_dir.mkdir(parents=True, exist_ok=True)

    split_stems: List[str] = []
    done_img = 0
    done_ann = 0

    for i, im in enumerate(images, 1):
        img_id = int(im["id"])
        file_name = im["file_name"]
        src = img_root / file_name
        if not src.exists():
            print(f"[MISS] {split} image: {src}")
            continue

        safe_name = file_name.replace("/", "__")
        stem = Path(safe_name).stem
        dst_img = out_img_dir / f"{stem}.png"
        dst_ann = out_ann_dir / f"{stem}.png"

        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[MISS] read fail: {src}")
            continue
        cv2.imwrite(str(dst_img), img)

        h = int(im.get("height", img.shape[0]))
        w = int(im.get("width", img.shape[1]))
        anns = by_image.get(img_id, [])

        mask = draw_polygon_mask(h, w, anns)
        cv2.imwrite(str(dst_ann), mask)

        split_stems.append(stem)
        done_img += 1
        done_ann += len(anns)
        print(f"[{split}] [{i}/{len(images)}] {stem} anns={len(anns)}")

    splits_dir = out_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    with (splits_dir / f"{split}.txt").open("w", encoding="utf-8") as f:
        for s in split_stems:
            f.write(s + "\n")

    return done_img, done_ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam-root", default="samdata_real")
    ap.add_argument("--out-root", default="mmseg_dataset_real")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    sam_root = Path(args.sam_root)
    out_root = Path(args.out_root)

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)

    total_img = 0
    total_ann = 0
    for split in ["train", "valid", "val", "test"]:
        n_img, n_ann = build_split(sam_root, out_root, split)
        total_img += n_img
        total_ann += n_ann

    # Keep both valid.txt and val.txt
    splits_dir = out_root / "splits"
    valid_txt = splits_dir / "valid.txt"
    val_txt = splits_dir / "val.txt"
    if valid_txt.exists() and not val_txt.exists():
        shutil.copy2(valid_txt, val_txt)
    if val_txt.exists() and not valid_txt.exists():
        shutil.copy2(val_txt, valid_txt)

    with (out_root / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": [c["name"] for c in TARGET_CATEGORIES],
                "class_name_to_id": CLASS_NAME_TO_ID,
                "categories": TARGET_CATEGORIES,
                "background_id": BACKGROUND_ID,
                "ignore_label": IGNORE_LABEL,
                "note": "ann_dir PNG pixel values are class_id; default background=0",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n=== Done ===")
    print(f"out_root: {out_root}")
    print(f"total_images: {total_img}")
    print(f"total_annotations: {total_ann}")
    print("structure:")
    print("- img_dir/train|valid|val|test (existing splits only)")
    print("- ann_dir/train|valid|val|test (existing splits only)")
    print("- splits/train.txt, valid.txt, val.txt, test.txt")
    print("- meta.json")


if __name__ == "__main__":
    main()
