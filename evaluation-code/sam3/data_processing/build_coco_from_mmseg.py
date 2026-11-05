#!/usr/bin/env python3
"""MMSeg label masks -> SAM3 COCO annotations (used for the curated and synthetic training images).

For every class present in a mask, each external contour with area >= 16 px and at least
3 points becomes one polygon annotation (simplified with approxPolyDP, epsilon 1 px).
Images without any remaining annotation are skipped. RGB images are symlinked.

python build_coco_from_mmseg.py --mmseg curation/mmseg_dataset --out sam3_coco/cur --split train
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

CATS = [{"id": i, "name": n} for i, n in enumerate(
    ["background", "elevator", "elevator_button", "door_button", "crosswalk", "pedestrian_signal",
     "aps_button", "bus_stop", "bus_stop_sign", "handrail", "escalator", "turnstile"])]


def one(args):
    maskp, imgp = args
    m = cv2.imread(maskp, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    if m.ndim == 3:
        m = m[:, :, 0]
    H, W = m.shape[:2]
    anns = []
    for c in np.unique(m):
        if c == 0 or c >= 12:
            continue
        cnts, _ = cv2.findContours((m == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < 16 or len(cnt) < 3:
                continue
            cnt = cv2.approxPolyDP(cnt, 1.0, True)
            if len(cnt) < 3:
                continue
            pts = cnt.reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(cnt)
            anns.append({"category_id": int(c), "segmentation": [pts.astype(float).flatten().tolist()],
                         "bbox": [float(x), float(y), float(w), float(h)], "area": float(cv2.contourArea(cnt)),
                         "iscrowd": 0})
    return (os.path.basename(imgp), W, H, imgp, anns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmseg", required=True, help="MMSeg dataset root (img_dir/, ann_dir/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    masks = sorted(glob.glob(f"{a.mmseg}/ann_dir/{a.split}/*.png"))
    tasks = []
    for mp in masks:
        ip = f"{a.mmseg}/img_dir/{a.split}/{os.path.basename(mp)}"
        if os.path.exists(ip):
            tasks.append((mp, ip))
    print(f"{len(tasks)} masks", flush=True)
    outimg = f"{a.out}/{a.split}/images"
    os.makedirs(outimg, exist_ok=True)
    with Pool(a.workers) as p:
        res = p.map(one, tasks, chunksize=64)

    images, annotations = [], []
    ii = ai = 1
    for r in res:
        if r is None:
            continue
        name, W, H, ip, anns = r
        if not anns:
            continue
        link = f"{outimg}/{name}"
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(ip), link)
        images.append({"id": ii, "file_name": name, "width": W, "height": H})
        for an in anns:
            annotations.append({"id": ai, "image_id": ii, **an})
            ai += 1
        ii += 1
    with open(f"{a.out}/{a.split}/_annotations.coco.json", "w") as f:
        json.dump({"images": images, "annotations": annotations, "categories": CATS}, f)
    print(f"DONE {a.out}/{a.split}: imgs={len(images)} anns={len(annotations)}", flush=True)


if __name__ == "__main__":
    main()
