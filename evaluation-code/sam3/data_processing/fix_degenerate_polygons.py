#!/usr/bin/env python3
"""Replace zero-area polygons in a SAM3 COCO training file by their bounding-box rectangle.

A few real training polygons enclose no area (collinear or repeated points). SAM3's box
losses produce NaN for them, so each such annotation gets the rectangle
[x, y, x+w, y, x+w, y+h, x, y+h] of its bbox and area w*h. Other annotations are unchanged.
In the NavAble real training split this changes 8 annotations.

python fix_degenerate_polygons.py sam3_coco/real/train/_annotations.coco.json
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotation_file")
    a = ap.parse_args()

    with open(a.annotation_file) as f:
        coco = json.load(f)
    changed = []
    for ann in coco["annotations"]:
        if ann["area"] > 0:
            continue
        x, y, w, h = ann["bbox"]
        ann["segmentation"] = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        ann["area"] = w * h
        changed.append(ann["id"])
    with open(a.annotation_file, "w") as f:
        json.dump(coco, f)
    print(f"{len(changed)} annotations replaced: {changed}")


if __name__ == "__main__":
    main()
