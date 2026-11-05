#!/usr/bin/env python3
"""Merge SAM3 COCO training sets of several sources into one training mix.

Images are symlinked as `<source>__<file_name>` (the prefix is what the source-aware
query policy reads); image/annotation ids are renumbered in source order. valid/ and
test/ link to the real dataset's splits.

python merge_coco.py --out sam3_data/real_cur_syn --sources real cur syn \
    --real sam3_coco/real --cur sam3_coco/cur --syn sam3_coco/syn
"""
import argparse
import json
import os

CATS = [{"id": i, "name": n} for i, n in enumerate(
    ["background", "elevator", "elevator_button", "door_button", "crosswalk", "pedestrian_signal",
     "aps_button", "bus_stop", "bus_stop_sign", "handrail", "escalator", "turnstile"])]


def add(prefix, root, outimg, images, anns, ni, ai):
    with open(f"{root}/train/_annotations.coco.json") as f:
        coco = json.load(f)
    imgdir = f"{root}/train/images"
    remap = {}
    for im in coco["images"]:
        name = f"{prefix}__{im['file_name']}"
        link = f"{outimg}/{name}"
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(f"{imgdir}/{im['file_name']}"), link)
        remap[im["id"]] = ni
        images.append({"id": ni, "file_name": name, "width": im["width"], "height": im["height"]})
        ni += 1
    for a in coco["annotations"]:
        if a["image_id"] not in remap:
            continue
        anns.append({**a, "id": ai, "image_id": remap[a["image_id"]]})
        ai += 1
    print(f"  [{prefix}] +{len(remap)} images", flush=True)
    return ni, ai


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", required=True, choices=["real", "cur", "syn"])
    ap.add_argument("--real", required=True, help="real COCO dataset (train/, valid/, test/)")
    ap.add_argument("--cur", help="curated COCO dataset (train/)")
    ap.add_argument("--syn", help="synthetic COCO dataset (train/)")
    a = ap.parse_args()
    roots = {"real": a.real, "cur": a.cur, "syn": a.syn}

    outimg = f"{a.out}/train/images"
    os.makedirs(outimg, exist_ok=True)
    images, anns = [], []
    ni = ai = 1
    for source in a.sources:
        assert roots[source], f"--{source} is required"
        ni, ai = add(source, roots[source], outimg, images, anns, ni, ai)
    with open(f"{a.out}/train/_annotations.coco.json", "w") as f:
        json.dump({"images": images, "annotations": anns, "categories": CATS}, f)
    for split in ("valid", "test"):
        link = f"{a.out}/{split}"
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(f"{a.real}/{split}"), link)
    print(f"DONE {a.out}: train images={len(images)} annotations={len(anns)}", flush=True)


if __name__ == "__main__":
    main()
