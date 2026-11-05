#!/usr/bin/env python3
"""Merge the training splits of several MMSeg-format sources into one folder (symlinks).

Training images and labels are linked as `<source>__<name>`; val/ and test/ link to the
real dataset's splits. Available metadata (public classes.json or legacy meta.json)
is copied from the real dataset without changing its label order.

python merge_mmseg_datasets.py --out data/segman/real_cur_syn --sources real cur syn \
    --real data/real/mmseg_dataset --cur data/curated/mmseg_dataset --syn data/synthetic/mmseg_dataset
"""
import argparse
import glob
import os
import shutil
from pathlib import Path


def link_train(out, sources, roots):
    for sub in ("img_dir", "ann_dir"):
        (Path(out) / sub / "train").mkdir(parents=True, exist_ok=True)
    n = 0
    for prefix in sources:
        d = roots[prefix]
        for ip in sorted(glob.glob(f"{d}/img_dir/train/*.png")):
            name = os.path.basename(ip)
            ap = f"{d}/ann_dir/train/{name}"
            if not os.path.exists(ap):
                continue
            for sub, src in (("img_dir", ip), ("ann_dir", ap)):
                link = Path(out) / sub / "train" / f"{prefix}__{name}"
                if not link.is_symlink():
                    os.symlink(os.path.realpath(src), link)
            n += 1
        print(f"  [{prefix}] linked")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", required=True, choices=["real", "cur", "syn"])
    ap.add_argument("--real", required=True)
    ap.add_argument("--cur")
    ap.add_argument("--syn")
    a = ap.parse_args()
    roots = {"real": a.real, "cur": a.cur, "syn": a.syn}
    for source in a.sources:
        assert roots[source], f"--{source} is required"

    n = link_train(a.out, a.sources, roots)
    for sub in ("img_dir", "ann_dir"):
        for split in ("val", "test"):
            link = Path(a.out) / sub / split
            if not (link.is_symlink() or link.exists()):
                os.symlink(os.path.realpath(f"{a.real}/{sub}/{split}"), link)
    for name in ("classes.json", "meta.json"):
        metadata = Path(a.real) / name
        if metadata.is_file():
            shutil.copy(metadata, Path(a.out) / name)
    print(f"done: {n} training images in {a.out}")


if __name__ == "__main__":
    main()
