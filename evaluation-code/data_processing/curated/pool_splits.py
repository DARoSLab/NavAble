#!/usr/bin/env python3
"""Pool the curated YOLO train/val/test splits into one training split.

The curated images are used for training only; the real val/test splits are used for
model selection and evaluation. All images listed in <src-root>/splits/{train,val,test}.txt
(in that order) are shuffled with random.Random(seed); the first `--val-size` go to val,
the next `--test-size` to test and the rest to train.

python pool_splits.py \
  --src-root curation/mmseg_dataset_yolo_splits \
  --out-root curation/mmseg_dataset
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True, help="output of build_mmseg_dataset_curation.py")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-size", type=int, default=1)
    ap.add_argument("--test-size", type=int, default=1)
    ap.add_argument("--splits-only", action="store_true", help="write splits/*.txt only, copy no images")
    args = ap.parse_args()

    src, out = Path(args.src_root), Path(args.out_root)
    items = []
    for split in ("train", "val", "test"):
        stems = (src / "splits" / f"{split}.txt").read_text().split()
        items += [(split, stem) for stem in stems]

    random.Random(args.seed).shuffle(items)
    assigned = {
        "val": items[:args.val_size],
        "test": items[args.val_size:args.val_size + args.test_size],
        "train": items[args.val_size + args.test_size:],
    }

    (out / "splits").mkdir(parents=True, exist_ok=True)
    for split, entries in assigned.items():
        (out / "splits" / f"{split}.txt").write_text("".join(stem + "\n" for _, stem in entries))
        if args.splits_only:
            continue
        for sub in ("img_dir", "ann_dir"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
        for old_split, stem in entries:
            for sub in ("img_dir", "ann_dir"):
                shutil.copy2(src / sub / old_split / f"{stem}.png", out / sub / split / f"{stem}.png")
        print(f"{split}: {len(entries)}")
    if not args.splits_only and (src / "meta.json").exists():
        shutil.copy2(src / "meta.json", out / "meta.json")


if __name__ == "__main__":
    main()
