"""Semantic-segmentation test of a fine-tuned SAM3 checkpoint on the NavAble real split.

    python test.py --checkpoint sam3_real_cur.pt --data-root data/real/mmseg_dataset \
        --split test --out-dir results/sam3_real_cur

Every image is prompted with the 11 foreground class names. Instances with confidence
> 0.5 are kept; a pixel takes the class of the instance with the highest
confidence x mask probability among those with mask probability > 0.5, and background
otherwise. Inference runs in FP32 (no autocast, no TF32). Metrics follow MMSegmentation
(ignore label 255, NaN classes skipped in means); fg_* means exclude background.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from navable_sam3.fp32_eval import install_fp32_mlp
from navable_sam3.semantic import (CLASSES, CONFIDENCE_THRESHOLD, MASK_THRESHOLD, merge_class_instances,
                                   sufficient_statistics, summarize_counts)


def load_model(checkpoint):
    from sam3.model_builder import build_sam3_image_model
    install_fp32_mlp()
    model = build_sam3_image_model(device="cpu", eval_mode=True, load_from_HF=False, checkpoint_path=None,
                                   enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    model.load_state_dict(state, strict=True)
    del state
    return model.cuda().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="MMSeg-format real dataset (img_dir/, ann_dir/)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--save-masks", action="store_true", help="write predicted label PNGs to <out-dir>/masks")
    args = parser.parse_args()

    images = sorted((args.data_root / "img_dir" / args.split).glob("*.png"))
    assert images, f"no images in {args.data_root / 'img_dir' / args.split}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_masks:
        (args.out_dir / "masks").mkdir(exist_ok=True)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model = load_model(args.checkpoint)
    from sam3.model.sam3_image_processor import Sam3Processor
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=CONFIDENCE_THRESHOLD)

    totals = np.zeros((4, len(CLASSES)), dtype=np.int64)
    gt_manifest = hashlib.sha256()
    start = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for index, path in enumerate(images, 1):
            with Image.open(path) as raw:
                image = raw.convert("RGB")
            gt_path = args.data_root / "ann_dir" / args.split / path.name
            target = np.asarray(Image.open(gt_path)).copy()
            assert target.shape == (image.height, image.width), path.name

            state = processor.set_image(image)
            semantic = torch.zeros(target.shape, dtype=torch.uint8, device="cuda")
            best_score = torch.zeros(target.shape, dtype=torch.float32, device="cuda")
            for class_id, prompt in enumerate(CLASSES[1:], 1):
                processor.reset_all_prompts(state)
                state = processor.set_text_prompt(prompt=prompt, state=state)
                # Sam3Processor's masks_logits already holds probabilities.
                merge_class_instances(semantic, best_score, state["masks_logits"], state["scores"], class_id)
            prediction = semantic.cpu().numpy()

            if args.save_masks:
                Image.fromarray(prediction).save(args.out_dir / "masks" / path.name)
            totals += sufficient_statistics(prediction, target)
            gt_manifest.update(path.name.encode() + b"\0" + hashlib.sha256(gt_path.read_bytes()).digest())
            processor.reset_all_prompts(state)
            if index % 50 == 0 or index == len(images):
                print(f"{index}/{len(images)} images, {time.monotonic() - start:.0f} s", flush=True)

    result = dict(checkpoint=str(args.checkpoint), split=args.split, images=len(images),
                  gt_manifest_sha256=gt_manifest.hexdigest(), **summarize_counts(totals))
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    for row in result["per_class"]:
        print(f"{row['Class']:18s} IoU {row['IoU']}")


if __name__ == "__main__":
    main()
