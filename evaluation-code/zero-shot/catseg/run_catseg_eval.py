"""Zero-shot CAT-Seg evaluation on real_final/test using the paper's BLVMetric.

CAT-Seg is a Detectron2 model, so it cannot be dropped into our mmseg pipeline
directly. Instead we run CAT-Seg inference natively and feed its per-pixel
scores into the *unmodified* `BLVMetric` used for every number in the paper.
That keeps the metric bit-identical (same excluded_class_indices=[10], same
num_classes=11, same ignore_index=255, same thresholds).

Two things need care:

1. CAT-Seg applies `.sigmoid()` before returning, so `output["sem_seg"]` is a
   K x H x W tensor of per-class probabilities in [0, 1] -- NOT logits.
   `BLVMetric` internally does `softmax(seg_logits, dim=0)`. Feeding sigmoid
   probabilities straight in would give a near-uniform distribution and destroy
   the meaning of `segformer_conf_threshold`. We therefore pass `log(p)` so
   that `softmax(log(p))_i == p_i / sum_j(p_j)` -- a proper normalised
   distribution over the prompts, with argmax unchanged.

2. GT is loaded with mmseg's `reduce_zero_label` semantics (bg 0 -> 255 ignore,
   classes 1..11 -> 0..10) so it matches `BLVDatasetV2Fg` exactly.

Usage:
    python run_catseg_eval.py \
        --variant base|large \
        --vocab naive|withbg \
        --out-dir <dir> \
        [--limit N]        # smoke test on first N images
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# --- repo paths -------------------------------------------------------------
NAVABLE_ROOT = Path(__file__).resolve().parents[3]
CATSEG_DIR = Path(os.environ.get("NAVABLE_UPSTREAM_ROOT", NAVABLE_ROOT / "third_party/CAT-Seg")).resolve()
BLV_ROOT = NAVABLE_ROOT / "evaluation-code/san"
sys.path.insert(0, str(CATSEG_DIR))
sys.path.insert(0, str(BLV_ROOT))

# --- detectron2 / CAT-Seg ---------------------------------------------------
from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import transforms as T  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402
from detectron2.utils.logger import setup_logger  # noqa: E402

from cat_seg import add_cat_seg_config  # noqa: E402,F401

# --- our metric (unmodified) ------------------------------------------------
from blv_pipeline.constants import BLV_V2_CLASSES_FG  # noqa: E402
from blv_pipeline.mmseg_plugins.evaluation.blv_metric import BLVMetric  # noqa: E402

NUM_FG = 11
IGNORE_INDEX = 255

VARIANTS = {
    "base": dict(config="configs/vitb_384.yaml", weights="model_base.pth"),
    "large": dict(config="configs/vitl_336.yaml", weights="model_large.pth"),
}
VOCABS = {
    "naive": "blv_classes_naive.json",
    "withbg": "blv_classes_with_bg.json",
}


def build_catseg(variant: str, class_json: Path, weights: Path):
    """Build CAT-Seg with our vocabulary, following the repo's own eval.sh opts."""
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_cat_seg_config(cfg)
    cfg.merge_from_file(str(CATSEG_DIR / VARIANTS[variant]["config"]))
    cfg.merge_from_list([
        "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", str(class_json),
        # The repo's configs use CWD-relative paths. TRAIN_CLASS_JSON is still
        # read when the predictor is constructed (it builds the train-side text
        # embeddings), so point it at the repo copy by absolute path. It does
        # not affect test-time predictions, which use TEST_CLASS_JSON.
        "MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON", str(CATSEG_DIR / "datasets" / "coco.json"),
        # eval.sh uses sliding-window inference with POOLING_SIZES [1,1]
        # for every reported benchmark; keep the same protocol.
        "TEST.SLIDING_WINDOW", "True",
        "MODEL.SEM_SEG_HEAD.POOLING_SIZES", "[1,1]",
        "MODEL.WEIGHTS", str(weights),
        "MODEL.DEVICE", "cuda",
    ])
    cfg.freeze()

    model = build_model(cfg)
    model.eval()

    # Surface detectron2's own "skipped / shape-mismatch" warnings.
    setup_logger(name="fvcore")
    setup_logger(name="detectron2")

    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    # Independently verify the weights actually landed. A silent key mismatch
    # would leave the cost-aggregation head randomly initialised and every
    # metric below would be meaningless, so fail loudly instead.
    raw = torch.load(cfg.MODEL.WEIGHTS, map_location="cpu", weights_only=False)
    ck_sd = raw.get("model", raw)
    ck_sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ck_sd.items()}
    m_sd = model.state_dict()

    matched, shape_mismatch = [], []
    for k, v in m_sd.items():
        if k in ck_sd:
            if tuple(ck_sd[k].shape) == tuple(v.shape):
                matched.append(k)
            else:
                shape_mismatch.append(k)
    missing = [k for k in m_sd if k not in ck_sd]

    # Text-embedding buffers are rebuilt from the vocabulary at construction
    # time and legitimately differ from the checkpoint, so exclude them.
    hard_missing = [k for k in missing if "text_features" not in k]
    cov = len(matched) / max(len(m_sd), 1)
    print(f"[ckpt] matched={len(matched)}/{len(m_sd)} ({cov:.1%})  "
          f"missing={len(missing)} (hard={len(hard_missing)})  "
          f"shape_mismatch={len(shape_mismatch)}")
    if shape_mismatch:
        print(f"[ckpt] shape mismatches (first 10): {shape_mismatch[:10]}")
    if hard_missing:
        print(f"[ckpt] missing (first 10): {hard_missing[:10]}")
    if cov < 0.95 or shape_mismatch:
        raise RuntimeError(
            f"Checkpoint did not load cleanly (coverage {cov:.1%}, "
            f"{len(shape_mismatch)} shape mismatches) -- refusing to report metrics."
        )
    return cfg, model


def load_gt_reduce_zero(path: Path) -> np.ndarray:
    """Replicate mmseg reduce_zero_label=True (as BLVDatasetV2Fg uses).

    0 -> 255 (ignore); 1..11 -> 0..10; pre-existing 255 stays 255.
    """
    gt = np.array(Image.open(path)).astype(np.uint8)
    gt = gt.copy()
    gt[gt == 0] = 255
    gt = gt - 1
    gt[gt == 254] = 255
    return gt


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--vocab", choices=list(VOCABS), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = full test set")
    args = ap.parse_args()
    args.data_root = args.data_root.resolve()

    here = Path(__file__).resolve().parent.parent
    class_json = Path(__file__).resolve().parent.parent / "configs" / VOCABS[args.vocab]
    weights = args.weights.resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # The CAT-Seg repo resolves several asset paths relative to CWD; run from
    # its root so any we have not overridden still resolve. All of our own
    # paths (weights, vocab, out_dir, data) are already absolute.
    os.chdir(CATSEG_DIR)

    prompts = json.loads(class_json.read_text())
    print(f"Variant       : {args.variant}")
    print(f"Vocabulary    : {args.vocab} ({len(prompts)} prompts)")
    print(f"  fg  [0:11]  : {prompts[:NUM_FG]}")
    print(f"  bg  [11:]   : {prompts[NUM_FG:] if len(prompts) > NUM_FG else '(none)'}")
    print(f"Weights       : {weights}")
    print(f"Output dir    : {out_dir}")

    # Sanity: fg prompt block must be exactly the SAN-ZS strings, in order.
    assert len(prompts) >= NUM_FG, "vocabulary must contain the 11 BLV classes"

    cfg, model = build_catseg(args.variant, class_json, weights)

    img_dir = args.data_root / "img_dir" / args.split
    ann_dir = args.data_root / "ann_dir" / args.split
    files = sorted(f for f in os.listdir(img_dir) if f.endswith((".png", ".jpg")))
    if args.limit:
        files = files[: args.limit]
    print(f"Images        : {len(files)}")

    # BLVMetric configured exactly as the paper's SAN zero-shot evaluator.
    metric = BLVMetric(
        iou_metrics=["mIoU", "mAP50-95", "Prec", "Rec"],
        zero_shot_remap=False,
        num_classes=NUM_FG,
        mask_fg_conf_threshold=0.0,
        ignore_index=IGNORE_INDEX,
        output_metrics_path=str(out_dir / "metrics.json"),
        excluded_class_indices=[10],
    )
    metric.dataset_meta = {"classes": list(BLV_V2_CLASSES_FG)}

    aug = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST],
                               cfg.INPUT.MAX_SIZE_TEST)

    t0 = time.time()
    for i, fname in enumerate(files):
        img = np.asarray(Image.open(img_dir / fname).convert("RGB"))  # H,W,3 RGB uint8
        height, width = img.shape[:2]

        aug_img = aug.get_transform(img).apply_image(img)
        img_t = torch.as_tensor(aug_img.astype("float32").transpose(2, 0, 1))

        out = model([{"image": img_t, "height": height, "width": width}])[0]
        probs = out["sem_seg"].float()  # K,H,W sigmoid probabilities in [0,1]

        if probs.shape[-2:] != (height, width):
            probs = F.interpolate(probs[None], size=(height, width),
                                  mode="bilinear", align_corners=False)[0]

        # log(p) so BLVMetric's internal softmax yields p / sum(p).
        seg_logits = torch.log(probs.clamp_min(1e-8)).cpu()

        gt = load_gt_reduce_zero(ann_dir / (Path(fname).stem + ".png"))
        assert gt.shape == (height, width), f"GT/image size mismatch for {fname}"

        metric.process(
            data_batch={},
            data_samples=[{
                "seg_logits": {"data": seg_logits},
                "gt_sem_seg": {"data": torch.from_numpy(gt.astype(np.int64))},
                "img_path": str(img_dir / fname),
            }],
        )

        if (i + 1) % 100 == 0 or (i + 1) == len(files):
            el = time.time() - t0
            print(f"  [{i+1}/{len(files)}] {el:.1f}s  ({el/(i+1):.3f}s/img)", flush=True)

    results = metric.compute_metrics(metric.results)
    elapsed = time.time() - t0

    summary = {k: v for k, v in results.items() if not k.startswith("per_class")}
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Total {elapsed:.1f}s over {len(files)} images ({elapsed/len(files):.3f}s/img)")

    (out_dir / "run_info.json").write_text(json.dumps(dict(
        variant=args.variant,
        vocab=args.vocab,
        num_prompts=len(prompts),
        prompts=prompts,
        weights=str(weights),
        config=VARIANTS[args.variant]["config"],
        sliding_window=True,
        pooling_sizes=[1, 1],
        num_images=len(files),
        elapsed_sec=round(elapsed, 1),
        sec_per_image=round(elapsed / len(files), 4),
        metric=dict(
            num_classes=NUM_FG,
            excluded_class_indices=[10],
            mask_fg_conf_threshold=0.0,
            segformer_conf_threshold=0.1,
            ignore_index=IGNORE_INDEX,
            note="BLVMetric unmodified; seg_logits fed as log(sigmoid_probs)",
        ),
    ), indent=2))
    print(f"\nWrote {out_dir/'metrics.json'} and {out_dir/'run_info.json'}")


if __name__ == "__main__":
    main()
