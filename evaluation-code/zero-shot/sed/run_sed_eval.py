"""Zero-shot SED evaluation on real_final/test using the paper's BLVMetric.

Mirrors rebuttal-stuff/cat-seg/tools/run_catseg_eval.py. SED is the same
detectron2/yacs lineage as CAT-Seg (identical requirements.txt, identical
eval.sh signature, same MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON vocabulary hook),
so the metric wiring is shared:

1. SED returns `output["sem_seg"]` as K x H x W **sigmoid probabilities**
   (sed_model.py: `outputs = outputs.sigmoid()` before `sem_seg_postprocess`),
   not logits. `BLVMetric` applies `softmax` internally, so we feed `log(p)`,
   giving `softmax(log p) = p / sum(p)` -- a proper normalised distribution
   with argmax unchanged. Feeding raw sigmoid values would flatten the
   distribution and silently break `segformer_conf_threshold=0.1`.

2. GT uses mmseg `reduce_zero_label` semantics to match `BLVDatasetV2Fg`.

Two SED-specific details:

* SED vendors a *modified* open_clip at `SED/open_clip/src` whose
  `encode_image()` accepts `dense=True`. Stock open_clip (pip 3.3.0, also in
  this env for CAT-Seg) does NOT, and would raise TypeError. We prepend the
  vendored path to sys.path so SED gets its fork without mutating the env.

* SED hardcodes `self.sliding_window = False` inside `forward()`, so unlike
  CAT-Seg there is no sliding-window option to set; we use repo defaults,
  matching its own eval.sh (which passes only POOLING_SIZES).

Usage:
    python run_sed_eval.py --variant base|large --vocab naive|withbg \
        --out-dir <dir> [--limit N]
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

NAVABLE_ROOT = Path(__file__).resolve().parents[3]
SED_DIR = Path(os.environ.get("NAVABLE_UPSTREAM_ROOT", NAVABLE_ROOT / "third_party/SED")).resolve()
BLV_ROOT = NAVABLE_ROOT / "evaluation-code/san"
# Vendored open_clip (dense=True support) must win over the pip install.
sys.path.insert(0, str(SED_DIR / "open_clip" / "src"))
sys.path.insert(0, str(SED_DIR))
sys.path.insert(0, str(BLV_ROOT))

from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import transforms as T  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402
from detectron2.utils.logger import setup_logger  # noqa: E402

from sed import add_sed_config  # noqa: E402,F401

from blv_pipeline.constants import BLV_V2_CLASSES_FG  # noqa: E402
from blv_pipeline.mmseg_plugins.evaluation.blv_metric import BLVMetric  # noqa: E402

NUM_FG = 11
IGNORE_INDEX = 255

VARIANTS = {
    "base": dict(config="configs/convnextB_768.yaml", weights="sed_convnext_base.pth"),
    "large": dict(config="configs/convnextL_768.yaml", weights="sed_convnext_large.pth"),
}
VOCABS = {"naive": "blv_classes_naive.json", "withbg": "blv_classes_with_bg.json"}


def build_sed(variant: str, class_json: Path, weights: Path):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_sed_config(cfg)
    cfg.merge_from_file(str(SED_DIR / VARIANTS[variant]["config"]))
    cfg.merge_from_list([
        "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", str(class_json),
        # Repo configs use CWD-relative paths; TRAIN_CLASS_JSON is still read
        # when the predictor is built. Does not affect test predictions.
        "MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON", str(SED_DIR / "datasets" / "coco.json"),
        # SED's own eval.sh passes only POOLING_SIZES (no SLIDING_WINDOW --
        # forward() hardcodes it off). Keep their protocol.
        "MODEL.SEM_SEG_HEAD.POOLING_SIZES", "[1,1]",
        "MODEL.WEIGHTS", str(weights),
        "MODEL.DEVICE", "cuda",
    ])
    cfg.freeze()

    model = build_model(cfg)
    model.eval()

    setup_logger(name="fvcore")
    setup_logger(name="detectron2")
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    # Independently verify the weights landed; a silent key mismatch would make
    # every metric below meaningless.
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
    cov = len(matched) / max(len(m_sd), 1)
    print(f"[ckpt] matched={len(matched)}/{len(m_sd)} ({cov:.1%})  "
          f"missing={len(missing)}  shape_mismatch={len(shape_mismatch)}")
    if shape_mismatch:
        print(f"[ckpt] shape mismatches (first 10): {shape_mismatch[:10]}")
    if missing:
        print(f"[ckpt] missing (first 15): {missing[:15]}")
    if cov < 0.90 or shape_mismatch:
        raise RuntimeError(
            f"Checkpoint did not load cleanly (coverage {cov:.1%}, "
            f"{len(shape_mismatch)} shape mismatches) -- refusing to report metrics."
        )
    return cfg, model


def load_gt_reduce_zero(path: Path) -> np.ndarray:
    """mmseg reduce_zero_label=True: 0 -> 255 ignore; 1..11 -> 0..10."""
    gt = np.array(Image.open(path)).astype(np.uint8).copy()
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
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.data_root = args.data_root.resolve()

    here = Path(__file__).resolve().parent.parent
    class_json = Path(__file__).resolve().parent.parent / "configs" / VOCABS[args.vocab]
    weights = args.weights.resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    os.chdir(SED_DIR)  # repo resolves some asset paths relative to CWD

    import open_clip
    print(f"open_clip from: {open_clip.__file__}")
    assert "SED/open_clip/src" in open_clip.__file__, (
        "SED requires its vendored open_clip (encode_image(dense=True)); "
        f"got {open_clip.__file__}"
    )

    prompts = json.loads(class_json.read_text())
    print(f"Variant       : {args.variant}")
    print(f"Vocabulary    : {args.vocab} ({len(prompts)} prompts)")
    print(f"  fg  [0:11]  : {prompts[:NUM_FG]}")
    print(f"  bg  [11:]   : {prompts[NUM_FG:] if len(prompts) > NUM_FG else '(none)'}")
    print(f"Weights       : {weights}")
    print(f"Output dir    : {out_dir}")

    cfg, model = build_sed(args.variant, class_json, weights)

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
        img = np.asarray(Image.open(img_dir / fname).convert("RGB"))
        height, width = img.shape[:2]

        aug_img = aug.get_transform(img).apply_image(img)
        img_t = torch.as_tensor(aug_img.astype("float32").transpose(2, 0, 1))

        out = model([{"image": img_t, "height": height, "width": width}])[0]
        probs = out["sem_seg"].float()  # K,H,W sigmoid probabilities

        if probs.shape[-2:] != (height, width):
            probs = F.interpolate(probs[None], size=(height, width),
                                  mode="bilinear", align_corners=False)[0]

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

        if (i + 1) % 200 == 0 or (i + 1) == len(files):
            el = time.time() - t0
            print(f"  [{i+1}/{len(files)}] {el:.1f}s  ({el/(i+1):.3f}s/img)", flush=True)

    results = metric.compute_metrics(metric.results)
    elapsed = time.time() - t0

    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("per_class")}, indent=2))
    print(f"Total {elapsed:.1f}s over {len(files)} images ({elapsed/len(files):.3f}s/img)")

    (out_dir / "run_info.json").write_text(json.dumps(dict(
        model="SED",
        variant=args.variant,
        vocab=args.vocab,
        num_prompts=len(prompts),
        prompts=prompts,
        weights=str(weights),
        config=VARIANTS[args.variant]["config"],
        sliding_window=False,
        pooling_sizes=[1, 1],
        fast_inference=False,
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
