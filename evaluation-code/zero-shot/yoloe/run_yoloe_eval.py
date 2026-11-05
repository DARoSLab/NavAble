"""Zero-shot YOLOE evaluation on real_final/test using the paper's BLVMetric.

YOLOE differs from CAT-Seg / SED in one important way: it is an *instance*
segmenter (open-vocabulary detection + masks), not a semantic segmenter. It
emits a variable-length list of (binary mask, class id, confidence) per image
rather than a per-class score map. Converting that to something `BLVMetric` can
score requires an explicit, documented rasterisation rule.

Rasterisation rule
------------------
For each image we build a dense per-class score map

    score[c, y, x] = max(confidence of class-c detections covering (y, x)),
                     or 0 if no class-c detection covers it

then hand `log(score)` to `BLVMetric` exactly as we do for CAT-Seg and SED.
Because `BLVMetric` applies `softmax` internally, this yields

    softmax(log s)[c] = s[c] / sum_c' s[c']

i.e. overlapping detections are resolved in favour of the most confident class,
and argmax is preserved. Pixels covered by NO detection get an all-zero column,
which softmaxes to a uniform 1/11 = 0.0909 -- below the metric's
`segformer_conf_threshold=0.1` -- and are therefore assigned `ignore_index`.
That is the desired behaviour: unlike CAT-Seg/SED, YOLOE abstains natively, so
it needs no background vocabulary. This mirrors how the paper's SAN zero-shot
baseline abstains via its "no-object" query slot.

Consequence: the free parameter for YOLOE is the *detection confidence
threshold*, not the vocabulary. We therefore sweep `conf` instead of naive/bg.

Everything downstream (metric, class order, prompts, turnstile exclusion) is
identical to the other rebuttal models.

Usage:
    python run_yoloe_eval.py --variant 11l|11m --conf 0.25 --out-dir <dir> [--limit N]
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
from PIL import Image

NAVABLE_ROOT = Path(__file__).resolve().parents[3]
YOLOE_DIR = Path(os.environ.get("NAVABLE_UPSTREAM_ROOT", NAVABLE_ROOT / "third_party/YOLOE")).resolve()
BLV_ROOT = NAVABLE_ROOT / "evaluation-code/san"
# ultralytics/nn/text_model.py does a top-level `import clip`. OpenAI's CLIP
# cannot be pip-installed here: its setup.py needs `pkg_resources`, which
# setuptools >= 81 no longer ships. It is a plain package though, so inject it
# on the path instead of installing (no env mutation, same trick as SED's
# vendored open_clip).
sys.path.insert(0, str(YOLOE_DIR / "third_party" / "CLIP"))
sys.path.insert(0, str(BLV_ROOT))

from blv_pipeline.constants import BLV_V2_CLASSES_FG  # noqa: E402
from blv_pipeline.mmseg_plugins.evaluation.blv_metric import BLVMetric  # noqa: E402

NUM_FG = 11
IGNORE_INDEX = 255

# Identical prompt strings to the paper's SAN zero-shot row and to the
# CAT-Seg / SED runs, in canonical BLV_V2_CLASSES_FG order.
PROMPTS = [
    "elevator", "elevator button", "door button", "crosswalk",
    "pedestrian signal", "accessible pedestrian signal button",
    "bus stop", "bus stop sign", "handrail", "escalator", "turnstile",
]

VARIANTS = {"11l": "yoloe-11l-seg.pt", "11m": "yoloe-11m-seg.pt"}


def load_gt_reduce_zero(path: Path) -> np.ndarray:
    """mmseg reduce_zero_label=True: 0 -> 255 ignore; 1..11 -> 0..10."""
    gt = np.array(Image.open(path)).astype(np.uint8).copy()
    gt[gt == 0] = 255
    gt = gt - 1
    gt[gt == 254] = 255
    return gt


def result_to_score_map(res, height: int, width: int) -> np.ndarray:
    """Instance results -> dense C x H x W max-confidence score map."""
    score = np.zeros((NUM_FG, height, width), dtype=np.float32)
    if res.masks is None or len(res.masks) == 0:
        return score
    masks = res.masks.data.cpu().numpy()             # N x h x w, binary
    cls = res.boxes.cls.cpu().numpy().astype(int)    # N
    conf = res.boxes.conf.cpu().numpy()              # N
    for m, c, s in zip(masks, cls, conf):
        if not (0 <= c < NUM_FG):
            continue
        if m.shape != (height, width):
            # retina_masks should already be native-res; guard anyway.
            m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(
                (width, height), Image.NEAREST)) > 127
        sel = m.astype(bool)
        np.maximum(score[c], np.where(sel, s, 0.0), out=score[c])
    return score


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--conf", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.data_root = args.data_root.resolve()

    here = Path(__file__).resolve().parent.parent
    weights = args.weights.resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # MobileCLIP is loaded CWD-relative ('mobileclip_blt.pt'), so run from the
    # repo root where download_weights.sh placed it.
    os.chdir(YOLOE_DIR)
    assert (YOLOE_DIR / "mobileclip_blt.pt").is_file(), \
        "mobileclip_blt.pt missing from YOLOE repo root (run download_weights.sh)"

    from ultralytics import YOLOE
    import ultralytics
    print(f"ultralytics fork: {ultralytics.__file__}")

    print(f"Variant   : {args.variant}  ({weights.name})")
    print(f"conf      : {args.conf}")
    print(f"Prompts   : {PROMPTS}")
    print(f"Output dir: {out_dir}")

    model = YOLOE(str(weights))
    model.to("cuda")
    model.set_classes(PROMPTS, model.get_text_pe(PROMPTS))

    # Verify the vocabulary actually took, in our canonical order.
    names = [model.names[i] for i in range(len(model.names))]
    print(f"[vocab] model.names = {names}")
    if names != PROMPTS:
        raise RuntimeError(f"class order mismatch:\n  got      {names}\n  expected {PROMPTS}")

    img_dir = args.data_root / "img_dir" / args.split
    ann_dir = args.data_root / "ann_dir" / args.split
    files = sorted(f for f in os.listdir(img_dir) if f.endswith((".png", ".jpg")))
    if args.limit:
        files = files[: args.limit]
    print(f"Images    : {len(files)}")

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

    n_det = 0
    t0 = time.time()
    for i, fname in enumerate(files):
        img = Image.open(img_dir / fname).convert("RGB")
        width, height = img.size

        res = model.predict(img, conf=args.conf, retina_masks=True, verbose=False)[0]
        if res.masks is not None:
            n_det += len(res.masks)

        score = result_to_score_map(res, height, width)
        seg_logits = torch.log(torch.from_numpy(score).clamp_min(1e-8))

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
            print(f"  [{i+1}/{len(files)}] {el:.1f}s ({el/(i+1):.3f}s/img)  dets so far={n_det}", flush=True)

    results = metric.compute_metrics(metric.results)
    elapsed = time.time() - t0

    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("per_class")}, indent=2))
    print(f"Total detections across {len(files)} images: {n_det} ({n_det/len(files):.2f}/img)")
    print(f"Total {elapsed:.1f}s ({elapsed/len(files):.3f}s/img)")

    (out_dir / "run_info.json").write_text(json.dumps(dict(
        model="YOLOE",
        variant=args.variant,
        weights=str(weights),
        conf_threshold=args.conf,
        retina_masks=True,
        prompts=PROMPTS,
        num_prompts=len(PROMPTS),
        num_images=len(files),
        total_detections=n_det,
        detections_per_image=round(n_det / len(files), 3),
        elapsed_sec=round(elapsed, 1),
        sec_per_image=round(elapsed / len(files), 4),
        rasterisation="per-class max detection confidence; log(score) -> BLVMetric softmax; "
                      "pixels with no detection fall below segformer_conf_threshold=0.1 -> ignore_index",
        metric=dict(
            num_classes=NUM_FG,
            excluded_class_indices=[10],
            mask_fg_conf_threshold=0.0,
            segformer_conf_threshold=0.1,
            ignore_index=IGNORE_INDEX,
            note="BLVMetric unmodified",
        ),
    ), indent=2))
    print(f"\nWrote {out_dir/'metrics.json'} and {out_dir/'run_info.json'}")


if __name__ == "__main__":
    main()
