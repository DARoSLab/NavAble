# Zero-shot segmentation baselines

The release includes SAN, CAT-Seg-L, SED-L, YOLOE-11M, and SAM3. Use their official pretrained weights, not NavAble fine-tuned weights. Run each model family in its own environment/process.

## Upstream sources

| Model | Upstream repository | Pinned revision |
|---|---|---|
| SAN | [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | `b040e147adfa027bbc071b624bedf0ae84dfc922` |
| CAT-Seg | [cvlab-kaist/CAT-Seg](https://github.com/cvlab-kaist/CAT-Seg) | `6d3a188af95165147fe2f34a8237fa7d2633e784` |
| SED | [xb534/SED](https://github.com/xb534/SED) | `db20d93c0ec8b0ce7fae267a10f826dfc7da15f5` |
| YOLOE | [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe) | `40cd606cabdbe2b566d6f14a6b162c89206e9a1b` |
| SAM3 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | See [SAM3 setup](../sam3/README.md) |

Clone the chosen source into `third_party/<name>`, check out the revision above, and follow its installation instructions. CAT-Seg and SED require Detectron2; the native paper evaluators additionally import NavAble's MMSeg metric. The existing validation environment uses PyTorch 2.4.1/CUDA 12.1 and Detectron2 0.6.

SED requires its **vendored `open_clip`** (`SED/open_clip/src`), which implements dense image features. Its adapter prepends that directory automatically. YOLOE requires its repository's `ultralytics` fork and `mobileclip_blt.pt` in the upstream root; use its `download_weights.sh`/upstream checkpoint instructions. Do not substitute a current unrelated Ultralytics package for the pinned fork.

Official weight links and recorded SHA-256 hashes are in [checkpoints](../../docs/checkpoints.md#zero-shot-initialization-weights) and [zero_shot_checkpoints.json](zero_shot_checkpoints.json).

## Common semantic evaluation

Run these commands from the NavAble root after installing the appropriate environment. Replace the checkpoint path with the file you downloaded.

```bash
# SAN
python tools/evaluate.py --model san --zero-shot \
  --mmseg-root third_party/mmsegmentation --checkpoint checkpoints/pretrained/san_coco.pth \
  --data-root data/real/mmseg_dataset --out-dir outputs/san-zs

# CAT-Seg-L (+background vocabulary)
python tools/evaluate.py --model catseg --upstream-root third_party/CAT-Seg \
  --checkpoint checkpoints/pretrained/model_large.pth \
  --data-root data/real/mmseg_dataset --out-dir outputs/catseg-zs

# SED-L (+background vocabulary)
python tools/evaluate.py --model sed --upstream-root third_party/SED \
  --checkpoint checkpoints/pretrained/sed_convnext_large.pth \
  --data-root data/real/mmseg_dataset --out-dir outputs/sed-zs

# YOLOE-11M (confidence 0.05)
python tools/evaluate.py --model yoloe --upstream-root third_party/YOLOE \
  --checkpoint checkpoints/pretrained/yoloe-11m-seg.pt \
  --data-root data/real/mmseg_dataset --out-dir outputs/yoloe-zs

# SAM3 (confidence 0.25)
python tools/evaluate.py --model sam3 --zero-shot --checkpoint checkpoints/pretrained/sam3.pt \
  --data-root data/real/mmseg_dataset --out-dir outputs/sam3-zs
```

Add `--limit 2 --save-masks --save-overlays 2` for a short check. The default class-11 prompt is `turnstile`. The supplemental door evaluation instead uses `--door-prompt 'revolving door' --class-ids 11` on its separate held-out set. Fix prompts and thresholds before evaluating; do not select them on the test set.

CAT-Seg uses sliding-window inference; SED follows its native non-sliding setup. Both use the 35-entry foreground/background vocabulary in `configs/blv_classes_with_bg.json`, assigning background prompts to label 0. YOLOE and zero-shot SAM3 resolve overlapping masks by highest instance confidence; uncovered pixels are background. Fine-tuned SAM3 uses a different overlap rule, described in its guide.

## Native paper evaluators

`catseg/run_catseg_eval.py`, `sed/run_sed_eval.py`, and `yoloe/run_yoloe_eval.py` preserve the existing paper evaluation implementation, including the historical `BLVMetric` and its component-based AP. Their builders are also reused by the common evaluator. Paths are now explicit:

```bash
NAVABLE_UPSTREAM_ROOT="$PWD/third_party/CAT-Seg" \
python evaluation-code/zero-shot/catseg/run_catseg_eval.py \
  --variant large --vocab withbg --weights checkpoints/pretrained/model_large.pth \
  --data-root data/real/mmseg_dataset --out-dir outputs/catseg-native --limit 2
```

For SED use `sed/run_sed_eval.py --variant large --vocab withbg`; for YOLOE use `yoloe/run_yoloe_eval.py --variant 11m --conf 0.05`, with the corresponding upstream root and weights. Omit `--limit` for the full split.

**Keep the scoring protocol with the results.** These native scripts reduce label zero to ignore and use the original component-scoring metric. The common evaluator instead includes background false positives and fixes an explicit foreground denominator. Its semantic metrics and the native component AP are not interchangeable, and neither a smoke test nor a changed protocol establishes exact reproduction of the manuscript's zero-shot table.
