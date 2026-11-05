# SAN (CLIP ViT-B/16)

SAN uses MMSegmentation with NavAble's custom dataset, metric, and query-filtering head. The public recipe names are `real`, `real_cur`, `real_syn`, and `real_cur_syn`. The combined recipe loads all three training sources. Synthetic-containing recipes repeat the real source six times, preserving the real-source weighting used by the existing SAN implementation.

## Setup and training

Use the [modern MMSeg environment](../../docs/installation.md#mmsegmentation-and-san). Download the [official COCO-Stuff initialization](https://download.openmmlab.com/mmsegmentation/v0.5/san/san-vit-b16_20230906-fd0a7684.pth) as `checkpoints/pretrained/san_coco.pth`.

```bash
python tools/train_mmseg.py --model san --recipe real_cur_syn \
  --mmseg-root third_party/mmsegmentation \
  --data-real data/real/mmseg_dataset \
  --data-cur data/curated/mmseg_dataset \
  --data-syn data/synthetic/mmseg_dataset \
  --init-checkpoint checkpoints/pretrained/san_coco.pth \
  --work-dir work_dirs/san-real-cur-syn
```

Run from the repository root. Configs are `configs/san_<recipe>.py`. The launcher preserves the custom head, CLIP vocabulary, augmentations, AdamW settings, and source repetition while resolving paths explicitly. It uses local logging without W&B. The portable launcher uses FP32 for SAN: the short FP16 check produced non-finite gradients, while FP32 avoids skipped optimizer updates. Add `--smoke-iters 2 --batch-size 2 --workers 0` for a bounded startup test.

| Recipe | Training sources | Iterations |
|---|---|---:|
| real | real | 6,000 |
| real_cur | real + curated | 30,000 |
| real_syn | real + synthetic | 180,000 |
| real_cur_syn | real + curated + synthetic | 324,000 |

These runnable release recipes are maintained separately from the published checkpoint artifacts. In particular, the combined-source SAN recipe is not claimed to exactly regenerate the previously published file. Use the [pinned checkpoint manifest](../../checkpoints.json) when evaluating released weights.

## Inference

```bash
python tools/evaluate.py --model san \
  --checkpoint checkpoints/navable_san-vit-b16_real-cur-syn.pth \
  --data-root data/real/mmseg_dataset --out-dir outputs/san-real-cur-syn \
  --save-masks --save-overlays 6
```

SAN has 11 foreground text classes and a background/no-object channel. Its native foreground IDs 0–10 and background channel 11 are remapped by the shared evaluator to checkpoint mask IDs 1–11 and background 0. Keep exported ground truth in checkpoint order. The custom head retains query threshold 0.1 and background floor 0.5.

For zero-shot inference, use the official checkpoint above plus `--zero-shot --mmseg-root third_party/mmsegmentation`. See [zero-shot protocols](../zero-shot/README.md) and [common evaluation](../README.md#common-inference-and-semantic-metrics).
