# SAM3

Full fine-tuning, source-aware queries for partially annotated data, and FP32 semantic inference. The four recipes are `real`, `real_cur`, `real_syn`, and `real_cur_syn`.

## Installation

Use a dedicated environment and the pinned upstream code:

```bash
git clone https://github.com/facebookresearch/sam3.git third_party/sam3
git -C third_party/sam3 checkout bfbed072a07a6a52c8d5fdc75a7a186251a835b1
git -C third_party/sam3 apply ../../evaluation-code/sam3/patches/sam3_navable.patch
pip install -e 'third_party/sam3[train]'
```

Follow the pinned upstream requirements for your GPU/CUDA environment. Release smoke tests use Python 3.12, PyTorch 2.11.0/CUDA 12.8, Hydra 1.3.2, and OmegaConf 2.3.0. The patch guards degenerate box overlaps, non-finite matcher costs, mixed decoder dtypes, and the training ViT MLP. It must be applied before training. Official initialization weights are available at [facebook/sam3](https://huggingface.co/facebook/sam3), subject to its access terms.

## Data

SAM3 needs COCO polygon annotations. Starting with the [exported MMSeg datasets](../../docs/data.md):

```bash
for split in train val test; do
  python evaluation-code/sam3/data_processing/build_coco_from_mmseg.py \
    --mmseg data/real/mmseg_dataset --out data/sam3_coco/real --split "$split" --workers 4
done
mv data/sam3_coco/real/val data/sam3_coco/real/valid
python evaluation-code/sam3/data_processing/build_coco_from_mmseg.py \
  --mmseg data/curated/mmseg_dataset --out data/sam3_coco/cur --workers 4
python evaluation-code/sam3/data_processing/build_coco_from_mmseg.py \
  --mmseg data/synthetic/mmseg_dataset --out data/sam3_coco/syn --workers 4

python evaluation-code/sam3/data_processing/merge_coco.py \
  --out data/sam3/real_cur_syn --sources real cur syn \
  --real data/sam3_coco/real --cur data/sam3_coco/cur --syn data/sam3_coco/syn
```

Use `--sources real cur` or `--sources real syn` and a matching output folder for the other mixes. Real-only training can read `data/sam3_coco/real` directly. The merge tool prefixes filenames with `real__`, `cur__`, or `syn__`. Preserve those prefixes: mixed-source training queries all classes on dense real images, but only annotated classes plus the background prompt on curated/synthetic images. Otherwise unlabelled objects would be learned as absent.

Mask-to-polygon conversion retains external contours of at least 16 pixels, simplifies them, and skips images with no surviving annotation. It does not recover holes or original annotation boundaries exactly. Use the original COCO path in [raw data processing](../data_processing/README.md) when those annotations are available.

## Train and smoke-test

```bash
torchrun --standalone --nproc_per_node=4 evaluation-code/sam3/train.py \
  evaluation-code/sam3/configs/real_cur_syn.yaml \
  --data-root data/sam3/real_cur_syn --sam3-checkpoint checkpoints/pretrained/sam3.pt \
  --output-dir work_dirs/sam3-real-cur-syn
```

The trainer uses a 32-image optimizer step, divided into single-image micro-batches; the GPU count must divide 32. The existing recipe runs 20 epochs, BF16 autocast, FP32 focal loss, finite-gradient clipping at norm 1, and source-aware text queries. Learning rates are 8e-5 for the transformer, 2.5e-5 for the vision backbone, and 5e-6 for the language backbone; weight decay is 0.1 with bias/LayerNorm exceptions. Validation and checkpoint handling remain in `navable_sam3/trainer.py`.

For **one optimizer step**, use `--nproc_per_node=1` and append `--smoke-steps 1`. This retains 32 single-image micro-batches, disables validation/checkpoint writes, and requires at least 32 training images. `--dry-run` resolves the configuration without constructing the trainer. Smoke output belongs in a separate work directory.

## Inference

```bash
python tools/evaluate.py --model sam3 \
  --checkpoint 'checkpoints/navable_sam3-real+cur+syn.pth' \
  --data-root data/real/mmseg_dataset --out-dir outputs/sam3-real-cur-syn \
  --save-masks --save-overlays 6
```

Inference uses FP32 with the supplied unfused MLP patch, resolution 1008, confidence >0.5, and mask probability >0.5. Overlapping fine-tuned masks are resolved by highest confidence × mask probability. Zero-shot uses official weights, `--zero-shot`, confidence 0.25, and maximum-confidence overlap resolution. These choices are intentionally distinct and recorded in the run configuration. See [zero-shot protocols](../zero-shot/README.md).

[Hugging Face checkpoints](../../docs/checkpoints.md) are complete files; they do not need joining. The native `test.py` is retained for historical results. Upstream code revisions and polygon rasterization can change scores slightly, so record both when comparing with the paper.

### Original camera-ready evaluator

The native camera-ready evaluator is retained unchanged. From the NavAble root, in the SAM3 environment:

```bash
python evaluation-code/sam3/test.py \
  --checkpoint checkpoints/navable_sam3-real.pth \
  --data-root data/real/mmseg_dataset --split test \
  --out-dir outputs/sam3-native-real --save-masks
```

Its foreground means skip undefined class scores, whereas the common evaluator uses an explicit foreground class list. Preserve that distinction when comparing metrics. The native script processes the whole supplied split and has no `--limit`; use the common evaluator for bounded smoke tests. See the [camera-ready source audit](../../docs/release-notes.md#camera-ready-source-audit).
