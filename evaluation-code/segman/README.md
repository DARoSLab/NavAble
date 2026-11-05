# SegMAN-B

The four configs in `configs/` retain the repository's SegMAN-B training implementation. Use SegMAN's own MMSeg 0.x environment for training; modern MMSeg 1.x is a separate environment.

## Installation

```bash
git clone https://github.com/yunxiangfu2001/SegMAN.git third_party/SegMAN
git -C third_party/SegMAN checkout 9ced66ab27f23b0dbc1b0a2fe0ba42e133c55ac8
```

Follow the [upstream setup](https://github.com/yunxiangfu2001/SegMAN/tree/9ced66ab27f23b0dbc1b0a2fe0ba42e133c55ac8) for MMSegmentation 0.30, MMCV 1.7.2, NATTEN, and selective-scan kernels. The existing recipe notes use Python 3.10 and PyTorch 2.1.2/CUDA 12.1. Download `SegMAN_Encoder_b.pth.tar` from the upstream model table into `third_party/SegMAN/segmentation/pretrained/`; this ImageNet-pretrained encoder is the training initialization.

## Prepare training sources

SegMAN reads one MMSeg folder per recipe. Merge with symlinks; validation/test are always the real splits:

```bash
python evaluation-code/segman/tools/merge_mmseg_datasets.py \
  --out data/segman/real_cur --sources real cur \
  --real data/real/mmseg_dataset --cur data/curated/mmseg_dataset
python evaluation-code/segman/tools/merge_mmseg_datasets.py \
  --out data/segman/real_syn --sources real syn \
  --real data/real/mmseg_dataset --syn data/synthetic/mmseg_dataset
python evaluation-code/segman/tools/merge_mmseg_datasets.py \
  --out data/segman/real_cur_syn --sources real cur syn \
  --real data/real/mmseg_dataset --cur data/curated/mmseg_dataset \
  --syn data/synthetic/mmseg_dataset
```

## Train

Set `NAVABLE_REPO` to this checkout's absolute path, then use the native upstream trainer:

```bash
export NAVABLE_REPO="$PWD"
cd third_party/SegMAN/segmentation
python tools/train.py "$NAVABLE_REPO/evaluation-code/segman/configs/segman_b_real_cur_syn.py" \
  --work-dir "$NAVABLE_REPO/work_dirs/segman-real-cur-syn" --seed 42 \
  --cfg-options data.train.data_root="$NAVABLE_REPO/data/segman/real_cur_syn" \
  data.val.data_root="$NAVABLE_REPO/data/real/mmseg_dataset" \
  data.test.data_root="$NAVABLE_REPO/data/real/mmseg_dataset"
```

Choose `segman_b_real.py`, `segman_b_real_cur.py`, `segman_b_real_syn.py`, or `segman_b_real_cur_syn.py`. For Real, point `data.train.data_root` at the real root. The default crop is 512, batch size 8, AdamW lr 6e-5, and decoder lr multiplier 10. Configs retain the original iteration budgets; if your exported source sizes differ, adjust the budget explicitly instead of assuming the same epoch coverage.

For a short training startup check, append `--no-validate` and these entries to `--cfg-options`: `runner.max_iters=2 data.samples_per_gpu=2 data.workers_per_gpu=0 checkpoint_config.interval=999999 checkpoint_config.save_last=False`. Use a separate work directory. This checks startup, not paper accuracy.

## Inference

From the NavAble root, in the original SegMAN environment:

```bash
python tools/evaluate.py --model segman --segman-root third_party/SegMAN \
  --checkpoint 'checkpoints/navable_segman-real+cur+syn.pth' \
  --data-root data/real/mmseg_dataset --out-dir outputs/segman-real-cur-syn \
  --save-masks --save-overlays 6
```

The common adapter retains whole-image FP32 preprocessing: fit within 2048×512, resize dimensions to multiples of 32, normalize, and resize logits to the original image before argmax. An optional [MMSeg 1.x inference adapter](../../docs/installation.md#segman) is available; it is not a replacement training implementation.

The original `tools/test_navable.py` is also retained for the native environment and its historical metric convention. See [shared metric definitions](../README.md#common-inference-and-semantic-metrics) and [checkpoints](../../docs/checkpoints.md).

### Original camera-ready evaluator

Both the native evaluator and its metric implementation are unchanged from the camera-ready implementation. Use the original SegMAN MMSeg 0.x environment. Starting from the NavAble root:

```bash
(
  NAVABLE_REPO="$PWD"
  cd third_party/SegMAN/segmentation
  python "$NAVABLE_REPO/evaluation-code/segman/tools/test_navable.py" \
    "$NAVABLE_REPO/evaluation-code/segman/configs/segman_b_real.py" \
    "$NAVABLE_REPO/checkpoints/navable_segman-real.pth" \
    --data-root "$NAVABLE_REPO/data/real/mmseg_dataset" --split test \
    --out-dir "$NAVABLE_REPO/outputs/segman-native-real" --save-masks
)
```

The native means skip undefined class scores; the common evaluator fixes an explicit foreground denominator. This native script evaluates the entire supplied split and has no `--limit`. Use the common evaluator for bounded smoke tests. See the [camera-ready source audit](../../docs/release-notes.md#camera-ready-source-audit).
