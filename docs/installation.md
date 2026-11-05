# Environments and upstream code

Use separate environments for the model families below. SegMAN's original MMSeg 0.x stack and the modern MMSeg 1.x stack are incompatible in one environment. No weights, datasets, or upstream source trees are vendored in this repository.

## MMSegmentation and SAN

The reference modern stack is Python 3.10, PyTorch 2.4.1/CUDA 12.1, MMCV 2.1.0, MMEngine 0.10.7, MMDetection 3.3.0, and MMSegmentation commit `b040e147adfa027bbc071b624bedf0ae84dfc922`.

```bash
conda create -n navable-mmseg python=3.10 pip -y
conda activate navable-mmseg
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r evaluation-code/requirements-mmseg.txt
mkdir -p third_party
git clone https://github.com/open-mmlab/mmsegmentation.git third_party/mmsegmentation
git -C third_party/mmsegmentation checkout b040e147adfa027bbc071b624bedf0ae84dfc922
```

Install **MMCV with compiled CUDA ops**, matched to your PyTorch/CUDA/GPU combination. `mmcv-lite` is insufficient for Mask2Former. If no matching wheel is available, build from source in a GPU development environment with CUDA 12.1 and a compatible C++ compiler:

```bash
MMCV_WITH_OPS=1 pip install -v --no-build-isolation --no-binary mmcv mmcv==2.1.0
pip install --no-deps -e third_party/mmsegmentation
git -C third_party/mmsegmentation apply \
  ../../evaluation-code/deeplabv3-encnet-mask2former-segformer/patches/mmseg_v1.2.2_navable.patch
python -c "import torch, mmcv, mmengine, mmseg; from mmcv.ops import MultiScaleDeformableAttention; print(torch.__version__, mmcv.__version__, mmseg.__version__)"
```

The patch fixes class-weight handling at ignored pixels. Dataset and metric registration are handled by the release launcher; no source files need to be copied into MMSeg. Apply the patch once to a clean checkout; `git apply --check` can check applicability before modifying it. Build CUDA extensions for the GPUs where you will run them, not only the GPU used to compile them.

A full NavAble checkpoint supplies inference weights, so the common evaluator disables redundant backbone downloads. Training requires an explicit pretrained checkpoint or `--from-scratch`. The original [MMSeg model configs](https://github.com/open-mmlab/mmsegmentation/tree/b040e147adfa027bbc071b624bedf0ae84dfc922/configs) provide ADE20K initialization links; SAN's COCO-Stuff initialization is in [checkpoints](checkpoints.md).

## SegMAN

Use the original upstream environment described in [the SegMAN guide](../evaluation-code/segman/README.md): MMSegmentation 0.30, MMCV 1.7.2, and SegMAN commit `9ced66ab27f23b0dbc1b0a2fe0ba42e133c55ac8`. Build its selective-scan and NATTEN kernels for the target GPU. Training uses the upstream `segmentation/tools/train.py`.

For inference in an already-working modern MMSeg environment, an optional import/registry adapter is supplied:

```bash
python tools/prepare_segman_adapter.py --segman-root third_party/SegMAN \
  --out-dir third_party/segman_compat
```

It writes upstream-derived code and a transformation/hash record outside versioned project code, preserves forward functions, and does not replace the original training implementation. With PyTorch 2.4.1/CUDA 12.1, the inference validation used NATTEN 0.17.3, timm 0.9.16, and einops 0.8.1. Add `--segman-adapter third_party/segman_compat` to the common evaluator only for this environment.

## SAM3

Follow [SAM3's component guide](../evaluation-code/sam3/README.md) and install its pinned upstream revision with the supplied patch. SAM3 requires its own environment and official pretrained weights from [facebook/sam3](https://huggingface.co/facebook/sam3). Follow the upstream access terms. The release's training launcher uses `torchrun`; its inference path uses FP32 and the supplied unfused ViT MLP fix.

## Other zero-shot models

[Zero-shot setup](../evaluation-code/zero-shot/README.md) lists pinned CAT-Seg, SED, and YOLOE sources and checkpoints. SED must use its vendored `open_clip` implementation. Run different model families as separate processes/environments to avoid import collisions.

## Synthetic generation and collection

The [asset pipeline](../NavAble%20Synthetic%20Data%20Generation/README.md) has its own CUDA/Conda installer. Initialize its two submodules with `git submodule update --init --recursive` before setup. Set `GEMINI_API_KEY` in the environment when using VLM validation; do not put credentials in config files.

The [collector](../navable_synth_data_collector/README.md) runs inside Isaac Sim 5.1's Python environment. Its CPU unit tests do not require Isaac Sim; actual rendering requires a working Isaac Sim installation and an RTX GPU.

## Cluster use

Inspect your cluster's current partitions, GPU types, and memory limits before requesting an allocation. Run training, inference, kernel builds, full data export, and rendering in scheduled jobs. Start with `--limit 2` or the bounded training smoke options before a larger run. The repository does not hardcode an institution, Slurm account, or GPU partition.
