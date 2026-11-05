# DeepLabv3+, EncNet, Mask2Former, and SegFormer

These are the repository's MMSegmentation recipes. Use the [shared launcher](../README.md) instead of copying configs and Python modules into an upstream checkout.

## Setup and training

Follow [installation](../../docs/installation.md#mmsegmentation-and-san), including the ignored-label loss patch. It is needed when class weights and label 255 occur together.

```bash
python tools/train_mmseg.py --model segformer --recipe real \
  --mmseg-root third_party/mmsegmentation \
  --data-real data/real/mmseg_dataset \
  --init-checkpoint checkpoints/pretrained/segformer_ade20k.pth \
  --work-dir work_dirs/segformer-real
```

Commands run from the NavAble repository root. For `real_cur`, `real_syn`, or `real_cur_syn`, add `--data-cur` and/or `--data-syn` as appropriate. Configs live in `configs/<recipe>/<model>.py`; upstream `_base_` paths are resolved by the launcher. All models use 12 output classes, background weight 0.1, and foreground weights 1.0. Image suffixes are `.png`, matching the public exporter. Validation/test use the real root only.

| Model | Backbone | Crop | Optimizer | Base learning rate |
|---|---|---:|---|---:|
| DeepLabv3+ | ResNet-101-d8 | 512 | SGD | 0.005 |
| EncNet | ResNet-101-d8 | 512 | SGD | 0.005 |
| SegFormer | MiT-B5 | 640 | AdamW | 0.00001 |
| Mask2Former | Swin-L | 640 | AdamW | See selected config |

The checked-in configs are the source of truth for the released training schedules; some differ from the manuscript's summarized budgets. In particular the combined-source four-model configs retain their existing 1.2M-iteration schedules. No full retraining was done for this release cleanup. Change budgets deliberately for your experiment and keep the saved resolved config with its results.

Initialization weights are available from the pinned MMSeg [DeepLabv3+](https://github.com/open-mmlab/mmsegmentation/tree/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/deeplabv3plus), [EncNet](https://github.com/open-mmlab/mmsegmentation/tree/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/encnet), [SegFormer](https://github.com/open-mmlab/mmsegmentation/tree/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/segformer), and [Mask2Former](https://github.com/open-mmlab/mmsegmentation/tree/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/mask2former) model pages. Download the backbone/architecture variant listed above and pass the downloaded file through `--init-checkpoint`.

## Smoke test and inference

Add `--smoke-iters 2 --batch-size 2 --workers 0` for two training iterations with no checkpoint or validation pass. A released NavAble checkpoint is suitable for this startup check. Mask2Former runs in FP32; reduce per-GPU batch size if memory is insufficient.

```bash
python tools/evaluate.py --model segformer \
  --checkpoint 'checkpoints/navable_segformer-real+cur+syn.pth' \
  --data-root data/real/mmseg_dataset --out-dir outputs/segformer-real-cur-syn \
  --save-masks --save-overlays 6
```

The evaluator loads the released checkpoint's embedded inference config and checks the full model state strictly. See [checkpoint links](../../docs/checkpoints.md) and [metric definitions](../README.md#common-inference-and-semantic-metrics). `stochastic_inference/` is an optional research utility, separate from deterministic paper evaluation.

## Inspecting zero-IoU classes

Check `gt_pixels` and `predicted_pixels` in `per_class.csv`, then compare ground truth with saved overlays. EncNet's Real+Cur paper run, for example, produced no bus-stop predictions. Verify checkpoint label order, mask alignment, source balance, and class-loss weights before attributing a zero score to model capacity or a domain gap. A class absent from both ground truth and predictions has undefined IoU; it should not silently change a fixed benchmark denominator.
