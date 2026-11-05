# Training, inference, and evaluation

Run commands from the repository root unless a component guide says otherwise. Install the model-specific [environment](../docs/installation.md) and [prepare the data](../docs/data.md) first.

## Components

| Architecture | Training entry point | Details |
|---|---|---|
| DeepLabv3+, EncNet, Mask2Former, SegFormer | `tools/train_mmseg.py` | [MMSeg recipes](deeplabv3-encnet-mask2former-segformer/README.md) |
| SAN | `tools/train_mmseg.py --model san` | [SAN recipes](san/README.md) |
| SegMAN | Upstream `segmentation/tools/train.py` | [SegMAN](segman/README.md) |
| SAM3 | `evaluation-code/sam3/train.py` | [SAM3](sam3/README.md) |
| Zero-shot baselines | `tools/evaluate.py` or native evaluators | [Zero-shot guide](zero-shot/README.md) |

The directory is named `evaluation-code` for compatibility with earlier releases; it contains training code too.

## Train MMSegmentation models and SAN

```bash
python tools/train_mmseg.py --model segformer --recipe real_cur_syn \
  --mmseg-root third_party/mmsegmentation \
  --data-real data/real/mmseg_dataset \
  --data-cur data/curated/mmseg_dataset \
  --data-syn data/synthetic/mmseg_dataset \
  --init-checkpoint checkpoints/pretrained/segformer_ade20k.pth \
  --work-dir work_dirs/segformer-real-cur-syn
```

`--init-checkpoint` is the architecture's upstream initialization checkpoint (links in the component guides). For a startup test you can also use the corresponding released NavAble checkpoint. Changing `--model` selects `deeplabv3plus`, `encnet`, `mask2former`, `segformer`, or `san`. The four `--recipe` values are `real`, `real_cur`, `real_syn`, and `real_cur_syn`; provide each source root required by the selected recipe.

The launcher resolves upstream base configs, registers local dataset/metric extensions, sets dataset paths, and saves `resolved_config.py` in the work directory. It retains the recipe's augmentation, losses, optimizer, and iteration schedule. Validation and testing always read the real data root. Logging is local by default; no W&B account is required. Mask2Former and SAN use FP32 for numerical stability. To intentionally train without pretrained initialization, pass `--from-scratch` instead.

For multiple GPUs, launch the same command with `torchrun --standalone --nproc_per_node=4 tools/train_mmseg.py ... --launcher pytorch`. `--batch-size` is per GPU. Changing the effective batch size or iteration budget changes the training recipe.

## Short checks without full training

Append `--dry-run` to resolve a training config and verify data directories without constructing a model. Append `--smoke-iters 2 --batch-size 2 --workers 0` to run exactly two FP32 optimizer iterations, with finite-gradient/update checks and no validation or checkpoint saving. FP32 avoids spending a short smoke test on AMP loss-scaler calibration; normal training retains each recipe's precision setting. Use a new work directory for a smoke test.

SAM3 supports `--smoke-steps 1` and `--dry-run`; SegMAN's guide gives a bounded upstream command. On a cluster, run all GPU checks through its scheduler, requesting only the needed resources. CPU unit tests are described in [validation](../docs/validation.md).

## Common inference and semantic metrics

`tools/evaluate.py` accepts one checkpoint and either `--images` (an image or image directory, no labels) or `--data-root` (MMSeg layout, labels required). All paths are command-line arguments; no Unity account or directory structure is required.

```bash
python tools/evaluate.py --model mask2former \
  --checkpoint 'checkpoints/navable_mask2former-real+syn.pth' \
  --data-root data/real/mmseg_dataset --out-dir outputs/mask2former-real-syn \
  --save-masks --save-overlays 6
```

Supported models: the seven fine-tuned architectures plus `catseg`, `sed`, and `yoloe`. SAN/SAM3 use `--zero-shot` for their official pretrained checkpoints. SegMAN needs `--segman-root`; CAT-Seg/SED/YOLOE need `--upstream-root`. Details are in their component guides.

- **Metrics:** pool pixel counts across the dataset, then compute IoU, precision, recall. Ground-truth background contributes false positives for foreground predictions; only label 255 is ignored. Metrics are percentages.
- **Denominator:** `--class-ids` explicitly fixes the foreground classes; default IDs 1–10 match the original 1,482-image real test set. Choose `--class-ids 11` for the revolving-door-only set, or `--class-ids 1 2 3 4 5 6 7 8 9 10 11` when all foreground classes are evaluated. Undefined precision contributes zero to the fixed mean; an undefined selected IoU makes aggregate IoU `null` instead of silently changing the denominator.
- **Outputs:** `metrics.json`, `per_class.csv`, `run.json`, `inputs.json`, optional `masks/` and `overlays/`. Masks use checkpoint IDs 0–11. `run.json` records completion, checkpoint SHA-256, arguments, and precision; incomplete jobs remain marked incomplete.
- **Prompts:** historical code calls class 11 `turnstile`; the public dataset calls it `revolving_door`. The default prompt is `turnstile`. Use `--door-prompt 'revolving door'` for the supplemental door protocol, and report this choice.
- **Smoke tests:** `--limit 2` processes the first two sorted images. These outputs are explicitly marked as smoke tests and are not benchmark scores.

The common evaluator reports semantic pixel metrics, not instance AP. The [native zero-shot evaluators](zero-shot/README.md#native-paper-evaluators) retain the historical scoring path for comparisons to those paper tables. Its treatment of ignored background and component AP differs from the common evaluator; keep the protocol with the reported numbers.
