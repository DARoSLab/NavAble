# Release validation

Validation uses short jobs, not full retraining. Checks were run on Unity on 2026-11-05, with GPU work scheduled on a single NVIDIA L40S per job. The website and published weight files were not modified.

## Recorded results

| Check | Result |
|---|---|
| CPU tests | 72 passed (includes collector tests and semantic metric checks) |
| Python syntax / local Markdown links | Passed |
| Modern MMSeg/SAN config loading | All 20 model/recipe combinations passed |
| Fine-tuned inference | All 7 architectures passed on one image each |
| Zero-shot inference | All 5 baselines passed on one image each |
| Modern MMSeg/SAN training | Two FP32 optimizer updates per architecture, with finite-gradient checks |
| SAM3 training | One BF16 optimizer update, 32 micro-batches, finite-gradient clipping |
| SegMAN component training | One FP32 forward/backward/optimizer update using the modern API adapter |
| Checkpoint downloader | Selection and existing-file SHA-256 verification passed |
| Asset-pipeline CLI | Both entry points' help commands passed |

A same-image regression comparison against the original research scripts gave
identical masks for all seven fine-tuned models, YOLOE zero-shot, and SAM3
zero-shot. SAN-ZS, CAT-Seg, and SED differed by 16, 1, and 2 pixels respectively
out of 2,073,600 pixels each (all below 0.001%). These are recorded differences,
not a claim of bitwise reproducibility across environments. The compact
[counts](prediction_regression.json) contain no input images or private cluster paths.

## Scope

- CPU unit tests cover pooled semantic metrics, ignored labels, foreground denominators, checkpoint-manifest coverage, and the collector's existing tests.
- All 20 modern MMSeg/SAN model/recipe combinations load their upstream base configs.
- One-image inference runs cover the seven fine-tuned architectures and five zero-shot baselines, including strict state loading where applicable and saved prediction masks.
- Short training checks cover the five modern MMSeg models, plus one SAM3 optimizer step (32 micro-batches). SegMAN is checked with one forward/backward/optimizer step through its backbone, decoder, and configured loss using the optional modern API adapter.
- Model training smoke mode explicitly checks finite gradients and actual optimizer calls. AMP scale calibration can skip an initial update, so bounded modern-model smoke tests use FP32.

The original SegMAN 0.x end-to-end training launcher is documented but is not certified by the modern-adapter component check. Complete clean model-environment installation, full retraining, full-split metric reproduction, VLM web/API calls, SAM 3D reconstruction, and Isaac Sim rendering are outside this smoke-test scope. Collector unit tests use simulator stubs, so passing them does not establish renderer behavior.

## Public-data recheck

A second check on 2026-11-05 used a fresh Python 3.10 environment, an empty Hugging Face cache, and disabled authentication. The documented public exporter downloaded two examples from each of real train/validation/test, curated train, and synthetic train (10 images total). Image/mask dimensions, integer labels, checkpoint class order, and split directories passed validation. The observed data revision matched `40573984718b2e77d0bd11b25458b501634ff324`.

- The clean CPU environment passed 73 tests and skipped one PyTorch-only test because PyTorch was intentionally absent. The original model-environment run above covered that test.
- Anonymous metadata access confirmed all 28 checkpoint filenames, sizes, and LFS hashes. One SegFormer Real checkpoint was freshly downloaded (about 0.33 GB), verified against the pinned SHA-256, and verified again through the offline reuse path.
- SegMAN source merging and SAM3 mask-to-COCO conversion/merging passed on the public samples, preserving the real validation/test splits and all three training-source prefixes.
- Using the freshly downloaded checkpoint, SegFormer passed two-image labelled evaluation, one-image unlabelled prediction, and two FP32 optimizer updates on the six-image Real+Cur+Syn training sample. Masks, overlays, metrics, hashes, completion records, finite gradients, and disabled smoke-checkpoint saving were checked. The complete conversion/inference/training job took 57 seconds on one L40S in the existing model environment; an earlier allocation with no usable CUDA device was retried on another node.
- Two compatibility issues were fixed: Hugging Face CLI 2.4.0 needs repeated `--include` options for multiple patterns, and the SegMAN merger must accept public `classes.json` metadata as well as legacy `meta.json`. Regression tests cover both metadata formats.

Data dependencies tested: `huggingface_hub==2.4.0`, `datasets==5.1.0`, `pyarrow==25.0.1`, `fsspec==2026.7.0`, `numpy==1.26.4`, and `pillow==12.3.0`. These are data-tool versions; model environments remain separate. Follow the [two-image smoke-test guide](smoke-test.md) to repeat the public download and inference workflow.

At the time of this check, anonymous access to `DARoSLab/NavAble` returned HTTP 404, so testing used the local checkout. Public cloning must be verified after the repository is made public; Hugging Face data and checkpoints were accessible without credentials.

## Repeat the CPU checks

```bash
pip install 'pytest>=8,<9' numpy Pillow pyyaml
python tools/check_release.py
python -m pytest tests navable_synth_data_collector/navable_synth_data_collector/tests/unit -q
```

The GitHub Actions workflow runs these lightweight checks on CPU. It does not download model weights or start training.

## Repeat model checks

Use the component's documented training command with `--smoke-iters 2` (modern MMSeg/SAN), `--smoke-steps 1` (SAM3), or the bounded native SegMAN overrides. For inference, append `--limit 1 --save-masks` to `tools/evaluate.py`, and use a fresh output directory. Preserve `run.json`, `inputs.json`, the resolved config, logs, and dependency versions with your run.

The checksum-pinned checkpoint manifest comes from the independently verified evaluation artifacts. A startup test establishes executable code paths; it does not reproduce the paper's accuracy or establish the training history of a published checkpoint.
