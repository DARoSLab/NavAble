# Small public-data smoke test

This checks the path from public Hugging Face data to saved predictions using two images and one checkpoint. It does not train a model or reproduce full-benchmark accuracy. Run downloads and inference in a small scheduled job on a cluster.

## 1. Export two test images

From the NavAble repository root, use a Python 3.10+ environment for data tools:

```bash
pip install huggingface_hub==2.4.0
hf download NavAble/NeurIPS_2026_BLV --repo-type dataset \
  --revision 40573984718b2e77d0bd11b25458b501634ff324 \
  --include 'tools/*' --include 'class_index.json' --local-dir navable_hf
pip install -r navable_hf/tools/requirements.txt
python navable_hf/tools/export.py --config real_ours --split test \
  --label-order checkpoint --max-rows 2 --out data/smoke-real
```

The public dataset needs no Hugging Face token. Repeat `--include` for each pattern with this CLI version. `--max-rows` limits exported images; Parquet streaming may read a larger row group over the network. This does not download the full dataset.

Expect two matching files under each of `data/smoke-real/img_dir/test/` and `data/smoke-real/ann_dir/test/`, plus `classes.json` with `label_order` set to `checkpoint`.

## 2. Download and verify one checkpoint

```bash
python tools/download_checkpoints.py --model segformer --recipe real --out-dir checkpoints
python tools/download_checkpoints.py --model segformer --recipe real \
  --out-dir checkpoints --verify-only
```

This downloads approximately 0.33 GB, verifies the pinned SHA-256, and reuses an already verified file.

## 3. Run two-image inference

Activate the [MMSeg environment](installation.md#mmsegmentation-and-san), then run:

```bash
python tools/evaluate.py --model segformer \
  --checkpoint checkpoints/navable_segformer-real.pth \
  --data-root data/smoke-real --split test --limit 2 \
  --out-dir outputs/smoke-segformer --save-masks --save-overlays 2
```

Expect `run.json` with `completed: true`, `inputs.json`, `metrics.json`, `per_class.csv`, two prediction masks, and two overlays. Use a fresh output directory for each run. The metrics are marked `smoke_test: true`; aggregate IoU can be `null` because two images do not cover all benchmark classes. Check execution and mask dimensions rather than treating this sample as a paper score.

For full evaluation, use the [complete test split](data.md), omit `--limit`, and follow the documented preprocessing and metric protocol. Current public masks and synthetic renders differ from the original paper inputs; see [reproduction scope](data.md#reproduction-scope).
