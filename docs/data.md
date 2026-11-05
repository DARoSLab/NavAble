# Data and label preparation

The public dataset, 3D assets, and model checkpoints are hosted in [NavAble/NeurIPS_2026_BLV](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV). Download only the components you need; the complete synthetic release is much larger than the real data.

Start with the [two-image smoke test](smoke-test.md) to check public access and inference before exporting a complete split.

## Export Hugging Face data to MMSegmentation

The dataset includes its own exporter. Download its tools and dependencies:

```bash
pip install huggingface_hub==2.4.0
hf download NavAble/NeurIPS_2026_BLV --repo-type dataset \
  --revision 40573984718b2e77d0bd11b25458b501634ff324 \
  --include 'tools/*' --include 'class_index.json' --local-dir navable_hf
pip install -r navable_hf/tools/requirements.txt
```

Export real train, validation, and test splits using **checkpoint label order**:

```bash
for split in train validation test; do
  python navable_hf/tools/export.py --config real_ours --split "$split" \
    --label-order checkpoint --out data/real/mmseg_dataset
done
mv data/real/mmseg_dataset/img_dir/validation data/real/mmseg_dataset/img_dir/val
mv data/real/mmseg_dataset/ann_dir/validation data/real/mmseg_dataset/ann_dir/val
```

Export the additional training sources when required:

```bash
python navable_hf/tools/export.py --config real_curated --split train \
  --label-order checkpoint --out data/curated/mmseg_dataset
python navable_hf/tools/export.py --config syn --split train \
  --label-order checkpoint --out data/synthetic/mmseg_dataset
```

Use `--max-rows 32` to make a small startup dataset first. This limit is for testing the pipeline, not a paper training configuration. The exporter can also read a downloaded snapshot through `--data-dir`. The tool revision above pins the exporter; record the data snapshot/revision you use as well, since streaming tools may read the current dataset revision.

The folder layout is:

```text
data/real/mmseg_dataset/
  img_dir/{train,val,test}/*.png
  ann_dir/{train,val,test}/*.png
```

Each label mask is a single-channel integer PNG with the same size and stem as its image. Do not use RGB visualization masks as training labels. Curated and synthetic roots are training sources; all evaluation comes from the separate real root.

## Class order

The Hugging Face storage order differs from the model checkpoint order. Always pass `--label-order checkpoint` to the exporter. Do not subtract one from these masks: model-specific SAN handling performs its own remap internally.

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | background | 6 | aps_button |
| 1 | elevator | 7 | bus_stop |
| 2 | elevator_button | 8 | bus_stop_sign |
| 3 | door_button | 9 | handrail |
| 4 | crosswalk | 10 | escalator |
| 5 | pedestrian_signal | 11 | revolving_door (`turnstile` in historical configs) |

255 is the ignore label. Class 11 has no ground-truth instances in the original real benchmark; it is evaluated separately in the revolving-door supplement.

## Other formats and raw annotations

- [Raw data processing](../evaluation-code/data_processing/README.md): COCO polygons, curated YOLO masks, and Isaac Sim renders to MMSeg format.
- [SegMAN](../evaluation-code/segman/README.md): merge training sources with symlinks while keeping real validation/test splits.
- [SAM3](../evaluation-code/sam3/README.md): convert masks to COCO, then merge sources using `real__`, `cur__`, and `syn__` filename prefixes. Preserve these prefixes: the trainer uses them to distinguish dense from partial labels.

## Reproduction scope

The original paper used real splits of 3,703 training, 396 validation, and 1,482 test images. Training recipes and released weights are separate artifacts; use the checksum-pinned weights to evaluate the released models.

The existing release notes identify two data differences that affect exact reproduction: Hugging Face real masks use COCO rasterization, whereas the original training/evaluation pipeline used OpenCV polygon filling; the public synthetic data is a later re-render. Converting semantic masks back to SAM3 polygons also differs from using the original annotated polygons. Therefore retraining on the current public data is a reproducible release recipe, not a promise of identical paper scores. Preserve split manifests, label order, rasterization, prompts, and source versions when comparing results.

Dataset and external-asset terms are described in the [dataset card](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/blob/main/README.md); the repository's code license does not replace those terms.
