# Data processing

Start from [Hugging Face exports](../../docs/data.md) for public training/inference. The scripts here also support original raw annotations and simulator outputs.

All semantic outputs use checkpoint IDs: 0 background, 1 elevator, 2 elevator_button, 3 door_button, 4 crosswalk, 5 pedestrian_signal, 6 aps_button, 7 bus_stop, 8 bus_stop_sign, 9 handrail, 10 escalator, 11 revolving_door (historical name `turnstile`); 255 means ignore.

## Original real annotations

Input: `raw_dataset/{train,val,test}/<class>/{images/,annotations.json}` with COCO polygons.

```bash
python evaluation-code/data_processing/real/adjust_json.py --root raw_dataset
python evaluation-code/data_processing/real/realsamdata_generate.py \
  --real-root raw_dataset --out-root data/sam3_coco/real
python evaluation-code/data_processing/real/realmmseg_process.py \
  --sam-root data/sam3_coco/real --out-root data/real/mmseg_dataset
mv data/real/mmseg_dataset/img_dir/valid data/real/mmseg_dataset/img_dir/val
mv data/real/mmseg_dataset/ann_dir/valid data/real/mmseg_dataset/ann_dir/val
```

The first converter produces COCO split folders and deterministic source names. The second uses OpenCV polygon filling, with later annotations overwriting earlier ones. `real/coco_to_mmseg.py` is an alternative with different naming. Do not interchange polygon rasterizers silently when comparing metrics.

## Original curated YOLO segmentation data

```bash
python evaluation-code/data_processing/curated/build_mmseg_dataset_curation.py \
  --src-root curation/YOLO_seg_dataset --out-root data/curated_original_splits
python evaluation-code/data_processing/curated/pool_splits.py \
  --src-root data/curated_original_splits --out-root data/curated/mmseg_dataset
```

Curated images are a training source. Any placeholder validation/test folders produced by this utility are not used by the release training launcher; model validation/test always use the separate real data root.

## Isaac Sim captures

Input: `collected_data/<class>/<location>/[<sub>/]<asset>/<trajectory>/`, containing paired RGB frames, RGBA semantic masks, and semantic-label JSON. See the [collector](../../navable_synth_data_collector/README.md).

```bash
python evaluation-code/data_processing/synthetic/classify_to_processed.py \
  --src-root collected_data --out-root collected_data_processed --mode hardlink
python evaluation-code/data_processing/synthetic/make_mmseg_from_flat_synthetic.py \
  --dataset-root collected_data_processed --out-root data/synthetic/mmseg_dataset \
  --train-only --img-mode hardlink
```

Hardlinks require the same filesystem; use the copy mode when staging across filesystems. `synthetic/make_subset.py` is an optional trajectory/class sampling utility for setting a custom data budget; its sampling choices are independent of the four source-combination names. Save the selected filenames and seed with any experiment using it. Check each script's `--help` before processing a full corpus.

## Training combinations

| Recipe | Sources |
|---|---|
| real | real |
| real_cur | real + curated |
| real_syn | real + synthetic |
| real_cur_syn | real + curated + synthetic |

MMSeg models/SAN read these source roots directly. [SegMAN](../segman/README.md) merges source folders with symlinks. [SAM3](../sam3/README.md) converts masks to COCO and preserves source prefixes for its partial-label policy. Full conversion/export should run in a scheduled CPU job on a cluster.
