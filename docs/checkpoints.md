# Checkpoints

## Fine-tuned NavAble models

All 28 files are hosted in the [Hugging Face dataset repository](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/tree/main). The downloader pins revision `40573984718b2e77d0bd11b25458b501634ff324` and verifies file size and SHA-256 against [checkpoints.json](../checkpoints.json). Files are complete `.pth` artifacts; no GitHub release splitting/joining is required.

```bash
pip install huggingface_hub
python tools/download_checkpoints.py --list
python tools/download_checkpoints.py --model segformer --recipe real_syn
python tools/download_checkpoints.py --model sam3 --out-dir checkpoints
python tools/download_checkpoints.py --verify-only --model segformer --recipe real_syn
```

Omit filters to download all 28 models (about 27.9 GB). Existing files are verified and reused. Run large downloads/checksums in a scheduled job on an HPC cluster. `--list` does not use the network or load a model.

| Model | Recipe | Published file | GB |
|---|---|---|---:|
| deeplabv3plus | real | [navable_deeplabv3plus-real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_deeplabv3plus-real.pth) | 0.25 |
| deeplabv3plus | real_cur | [navable_deeplabv3plus-real+cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_deeplabv3plus-real%2Bcur.pth) | 0.51 |
| deeplabv3plus | real_cur_syn | [navable_deeplabv3plus-real+cur+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_deeplabv3plus-real%2Bcur%2Bsyn.pth) | 0.40 |
| deeplabv3plus | real_syn | [navable_deeplabv3plus-real+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_deeplabv3plus-real%2Bsyn.pth) | 0.28 |
| encnet | real | [navable_encnet-real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_encnet-real.pth) | 0.22 |
| encnet | real_cur | [navable_encnet-real+cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_encnet-real%2Bcur.pth) | 0.23 |
| encnet | real_cur_syn | [navable_encnet-real+cur+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_encnet-real%2Bcur%2Bsyn.pth) | 0.39 |
| encnet | real_syn | [navable_encnet-real+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_encnet-real%2Bsyn.pth) | 0.48 |
| mask2former | real | [navable_mask2former-real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_mask2former-real.pth) | 0.88 |
| mask2former | real_cur | [navable_mask2former-real+cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_mask2former-real%2Bcur.pth) | 0.96 |
| mask2former | real_cur_syn | [navable_mask2former-real+cur+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_mask2former-real%2Bcur%2Bsyn.pth) | 3.26 |
| mask2former | real_syn | [navable_mask2former-real+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_mask2former-real%2Bsyn.pth) | 0.98 |
| sam3 | real | [navable_sam3-real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_sam3-real.pth) | 3.37 |
| sam3 | real_cur | [navable_sam3-real+cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_sam3-real%2Bcur.pth) | 3.37 |
| sam3 | real_cur_syn | [navable_sam3-real+cur+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_sam3-real%2Bcur%2Bsyn.pth) | 3.37 |
| sam3 | real_syn | [navable_sam3-real+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_sam3-real%2Bsyn.pth) | 3.37 |
| san | real | [navable_san-vit-b16_real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_san-vit-b16_real.pth) | 0.63 |
| san | real_cur | [navable_san-vit-b16_real-cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_san-vit-b16_real-cur.pth) | 0.64 |
| san | real_cur_syn | [navable_san-vit-b16_real-cur-syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_san-vit-b16_real-cur-syn.pth) | 0.65 |
| san | real_syn | [navable_san-vit-b16_real-syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_san-vit-b16_real-syn.pth) | 0.66 |
| segformer | real | [navable_segformer-real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segformer-real.pth) | 0.33 |
| segformer | real_cur | [navable_segformer-real+cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segformer-real%2Bcur.pth) | 0.99 |
| segformer | real_cur_syn | [navable_segformer-real+cur+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segformer-real%2Bcur%2Bsyn.pth) | 0.46 |
| segformer | real_syn | [navable_segformer-real+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segformer-real%2Bsyn.pth) | 0.36 |
| segman | real | [navable_segman-real.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segman-real.pth) | 0.21 |
| segman | real_cur | [navable_segman-real+cur.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segman-real%2Bcur.pth) | 0.21 |
| segman | real_cur_syn | [navable_segman-real+cur+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segman-real%2Bcur%2Bsyn.pth) | 0.21 |
| segman | real_syn | [navable_segman-real+syn.pth](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/resolve/40573984718b2e77d0bd11b25458b501634ff324/navable_segman-real%2Bsyn.pth) | 0.21 |

Recipe names in this table identify the published release files. The runnable training configs use the same four public names; they are maintained separately from weight provenance and are not a guarantee that retraining produces identical weights. See [data reproduction scope](data.md#reproduction-scope) and [SAN training](../evaluation-code/san/README.md).

## Zero-shot initialization weights

These are upstream pretrained models, separate from the fine-tuned NavAble files. Download them from their publishers; the recorded hashes are in [zero_shot_checkpoints.json](../evaluation-code/zero-shot/zero_shot_checkpoints.json).

| Model | Weights |
|---|---|
| SAN ViT-B/16 | [COCO-Stuff checkpoint](https://download.openmmlab.com/mmsegmentation/v0.5/san/san-vit-b16_20230906-fd0a7684.pth) |
| CAT-Seg-L | [model_large.pth](https://huggingface.co/spaces/hamacojr/CAT-Seg-weights/resolve/main/model_large.pth) |
| SED-L | [Official model table](https://github.com/xb534/SED#model-zoo) |
| YOLOE-11M | [yoloe-11m-seg.pt](https://huggingface.co/jameslahm/yoloe/resolve/main/yoloe-11m-seg.pt) |
| SAM3 | [facebook/sam3](https://huggingface.co/facebook/sam3) (upstream access terms apply) |

The native checkpoints are PyTorch serialized objects. Load trusted publisher files and verify hashes; compatibility loading is not a sandbox. Training initialization for the other architectures is linked from their component guides.
