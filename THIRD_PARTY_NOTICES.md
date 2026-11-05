# Third-party notices

The root MIT license covers NavAble-authored code. It does not relicense datasets, downloaded checkpoints, external assets, or upstream dependencies. Preserve their notices when redistributing them.

| Component | Upstream source / terms |
|---|---|
| MMSegmentation, MMCV, MMEngine, MMDetection | [OpenMMLab](https://github.com/open-mmlab); retain upstream Apache-2.0 notices |
| SegMAN and generated compatibility code | [SegMAN](https://github.com/yunxiangfu2001/SegMAN); retain its code and dependency licenses |
| SAM3 | [SAM3](https://github.com/facebookresearch/sam3) and [model card](https://huggingface.co/facebook/sam3) |
| CAT-Seg / SED / Detectron2 / CLIP | [CAT-Seg](https://github.com/cvlab-kaist/CAT-Seg), [SED](https://github.com/xb534/SED), [Detectron2](https://github.com/facebookresearch/detectron2), [CLIP](https://github.com/openai/CLIP) |
| YOLOE / Ultralytics | [YOLOE](https://github.com/THU-MIG/yoloe); its upstream license applies to that dependency |
| SAM 3D Objects / Grounded SAM 2 | Git submodules under the asset pipeline; retain each submodule's license |
| Isaac Sim / Omniverse | NVIDIA's applicable software and asset terms |
| NavAble data and external 3D assets | [Dataset card](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/blob/main/README.md), plus original source/asset terms where applicable |

Model initialization checkpoints come from their original publishers. The optional SegMAN adapter transforms a user's upstream checkout and writes the derived files under `third_party/`; keep the upstream license with those files. No third-party model weights are bundled with this source repository.
