<h1 align="center">🦮 NavAble</h1>

<p align="center">
  <strong>A Large-Scale Dataset and Synthetic Data Generation Pipeline for Blind Navigation</strong><br>
  <strong>NeurIPS 2026 · Evaluations &amp; Datasets Track</strong>
</p>

<p align="center">
  <a href="https://hchlhwang.github.io/">Hochul Hwang</a><sup>1,†</sup> ·
  <a href="https://jahirsadik.github.io/">Jahir Sadik Monon</a><sup>1,†</sup> · Soowan Yang<sup>2</sup> · Shiven Umeshbhai Patel<sup>1</sup><br>
  Anh Nhat Hong Nguyen<sup>1</sup> · Kien Nguyen<sup>1</sup> · Keshav Garg<sup>1</sup> · Dylan Gage<sup>1</sup><br>
  Duretti Hordofaa<sup>1</sup> · Anshu Anjna<sup>1</sup> · Eshed Ohn-Bar<sup>3</sup> · Donghyun Kim<sup>1</sup><br>
  <sup>1</sup>University of Massachusetts Amherst · <sup>2</sup>DGIST · <sup>3</sup>Boston University<br>
  <sup>†</sup>Equal contribution
</p>

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-8a2be2.svg)](https://neurips.cc/virtual/2026/loc/sydney/poster/138983)
[![Dataset license: CC BY 4.0](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey.svg)](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/blob/main/README.md)
[![Code license: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Dataset on Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow?logo=huggingface)](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV)
[![28 checkpoints](https://img.shields.io/badge/Checkpoints-28-green.svg)](docs/checkpoints.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](docs/installation.md)

**[📄 Paper](https://arxiv.org/abs/2610.19330) · [🌐 Project website](https://guidedogrobot-navable.github.io/) · [🎬 Video](https://guidedogrobot-navable.github.io/#video) · [🤗 Dataset & assets](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV) · [📦 Checkpoints](docs/checkpoints.md) · [📝 BibTeX](#citation)**

Welcome to NavAble! We build perception tools for the objects that support **blind and low-vision (BLV) navigation**: pedestrian signals, door buttons, handrails, and other accessibility infrastructure. This repository brings together **real-world data, synthetic generation, and segmentation benchmarks** so you can explore the data, run a released model, or generate new training examples.

[![Nine synthetic navigation scenes showing crosswalks, signals, bus stops, handrails, doors, elevators, and escalators. Select to watch the project video.](docs/images/navable-teaser.jpg)](https://guidedogrobot-navable.github.io/#video)

<p align="center"><em>Examples from the NavAble Generator. 🎬 Select the image to watch the demonstration.</em></p>

| 🏷️ Accessibility classes | 🧱 3D assets | 🌍 Simulation environments | 🧠 Fine-tuned architectures |
|:---:|:---:|:---:|:---:|
| **11** | **500** | **37** | **7** |

**Explore:** [🧭 Start here](#start-here) · [🚀 Quick start](#quick-start) · [🗂️ Dataset](#dataset) · [🛠️ Generator](#generator) · [📊 Models & results](#models) · [🤖 Robot transfer](#robots) · [📁 Structure](#structure) · [⚖️ License](#license)

---

<a id="start-here"></a>
## 🧭 Start here

New to the project? The **[two-image smoke test](docs/smoke-test.md)** takes you from public data to saved predictions with one checkpoint.

| I want to… | Start with… |
|---|---|
| 🖼️ Try two public images | [Small download and inference test](docs/smoke-test.md) |
| ⚙️ Set up an environment | [Dependencies and pinned upstream code](docs/installation.md) |
| 🗂️ Download data and prepare labels | [Data preparation and class order](docs/data.md) |
| 📦 Download released models | [All 28 checkpoints, filenames, and checksums](docs/checkpoints.md) |
| 🏋️ Train, evaluate, or predict | [Training and inference guide](evaluation-code/README.md) |
| 💬 Run zero-shot baselines | [SAN, CAT-Seg, SED, YOLOE, and SAM3](evaluation-code/zero-shot/README.md) |
| 🧱 Create 3D assets | [Image-to-3D pipeline](NavAble%20Synthetic%20Data%20Generation/README.md) |
| 🎮 Render synthetic data | [Isaac Sim collector](navable_synth_data_collector/README.md) |
| ✅ See what was tested | [Release validation](docs/validation.md) |

<a id="quick-start"></a>
## 🚀 Quick start

```bash
git clone https://github.com/DARoSLab/NavAble.git
cd NavAble
```

Install the [MMSeg environment](docs/installation.md#mmsegmentation-and-san), then download one model:

```bash
python tools/download_checkpoints.py --model segformer --recipe real --out-dir checkpoints
```

**🖼️ Predict on your own image or folder:**

```bash
python tools/evaluate.py --model segformer \
  --checkpoint checkpoints/navable_segformer-real.pth \
  --images path/to/images --out-dir outputs/segformer --save-overlays 6
```

**📏 Evaluate a prepared test split:** use the [data guide](docs/data.md), or first try just two images with the [smoke-test guide](docs/smoke-test.md).

```bash
python tools/evaluate.py --model segformer \
  --checkpoint checkpoints/navable_segformer-real.pth \
  --data-root data/real/mmseg_dataset --split test \
  --out-dir outputs/segformer-test --save-masks --save-overlays 6
```

Outputs include per-class CSV and JSON metrics, checkpoint/input hashes, PNG masks, and overlays. Add `--limit 2` for a short startup check; use a fresh output directory for each run.

---

<a id="dataset"></a>
## 🗂️ The NavAble dataset

Three complementary sources provide dense supervision for accessibility-critical perception:

| Source | Scale reported in the manuscript | Purpose |
|---|---:|---|
| 📷 **Real** — newly collected images | ~5.5K | Densely annotated scenes from navigation settings |
| 🧹 **Cur** — curated public images | ~36K | Shared labels and reviewed masks across existing sources |
| 🌐 **Syn** — synthetic frames | ~452K | Controllable assets, environments, lighting, and viewpoints |

The original collected split has **3,703 train / 396 validation / 1,482 test images**. Validation and test use collected real data. Statistics and results here follow the camera-ready manuscript; the linked [arXiv preprint](https://arxiv.org/abs/2610.19330) contains earlier statistics. The [Hugging Face dataset card](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV) records the current release; its masks and synthetic re-render differ from the original paper inputs, as explained in [reproduction scope](docs/data.md#reproduction-scope).

<details>
<summary><strong>🏷️ View the 11 classes and checkpoint label IDs</strong></summary>

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | background | 6 | APS button |
| 1 | elevator | 7 | bus stop |
| 2 | elevator button | 8 | bus stop sign |
| 3 | door button | 9 | handrail |
| 4 | crosswalk | 10 | escalator |
| 5 | pedestrian signal | 11 | revolving door |

APS means accessible pedestrian signal. Class 11 is called `turnstile` in historical configs. The original real test benchmark contains the other 10 foreground classes; the supplemental revolving-door evaluation uses its separate held-out set. Hugging Face storage IDs differ from these checkpoint IDs: export with **`--label-order checkpoint`**. See [label preparation](docs/data.md#class-order).

</details>

<details>
<summary><strong>🔎 See examples of annotation curation</strong></summary>

![Noisy and inconsistent public annotations compared with curated and newly collected images with consistent masks.](docs/images/data-curation.png)

*Examples from the paper: boundary consistency, missing objects, and annotation quality motivate curation and targeted collection.*

</details>

📄 **[Export images and labels](docs/data.md)** · **[Process original annotations](evaluation-code/data_processing/README.md)** · **[Browse 3D assets](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/tree/main/synthetic_objects)**

<a id="generator"></a>
## 🛠️ From images to synthetic training data

![NavAble's generation pipeline: filter web images, reconstruct 3D assets, configure object placement and camera trajectories, and render across environments and lighting.](docs/images/generation-pipeline.png)

| Stage | What you can do | Guide |
|---|---|---|
| 🔍 **Find and filter** | Crawl candidate images and use a VLM to screen them | [Asset pipeline](NavAble%20Synthetic%20Data%20Generation/README.md) |
| 🧱 **Reconstruct** | Ground and segment an object, then create a textured 3D asset with SAM 3D Objects | [Pipeline design](NavAble%20Synthetic%20Data%20Generation/PIPELINE_OVERVIEW.md) |
| 🎮 **Record and replay** | Place an asset and record reusable camera trajectories in Isaac Sim | [Collector setup and controls](navable_synth_data_collector/README.md) |
| 🌅 **Render variations** | Replay across assets and environments to collect aligned annotations | [Collector CLI and output layout](navable_synth_data_collector/README.md#cli-reference) |

The published synthetic dataset includes RGB, semantic labels, depth, surface normals, and 2D/3D bounding boxes. The collector guide documents the annotators exposed by the current extension. To work on generation, initialize the upstream submodules with `git submodule update --init --recursive`, then follow the component's own environment setup.

🎬 **[Watch the generation demo](https://guidedogrobot-navable.github.io/#video)**

---

<a id="models"></a>
## 🧠 Models, training, and checkpoints

All architectures use the same four public recipe names:

| Recipe | Training sources |
|---|---|
| **Real** (`real`) | Newly collected real images |
| **Real+Cur** (`real_cur`) | Collected + curated real images |
| **Real+Syn** (`real_syn`) | Collected real + synthetic images |
| **Real+Cur+Syn** (`real_cur_syn`) | All three sources |

| Architecture | Backbone / family | Training guide |
|---|---|---|
| DeepLabv3+ | ResNet-101-d8 | [MMSeg recipes](evaluation-code/deeplabv3-encnet-mask2former-segformer/README.md) |
| EncNet | ResNet-101-d8 | [MMSeg recipes](evaluation-code/deeplabv3-encnet-mask2former-segformer/README.md) |
| SegFormer | MiT-B5 | [MMSeg recipes](evaluation-code/deeplabv3-encnet-mask2former-segformer/README.md) |
| Mask2Former | Swin-L | [MMSeg recipes](evaluation-code/deeplabv3-encnet-mask2former-segformer/README.md) |
| SAN | CLIP ViT-B/16 | [SAN](evaluation-code/san/README.md) |
| SegMAN | SegMAN-B | [SegMAN](evaluation-code/segman/README.md) |
| SAM3 | Promptable foundation model | [SAM3](evaluation-code/sam3/README.md) |

📦 **[Download all 28 checkpoints](docs/checkpoints.md)** with revision-pinned filenames and SHA-256 verification. Training recipes, released weights, and paper measurements are separate artifacts; the component guides describe their reproduction limits.

### 📊 Reported paper results

Foreground mIoU (%) reported in the camera-ready manuscript on the **1,482-image real test split**, averaged over the **10 present foreground classes**. Background and revolving door are excluded from this mean. **Bold** marks the best configuration within each architecture.

| Model | Real | Real+Cur | Real+Syn | Real+Cur+Syn |
|---|---:|---:|---:|---:|
| SegMAN | 62.20 | 69.78 | 69.39 | **71.70** |
| Mask2Former | 66.15 | 68.85 | **70.33** | 68.26 |
| SAM3 | **70.49** | 67.42 | 67.48 | 65.35 |
| SAN | 62.07 | 62.52 | 66.96 | **68.12**† |
| SegFormer | 57.81 | 59.01 | 62.76 | **63.15** |
| EncNet | 57.24 | 48.88 | **59.58** | 58.43 |
| DeepLabv3+ | **60.88** | 56.09 | 53.81 | 56.54 |

† SAN's 68.12 is the manuscript's aggregate Real+Cur+Syn result; its appendix describes a separate reference run. See [SAN's release-recipe scope](evaluation-code/san/README.md). These are reported paper measurements, not scores recomputed by the release smoke tests.

**What this shows:** adding synthetic data to Real improves **five of seven** architectures, with a largest gain of **+7.19 mIoU** for SegMAN. The highest overall score is **71.70 mIoU** with SegMAN Real+Cur+Syn. The benefit depends on architecture; DeepLabv3+ and SAM3 perform best on Real alone.

💬 The five **zero-shot baselines** are SAN, CAT-Seg, SED, YOLOE, and SAM3. The manuscript's strongest zero-shot result is CAT-Seg at **26.07 foreground mIoU**. Follow the [zero-shot guide](evaluation-code/zero-shot/README.md), including its distinction between the native paper evaluators and the common semantic evaluation protocol.

<a id="robots"></a>
## 🤖 Transfer to assistive robots

![Cane-shaped and quadruped mobility-assistive platforms with qualitative SegFormer comparisons between real-only and real-plus-synthetic training.](docs/images/robot-evaluation.png)

The paper evaluates SegFormer on unseen egocentric footage from a cane-shaped mobility-assistive device and a quadruped guide dog robot. Real+Syn improves foreground mIoU from **11.94 → 16.17** on the cane-shaped platform and **21.56 → 23.08** on the quadruped. These are relative perception gains; they do not establish reliable autonomous navigation. See the [paper and project presentation](https://guidedogrobot-navable.github.io/) for the evaluation context.

---

<a id="structure"></a>
## 📁 Repository structure

```text
NavAble/
├── NavAble Synthetic Data Generation/   # Image → mask → 3D asset → USDZ
├── navable_synth_data_collector/        # Isaac Sim GUI, trajectories, and CLI
├── evaluation-code/
│   ├── data_processing/                # Shared real / curated / synthetic conversion
│   ├── deeplabv3-encnet-mask2former-segformer/
│   ├── san/                            # SAN plugins and four recipes
│   ├── segman/                         # Native SegMAN configs and data merging
│   ├── sam3/                           # Source-aware training and COCO preparation
│   └── zero-shot/                      # Five paper baselines
├── tools/                              # Portable download, train, and inference entry points
├── docs/                               # Setup, data, checkpoints, smoke tests, and figures
├── tests/                              # Metrics, checkpoint manifest, and data regressions
├── checkpoints.json                    # 28 pinned checkpoint records
├── CITATION.cff                        # GitHub citation metadata
└── citation.bib                        # Copyable paper citation
```

The [release notes](docs/release-notes.md) summarize the camera-ready source audit, evaluation conventions, and documentation layout.

### ⚙️ Environments and hardware

| Component | Environment to use |
|---|---|
| MMSeg models + SAN | Python 3.10, tested PyTorch 2.4.1/CUDA 12.1, compiled MMCV ops; [setup](docs/installation.md#mmsegmentation-and-san) |
| SegMAN | Separate native MMSeg 0.x stack; optional modern inference adapter; [setup](evaluation-code/segman/README.md#installation) |
| SAM3 | Separate environment; smoke-tested with Python 3.12 and PyTorch 2.11/CUDA 12.8; [setup](evaluation-code/sam3/README.md#installation) |
| Asset generation | Linux, NVIDIA GPU, component-specific CUDA/Conda setup; [installation](NavAble%20Synthetic%20Data%20Generation/README.md#installation) |
| Synthetic collection | Isaac Sim 5.1 with an RTX GPU; gamepad optional; [installation](navable_synth_data_collector/README.md#installation) |

✅ Short checks cover public-data export, model inference, and bounded training steps. See [exact validation scope](docs/validation.md); full retraining and Isaac Sim rendering are outside those checks. Use a scheduler for GPU work on a cluster.

<a id="citation"></a>
## 📝 Citation

If NavAble helps your research, please cite our paper:

```bibtex
@inproceedings{hwang2026navable,
  title     = {{NavAble}: A Large-Scale Dataset and Synthetic Data Generation Pipeline for Blind Navigation},
  author    = {Hwang, Hochul and Monon, Jahir Sadik and Yang, Soowan and
               Patel, Shiven Umeshbhai and Nguyen, Anh Nhat Hong and Nguyen, Kien and
               Garg, Keshav and Gage, Dylan and Hordofaa, Duretti and
               Anjna, Anshu and Ohn-Bar, Eshed and Kim, Donghyun},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/sydney/poster/138983}
}
```

📥 [Download BibTeX](citation.bib) · [GitHub citation metadata](CITATION.cff)

<a id="license"></a>
## ⚖️ License

| Component | License / terms |
|---|---|
| **NavAble-authored code** | [MIT](LICENSE) |
| **NavAble dataset release** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as specified in the [dataset card](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV/blob/main/README.md) |
| **Fine-tuned SAM3 checkpoints** | Derived from SAM3 and subject to the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) |
| **Other weights, external assets, and upstream code** | Retain their original licenses; see [third-party notices](THIRD_PARTY_NOTICES.md) |

## 💬 Questions and contributions

Found a bug, tried a new setting, or have a suggestion? Please [open an issue](https://github.com/DARoSLab/NavAble/issues) with your command, environment, and a small reproducible example. Contributions are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md).

## 🙏 Acknowledgments

NavAble builds on [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), [SegMAN](https://github.com/yunxiangfu2001/SegMAN), [SAM3](https://github.com/facebookresearch/sam3), and the [zero-shot baseline projects](evaluation-code/zero-shot/README.md). The synthetic pipeline uses [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), [Grounded SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2), [SAM 2](https://github.com/facebookresearch/sam2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim), and [Omniverse Replicator](https://developer.nvidia.com/omniverse/replicator). We thank their authors and maintainers.

We acknowledge support from NIH, NSF, ETRI, and the NVIDIA Academic Grant Program, and thank Glidance for sharing evaluation data. Figures are from the [NavAble project website](https://guidedogrobot-navable.github.io/); [original image sources](docs/images/README.md) are recorded with the local copies.
