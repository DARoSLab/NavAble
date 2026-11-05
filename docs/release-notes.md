# Public release notes

This repository publishes the current NavAble implementation as a fresh source release with one initial commit. Earlier development history is not included. The release includes training recipes for seven architectures, fine-tuned and zero-shot evaluation, data preparation, the synthetic asset pipeline, and the Isaac Sim collector.

## Camera-ready source audit

The published files include the camera-ready model implementations, shared data preparation, updated SAN checkpoint names, and the Hugging Face data guide. The native evaluation commands remain available alongside the portable common evaluator.

A file-level comparison against the camera-ready implementation on 2026-11-05 confirmed:

| Component | Comparison with camera-ready source |
|---|---|
| Four MMSeg architectures | All 16 active recipe files have identical Python syntax trees after mapping their directories to the four public names. This includes the combined-source configs added in the camera-ready commit. |
| SAM3 configs | All four YAML files are byte-identical. |
| SAM3 core | Source-aware query policy, batching, FP32 helpers, upstream patch, and native `test.py` are unchanged. Trainer additions are opt-in smoke/dry-run support; the semantic merger accepts an optional confidence argument with its original default preserved. |
| SegMAN configs | All four have identical Python syntax trees; two introductory comments were renamed. |
| SegMAN native evaluation | `test_navable.py` and `metrics.py` are unchanged. Data merging additionally accepts the public exporter's `classes.json`. |
| Shared data preparation | Camera-ready conversion scripts are retained under `evaluation-code/data_processing/`. |
| SAN | Current naming, combined-source recipe, FP32 startup fix, and portable launcher are release adjustments described in the [SAN guide](../evaluation-code/san/README.md). |

Config-file equality does not mean every launcher runtime setting is unchanged: the portable launcher resolves paths, registers plugins, uses local logging, and selects the documented precision/smoke settings. The original [SAM3 evaluator](../evaluation-code/sam3/README.md#original-camera-ready-evaluator) and [SegMAN evaluator](../evaluation-code/segman/README.md#original-camera-ready-evaluator) remain documented alongside the common evaluator. Their NaN-skipping averages differ from the common evaluator's explicit foreground denominator.

The public snapshot preserves the implementation, configurations, checkpoints manifest, figures, licenses, and pinned upstream submodule references from the final development main branch. Publication edits update documentation that referred to development history unavailable in this repository.

## Documentation map

| Topic | Location |
|---|---|
| Project overview, authors, figures, findings, BibTeX | [Main README](../README.md), [citation.bib](../citation.bib), [CITATION.cff](../CITATION.cff) |
| Repository structure and component overview | [Main README](../README.md#structure) and the component guides below |
| Asset-generation stages, setup, and design decisions | [Asset pipeline](../NavAble%20Synthetic%20Data%20Generation/README.md) and [detailed design](../NavAble%20Synthetic%20Data%20Generation/PIPELINE_OVERVIEW.md) |
| Collector GUI, controls, headless CLI, and output layout | [Isaac Sim collector](../navable_synth_data_collector/README.md) |
| Class taxonomy, split layout, and Hugging Face exports | [Data guide](data.md) |
| Original real/curated/synthetic annotation conversion | [Raw processing guide](../evaluation-code/data_processing/README.md) |
| Fine-tuned checkpoint names and downloads | [28-file checkpoint index](checkpoints.md), [manifest](../checkpoints.json), and [downloader](../tools/download_checkpoints.py) |
| Training and inference commands | [Shared entry points](../evaluation-code/README.md), [four MMSeg models](../evaluation-code/deeplabv3-encnet-mask2former-segformer/README.md), [SAN](../evaluation-code/san/README.md), [SegMAN](../evaluation-code/segman/README.md), [SAM3](../evaluation-code/sam3/README.md) |
| Native zero-shot scoring and common pixel metrics | [Zero-shot protocols](../evaluation-code/zero-shot/README.md) and [semantic metrics](../evaluation-code/README.md#common-inference-and-semantic-metrics) |
| Hardware, dependencies, and reproducibility notes | [Installation](installation.md), [data reproduction scope](data.md#reproduction-scope), and [validation](validation.md) |
| Licenses and upstream acknowledgments | [Main README](../README.md#license), [MIT license](../LICENSE), and [third-party notices](../THIRD_PARTY_NOTICES.md) |

## Release conventions

- Training uses four public recipe names: `real`, `real_cur`, `real_syn`, `real_cur_syn`. Exploratory configs and institution-specific launch scripts were consolidated into the portable launchers.
- Hugging Face is the documented checkpoint download path, with pinned complete files and checksums. Earlier GitHub-release splitting/joining instructions are superseded by this path; remote checkpoint files were not modified.
- The README reports the seven-architecture manuscript results. These are reported paper measurements, not results from the release smoke tests. The component guides retain the distinction between runnable training recipes and historical weight provenance.
- Data-mask rasterization, synthetic re-render differences, and native-versus-common scoring conventions are documented explicitly. These affect exact numerical reproduction.
- The synthetic generator and collector implementation code is retained from the development release. Their documentation and code-license metadata were updated for publication.

## Upstream dependencies

The asset pipeline's upstream dependencies remain pinned Git submodules with their original licenses. Initialize them after cloning:

```bash
git submodule update --init --recursive
```

See [installation](installation.md) and [third-party notices](../THIRD_PARTY_NOTICES.md) for model-specific environments and dependency attribution.
