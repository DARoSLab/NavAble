# SAN checkpoints

See the [shared checkpoint manifest and downloads](../../../docs/checkpoints.md) for all four fine-tuned SAN files. The official [COCO-Stuff ViT-B/16 checkpoint](https://download.openmmlab.com/mmsegmentation/v0.5/san/san-vit-b16_20230906-fd0a7684.pth) is used for training initialization and zero-shot inference. Pass its location explicitly as `--init-checkpoint` or `--checkpoint`; see the [SAN guide](../README.md).
