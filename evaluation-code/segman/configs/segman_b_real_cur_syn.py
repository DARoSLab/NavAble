# SegMAN-B full fine-tuning on NavAble: real + curated + synthetic.
# 1 GPU, 8 images per batch, 20 epochs; the checkpoint with the best validation mIoU is kept.
norm_cfg = dict(type='SyncBN', requires_grad=True)
CLASSES = ('background', 'elevator', 'elevator_button', 'door_button',
           'crosswalk', 'pedestrian_signal', 'aps_button', 'bus_stop',
           'bus_stop_sign', 'handrail', 'escalator', 'turnstile')
PALETTE = [[0, 0, 0], [30, 144, 255], [0, 255, 255], [255, 0, 255],
           [255, 165, 0], [186, 85, 211], [50, 205, 50], [220, 20, 60],
           [255, 255, 0], [255, 105, 180], [0, 191, 255], [124, 252, 0]]
crop_size = (512, 512)
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 512),
        flip=False,
        transforms=[
            dict(type='AlignedResize', keep_ratio=True, size_divisor=32),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data_root = 'data/segman/real_cur_syn'
dataset_type = 'CustomDataset'
data = dict(
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(
        type='CustomDataset',
        data_root='data/segman/real_cur_syn',
        img_dir='img_dir/train',
        ann_dir='ann_dir/train',
        img_suffix='.png',
        seg_map_suffix='.png',
        classes=('background', 'elevator', 'elevator_button', 'door_button',
                 'crosswalk', 'pedestrian_signal', 'aps_button', 'bus_stop',
                 'bus_stop_sign', 'handrail', 'escalator', 'turnstile'),
        palette=[[0, 0, 0], [30, 144, 255], [0, 255, 255], [255, 0, 255],
                 [255, 165, 0], [186, 85, 211], [50, 205, 50], [220, 20, 60],
                 [255, 255, 0], [255, 105, 180], [0, 191, 255], [124, 252, 0]],
        reduce_zero_label=False,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations', reduce_zero_label=False),
            dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
            dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
            dict(type='RandomFlip', prob=0.5),
            dict(type='PhotoMetricDistortion'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_semantic_seg'])
        ]),
    val=dict(
        type='CustomDataset',
        data_root='data/real/mmseg_dataset',
        img_dir='img_dir/val',
        ann_dir='ann_dir/val',
        img_suffix='.png',
        seg_map_suffix='.png',
        classes=('background', 'elevator', 'elevator_button', 'door_button',
                 'crosswalk', 'pedestrian_signal', 'aps_button', 'bus_stop',
                 'bus_stop_sign', 'handrail', 'escalator', 'turnstile'),
        palette=[[0, 0, 0], [30, 144, 255], [0, 255, 255], [255, 0, 255],
                 [255, 165, 0], [186, 85, 211], [50, 205, 50], [220, 20, 60],
                 [255, 255, 0], [255, 105, 180], [0, 191, 255], [124, 252, 0]],
        reduce_zero_label=False,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(2048, 512),
                flip=False,
                transforms=[
                    dict(
                        type='AlignedResize', keep_ratio=True,
                        size_divisor=32),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]),
    test=dict(
        type='CustomDataset',
        data_root='data/real/mmseg_dataset',
        img_dir='img_dir/test',
        ann_dir='ann_dir/test',
        img_suffix='.png',
        seg_map_suffix='.png',
        classes=('background', 'elevator', 'elevator_button', 'door_button',
                 'crosswalk', 'pedestrian_signal', 'aps_button', 'bus_stop',
                 'bus_stop_sign', 'handrail', 'escalator', 'turnstile'),
        palette=[[0, 0, 0], [30, 144, 255], [0, 255, 255], [255, 0, 255],
                 [255, 165, 0], [186, 85, 211], [50, 205, 50], [220, 20, 60],
                 [255, 255, 0], [255, 105, 180], [0, 191, 255], [124, 252, 0]],
        reduce_zero_label=False,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(2048, 512),
                flip=False,
                transforms=[
                    dict(
                        type='AlignedResize', keep_ratio=True,
                        size_divisor=32),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]),
    train_dataloader=dict(drop_last=True))
model = dict(
    type='EncoderDecoder',
    backbone=dict(
        type='SegMANEncoder_b',
        pretrained='pretrained/SegMAN_Encoder_b.pth.tar',
        style='pytorch'),
    decode_head=dict(
        type='SegMANDecoder',
        in_channels=[96, 160, 364, 560],
        in_index=[0, 1, 2, 3],
        channels=180,
        feat_proj_dim=320,
        dropout_ratio=0.1,
        num_classes=12,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
    pretrained=None)
optimizer = dict(
    type='AdamW',
    lr=6e-05,
    betas=(0.9, 0.999),
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict(
            backbone=dict(lr_mult=1.0),
            pos_block=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0),
            head=dict(lr_mult=10.0))))
optimizer_config = dict()
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=1e-06,
    power=1.0,
    min_lr=0.0,
    by_epoch=False)
runner = dict(type='EpochBasedRunner', max_epochs=20)
checkpoint_config = dict(by_epoch=True, interval=-1, save_last=False)
evaluation = dict(
    interval=1, metric='mIoU', pre_eval=True, save_best='mIoU', by_epoch=True)
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
find_unused_parameters = False
seed = 42
