"""Compute SAM3's sigmoid focal loss in FP32 with its PyTorch implementation.

The loss is evaluated outside BF16 autocast and without the Triton kernel;
SAM3's own normalization is unchanged.
"""
import torch
from sam3.train.loss import loss_fns

_original = loss_fns.sigmoid_focal_loss


def sigmoid_focal_loss_fp32(inputs, targets, num_boxes, alpha=0.25, gamma=2,
                            loss_on_multimask=False, reduce=True, triton=True):
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        return _original(inputs.float(), targets.float(), num_boxes, alpha=alpha, gamma=gamma,
                         loss_on_multimask=loss_on_multimask, reduce=reduce, triton=False)


def install():
    loss_fns.sigmoid_focal_loss = sigmoid_focal_loss_fp32
