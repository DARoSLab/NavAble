"""SAM3 trainer used for the NavAble full fine-tuning runs.

Differences from sam3.train.trainer.Trainer:
- One optimizer step covers 32 images (see batching.py). Each GPU accumulates
  32 / world_size single-image micro-batches and the backward loss is multiplied
  by world_size / 4, so a step produces the same update as on 4 GPUs.
- BF16 autocast without a gradient scaler.
- Gradient clipping raises on NaN/Inf gradients instead of stepping with them.
- `best_segm_AP.pt` is saved whenever the validation segm AP improves.
"""
import contextlib
import math
from itertools import islice

import torch
from sam3.train.trainer import AverageMeter, Trainer
from sam3.train.utils.train_utils import get_amp_type

from .batching import GLOBAL_BATCH

BEST_METER = "val_roboflow100/detection/coco_eval_segm_AP"
REFERENCE_WORLD_SIZE = 4


class FiniteGradientClipper:
    def __init__(self, max_norm=1.0, norm_type=2):
        self.max_norm, self.norm_type = max_norm, norm_type

    def __call__(self, model):
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.max_norm, self.norm_type, error_if_nonfinite=True)


class NavAbleTrainer(Trainer):
    def __init__(self, smoke_steps=0, **kwargs):
        self.smoke_steps = smoke_steps
        super().__init__(**kwargs)
        world_size = torch.distributed.get_world_size()
        assert self.gradient_accumulation_steps * world_size == GLOBAL_BATCH
        assert self.optim_conf.amp.amp_dtype == "bfloat16"
        self.backward_loss_multiplier = world_size / REFERENCE_WORLD_SIZE

    def train_epoch(self, train_loader):
        if self.smoke_steps:
            loader, steps = train_loader, min(self.smoke_steps, len(train_loader))
            if not steps:
                raise ValueError('SAM3 smoke training needs at least 32 training images for one optimizer step')
            class BoundedLoader:
                def __len__(self):
                    return steps
                def __iter__(self):
                    return islice(loader, steps)
            train_loader = BoundedLoader()
        return super().train_epoch(train_loader)

    def _setup_components(self):
        super()._setup_components()
        # BF16 keeps the FP32 exponent range, so no loss scaling is needed.
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)

    def _run_step(self, batch, phase, loss_mts, extra_loss_mts, raise_on_error=True):
        # Same as Trainer._run_step except for the backward loss multiplier.
        self.optim.zero_grad(set_to_none=True)
        if self.gradient_accumulation_steps > 1:
            assert isinstance(batch, list), f"Expected a list of batches, got {type(batch)}"
            assert len(batch) == self.gradient_accumulation_steps, (
                f"Expected {self.gradient_accumulation_steps} batches, got {len(batch)}")
            accum_steps = len(batch)
        else:
            accum_steps = 1
            batch = [batch]

        for i, chunked_batch in enumerate(batch):
            ddp_context = self.model.no_sync() if i < accum_steps - 1 else contextlib.nullcontext()
            with ddp_context:
                with torch.amp.autocast(device_type="cuda", enabled=self.optim_conf.amp.enabled,
                                        dtype=get_amp_type(self.optim_conf.amp.amp_dtype)):
                    loss_dict, batch_size, extra_losses = self._step(chunked_batch, self.model, phase)

                assert len(loss_dict) == 1
                loss_key, loss = loss_dict.popitem()
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Loss is {loss.item()}, stopping training")

                self.scaler.scale(loss * self.backward_loss_multiplier).backward()
                loss_mts[loss_key].update(loss.item(), batch_size)
                for extra_loss_key, extra_loss in extra_losses.items():
                    if extra_loss_key not in extra_loss_mts:
                        extra_loss_mts[extra_loss_key] = AverageMeter(extra_loss_key, self.device, ":.2e")
                    extra_loss_mts[extra_loss_key].update(extra_loss.item(), batch_size)

    def _log_meters_and_save_best_ckpts(self, phases):
        out = super()._log_meters_and_save_best_ckpts(phases)
        ap = out.get("Meters_train/" + BEST_METER)
        key = "best/" + BEST_METER
        if ap is not None and ap > self.best_meter_values.get(key, float("-inf")):
            self.best_meter_values[key] = ap
            self.save_checkpoint(self.epoch + 1, checkpoint_names=["best_segm_AP"])
        return out
