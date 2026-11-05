"""Training data loader with a fixed 32-image optimizer step.

Each epoch draws one random permutation of the training images (seed + epoch).
Every optimizer step takes the next 32 images of it; rank r gets images
r, r + world_size, ... of that block, one image per micro-batch, so a step covers
the same 32 images whatever the number of GPUs (which must divide 32).
"""
import torch
from torch.utils.data import DataLoader

GLOBAL_BATCH = 32


class GlobalBatchSampler:
    def __init__(self, num_images, world_size, rank, epoch, shuffle=True, global_batch=GLOBAL_BATCH, seed=0):
        assert global_batch % world_size == 0, "the number of GPUs must divide the global batch"
        self.num_images, self.world_size, self.rank, self.epoch = num_images, world_size, rank, epoch
        self.shuffle, self.global_batch, self.seed = shuffle, global_batch, seed

    def __len__(self):
        return self.num_images // self.global_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.shuffle:
            order = torch.randperm(self.num_images, generator=generator).tolist()
        else:
            order = list(range(self.num_images))
        for step in range(len(self)):
            block = order[step * self.global_batch:(step + 1) * self.global_batch]
            yield block[self.rank::self.world_size]


class GlobalBatchTorchDataset:
    """Training replacement for sam3.train.data.torch_dataset.TorchDataset."""

    def __init__(self, dataset, batch_size, num_workers, shuffle, pin_memory, drop_last,
                 collate_fn, worker_init_fn=None, enable_distributed_sampler=True):
        assert drop_last
        self.dataset = dataset
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        self.batch_size = GLOBAL_BATCH // self.world_size
        assert batch_size == self.batch_size, (batch_size, self.batch_size)
        self.num_workers, self.shuffle, self.pin_memory = num_workers, shuffle, pin_memory
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn

    def get_loader(self, epoch):
        if hasattr(self.dataset, "epoch"):
            self.dataset.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)
        sampler = GlobalBatchSampler(len(self.dataset), self.world_size, self.rank, epoch, self.shuffle)
        return DataLoader(self.dataset, batch_sampler=sampler, num_workers=self.num_workers,
                          collate_fn=self.collate_fn, pin_memory=self.pin_memory,
                          worker_init_fn=self.worker_init_fn)
