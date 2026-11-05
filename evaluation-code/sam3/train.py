"""Full fine-tuning of SAM3 on one NavAble training mix.

    torchrun --nproc_per_node=4 train.py configs/real_cur_syn.yaml \
        --data-root data/sam3/real_cur_syn \
        --sam3-checkpoint checkpoints/sam3.pt \
        --output-dir work_dirs/sam3_real_cur_syn

An optimizer step is always 32 images: with N GPUs each GPU accumulates 32 / N
single-image micro-batches, so N must divide 32 (the paper runs used 1, 2 or 4).
"""
import argparse
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="folder with train/ and valid/, each holding images/ and _annotations.coco.json")
    parser.add_argument("--sam3-checkpoint", type=Path, required=True, help="public SAM3 weights (sam3.pt)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-steps", type=int, default=0,
                        help="Bounded optimizer steps, no validation/checkpoint writes; retains the 32-image step")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and save configuration without building the trainer")
    args = parser.parse_args()
    if args.smoke_steps < 0:
        parser.error('--smoke-steps must be nonnegative')
    if not args.sam3_checkpoint.is_file():
        parser.error(f'Missing checkpoint: {args.sam3_checkpoint}')
    if not (args.data_root / 'train/_annotations.coco.json').is_file():
        parser.error('Expected train/_annotations.coco.json under --data-root')

    import sam3
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sam3.train.utils.train_utils import register_omegaconf_resolvers
    from navable_sam3 import focal_fp32
    from navable_sam3.batching import GLOBAL_BATCH

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    assert GLOBAL_BATCH % world_size == 0, f"{world_size} GPUs do not divide the {GLOBAL_BATCH}-image batch"
    accumulation = GLOBAL_BATCH // world_size

    register_omegaconf_resolvers()
    cfg = OmegaConf.load(args.config)
    cfg.paths.data_root = str(args.data_root.resolve())
    cfg.paths.sam3_checkpoint = str(args.sam3_checkpoint.resolve())
    cfg.paths.experiment_log_dir = str(args.output_dir.resolve())
    cfg.paths.bpe_path = str(Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    cfg.trainer.gradient_accumulation_steps = accumulation
    cfg.trainer.data.train.batch_size = accumulation
    cfg.trainer.data.train.collate_fn.num_chunks = accumulation
    if args.smoke_steps:
        cfg.trainer.smoke_steps = args.smoke_steps
        cfg.trainer.max_epochs = 1
        cfg.trainer.mode = 'train_only'
        cfg.trainer.skip_first_val = True
        cfg.trainer.skip_saving_ckpts = True
        cfg.trainer.data.train.num_workers = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, args.output_dir / 'resolved_config.yaml')
    if args.dry_run:
        return

    focal_fp32.install()
    trainer = instantiate(cfg.trainer, _recursive_=False)
    trainer.run()


if __name__ == "__main__":
    main()
