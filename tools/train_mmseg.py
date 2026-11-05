#!/usr/bin/env python3
"""Train the four MMSeg models or SAN with portable paths; --smoke-iters is bounded."""
import argparse
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['deeplabv3plus', 'encnet', 'mask2former', 'segformer', 'san'])
    parser.add_argument('--recipe', required=True, choices=['real', 'real_cur', 'real_syn', 'real_cur_syn'])
    parser.add_argument('--mmseg-root', required=True, type=Path)
    parser.add_argument('--data-real', required=True, type=Path)
    parser.add_argument('--data-cur', type=Path)
    parser.add_argument('--data-syn', type=Path)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--init-checkpoint', type=Path, help='ADE20K/COCO-Stuff initialization, or a NavAble checkpoint for a smoke run')
    parser.add_argument('--from-scratch', action='store_true', help='Explicitly opt out of pretrained initialization (not the paper recipe)')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke-iters', type=int, default=0, help='Run this many optimizer iterations, without validation or checkpoint writes')
    parser.add_argument('--dry-run', action='store_true', help='Resolve config and verify data paths without building a model')
    parser.add_argument('--launcher', choices=['none', 'pytorch'], default='none')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.smoke_iters < 0 or args.workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Iteration/worker counts must be nonnegative and batch size positive')
    if not args.init_checkpoint and not args.from_scratch:
        parser.error('Provide --init-checkpoint, or explicitly choose --from-scratch')
    sources = [args.data_real]
    for kind, path in [('cur', args.data_cur), ('syn', args.data_syn)]:
        if kind in args.recipe.split('_'):
            if path is None:
                parser.error(f'--data-{kind} is required for {args.recipe}')
            sources.append(path)
    for path in sources:
        for folder in ['img_dir/train', 'ann_dir/train']:
            if not (path / folder).is_dir():
                parser.error(f'Missing dataset directory: {path / folder}')
    if args.init_checkpoint and not args.init_checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.init_checkpoint}')

    from navable.configs import load_config, register_plugins
    from navable.common import clear_pretraining, read_checkpoint
    from mmengine.runner import Runner
    from mmengine.hooks import Hook
    from mmseg.utils import register_all_modules
    register_all_modules()
    register_plugins(args.model)
    cfg = load_config(args.model, args.recipe, args.mmseg_root)
    # Retain native augmentation/loss/optimizer settings. Only source roots and
    # public runtime/logging are normalized here.
    dataset_type = 'BLVDatasetV2Fg' if args.model == 'san' else 'MyMMSegDataset'
    def dataset(root, split, pipeline):
        return dict(type=dataset_type, data_root=str(root.resolve()),
                    data_prefix=dict(img_path=f'img_dir/{split}', seg_map_path=f'ann_dir/{split}'),
                    pipeline=copy.deepcopy(pipeline))
    datasets = [dataset(path, 'train', cfg.train_pipeline) for path in sources]
    if args.model == 'san' and 'syn' in args.recipe.split('_'):
        datasets[0] = dict(type='RepeatDataset', times=6, dataset=datasets[0])
    cfg.train_dataloader.dataset = (datasets[0] if len(datasets) == 1 else dict(type='ConcatDataset', datasets=datasets))
    for split, key in [('val', 'val_dataloader'), ('test', 'test_dataloader')]:
        cfg[key].dataset = dataset(args.data_real, split, cfg.test_pipeline)
    for key in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        cfg[key].num_workers = args.workers
        cfg[key].persistent_workers = args.workers > 0
    if args.batch_size:
        cfg.train_dataloader.batch_size = args.batch_size
    cfg.work_dir = str(args.work_dir.resolve())
    cfg.launcher = args.launcher
    cfg.randomness = dict(seed=args.seed)
    cfg.visualizer = dict(type='SegLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
    cfg.default_hooks.visualization = dict(type='SegVisualizationHook', draw=False)
    cfg.load_from = None
    cfg.resume = False
    cfg.data_roots = [str(path.resolve()) for path in sources]
    cfg.navable_recipe = args.recipe
    cfg.navable_init_checkpoint = str(args.init_checkpoint.resolve()) if args.init_checkpoint else None
    clear_pretraining(cfg.model)
    if args.model in ('mask2former', 'san'):
        cfg.optim_wrapper.type = 'OptimWrapper'
        cfg.optim_wrapper.pop('loss_scale', None)
    if args.smoke_iters:
        # Avoid spending a two-step startup check on AMP loss-scaler calibration.
        cfg.optim_wrapper.type = 'OptimWrapper'
        cfg.optim_wrapper.pop('loss_scale', None)
        cfg.train_cfg.max_iters = args.smoke_iters
        cfg.train_cfg.val_begin = args.smoke_iters + 1
        cfg.train_cfg.val_interval = args.smoke_iters + 1
        cfg.val_dataloader = cfg.val_evaluator = cfg.val_cfg = None
        cfg.default_hooks.checkpoint = None
        cfg.default_hooks.logger.interval = 1
        cfg.train_dataloader.num_workers = 0
        cfg.train_dataloader.persistent_workers = False
        if args.batch_size is None:
            cfg.train_dataloader.batch_size = 2
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.dump(str(args.work_dir / 'resolved_config.py'))
    print(f'Config: {args.work_dir / "resolved_config.py"}', flush=True)
    if args.dry_run:
        return

    class InitializeWeights(Hook):
        priority = 'VERY_HIGH'
        def before_train(self, runner):
            if not args.init_checkpoint:
                return
            import torch
            weights = read_checkpoint(args.init_checkpoint)
            state = weights.get('state_dict', weights)
            model = runner.model.module if hasattr(runner.model, 'module') else runner.model
            expected = model.state_dict()
            differing = [k for k in state if k in expected and state[k].shape != expected[k].shape]
            # Classifiers/text buffers change shape when transferring ADE20K /
            # COCO-Stuff to NavAble. Surface all other mismatches.
            allowed = ('conv_seg', 'cls_embed', 'class_embed', 'class_weight', 'text', 'encmodule.fc', 'loss_decode')
            if any(not any(token in key for token in allowed) for key in differing):
                raise RuntimeError(f'Unexpected initialization shape mismatch: {differing}')
            state = {k: v for k, v in state.items() if k not in differing}
            report = model.load_state_dict(state, strict=False)
            missing = [k for k in report.missing_keys if not any(token in k for token in allowed)]
            if missing:
                raise RuntimeError(f'Initialization is missing non-classifier weights: {missing}')
            runner.logger.info(f'Initialization: excluded shapes={differing}; {report}')

    runner = Runner.from_cfg(cfg)
    runner.register_hook(InitializeWeights())
    if args.smoke_iters:
        class VerifySmokeSteps(Hook):
            def before_train(self, runner):
                import torch
                self.steps = 0
                def validate(optimizer, positional, keywords):
                    for group in optimizer.param_groups:
                        for parameter in group['params']:
                            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                                raise FloatingPointError('Non-finite smoke-test gradient before optimizer update')
                def stepped(optimizer, positional, keywords):
                    self.steps += 1
                self.before_handle = runner.optim_wrapper.optimizer.register_step_pre_hook(validate)
                self.handle = runner.optim_wrapper.optimizer.register_step_post_hook(stepped)
            def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
                import torch
                for name, parameter in runner.model.named_parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(f'Non-finite smoke-test gradient: {name}')
            def after_train(self, runner):
                self.handle.remove()
                self.before_handle.remove()
                if self.steps != args.smoke_iters:
                    raise RuntimeError(f'Expected {args.smoke_iters} optimizer steps, observed {self.steps}')
                runner.logger.info(f'Verified {self.steps} optimizer steps with finite gradients')
        runner.register_hook(VerifySmokeSteps())
    runner.train()


if __name__ == '__main__':
    main()
