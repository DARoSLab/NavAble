"""Architecture adapters. Each model keeps its native preprocessing and precision."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .common import CLASSES, PROMPTS, ROOT, clear_pretraining, read_checkpoint


def build_predictor(args):
    if args.model in ('deeplabv3plus', 'encnet', 'mask2former', 'segformer', 'san'):
        return mmseg_predictor(args)
    if args.model == 'sam3':
        return sam3_predictor(args)
    if args.model == 'segman':
        return segman_predictor(args)
    return zero_shot_predictor(args)


def mmseg_predictor(args):
    from mmseg.apis import init_model, inference_model
    from .configs import parse_config, load_config, SAN
    checkpoint = read_checkpoint(args.checkpoint)
    if args.config:
        from mmengine.config import Config
        cfg = Config.fromfile(str(args.config), import_custom_modules=False)
    elif args.model == 'san' and args.zero_shot:
        if not args.mmseg_root:
            raise ValueError('SAN zero-shot requires --mmseg-root')
        cfg = load_config('san', 'zeroshot', args.mmseg_root)
    else:
        embedded = checkpoint.get('meta', {}).get('cfg')
        if not isinstance(embedded, str):
            raise ValueError('No embedded config; supply a resolved --config')
        cfg = parse_config(embedded)
    cfg.pop('custom_imports', None)
    if args.model == 'san':
        sys.path.insert(0, str(SAN))
        import blv_pipeline.mmseg_plugins.decode_heads.blv_san_head  # noqa: F401
        vocabulary = list(cfg.model.text_encoder.vocabulary)
        vocabulary[-1] = args.door_prompt
        cfg.model.text_encoder.vocabulary = tuple(vocabulary)
    clear_pretraining(cfg.model)
    model = init_model(cfg, checkpoint=None, device=args.device)
    state = checkpoint['state_dict']
    if args.model == 'san' and args.zero_shot:
        expected = model.state_dict()
        mismatch = [k for k, v in state.items() if k in expected and v.shape != expected[k].shape]
        if any('text' not in k and 'class_weight' not in k for k in mismatch):
            raise RuntimeError(f'Unexpected checkpoint mismatch: {mismatch}')
        report = model.load_state_dict({k: v for k, v in state.items() if k not in mismatch}, strict=False)
        if any('text' not in k and 'class_weight' not in k for k in report.missing_keys + report.unexpected_keys):
            raise RuntimeError(f'Incomplete checkpoint: {report}')
    else:
        model.load_state_dict(state, strict=True)
    model.dataset_meta = dict(classes=CLASSES)
    model.eval()
    cfg.dump(str(args.out_dir / 'inference_config.py'))

    def predict(path):
        result = inference_model(model, str(path))
        logits = result.get('seg_logits')
        if logits is not None:
            import torch
            if not torch.isfinite(logits.data).all():
                raise RuntimeError(f'Non-finite logits for {path}')
        pred = result.pred_sem_seg.data[0].cpu().numpy()
        if args.model == 'san':
            pred = np.where(pred < 11, pred + 1, 0)
        return pred.astype(np.uint8)
    return predict


def sam3_predictor(args):
    import torch
    sys.path.insert(0, str(ROOT / 'evaluation-code/sam3'))
    from navable_sam3.fp32_eval import install_fp32_mlp
    from navable_sam3.semantic import merge_class_instances
    install_fp32_mlp()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(
        device='cpu', load_from_HF=False,
        checkpoint_path=str(args.checkpoint) if args.zero_shot else None,
        enable_inst_interactivity=False, compile=False)
    if not args.zero_shot:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)['model']
        model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()
    confidence = args.confidence if args.confidence is not None else (0.25 if args.zero_shot else 0.5)
    processor = Sam3Processor(model, resolution=1008, device=args.device, confidence_threshold=confidence)
    prompts = list(PROMPTS if args.zero_shot else CLASSES[1:])
    prompts[-1] = args.door_prompt
    (args.out_dir / 'prompts.json').write_text(json.dumps(prompts, indent=2) + '\n')

    def predict(path):
        image = Image.open(path).convert('RGB')
        state = processor.set_image(image)
        semantic = torch.zeros((image.height, image.width), dtype=torch.uint8, device=args.device)
        best = torch.zeros_like(semantic, dtype=torch.float32)
        for class_id, prompt in enumerate(prompts, 1):
            processor.reset_all_prompts(state)
            state = processor.set_text_prompt(prompt=prompt, state=state)
            if not args.zero_shot:
                merge_class_instances(semantic, best, state['masks_logits'], state['scores'], class_id,
                                      confidence_threshold=confidence)
            else:
                probabilities = state['masks_logits']
                if probabilities.ndim == 4:
                    probabilities = probabilities[:, 0]
                for probability, score in zip(probabilities, state['scores'].reshape(-1)):
                    update = (probability > 0.5) & (score > best) & (score > confidence)
                    semantic[update], best[update] = class_id, score
        processor.reset_all_prompts(state)
        return semantic.cpu().numpy()
    return predict


def segman_predictor(args):
    import torch
    import torch.nn.functional as F
    import mmcv
    if not args.segman_root:
        raise ValueError('SegMAN requires --segman-root pointing to the upstream repository')
    source = args.segman_root.resolve()
    sys.path.insert(0, str(source / 'kernels/selective_scan'))
    if args.segman_adapter:
        sys.path.insert(0, str(args.segman_adapter.resolve().parent))
        import segman_compat.segman_encoder  # noqa: F401
        import segman_compat.segman_decoder  # noqa: F401
        from mmengine.config import Config
        from mmengine.model import revert_sync_batchnorm
        from mmseg.registry import MODELS
        from mmseg.utils import register_all_modules
        register_all_modules()
        build = MODELS.build
    else:
        sys.path.insert(0, str(source / 'segmentation'))
        from mmcv import Config
        from mmcv.cnn.utils import revert_sync_batchnorm
        from mmseg.models import build_segmentor
        build = build_segmentor
    cfg = Config.fromfile(str(args.config or ROOT / 'evaluation-code/segman/configs/segman_b_real.py'))
    cfg.model.pretrained = cfg.model.backbone.pretrained = cfg.model.train_cfg = None
    model = build(cfg.model)
    model.load_state_dict(read_checkpoint(args.checkpoint)['state_dict'], strict=True)
    model = revert_sync_batchnorm(model).to(args.device).eval()
    mean, std = (np.array(cfg.img_norm_cfg[k], dtype=np.float32) for k in ('mean', 'std'))
    align = cfg.model.decode_head.align_corners

    def predict(path):
        image = mmcv.imread(str(path))
        original = image.shape[:2]
        image = mmcv.imrescale(image, (2048, 512))
        h, w = image.shape[:2]
        image = mmcv.imresize(image, (math.ceil(w/32)*32, math.ceil(h/32)*32), interpolation='bilinear')
        image = (image[..., ::-1].astype(np.float32) - mean) / std
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(args.device)
        logits = model.decode_head(model.extract_feat(tensor))
        logits = F.interpolate(logits, size=tensor.shape[-2:], mode='bilinear', align_corners=align)
        logits = F.interpolate(logits, size=original, mode='bilinear', align_corners=align)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f'Non-finite logits for {path}')
        return logits.argmax(1)[0].byte().cpu().numpy()
    return predict


def zero_shot_predictor(args):
    import torch
    import torch.nn.functional as F
    if not args.upstream_root:
        raise ValueError('CAT-Seg, SED and YOLOE require --upstream-root')
    source = args.upstream_root.resolve()
    sys.path.insert(0, str(source))
    if args.model == 'sed':
        sys.path.insert(0, str(source / 'open_clip/src'))
    if args.model == 'yoloe':
        sys.path.insert(0, str(source / 'third_party/CLIP'))
        os.chdir(source)  # Upstream loads mobileclip_blt.pt relative to its root.
        from ultralytics import YOLOE
        model = YOLOE(str(args.checkpoint)).to(args.device)
        prompts = list(PROMPTS)
        prompts[-1] = args.door_prompt
        model.set_classes(prompts, model.get_text_pe(prompts))
        confidence = args.confidence if args.confidence is not None else 0.05
        def predict(path):
            result = model.predict(str(path), conf=confidence, retina_masks=True, verbose=False, device=args.device)[0]
            h, w = result.orig_shape
            scores = np.zeros((11, h, w), dtype=np.float32)
            if result.masks is not None:
                for mask, cls, score in zip(result.masks.data, result.boxes.cls, result.boxes.conf):
                    mask = mask.float()[None, None]
                    if mask.shape[-2:] != (h, w):
                        mask = F.interpolate(mask, size=(h, w), mode='nearest')
                    active = mask[0, 0].cpu().numpy() > 0.5
                    c = int(cls)
                    if 0 <= c < 11:
                        scores[c, active] = np.maximum(scores[c, active], float(score))
            pred = scores.argmax(0).astype(np.uint8) + 1
            pred[scores.max(0) == 0] = 0
            return pred
    else:
        # Reuse the paper builders, including CAT-Seg sliding windows and SED's
        # vendored dense CLIP. Only the surrounding paths/output are generalized.
        os.environ['NAVABLE_UPSTREAM_ROOT'] = str(source)
        script = ROOT / 'evaluation-code/zero-shot' / args.model / f'run_{args.model}_eval.py'
        spec = importlib.util.spec_from_file_location('navable_native_zeroshot', script)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        prompts = json.loads((ROOT / 'evaluation-code/zero-shot/configs/blv_classes_with_bg.json').read_text())
        prompts[10] = args.door_prompt
        vocab = args.out_dir / 'prompts.json'
        vocab.write_text(json.dumps(prompts, indent=2) + '\n')
        os.chdir(source)
        builder = native.build_catseg if args.model == 'catseg' else native.build_sed
        cfg, model = builder('large', vocab, args.checkpoint)
        model.to(args.device)
        aug = native.T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST]*2, cfg.INPUT.MAX_SIZE_TEST)
        (args.out_dir / 'inference_config.yaml').write_text(cfg.dump())
        def predict(path):
            image = np.asarray(Image.open(path).convert('RGB'))
            h, w = image.shape[:2]
            image = aug.get_transform(image).apply_image(image)
            tensor = torch.as_tensor(image.astype('float32').transpose(2, 0, 1))
            probs = model([dict(image=tensor, height=h, width=w)])[0]['sem_seg'].float()
            if probs.shape[-2:] != (h, w):
                probs = F.interpolate(probs[None], size=(h, w), mode='bilinear', align_corners=False)[0]
            if not torch.isfinite(probs).all():
                raise RuntimeError(f'Non-finite predictions for {path}')
            labels = probs.argmax(0).cpu().numpy()
            return np.where(labels < 11, labels + 1, 0).astype(np.uint8)
    (args.out_dir / 'prompts.json').write_text(json.dumps(prompts, indent=2) + '\n')
    return predict
