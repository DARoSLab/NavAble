#!/usr/bin/env python3
"""
Real COCO annotations (annotations_adjusted.json per class folder) -> one COCO dataset per split.

Output: <out-root>/{train,valid,test}/{images/,_annotations.coco.json}; file names are
<split>__<class>__<image id>__<original name>, categories use the fixed NavAble ids 0..11.
This is the SAM3 training format and the input of realmmseg_process.py.

python realsamdata_generate.py --real-root raw_dataset --out-root sam_dataset
"""
import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


CLASS_NAME_TO_ID = {
    "background": 0,
    "elevator": 1,
    "elevator_button": 2,
    "door_button": 3,
    "crosswalk": 4,
    "pedestrian_signal": 5,
    "aps_button": 6,
    "bus_stop": 7,
    "bus_stop_sign": 8,
    "handrail": 9,
    "escalator": 10,
    "turnstile": 11,
}

TARGET_CATEGORIES = [
    {"id": cid, "name": name}
    for name, cid in sorted(CLASS_NAME_TO_ID.items(), key=lambda x: x[1])
]

CLASS_COLORS = {
    0: (80, 80, 80),
    1: (30, 144, 255),
    2: (0, 255, 255),
    3: (255, 0, 255),
    4: (255, 165, 0),
    5: (186, 85, 211),
    6: (50, 205, 50),
    7: (220, 20, 60),
    8: (255, 255, 0),
    9: (255, 105, 180),
    10: (0, 191, 255),
    11: (124, 252, 0),
}


def norm_name(s: str) -> str:
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")


def map_category_name_to_target_id(name: str) -> Optional[int]:
    n = norm_name(name)

    if n in {"background", "unlabelled", "unlabeled"}:
        return None

    mapping = {
        "elevator": CLASS_NAME_TO_ID["elevator"],

        "elevator_button": CLASS_NAME_TO_ID["elevator_button"],
        "elevatorbutton": CLASS_NAME_TO_ID["elevator_button"],
        "elevatorrequestbuttons": CLASS_NAME_TO_ID["elevator_button"],

        "door_button": CLASS_NAME_TO_ID["door_button"],
        "doorbutton": CLASS_NAME_TO_ID["door_button"],
        "accessibility_button": CLASS_NAME_TO_ID["door_button"],

        "crosswalk": CLASS_NAME_TO_ID["crosswalk"],
        "cross_walk": CLASS_NAME_TO_ID["crosswalk"],
        "pedestriancrossing": CLASS_NAME_TO_ID["crosswalk"],
        "pedestriancrossing_roadmarkings": CLASS_NAME_TO_ID["crosswalk"],

        "pedestrian_signal": CLASS_NAME_TO_ID["pedestrian_signal"],
        "pedestrian_signal_light": CLASS_NAME_TO_ID["pedestrian_signal"],
        "pedestriansignal": CLASS_NAME_TO_ID["pedestrian_signal"],
        "traffic_signal": CLASS_NAME_TO_ID["pedestrian_signal"],

        "aps_button": CLASS_NAME_TO_ID["aps_button"],
        "push_button": CLASS_NAME_TO_ID["aps_button"],
        "pedestrian_button": CLASS_NAME_TO_ID["aps_button"],
        "nyccrosswalk": CLASS_NAME_TO_ID["aps_button"],
        "mesh": CLASS_NAME_TO_ID["aps_button"],

        "bus_stop": CLASS_NAME_TO_ID["bus_stop"],
        "busstop": CLASS_NAME_TO_ID["bus_stop"],

        "bus_stop_sign": CLASS_NAME_TO_ID["bus_stop_sign"],
        "bus_stop_sign_stand": CLASS_NAME_TO_ID["bus_stop_sign"],
        "busstop_sign": CLASS_NAME_TO_ID["bus_stop_sign"],
        "busstopsignstand": CLASS_NAME_TO_ID["bus_stop_sign"],

        "handrail": CLASS_NAME_TO_ID["handrail"],
        "escalator": CLASS_NAME_TO_ID["escalator"],
        "turnstile": CLASS_NAME_TO_ID["turnstile"],
    }

    if n in CLASS_NAME_TO_ID:
        return CLASS_NAME_TO_ID[n]

    return mapping.get(n)


def is_polygon_seg(seg: Any) -> bool:
    if not isinstance(seg, list) or len(seg) == 0:
        return False

    if isinstance(seg[0], list):
        return all(isinstance(v, (int, float)) for poly in seg for v in poly)

    return all(isinstance(v, (int, float)) for v in seg)


def normalize_seg(seg: Any) -> List[List[float]]:
    if isinstance(seg, list) and len(seg) > 0:
        if isinstance(seg[0], list):
            return [list(map(float, poly)) for poly in seg if len(poly) >= 6]

        if all(isinstance(v, (int, float)) for v in seg) and len(seg) >= 6:
            return [list(map(float, seg))]

    return []


def bbox_from_polygon_list(seg_list: List[List[float]]) -> List[float]:
    xs, ys = [], []

    for poly in seg_list:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        xs.extend(pts[:, 0].tolist())
        ys.extend(pts[:, 1].tolist())

    if not xs:
        return [0.0, 0.0, 0.0, 0.0]

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def area_from_polygon(seg_list: List[List[float]]) -> float:
    total = 0.0

    for poly in seg_list:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            total += abs(cv2.contourArea(pts))

    return float(total)


def draw_overlay(image: np.ndarray, anns: List[Dict[str, Any]], alpha: float = 0.8) -> np.ndarray:
    base = image.copy()
    paint = image.copy()

    for ann in anns:
        cid = int(ann["category_id"])

        if cid == CLASS_NAME_TO_ID["background"]:
            continue

        color_rgb = CLASS_COLORS.get(cid, (255, 255, 255))
        color_bgr = tuple(reversed(color_rgb))

        for poly in ann["segmentation"]:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)

            if len(pts) < 3:
                continue

            cv2.fillPoly(paint, [pts], color_bgr)
            cv2.polylines(paint, [pts], True, (255, 255, 255), 2)

    return cv2.addWeighted(paint, alpha, base, 1 - alpha, 0)


def find_split_json_files(real_root: Path) -> List[Path]:
    """
    Only use adjusted annotations
    """
    files = sorted(list(real_root.rglob("annotations_adjusted.json")))

    uniq, seen = [], set()
    for p in files:
        rp = p.resolve()
        if rp not in seen:
            uniq.append(p)
            seen.add(rp)

    return uniq



def infer_split_from_path(real_root: Path, jf: Path) -> str:
    rel_parts = jf.relative_to(real_root).parts

    for part in rel_parts:
        if part in {"train", "valid", "val", "test"}:
            return "valid" if part == "val" else part

    stem = jf.stem.replace("_adjusted", "")

    if stem == "val":
        return "valid"

    return stem


def infer_dataset_dir(jf: Path) -> Path:
    """
    Case A:
        raw_dataset/test/aps_button/annotations_adjusted.json
        -> dataset_dir = raw_dataset/test/aps_button

    Case B:
        raw_dataset/test/aps_button/annotations.json
        -> dataset_dir = raw_dataset/test/aps_button

    Case C:
        raw_dataset/some_dataset/annotations/test_adjusted.json
        -> dataset_dir = raw_dataset/some_dataset
    """

    if jf.name in {"annotations.json", "annotations_adjusted.json"}:
        return jf.parent

    if jf.parent.name == "annotations":
        return jf.parent.parent

    return jf.parent


def build_project_name(real_root: Path, dataset_dir: Path) -> str:
    try:
        rel_parts = dataset_dir.relative_to(real_root).parts
    except ValueError:
        rel_parts = dataset_dir.parts[-2:]

    cleaned = [
        part.strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
        for part in rel_parts
    ]

    return "__".join(cleaned)


def extract_candidate_names(raw_value: str) -> List[str]:
    value = str(raw_value).strip()

    if not value:
        return []

    candidates = []

    for name in {
        Path(value).name,
        PureWindowsPath(value).name,
        value.replace("\\", "/").split("/")[-1],
    }:
        cleaned = str(name).strip()

        if cleaned:
            candidates.append(cleaned)

    return candidates


def build_relative_candidates(raw_value: str) -> List[Path]:
    value = str(raw_value).strip()

    if not value:
        return []

    candidates: List[Path] = []

    for normalized in [value, value.replace("\\", "/")]:
        parts = [part for part in normalized.split("/") if part not in {"", "."}]

        if not parts:
            continue

        candidate = Path(*parts)

        if candidate not in candidates:
            candidates.append(candidate)

    return candidates


def get_dataset_file_index(dataset_dir: Path, cache: Dict[str, Any]) -> Dict[str, List[Path]]:
    index_key = f"index::{dataset_dir.resolve()}"

    if index_key in cache:
        return cache[index_key]

    file_index: Dict[str, List[Path]] = defaultdict(list)

    for path in dataset_dir.rglob("*"):
        if path.is_file():
            file_index[path.name].append(path)

    cache[index_key] = file_index

    return file_index


def get_root_file_index(real_root: Path, cache: Dict[str, Any]) -> Dict[str, List[Path]]:
    index_key = f"root-index::{real_root.resolve()}"

    if index_key in cache:
        return cache[index_key]

    file_index: Dict[str, List[Path]] = defaultdict(list)

    for path in real_root.rglob("*"):
        if path.is_file():
            file_index[path.name].append(path)

    cache[index_key] = file_index

    return file_index


def resolve_image_path(
    real_root: Path,
    dataset_dir: Path,
    split: str,
    img_item: Dict[str, Any],
    cache: Dict[str, Any],
) -> Optional[Path]:
    raw_fn = str(img_item.get("file_name", "")).strip()

    if not raw_fn:
        return None

    raw_path = str(img_item.get("path", "")).strip()

    candidate_names = []

    for name in extract_candidate_names(raw_fn) + extract_candidate_names(raw_path):
        if name not in candidate_names:
            candidate_names.append(name)

    normalized_names = []

    for name in candidate_names:
        if name not in normalized_names:
            normalized_names.append(name)

        for prefix in ("train_", "valid_", "val_", "test_"):
            if name.startswith(prefix):
                stripped = name[len(prefix):]
                if stripped and stripped not in normalized_names:
                    normalized_names.append(stripped)

    candidate_names = normalized_names

    candidates: List[Path] = []

    for raw_value in [raw_fn, raw_path]:
        if not raw_value:
            continue

        for relative_candidate in build_relative_candidates(raw_value):
            candidates.extend(
                [
                    dataset_dir / relative_candidate,
                    dataset_dir.parent / relative_candidate,
                    dataset_dir.parent.parent / relative_candidate,
                ]
            )

    for name in candidate_names:
        candidates.extend(
            [
                dataset_dir / "images" / split / name,
                dataset_dir / "images" / "train" / name,
                dataset_dir / "images" / "valid" / name,
                dataset_dir / "images" / "val" / name,
                dataset_dir / "images" / "test" / name,
                dataset_dir / "images" / name,
                dataset_dir / name,
            ]
        )

    for raw_value in [raw_path, raw_fn]:
        if not raw_value:
            continue

        p = Path(raw_value)

        if p.exists() and p.is_file():
            candidates.insert(0, p)

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    for key in candidate_names:
        cache_key = f"{dataset_dir}|{split}|{key}"

        if (
            key
            and cache_key in cache
            and cache[cache_key].exists()
            and cache[cache_key].is_file()
        ):
            return cache[cache_key]

    file_index = get_dataset_file_index(dataset_dir, cache)

    for key in candidate_names:
        hits = file_index.get(key, [])

        if hits:
            cache[f"{dataset_dir}|{split}|{key}"] = hits[0]
            return hits[0]

    root_file_index = get_root_file_index(real_root, cache)

    for key in candidate_names:
        hits = root_file_index.get(key, [])

        if hits:
            cache[f"{dataset_dir}|{split}|{key}"] = hits[0]
            return hits[0]

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", default="real-data")
    ap.add_argument("--out-root", default="samdata_real")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    real_root = Path(args.real_root)
    out_root = Path(args.out_root)

    if not real_root.exists():
        print(f"[ERROR] real_root does not exist: {real_root}")
        return

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)

    for split in ["train", "valid", "test"]:
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / "overlays" / split).mkdir(parents=True, exist_ok=True)

    json_files = find_split_json_files(real_root)

    if not json_files:
        print(f"[ERROR] no json files in {real_root}")
        return

    print(f"[INFO] found json files: {len(json_files)}")

    split_map: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "valid": [],
        "test": [],
    }

    unknown_name_counter = Counter()
    non_polygon_skipped = 0
    image_not_found = 0
    image_find_cache: Dict[str, Any] = {}

    for jf_idx, jf in enumerate(json_files, 1):
        split = infer_split_from_path(real_root, jf)

        if split not in {"train", "valid", "test"}:
            print(f"[SKIP] unknown split={split}, file={jf}")
            continue

        dataset_dir = infer_dataset_dir(jf)
        project_name = build_project_name(real_root, dataset_dir)

        with jf.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        cats = {int(c["id"]): c.get("name", "") for c in coco.get("categories", [])}
        images = {int(i["id"]): i for i in coco.get("images", [])}

        anns_by_img = defaultdict(list)

        for ann in coco.get("annotations", []):
            if not isinstance(ann, dict):
                continue

            src_cat_id = ann.get("category_id")

            if src_cat_id is None:
                continue

            src_name = cats.get(int(src_cat_id), "")
            tgt_id = map_category_name_to_target_id(src_name)

            if tgt_id is None:
                if norm_name(src_name) not in {"background", "unlabelled", "unlabeled"}:
                    unknown_name_counter[src_name] += 1
                continue

            seg_raw = ann.get("segmentation")

            if not is_polygon_seg(seg_raw):
                non_polygon_skipped += 1
                continue

            seg = normalize_seg(seg_raw)

            if not seg:
                non_polygon_skipped += 1
                continue

            bbox = ann.get("bbox")

            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = bbox_from_polygon_list(seg)

            area = ann.get("area")

            if area is None or not isinstance(area, (int, float)):
                area = area_from_polygon(seg)

            anns_by_img[int(ann["image_id"])].append(
                {
                    "category_id": int(tgt_id),
                    "segmentation": seg,
                    "bbox": [float(x) for x in bbox],
                    "area": float(area),
                    "iscrowd": int(ann.get("iscrowd", 0)),
                }
            )

        for old_img_id in sorted(images.keys()):
            img_item = images[old_img_id]

            img_path = resolve_image_path(
                real_root=real_root,
                dataset_dir=dataset_dir,
                split=split,
                img_item=img_item,
                cache=image_find_cache,
            )

            if img_path is None:
                image_not_found += 1
                print(
                    f"[MISS] image not found: project={project_name}, split={split}, "
                    f"file={img_item.get('file_name')}"
                )
                continue

            split_map[split].append(
                {
                    "project_name": project_name,
                    "img_item": img_item,
                    "img_path": img_path,
                    "anns": anns_by_img.get(old_img_id, []),
                }
            )

        print(
            f"[{jf_idx}/{len(json_files)}] loaded: "
            f"split={split}, project={project_name}, images={len(images)}, file={jf}"
        )

    total_img = 0
    total_ann = 0
    class_counter = Counter()

    for split in ["train", "valid", "test"]:
        out_images = []
        out_annotations = []
        ann_id = 1
        img_id = 1

        split_samples = split_map[split]
        n = len(split_samples)

        print(f"\n[INFO] writing split={split}, samples={n}")

        for i, s in enumerate(split_samples, 1):
            project_name = s["project_name"]
            img_item = s["img_item"]
            src_img = s["img_path"]
            anns = s["anns"]

            if not src_img.is_file():
                print(f"[SKIP] not file: {src_img}")
                continue

            current_anns = []
            split_anns_for_overlay = []

            for a in anns:
                current_anns.append(
                    {
                        "id": None,
                        "image_id": img_id,
                        "category_id": a["category_id"],
                        "segmentation": a["segmentation"],
                        "bbox": a["bbox"],
                        "area": a["area"],
                        "iscrowd": a["iscrowd"],
                    }
                )

                split_anns_for_overlay.append(
                    {
                        "category_id": a["category_id"],
                        "segmentation": a["segmentation"],
                    }
                )

            if len(current_anns) == 0:
                continue

            raw_file_name = str(img_item.get("file_name", "unknown.png"))
            base_file_name = Path(raw_file_name).name
            safe_base = base_file_name.replace("/", "_").replace("\\", "_")
            unified_name = f"{project_name}__{img_item['id']}__{safe_base}"

            dst_img = out_root / split / "images" / unified_name
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)

            w = int(img_item.get("width", 0) or 0)
            h = int(img_item.get("height", 0) or 0)

            if w == 0 or h == 0:
                im = cv2.imread(str(dst_img))
                if im is not None:
                    h, w = im.shape[:2]

            out_images.append(
                {
                    "id": img_id,
                    "file_name": unified_name,
                    "width": w,
                    "height": h,
                }
            )

            for ann in current_anns:
                ann["id"] = ann_id
                out_annotations.append(ann)
                class_counter[ann["category_id"]] += 1
                ann_id += 1

            img_np = cv2.imread(str(dst_img), cv2.IMREAD_COLOR)

            if img_np is not None:
                ov = draw_overlay(img_np, split_anns_for_overlay, alpha=0.8)
                overlay_rel = f"{project_name}/{img_item['id']}__{safe_base}"
                ov_path = out_root / "overlays" / split / overlay_rel
                ov_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ov_path), ov)

            total_img += 1
            total_ann += len(current_anns)

            print(f"[{split}] [{i}/{n}] {unified_name} anns={len(current_anns)}")

            img_id += 1

        with (out_root / split / "_annotations.coco.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "images": out_images,
                    "annotations": out_annotations,
                    "categories": TARGET_CATEGORIES,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    print("\n=== Done ===")
    print(f"out_root: {out_root}")
    print(f"total_images: {total_img}")
    print(f"total_annotations: {total_ann}")
    print(f"image_not_found: {image_not_found}")

    print("\nclass counts:")

    for c in TARGET_CATEGORIES:
        print(f"  {c['id']} {c['name']}: {class_counter[c['id']]}")

    if unknown_name_counter:
        print("\n[WARN] unmapped source category names:")

        for k, v in unknown_name_counter.most_common():
            print(f"  {k!r}: {v}")

    if non_polygon_skipped > 0:
        print(f"\n[WARN] non-polygon skipped: {non_polygon_skipped}")


if __name__ == "__main__":
    main()
