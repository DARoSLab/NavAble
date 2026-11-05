#!/usr/bin/env python3
"""Build a flattened subset of collected_data, balanced by either images or annotations.

Image mode (default):
  k frames per trajectory via multi-modal Gaussian; per-class k chosen so each class yields
  ~target frames. Output layout: dst/<class>/<modality>/<stem>.<ext>.

Annotation mode:
  Pre-sample K candidates per trajectory, count per-class annotations on each, then greedily
  fill until every (required) class hits a soft-floor target. Output layout (pooled):
  dst/<modality>/<stem>.<ext>; manifest carries the source class.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CANONICAL_CLASSES: tuple[str, ...] = (
    "aps_button",
    "bus_stop",
    "bus_stop_sign",
    "crosswalk",
    "door_button",
    "elevator",
    "elevator_button",
    "escalator",
    "handrail",
    "pedestrian_signal",
    "turnstile",
)
CLASS_INDEX: dict[str, int] = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
N_CLASSES: int = len(CANONICAL_CLASSES)

MODALITIES: list[tuple[str, str]] = [
    ("rgb",                              "rgb_{idx:06d}.png"),
    ("bounding_box_2d_tight",            "bounding_box_2d_tight_{idx:06d}.npy"),
    ("bounding_box_2d_tight_labels",     "bounding_box_2d_tight_labels_{idx:06d}.json"),
    ("bounding_box_2d_tight_prim_paths", "bounding_box_2d_tight_prim_paths_{idx:06d}.json"),
    ("semantic_segmentation",            "semantic_segmentation_{idx:06d}.png"),
    ("semantic_segmentation_labels",     "semantic_segmentation_labels_{idx:06d}.json"),
]

IMAGE_MANIFEST_FIELDNAMES: list[str] = [
    "class",
    "location",
    "sublocation",
    "asset",
    "trajectory",
    "n_frames",
    "sampled_index",
    "mode",
    "new_basename",
]

ANNOTATION_MANIFEST_FIELDNAMES: list[str] = [
    "primary_class",
    "location",
    "sublocation",
    "asset",
    "trajectory",
    "n_frames",
    "sampled_index",
    "new_basename",
    "n_annotations",
    *[f"vec_{class_name}" for class_name in CANONICAL_CLASSES],
]


@dataclass(frozen=True)
class Trajectory:
    path: Path
    rel_parts: tuple[str, ...]
    class_name: str
    location: str
    sublocation: str
    asset: str
    traj_name: str
    n_frames: int


@dataclass
class CandidateFrame:
    traj: Trajectory
    idx: int
    vec: np.ndarray  # int32, shape (N_CLASSES,)
    n_anns: int
    tie_hash: int = field(default=0)


def discover_trajectories(src: Path) -> list[Trajectory]:
    """Walk src and return every directory containing metadata.txt as a Trajectory."""
    out: list[Trajectory] = []
    for dirpath, dirnames, filenames in os.walk(src):
        if "metadata.txt" not in filenames:
            continue
        path = Path(dirpath)
        rel = path.relative_to(src)
        parts = rel.parts
        # Expected: (class, location, [sublocation,] asset, traj)  -> length 4 or 5
        if len(parts) == 4:
            class_name, location, asset, traj_name = parts
            sublocation = "NA"
        elif len(parts) == 5:
            class_name, location, sublocation, asset, traj_name = parts
        else:
            print(f"[warn] skipping unexpected path depth: {rel}", file=sys.stderr)
            continue

        n_frames = sum(
            1 for f in filenames if f.startswith("rgb_") and f.endswith(".png")
        )
        if n_frames == 0:
            print(f"[warn] no rgb frames in {rel}", file=sys.stderr)
            continue

        out.append(
            Trajectory(
                path=path,
                rel_parts=parts,
                class_name=class_name,
                location=location,
                sublocation=sublocation,
                asset=asset,
                traj_name=traj_name,
                n_frames=n_frames,
            )
        )
    out.sort(key=lambda t: t.rel_parts)
    return out


def sample_k(n: int, k: int, rng: np.random.Generator) -> list[int]:
    """Sample k distinct frame indices via a k-mode Gaussian mixture.

    Modes are placed at percentiles (i+0.5)/k so they tile [0, n-1] evenly and frames
    end up farther apart on average than uniform sampling. If k >= n, return all indices.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    if k >= n:
        return list(range(n))

    last = n - 1
    # Half a bucket width: keeps each mode mostly inside its slot so frames stay separated.
    std = max(0.5 * last / k, 0.5)

    chosen: set[int] = set()
    for i in range(k):
        mu = (i + 0.5) / k * last
        # Draw until we land on an unused index; bounded retries then fall back to nearest free.
        for _ in range(32):
            idx = int(round(np.clip(rng.normal(mu, std), 0, last)))
            if idx not in chosen:
                chosen.add(idx)
                break
        else:
            # Walk outward from mu to find a free index.
            base = int(round(np.clip(mu, 0, last)))
            for delta in range(n):
                for cand in (base - delta, base + delta):
                    if 0 <= cand <= last and cand not in chosen:
                        chosen.add(cand)
                        break
                else:
                    continue
                break
    return sorted(chosen)


def compute_k_per_class(
    trajectories: list[Trajectory],
    target_per_class: int,
) -> dict[str, int]:
    """Pick k per class so n_traj * k is closest to target_per_class (k >= 1)."""
    counts: dict[str, int] = {}
    for t in trajectories:
        counts[t.class_name] = counts.get(t.class_name, 0) + 1
    return {c: max(1, round(target_per_class / n)) for c, n in counts.items()}


def traj_rng(global_seed: int, traj: Trajectory) -> np.random.Generator:
    h = hashlib.blake2b("/".join(traj.rel_parts).encode(), digest_size=8).digest()
    sub_seed = int.from_bytes(h, "big") ^ global_seed
    return np.random.default_rng(sub_seed & ((1 << 63) - 1))


def new_basename_stem(traj: Trajectory, idx: int) -> str:
    return (
        f"{traj.class_name}__{traj.location}__{traj.sublocation}__"
        f"{traj.asset}__{traj.traj_name}__frame_{idx:06d}"
    )


def emit_frame(
    traj: Trajectory,
    idx: int,
    dst_root: Path,
    dry_run: bool,
    pooled: bool = False,
) -> list[tuple[Path, Path]]:
    """Plan (and execute unless dry_run) the 6 file copies for one frame. Returns (src, dst) pairs.

    pooled=False: dst/<class>/<modality>/<stem>.<ext>  (image mode)
    pooled=True : dst/<modality>/<stem>.<ext>          (annotation mode)
    """
    stem = new_basename_stem(traj, idx)
    pairs: list[tuple[Path, Path]] = []
    for modality, pattern in MODALITIES:
        src_name = pattern.format(idx=idx)
        src = traj.path / src_name
        ext = Path(src_name).suffix
        if pooled:
            dst = dst_root / modality / f"{stem}{ext}"
        else:
            dst = dst_root / traj.class_name / modality / f"{stem}{ext}"
        if not src.exists():
            raise FileNotFoundError(f"missing source frame: {src}")
        pairs.append((src, dst))

    if not dry_run:
        for src, dst in pairs:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return pairs


def ensure_class_tree(dst_root: Path, classes: set[str]) -> None:
    for class_name in sorted(classes):
        for modality, _ in MODALITIES:
            (dst_root / class_name / modality).mkdir(parents=True, exist_ok=True)


def ensure_modality_tree(dst_root: Path) -> None:
    for modality, _ in MODALITIES:
        (dst_root / modality).mkdir(parents=True, exist_ok=True)


def emit_frame_pooled(
    traj: Trajectory,
    idx: int,
    dst_root: Path,
    dry_run: bool,
) -> list[tuple[Path, Path]]:
    return emit_frame(traj, idx, dst_root, dry_run, pooled=True)


def compute_target_from_percentage(percentage: float, grand_total: int) -> int:
    return round(percentage * grand_total / N_CLASSES)


def compute_grand_totals(candidates: list[CandidateFrame]) -> tuple[np.ndarray, int]:
    if not candidates:
        per_class = np.zeros(N_CLASSES, dtype=np.int64)
    else:
        per_class = np.sum(
            np.stack([c.vec.astype(np.int64) for c in candidates], axis=0),
            axis=0,
        )
    return per_class, int(per_class.sum())


def vector_to_class_dict(vec: np.ndarray) -> dict[str, int]:
    return {class_name: int(vec[i]) for i, class_name in enumerate(CANONICAL_CLASSES)}


def print_generated_stats(total_images_selected: int, annotations_per_class: np.ndarray) -> None:
    print("[stats] generated subset")
    print(f"  total_images_selected: {total_images_selected}")
    print(f"  total_annotations_selected: {int(annotations_per_class.sum())}")
    print(f"  {'class':<22} {'annotations':>12}")
    for i, class_name in enumerate(CANONICAL_CLASSES):
        print(f"  {class_name:<22} {int(annotations_per_class[i]):>12}")


def annotation_vector_for_frame(traj_path: Path, idx: int) -> np.ndarray:
    labels_path = traj_path / f"bounding_box_2d_tight_labels_{idx:06d}.json"
    npy_path = traj_path / f"bounding_box_2d_tight_{idx:06d}.npy"
    vec = np.zeros(N_CLASSES, dtype=np.int64)
    with labels_path.open() as f:
        labels = json.load(f)
    arr = np.load(npy_path)
    for row in arr:
        sid = str(int(row["semanticId"]))
        entry = labels.get(sid)
        if entry is None:
            continue
        cls = entry.get("class")
        ci = CLASS_INDEX.get(cls)
        if ci is not None:
            vec[ci] += 1
    return vec


def safe_annotation_vector_for_frame(
    traj_path: Path,
    rel_parts: tuple[str, ...],
    idx: int,
) -> np.ndarray:
    try:
        return annotation_vector_for_frame(traj_path, idx)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        sys.stderr.write(f"[warn] failed annotation stats {'/'.join(rel_parts)}/{idx}: {e}\n")
        return np.zeros(N_CLASSES, dtype=np.int64)


def annotation_totals_from_rows(rows: list[dict]) -> np.ndarray:
    totals = np.zeros(N_CLASSES, dtype=np.int64)
    for row in rows:
        vec = row.get("_annotation_vec")
        if vec is not None:
            totals += np.asarray(vec, dtype=np.int64)
    return totals


def count_trajectories_by_class(trajectories: list[Trajectory]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in trajectories:
        counts[t.class_name] = counts.get(t.class_name, 0) + 1
    return counts


def write_manifest(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["new_basename"]))


def write_summary(path: Path, summary: dict) -> None:
    with path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")


def process_trajectory(
    traj: Trajectory,
    dst_root: Path,
    global_seed: int,
    k: int,
    dry_run: bool,
) -> list[dict]:
    rng = traj_rng(global_seed, traj)
    indices = sample_k(traj.n_frames, k, rng)
    rows: list[dict] = []
    for mode_i, idx in enumerate(indices):
        emit_frame(traj, idx, dst_root, dry_run)
        annotation_vec = safe_annotation_vector_for_frame(traj.path, traj.rel_parts, idx)
        rows.append(
            {
                "class": traj.class_name,
                "location": traj.location,
                "sublocation": traj.sublocation,
                "asset": traj.asset,
                "trajectory": traj.traj_name,
                "n_frames": traj.n_frames,
                "sampled_index": idx,
                "mode": f"m{mode_i}",
                "new_basename": new_basename_stem(traj, idx),
                "_annotation_vec": annotation_vec,
            }
        )
    return rows


def extract_vectors_for_traj(
    args_tuple: tuple[str, tuple[str, ...], list[int]],
) -> tuple[tuple[str, ...], list[dict]]:
    """Worker (process-pool friendly): for each candidate idx, return per-class annotation counts.

    Reads the labels JSON and the bbox npy, counts rows whose class is in CANONICAL_CLASSES.
    Returns (rel_parts, [{idx, vec, n_anns}, ...]).
    """
    traj_path_str, rel_parts, indices = args_tuple
    traj_path = Path(traj_path_str)
    out: list[dict] = []
    for idx in indices:
        vec = safe_annotation_vector_for_frame(traj_path, rel_parts, idx)
        out.append({"idx": idx, "vec": vec.tolist(), "n_anns": int(vec.sum())})
    return rel_parts, out


def build_candidate_pool(
    trajectories: list[Trajectory],
    candidates_per_traj: int,
    global_seed: int,
    workers: int,
) -> list[CandidateFrame]:
    """Pre-sample K indices per trajectory, then extract per-class annotation vectors in parallel."""
    # Stage 1: per-trajectory candidate indices via the existing multi-modal Gaussian.
    work: list[tuple[str, tuple[str, ...], list[int]]] = []
    traj_by_rel: dict[tuple[str, ...], Trajectory] = {}
    for t in trajectories:
        rng = traj_rng(global_seed, t)
        idxs = sample_k(t.n_frames, candidates_per_traj, rng)
        work.append((str(t.path), t.rel_parts, idxs))
        traj_by_rel[t.rel_parts] = t

    # Stage 2: parallel I/O + count.
    candidates: list[CandidateFrame] = []
    print(
        f"[info] extracting annotation vectors from {sum(len(w[2]) for w in work)} "
        f"candidate frames across {len(work)} trajectories ..."
    )
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rel_parts, results in ex.map(extract_vectors_for_traj, work, chunksize=8):
            traj = traj_by_rel[rel_parts]
            for r in results:
                vec = np.asarray(r["vec"], dtype=np.int32)
                tie = int.from_bytes(
                    hashlib.blake2b(
                        f"{'/'.join(rel_parts)}/{r['idx']}".encode(),
                        digest_size=8,
                    ).digest(),
                    "big",
                ) ^ global_seed
                candidates.append(
                    CandidateFrame(
                        traj=traj,
                        idx=int(r["idx"]),
                        vec=vec,
                        n_anns=int(r["n_anns"]),
                        tie_hash=tie & ((1 << 64) - 1),
                    )
                )
            done += 1
            if done % 500 == 0 or done == len(work):
                print(f"[progress] vectorized {done}/{len(work)} trajectories")
    return candidates


def greedy_select(
    candidates: list[CandidateFrame],
    target_per_class: int,
    required_idx: set[int],
) -> tuple[list[CandidateFrame], np.ndarray]:
    """Greedy soft-floor fill. Returns (selected_candidates, picked_per_class).

    Score: deficit_required @ v_f. Tie-breaks: lower picked count for the candidate's
    trajectory, then lower deterministic hash. Stops when all required classes are at
    or above target_per_class, or when no candidate can reduce deficit.
    """
    candidates = [c for c in candidates if c.n_anns > 0]
    n = len(candidates)
    picked_per_class = np.zeros(N_CLASSES, dtype=np.int64)
    if n == 0 or target_per_class <= 0 or not required_idx:
        return [], picked_per_class

    V = np.stack([c.vec.astype(np.int64) for c in candidates], axis=0)
    tie = [int(c.tie_hash) for c in candidates]
    traj_to_id: dict[tuple[str, ...], int] = {}
    traj_ids: list[int] = []
    for c in candidates:
        traj_id = traj_to_id.setdefault(c.traj.rel_parts, len(traj_to_id))
        traj_ids.append(traj_id)
    traj_ids_arr = np.asarray(traj_ids, dtype=np.int64)
    picked_per_traj = np.zeros(len(traj_to_id), dtype=np.int64)
    selected = np.zeros(n, dtype=bool)
    chosen: list[int] = []
    required_mask = np.zeros(N_CLASSES, dtype=np.int64)
    for j in required_idx:
        required_mask[j] = 1

    def score_for(i: int, deficit_req: np.ndarray) -> int:
        return int(V[i] @ deficit_req)

    def heap_entry(
        i: int,
        deficit_req: np.ndarray,
        version: int,
    ) -> tuple[int, int, int, int, int] | None:
        score = score_for(i, deficit_req)
        if score <= 0:
            return None
        return (
            -score,
            int(picked_per_traj[traj_ids_arr[i]]),
            tie[i],
            i,
            version,
        )

    initial_deficit = target_per_class * required_mask
    heap = [
        entry
        for i in range(n)
        if (entry := heap_entry(i, initial_deficit, 0)) is not None
    ]
    heapq.heapify(heap)
    version = 0

    while heap:
        deficit = np.maximum(target_per_class - picked_per_class, 0)
        deficit_req = deficit * required_mask
        if deficit_req.sum() == 0:
            break

        neg_score, traj_count, tie_hash, best_i, entry_version = heapq.heappop(heap)
        if selected[best_i]:
            continue

        current_entry = heap_entry(best_i, deficit_req, version)
        if current_entry is None:
            continue
        if current_entry != (neg_score, traj_count, tie_hash, best_i, entry_version):
            heapq.heappush(heap, current_entry)
            continue

        selected[best_i] = True
        picked_per_class += V[best_i]
        picked_per_traj[traj_ids_arr[best_i]] += 1
        chosen.append(best_i)
        version += 1

    return [candidates[i] for i in chosen], picked_per_class


def run_image_mode(argparse_args: argparse.Namespace, trajectories: list[Trajectory], dst: Path) -> int:
    per_class = count_trajectories_by_class(trajectories)
    total_images_by_class: dict[str, int] = {
        c: sum(t.n_frames for t in trajectories if t.class_name == c)
        for c in sorted(per_class)
    }
    grand_total_images = sum(total_images_by_class.values())

    target_per_class: int | None = argparse_args.target_per_class
    if argparse_args.percentage is not None:
        target_per_class = compute_target_from_percentage(
            argparse_args.percentage,
            grand_total_images,
        )
        print(
            f"[info] total_images={grand_total_images}; "
            f"percentage={argparse_args.percentage} -> target-per-class={target_per_class}"
        )

    if argparse_args.k is None and target_per_class is None:
        print(
            "[error] image mode requires --percentage, --target-per-class, or --k",
            file=sys.stderr,
        )
        return 2
    if argparse_args.k is not None and argparse_args.k <= 0:
        print("[error] --k must be positive", file=sys.stderr)
        return 2
    if argparse_args.k is None and target_per_class is not None and target_per_class <= 0:
        print(
            f"[error] target-per-class computed as {target_per_class}; "
            "increase --percentage or pass a positive --target-per-class",
            file=sys.stderr,
        )
        return 2

    if argparse_args.k is not None:
        k_per_class = {c: argparse_args.k for c in per_class}
        if argparse_args.percentage is not None:
            print("[warn] --k overrides the percentage-derived image target")
        print(f"[info] using fixed k={argparse_args.k} for every class")
    else:
        assert target_per_class is not None
        k_per_class = compute_k_per_class(trajectories, target_per_class)
        print(f"[info] target-per-class={target_per_class}; computed k per class:")

    planned_by_class = {
        c: sum(min(k_per_class[c], t.n_frames) for t in trajectories if t.class_name == c)
        for c in sorted(per_class)
    }
    print(f"  {'class':<22} {'n_traj':>7} {'k':>4} {'planned':>9} {'pool':>9}")
    for c in sorted(per_class):
        print(
            f"  {c:<22} {per_class[c]:>7} {k_per_class[c]:>4} "
            f"{planned_by_class[c]:>9} {total_images_by_class[c]:>9}"
        )

    if argparse_args.dry_run:
        print("[dry-run] no files will be written")
    else:
        dst.mkdir(parents=True, exist_ok=True)
        ensure_class_tree(dst, set(per_class.keys()))

    manifest_rows: list[dict] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=argparse_args.workers) as ex:
        futures = {
            ex.submit(
                process_trajectory,
                t,
                dst,
                argparse_args.seed,
                k_per_class[t.class_name],
                argparse_args.dry_run,
            ): t
            for t in trajectories
        }
        done = 0
        total = len(futures)
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                manifest_rows.extend(fut.result())
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"[error] {'/'.join(t.rel_parts)}: {e}", file=sys.stderr)
            done += 1
            if done % 500 == 0 or done == total:
                print(f"[progress] {done}/{total} trajectories")

    picked_by_class = {c: 0 for c in sorted(per_class)}
    for row in manifest_rows:
        picked_by_class[row["class"]] = picked_by_class.get(row["class"], 0) + 1

    if target_per_class is None:
        shortfall_by_class = {c: 0 for c in sorted(per_class)}
    else:
        shortfall_by_class = {
            c: max(target_per_class - picked_by_class.get(c, 0), 0)
            for c in sorted(per_class)
        }
    annotation_per_class = annotation_totals_from_rows(manifest_rows)

    summary = {
        "mode": "images",
        "percentage": argparse_args.percentage,
        "target_per_class": target_per_class,
        "total_images_selected": len(manifest_rows),
        "total_annotations_selected": int(annotation_per_class.sum()),
        "annotation_per_class": vector_to_class_dict(annotation_per_class),
        "picked_per_class": picked_by_class,
        "candidate_pool_per_class": total_images_by_class,
        "shortfall_per_class": shortfall_by_class,
    }

    if not argparse_args.dry_run:
        manifest_path = dst / "manifest.csv"
        write_manifest(manifest_path, manifest_rows, IMAGE_MANIFEST_FIELDNAMES)
        print(f"[info] manifest written: {manifest_path}")
        summary_path = dst / "summary.json"
        write_summary(summary_path, summary)
        print(f"[info] summary written: {summary_path}")

    print_generated_stats(len(manifest_rows), annotation_per_class)
    print(
        f"[done] mode=images trajectories={len(trajectories)} "
        f"frames_emitted={len(manifest_rows)} "
        f"files_emitted={len(manifest_rows) * len(MODALITIES)} errors={errors}"
    )
    return 0 if errors == 0 else 1


def run_annotation_mode(
    argparse_args: argparse.Namespace,
    trajectories: list[Trajectory],
    dst: Path,
) -> int:
    if argparse_args.candidates_per_traj <= 0:
        print("[error] --candidates-per-traj must be positive", file=sys.stderr)
        return 2
    if argparse_args.target_per_class is None:
        print(
            "[error] annotation mode requires --target-per-class",
            file=sys.stderr,
        )
        return 2
    target_per_class = argparse_args.target_per_class

    required_classes = (
        set(argparse_args.classes) if argparse_args.classes else set(CANONICAL_CLASSES)
    )
    unknown_required = sorted(required_classes - set(CANONICAL_CLASSES))
    if unknown_required:
        print(
            f"[error] annotation mode requires canonical classes; "
            f"unknown: {unknown_required}; canonical: {list(CANONICAL_CLASSES)}",
            file=sys.stderr,
        )
        return 2
    required_idx = {CLASS_INDEX[c] for c in required_classes}

    candidates = build_candidate_pool(
        trajectories,
        argparse_args.candidates_per_traj,
        argparse_args.seed,
        argparse_args.workers,
    )
    candidate_pool_per_class, grand_total_annotations = compute_grand_totals(candidates)
    print(f"[info] total_candidate_annotations={grand_total_annotations}")

    if target_per_class <= 0:
        print(
            f"[error] target-per-class must be positive; got {target_per_class}",
            file=sys.stderr,
        )
        return 2

    print(
        f"[info] annotation target T={target_per_class}; "
        f"required_classes={sorted(required_classes)}"
    )
    print(f"  {'class':<22} {'candidate_pool':>15} {'target':>9} {'required':>9}")
    for i, class_name in enumerate(CANONICAL_CLASSES):
        required = "yes" if i in required_idx else "no"
        target = str(target_per_class) if i in required_idx else "-"
        print(
            f"  {class_name:<22} {int(candidate_pool_per_class[i]):>15} "
            f"{target:>9} {required:>9}"
        )

    selected, picked_per_class = greedy_select(candidates, target_per_class, required_idx)

    shortfall_per_class = np.zeros(N_CLASSES, dtype=np.int64)
    for i in required_idx:
        shortfall_per_class[i] = max(target_per_class - int(picked_per_class[i]), 0)
        if shortfall_per_class[i] > 0:
            print(
                f"[warn] class {CANONICAL_CLASSES[i]} reached "
                f"{int(picked_per_class[i])}/{target_per_class}"
            )

    if argparse_args.dry_run:
        print("[dry-run] no files will be written")
    else:
        dst.mkdir(parents=True, exist_ok=True)
        ensure_modality_tree(dst)

    manifest_rows: list[dict] = []
    emitted_candidates: list[CandidateFrame] = []
    errors = 0
    for done, candidate in enumerate(selected, start=1):
        try:
            emit_frame_pooled(
                candidate.traj,
                candidate.idx,
                dst,
                argparse_args.dry_run,
            )
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(
                f"[error] {'/'.join(candidate.traj.rel_parts)}/{candidate.idx}: {e}",
                file=sys.stderr,
            )
            continue

        row = {
            "primary_class": candidate.traj.class_name,
            "location": candidate.traj.location,
            "sublocation": candidate.traj.sublocation,
            "asset": candidate.traj.asset,
            "trajectory": candidate.traj.traj_name,
            "n_frames": candidate.traj.n_frames,
            "sampled_index": candidate.idx,
            "new_basename": new_basename_stem(candidate.traj, candidate.idx),
            "n_annotations": candidate.n_anns,
        }
        row.update(
            {
                f"vec_{class_name}": int(candidate.vec[i])
                for i, class_name in enumerate(CANONICAL_CLASSES)
            }
        )
        manifest_rows.append(row)
        emitted_candidates.append(candidate)

        if done % 500 == 0 or done == len(selected):
            print(f"[progress] emitted {done}/{len(selected)} selected frames")

    emitted_per_class, _ = compute_grand_totals(emitted_candidates)
    emitted_shortfall = np.zeros(N_CLASSES, dtype=np.int64)
    for i in required_idx:
        emitted_shortfall[i] = max(target_per_class - int(emitted_per_class[i]), 0)

    summary = {
        "mode": "annotations",
        "target_per_class": target_per_class,
        "total_images_selected": len(manifest_rows),
        "total_annotations_selected": int(emitted_per_class.sum()),
        "annotation_per_class": vector_to_class_dict(emitted_per_class),
        "picked_per_class": vector_to_class_dict(emitted_per_class),
        "candidate_pool_per_class": vector_to_class_dict(candidate_pool_per_class),
        "shortfall_per_class": vector_to_class_dict(emitted_shortfall),
    }

    if not argparse_args.dry_run:
        manifest_path = dst / "manifest.csv"
        write_manifest(manifest_path, manifest_rows, ANNOTATION_MANIFEST_FIELDNAMES)
        print(f"[info] manifest written: {manifest_path}")
        summary_path = dst / "summary.json"
        write_summary(summary_path, summary)
        print(f"[info] summary written: {summary_path}")

    print_generated_stats(len(manifest_rows), emitted_per_class)
    print(
        f"[done] mode=annotations trajectories={len(trajectories)} "
        f"candidate_frames={len(candidates)} frames_selected={len(selected)} "
        f"frames_emitted={len(manifest_rows)} "
        f"files_emitted={len(manifest_rows) * len(MODALITIES)} errors={errors}"
    )
    return 0 if errors == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output root, e.g. data/synthetic_selected",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--mode",
        choices=("images", "annotations"),
        default="images",
        help="images: uniform images per class (per-class output tree). "
             "annotations: uniform annotations per class via greedy fill (pooled output tree).",
    )
    parser.add_argument(
        "--percentage",
        type=float,
        default=None,
        help="Image mode only: fraction of full dataset, split equally across classes. "
             "target_per_class = round(percentage * grand_total / N_CLASSES). "
             "Mutually exclusive with --target-per-class.",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=None,
        help="Per-class target. In image mode: approximate frames per class. "
             "In annotation mode: soft-floor annotations per class.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Image mode only: force the same k for every class (skips target-per-class).",
    )
    parser.add_argument(
        "--candidates-per-traj",
        type=int,
        default=8,
        help="Annotation mode only: K candidate frames per trajectory (multi-modal Gaussian).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Restrict to these class names. In annotation mode, only these classes "
             "must hit the target (others may co-occur).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Flag validation.
    if args.mode == "annotations" and args.percentage is not None:
        print(
            "[error] --percentage is image-mode only; use --target-per-class for --mode annotations",
            file=sys.stderr,
        )
        return 2
    if args.percentage is not None and args.target_per_class is not None:
        print("[error] --percentage and --target-per-class are mutually exclusive", file=sys.stderr)
        return 2
    if args.percentage is not None and args.percentage < 0:
        print("[error] --percentage must be non-negative", file=sys.stderr)
        return 2
    if args.target_per_class is not None and args.target_per_class <= 0:
        print("[error] --target-per-class must be positive", file=sys.stderr)
        return 2
    if args.workers <= 0:
        print("[error] --workers must be positive", file=sys.stderr)
        return 2
    if args.mode == "annotations" and args.k is not None:
        print("[error] --k is image-mode only; remove it for --mode annotations", file=sys.stderr)
        return 2
    if args.mode == "images" and args.candidates_per_traj != 8:
        print("[warn] --candidates-per-traj is annotation-mode only; ignoring in image mode")

    src: Path = args.src.resolve()
    dst: Path = args.dst.resolve()
    if not src.is_dir():
        print(f"[error] src not found: {src}", file=sys.stderr)
        return 2

    print(f"[info] discovering trajectories under {src} ...")
    trajectories = discover_trajectories(src)
    print(f"[info] found {len(trajectories)} trajectories")

    if args.classes:
        wanted = set(args.classes)
        all_classes = {t.class_name for t in trajectories}
        unknown = sorted(wanted - all_classes)
        if unknown:
            print(f"[error] unknown class(es): {unknown}; available: {sorted(all_classes)}", file=sys.stderr)
            return 2
        trajectories = [t for t in trajectories if t.class_name in wanted]
        print(f"[info] filtered to classes {sorted(wanted)} -> {len(trajectories)} trajectories")

    per_class: dict[str, int] = {}
    for t in trajectories:
        per_class[t.class_name] = per_class.get(t.class_name, 0) + 1
    if not per_class:
        print("[error] no trajectories remain after filtering", file=sys.stderr)
        return 2

    if args.mode == "images":
        return run_image_mode(args, trajectories, dst)
    return run_annotation_mode(args, trajectories, dst)


if __name__ == "__main__":
    sys.exit(main())
