"""Are the label files HGGD's authors publish the labels generated here?

HGGD trains on per-view grasp labels. Its authors publish such files for GraspNet-1Billion,
and ``grasppanda prepare --view-grasps`` generates them from the dense labels as the
released converter does. This tool compares the two on training frames, grasp by grasp:

    python -m tools.hggd_label_compare --released /path/to/6dto2drefine_realsense \\
        --density 0.02,60 --density 0.01,30 --json released_labels.json

``--released`` is the directory that holds ``6d_dataset``; each ``--density`` is a
suppression setting (metres, degrees) whose labels were built with ``grasppanda prepare``.
The frames are every ``--frame-step``-th frame of the scenes of ``--split`` (default: the
ten ``val_dev`` scenes, which are training scenes). ``--reference-sha256`` names the
release as imported (``view_grasps.source: legacy_import``); with it the record also
holds the labels a frame over the whole training split, read from the manifests of the
imported asset and of each density.

How a label is recognised. A per-view label holds a pixel, a depth, three angles and a
width. The angles are a function of the grasp frame alone, and the converter moves a
grasp centre only along its closing axis. So a label is *the* annotated grasp whose frame
gives the same angles on the same object and whose closing line passes through the
label's centre: :func:`identify` returns that grasp and the distance from the line, which
is zero to rounding for a label derived from the dense labels. With the grasp known,
every stored value can be compared with what the dense labels say.

What is reported, per set of labels:

* labels a frame, and how many are annotated grasps that pass the converter's filters;
* the widths of those grasps in the dense labels, and how the stored width relates to them;
* how far the stored centre is from the annotated point along the closing axis;
* for pairs of labels closer than a distance, the smallest rotation between them, and the
  nearest pair rotated by less than an angle, on the stored centres and on the annotated
  points: a suppression leaves no pair below both of its thresholds, on the centres it
  was applied to;

and between sets: how many grasps two sets share, and how far apart the centres of a
shared grasp are. Both are also given for the labels generated twice with different
seeds, which is what "the same labels" can mean when ties are broken at random.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

CONFIG = "hggd/hggd_r34w8_g1b-realsense_15e"
#: What the record says about itself.
ABOUT = (
    "Per-view grasp labels of HGGD on training frames, by tools/hggd_label_compare.py: the "
    "label files the authors publish (`released`) beside the labels generated here at a "
    "suppression distance (metres) and angle (degrees). A label is identified with the "
    "annotated grasp of the dense labels that has its angles and whose closing line passes "
    "through its centre. Lengths are metres, angles degrees, counts are per frame unless "
    "they are totals over the frames."
)
#: A label is an annotated grasp when its centre is this close to the closing line, metres.
ON_LINE = 1e-6
#: Angles of a label and of a grasp frame are the same below this, radians.
SAME_ANGLE = 2e-4
#: Distances below which pairs of labels are examined, metres.
DISTANCES = (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03)
#: Rotations below which the nearest pair of labels is looked for, degrees.
ANGLES = (30.0, 60.0)
QUANTILES = (50, 95, 99, 100)


def pair(text: str) -> tuple[float, float]:
    """``0.01,30`` -> ``(0.01, 30.0)``."""
    try:
        distance, angle = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"a density is `<metres>,<degrees>`, e.g. 0.01,30; got {text!r}"
        ) from None
    return distance, angle


def lift(labels: Mapping[str, np.ndarray], intrinsics: Sequence[float]) -> np.ndarray:
    """``(L, 3)`` camera-frame centres of per-view labels."""
    fx, fy, cx, cy = intrinsics
    depth = np.asarray(labels["depth"], dtype=np.float64)
    centers = np.asarray(labels["centers"], dtype=np.float64)
    return np.stack(
        [(centers[:, 0] - cx) / fx * depth, (centers[:, 1] - cy) / fy * depth, depth], axis=1
    )


def closing_lines(rotation: np.ndarray) -> np.ndarray:
    """``(G, 3)`` unit direction along which the converter moves a grasp centre."""
    from grasppanda.datasets.view_grasps import _dual_closing_axis

    axis = _dual_closing_axis(rotation)
    return axis / np.linalg.norm(axis, axis=1, keepdims=True)


def identify(
    labels: Mapping[str, np.ndarray],
    grasps: Any,
    intrinsics: Sequence[float],
    height: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The annotated grasp each label is.

    Args:
        labels: Per-view labels of a frame (``centers``, ``depth``, ``theta``, ``gamma``,
            ``beta``, ``object_id``).
        grasps: The frame's candidates as a ``GraspSet``, centres on the annotated points.
        intrinsics: ``(fx, fy, cx, cy)`` the labels were projected with.
        height: Finger thickness of the gripper, metres.

    Returns:
        ``index (L,)``: row of the grasp, ``-1`` when no grasp of the label's object has
        its angles; ``distance (L,)``: of the label's centre from that grasp's closing
        line (``inf`` without a grasp); ``shift (L,)``: signed position of the centre
        along the line, from the annotated point.
    """
    from scipy.spatial import cKDTree

    from grasppanda.datasets.view_grasps import grasp_rectangles

    count = len(labels["depth"])
    index = np.full(count, -1, dtype=np.int64)
    distance = np.full(count, np.inf)
    shift = np.full(count, np.nan)
    if count == 0 or len(grasps) == 0:
        return index, distance, shift
    image = grasp_rectangles(grasps, tuple(intrinsics), height)
    lines = closing_lines(grasps.rotation)

    def embed(theta: Any, gamma: Any, beta: Any, owner: Any) -> np.ndarray:
        # theta is periodic; another object is farther away than any angle
        return np.stack(
            [np.cos(theta), np.sin(theta), gamma, beta, np.asarray(owner, dtype=np.float64) * 10.0],
            axis=1,
        )

    tree = cKDTree(embed(image["theta"], image["gamma"], image["beta"], grasps.object_id))
    query = embed(labels["theta"], labels["gamma"], labels["beta"], labels["object_id"])
    centres = lift(labels, intrinsics)
    for row, rows in enumerate(tree.query_ball_point(query, r=SAME_ANGLE)):
        if not rows:
            continue
        rows = np.asarray(rows)
        offset = centres[row] - grasps.translation[rows]
        along = np.einsum("ij,ij->i", offset, lines[rows])
        away = np.linalg.norm(offset - along[:, None] * lines[rows], axis=1)
        best = int(np.argmin(away))
        index[row], distance[row], shift[row] = rows[best], away[best], along[best]
    return index, distance, shift


def metric_width(
    labels: Mapping[str, np.ndarray], rotation: np.ndarray, intrinsics: Sequence[float]
) -> np.ndarray:
    """``(L,)`` jaw opening in metres that the stored pixel width of a label stands for.

    The inverse of the width of ``grasp_rectangles``: with the grasp on the optical axis
    at depth ``z``, the jaw point is ``(0, 0, z) - w / 2 * R[:, 1]`` and the stored width
    is twice its projected offset over ``cos(gamma)``.
    """
    fx, fy, _, _ = intrinsics
    stored = np.asarray(labels["width"], dtype=np.float64)
    depth = np.asarray(labels["depth"], dtype=np.float64)
    scale = np.hypot(rotation[:, 0, 1] * fx, rotation[:, 1, 1] * fy) / np.cos(
        np.asarray(labels["gamma"], dtype=np.float64)
    )
    return stored * depth / (scale + stored * rotation[:, 2, 1] / 2)


def close_pairs(
    centres: np.ndarray, rotation: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Distance (metres) and rotation (degrees) of every pair closer than ``radius``."""
    from scipy.spatial import cKDTree

    if len(centres) < 2:
        return np.zeros(0), np.zeros(0)
    pairs = cKDTree(centres).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(0), np.zeros(0)
    first, second = pairs[:, 0], pairs[:, 1]
    distance = np.linalg.norm(centres[first] - centres[second], axis=1)
    trace = np.einsum("nij,nij->n", rotation[first], rotation[second])
    return distance, np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


class Tally:
    """Values collected over frames, summarised at the end."""

    def __init__(self) -> None:
        self.values: dict[str, list[np.ndarray]] = {}

    def add(self, name: str, values: Any) -> None:
        self.values.setdefault(name, []).append(np.asarray(values, dtype=np.float64).reshape(-1))

    def merge(self, other: Mapping[str, list[np.ndarray]]) -> None:
        for name, chunks in other.items():
            self.values.setdefault(name, []).extend(chunks)

    def all(self, name: str) -> np.ndarray:
        chunks = self.values.get(name)
        return np.concatenate(chunks) if chunks else np.zeros(0)

    def total(self, name: str) -> float:
        return float(self.all(name).sum())

    def quantiles(self, name: str, digits: int = 6) -> dict[str, float] | None:
        values = np.abs(self.all(name))
        if len(values) == 0:
            return None
        return {f"p{q}": round(float(np.percentile(values, q)), digits) for q in QUANTILES}


def frame_tally(
    sets: Mapping[str, Mapping[str, np.ndarray]],
    grasps: Any,
    refined: Mapping[str, np.ndarray],
    intrinsics: Sequence[float],
    height: float,
) -> dict[str, list[np.ndarray]]:
    """Everything that is counted on one frame.

    Args:
        sets: Label sets of the frame by name; ``released`` is compared with the others,
            and a set named ``<other>#again`` with ``<other>``.
        grasps: The frame's candidates (centres on the annotated points).
        refined: Centres of all candidates as the generator refines them, by seed name.
        intrinsics, height: As for :func:`identify`.
    """
    from grasppanda.datasets.view_grasps import GraspSet, grasp_rectangles

    tally = Tally()
    tally.add("frame/candidates", [len(grasps)])
    lines = closing_lines(grasps.rotation)
    moved = {
        name: np.einsum("ij,ij->i", centres - grasps.translation, lines)
        for name, centres in refined.items()
    }
    found: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, labels in sets.items():
        index, distance, shift = identify(labels, grasps, intrinsics, height)
        known = distance < ON_LINE
        rows = index[known]
        found[name] = (rows, shift[known])
        tally.add(f"{name}/labels", [len(index)])
        tally.add(f"{name}/identified", [int(known.sum())])
        tally.add(f"{name}/off_line", distance[np.isfinite(distance)])
        if not known.any():
            continue
        picked = {field: np.asarray(values)[known] for field, values in labels.items()}
        rotation = grasps.rotation[rows]
        annotated = grasps.width[rows]
        width = metric_width(picked, rotation, intrinsics)
        tally.add(f"{name}/best_score", [int((picked["score"] > 0.95).sum())])
        tally.add(f"{name}/annotated_width", annotated)
        tally.add(f"{name}/width_minus_annotated", width - annotated)
        tally.add(
            f"{name}/width_minus_annotated_less_shift", width - (annotated - 2 * shift[known])
        )
        tally.add(f"{name}/shift", shift[known])
        # the stored angles against those of the annotated grasp at the stored centre
        there = GraspSet(
            translation=lift(picked, intrinsics),
            rotation=rotation,
            width=width,
            depth=grasps.depth[rows],
            score=grasps.score[rows],
            object_id=grasps.object_id[rows],
        )
        again = grasp_rectangles(there, tuple(intrinsics), height)
        turn = (again["theta"] - picked["theta"] + math.pi) % (2 * math.pi) - math.pi
        tally.add(f"{name}/angle_difference", np.degrees(turn))
        tally.add(f"{name}/angle_difference", np.degrees(again["gamma"] - picked["gamma"]))
        tally.add(f"{name}/angle_difference", np.degrees(again["beta"] - picked["beta"]))
        tally.add(f"{name}/height_ratio", picked["height"] / again["height"] - 1.0)
        for where, centres in (
            ("stored", there.translation),
            ("annotated", grasps.translation[rows]),
        ):
            distance_of, angle_of = close_pairs(centres, rotation, max(DISTANCES))
            for limit in DISTANCES:
                near = distance_of < limit
                tally.add(f"{name}/pairs/{where}/{limit}", [int(near.sum())])
                tally.add(
                    f"{name}/least_angle/{where}/{limit}",
                    angle_of[near].min() if near.any() else [],
                )
            for limit in ANGLES:
                alike = angle_of < limit
                tally.add(
                    f"{name}/nearest/{where}/{limit}",
                    distance_of[alike].min() if alike.any() else [],
                )
    for name, (rows, shift) in found.items():
        other = "released" if "#" not in name else name.split("#")[0]
        if name == "released" or other not in found:
            continue
        theirs, their_shift = found[other]
        both, mine, yours = np.intersect1d(rows, theirs, return_indices=True)
        tally.add(f"{name}/shared_with/{other}", [len(both)])
        tally.add(f"{name}/shared_centre_distance/{other}", shift[mine] - their_shift[yours])
    # the same grasp refined here and in the released files, whether or not both kept it
    rows, shift = found["released"]
    for seed, along in moved.items():
        tally.add(f"released/centre_from_generated/{seed}", shift - along[rows])
    seeds = list(moved)
    if len(seeds) > 1 and len(rows):
        tally.add(
            "generated/centre_from_generated_again", moved[seeds[0]][rows] - moved[seeds[1]][rows]
        )
    return tally.values


def scene_tally(job: tuple[Any, ...]) -> tuple[int, int, dict[str, list[np.ndarray]]]:
    """All frames of one scene. Runs in a worker process."""
    released, camera, root, scene, frames, densities, threads = job
    import torch

    from grasppanda.datasets.assets import Asset
    from grasppanda.datasets.graspnet1b import GraspNet1B
    from grasppanda.datasets.view_grasps import (
        REFERENCE_INTRINSICS,
        SeededDraws,
        ViewGraspConfig,
        ViewGrasps,
        camera_grasps,
        frame_view_grasps,
        read_released_labels,
        refine_centers,
        released_label_file,
        scene_grasps,
        scene_models,
    )
    from grasppanda.structures import Gripper, SampleKey

    torch.set_num_threads(threads)
    dataset = GraspNet1B(
        camera=camera,
        split="train",
        root=root,
        preprocess=[{"type": "DepthToCloud"}, {"type": "NoWorkspace"}],
        transforms=[],
        object_labels=False,
        check_assets=False,
    )
    intrinsics = REFERENCE_INTRINSICS[camera]
    height = float(np.float32(Gripper().finger_height))
    plain = ViewGraspConfig()
    labels_hash = dataset.label_store.asset.spec.hash
    stores = {}
    for distance, angle in densities:
        config = ViewGraspConfig(nms_distance=distance, nms_angle=angle)
        store = ViewGrasps(Asset(ViewGrasps.spec(dataset.name, camera, config, labels_hash)))
        store.asset.require(
            [f"scene_{scene:04d}"],
            build=f"grasppanda prepare graspnet1b --view-grasps --camera {camera} --config "
            f"{CONFIG} --opts data.train.dataset.view_grasps.nms_distance={distance} "
            f"data.train.dataset.view_grasps.nms_angle={angle}",
        )
        stores[f"{distance:g},{angle:g}"] = (store, config)
    candidates = scene_grasps(dataset.scene_labels(scene), plain)
    models = None
    tally = Tally()
    for frame in frames:
        key = SampleKey(dataset.name, scene, camera, frame)
        poses = dataset.object_poses(key, plain.poses)
        if models is None:
            models = scene_models(dataset, [object_id for object_id, _ in poses])
        grasps = camera_grasps(candidates, poses, plain.approach_threshold)
        refined = {}
        for seed in (0, 1):
            drawn = SeededDraws(seed, key).sample("model_points", len(models), plain.model_points)
            refined[f"seed{seed}"] = refine_centers(
                grasps.translation,
                grasps.rotation,
                grasps.width,
                grasps.depth,
                models.placed(drawn, poses),
                height=height,
                finger_length=plain.finger_length,
            )
        sets = {"released": read_released_labels(released_label_file(released, scene, frame))}
        for name, (store, config) in stores.items():
            sets[name] = store.read(key)
            sets[f"{name}#again"], _ = frame_view_grasps(
                candidates,
                models,
                poses,
                config,
                intrinsics,
                dataset.image_size,
                SeededDraws(1, key),
            )
        tally.merge(frame_tally(sets, grasps, refined, intrinsics, height))
    return scene, len(frames), tally.values


def labels_a_frame(shards: Mapping[str, Mapping[str, Any]], scenes: Sequence[int]) -> float | None:
    """Labels a frame over ``scenes``, from the shard records of a view-grasp asset.

    ``None`` when the asset lacks one of the scenes: a mean over some of them would not be
    the number of the split.
    """
    names = [f"scene_{scene:04d}" for scene in scenes]
    if not names or any(name not in shards for name in names):
        return None
    grasps = sum(int(shards[name]["grasps"]) for name in names)
    frames = sum(int(shards[name]["frames"]) for name in names)
    return round(grasps / frames, 3)


def training_split(
    camera: str, densities: Sequence[tuple[float, float]], digest: str | None, root: str | None
) -> dict[str, Any]:
    """Labels a frame over all training scenes, per asset that is complete for them."""
    from grasppanda.datasets.assets import Asset
    from grasppanda.datasets.graspnet1b import GraspNet1B
    from grasppanda.datasets.view_grasps import ViewGraspConfig, ViewGraspImport, ViewGrasps

    dataset = GraspNet1B(
        camera=camera,
        split="train",
        root=root,
        preprocess=[{"type": "DepthToCloud"}, {"type": "NoWorkspace"}],
        transforms=[],
        object_labels=False,
        check_assets=False,
    )
    scenes = dataset.scenes()
    labels_hash = dataset.label_store.asset.spec.hash

    def counted(config: Any) -> float | None:
        asset = Asset(ViewGrasps.spec(dataset.name, camera, config, labels_hash))
        return labels_a_frame(asset.shards(), scenes) if asset.exists() else None

    found: dict[str, Any] = {"frames": len(dataset), "generated": []}
    if digest:
        found["released"] = counted(ViewGraspImport("legacy_import", digest))
    for distance, angle in densities:
        config = ViewGraspConfig(nms_distance=distance, nms_angle=angle)
        found["generated"].append(
            {"nms_distance": distance, "nms_angle": angle, "labels": counted(config)}
        )
    return found


def summary(tally: Tally, densities: Sequence[tuple[float, float]], frames: int) -> dict[str, Any]:
    """The record: per set of labels, and between sets."""

    def per_set(name: str) -> dict[str, Any]:
        labels = tally.all(f"{name}/labels")
        identified = tally.total(f"{name}/identified")
        annotated = tally.all(f"{name}/annotated_width")
        difference = tally.all(f"{name}/width_minus_annotated")
        less_shift = tally.all(f"{name}/width_minus_annotated_less_shift")
        entry: dict[str, Any] = {
            "labels": round(float(labels.mean()), 2),
            "fewest": int(labels.min()),
            "most": int(labels.max()),
            "total": int(labels.sum()),
            "identified": int(identified),
            "farthest_from_closing_line": float(np.nanmax(tally.all(f"{name}/off_line"))),
            "best_score_share": round(tally.total(f"{name}/best_score") / max(identified, 1), 4),
            "annotated_width": [round(float(annotated.min()), 4), round(float(annotated.max()), 4)],
            "width_is_annotated_share": round(float((np.abs(difference) < 1e-6).mean()), 4),
            "width_is_annotated_less_twice_shift_share": round(
                float((np.abs(less_shift) < 1e-6).mean()), 4
            ),
            "width_from_annotated": tally.quantiles(f"{name}/width_minus_annotated"),
            "shift_along_closing_axis": tally.quantiles(f"{name}/shift"),
            "largest_angle_difference": float(np.abs(tally.all(f"{name}/angle_difference")).max()),
            "largest_height_difference_relative": float(
                np.abs(tally.all(f"{name}/height_ratio")).max()
            ),
            "close_pairs": {},
        }
        for where in ("stored", "annotated"):
            rows = {}
            for limit in DISTANCES:
                least = tally.all(f"{name}/least_angle/{where}/{limit}")
                rows[f"{limit:g}"] = {
                    "pairs": round(tally.total(f"{name}/pairs/{where}/{limit}") / frames, 2),
                    "least_angle": round(float(least.min()), 2) if len(least) else None,
                }
            entry["close_pairs"][f"{where}_centres"] = rows
            for limit in ANGLES:
                nearest = tally.all(f"{name}/nearest/{where}/{limit}")
                entry["close_pairs"][f"{where}_centres"][
                    f"nearest_pair_within_{limit:g}_degrees"
                ] = round(float(nearest.min()), 5) if len(nearest) else None
        return entry

    record: dict[str, Any] = {"released": per_set("released"), "generated": []}
    for distance, angle in densities:
        name = f"{distance:g},{angle:g}"
        entry = {"nms_distance": distance, "nms_angle": angle, **per_set(name)}
        entry["shared_with_released"] = round(
            tally.total(f"{name}/shared_with/released") / frames, 2
        )
        entry["shared_centre_distance"] = tally.quantiles(f"{name}/shared_centre_distance/released")
        again = f"{name}#again"
        entry["generated_again"] = {
            "labels": round(tally.total(f"{again}/labels") / frames, 2),
            "shared": round(tally.total(f"{again}/shared_with/{name}") / frames, 2),
            "shared_centre_distance": tally.quantiles(f"{again}/shared_centre_distance/{name}"),
        }
        record["generated"].append(entry)
    record["same_grasp_centre"] = {
        "released_from_generated": tally.quantiles("released/centre_from_generated/seed0"),
        "generated_from_generated_again": tally.quantiles("generated/centre_from_generated_again"),
    }
    record["candidates"] = round(float(tally.all("frame/candidates").mean()), 1)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--released", required=True, help="released label files: the directory with 6d_dataset/"
    )
    parser.add_argument(
        "--density",
        type=pair,
        action="append",
        required=True,
        help="a suppression setting of the labels generated here, `<metres>,<degrees>`; repeat",
    )
    parser.add_argument("--camera", default="realsense")
    parser.add_argument("--split", default="val_dev", help="a split of training scenes")
    parser.add_argument("--frame-step", type=int, default=16)
    parser.add_argument("--root", help="dataset directory (default: resolved as in configs)")
    parser.add_argument(
        "--reference-sha256",
        metavar="DIGEST",
        help="the release as imported: adds the labels a frame over the whole training split",
    )
    parser.add_argument("--workers", type=int, default=4, help="processes, one scene each")
    parser.add_argument("--threads", type=int, default=1, help="threads of each process")
    parser.add_argument("--json", type=Path, help="write the record here")
    args = parser.parse_args(argv)

    from grasppanda.datasets.graspnet1b import GraspNet1B

    manifest = GraspNet1B.load_manifest(None)
    training = set(manifest.split("train").scenes)
    scenes = manifest.split(args.split).scenes
    if not set(scenes) <= training:
        parser.error(f"--split {args.split} holds scenes outside the training split")
    frames = list(manifest.frames)[:: args.frame_step]
    jobs = [
        (args.released, args.camera, args.root, scene, frames, tuple(args.density), args.threads)
        for scene in scenes
    ]
    tally, done = Tally(), 0
    workers = max(1, min(args.workers, len(jobs)))
    if workers == 1:
        results = map(scene_tally, jobs)
    else:
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        results = pool.map(scene_tally, jobs)
    for scene, count, values in results:
        tally.merge(values)
        done += count
        print(f"scene {scene}: {done} frames", file=sys.stderr, flush=True)
    record = {
        "about": ABOUT,
        "camera": args.camera,
        "split": args.split,
        "frame_step": args.frame_step,
        "frames": done,
        **summary(tally, args.density, done),
        "training_split": training_split(
            args.camera, args.density, args.reference_sha256, args.root
        ),
    }
    text = json.dumps(record, indent=2)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
