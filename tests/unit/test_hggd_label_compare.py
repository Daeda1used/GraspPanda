"""``tools/hggd_label_compare.py``: which annotated grasp a per-view label is, and what a
set of labels says about the suppression it went through. Synthetic grasps; the oracles
(the nearest line, the pairs, the width) are brute force."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pytest

from grasppanda.datasets.view_grasps import GraspSet, grasp_rectangles, suppress
from tools import hggd_label_compare as tool

from .conftest import REPO
from .test_hggd_labels import HEIGHT, grasp_set
from .test_zoo_pages import table_under

INTRINSICS = (600.0, 610.0, 320.0, 240.0)


def labels_of(grasps: GraspSet) -> dict[str, np.ndarray]:
    """Per-view labels of camera-frame grasps, as the generator stores them."""
    labels = grasp_rectangles(grasps, INTRINSICS, HEIGHT)
    labels["score"], labels["object_id"] = grasps.score, grasps.object_id
    return labels


def shifted(grasps: GraspSet, amount: np.ndarray) -> GraspSet:
    """The grasps with their centres moved along their closing lines."""
    return grasps.moved(grasps.translation + amount[:, None] * tool.closing_lines(grasps.rotation))


def test_a_density_is_two_numbers():
    assert tool.pair("0.01,30") == (0.01, 30.0)
    for text in ("0.01", "a,b", "1,2,3"):
        with pytest.raises(argparse.ArgumentTypeError):
            tool.pair(text)


def test_a_label_is_the_annotated_grasp_on_whose_closing_line_it_lies():
    rng = np.random.default_rng(0)
    grasps = grasp_set(rng, 200)
    amount = rng.uniform(-0.02, 0.02, len(grasps))
    kept = rng.permutation(len(grasps))[:60]
    moved = shifted(grasps, amount).take(kept)
    index, distance, shift = tool.identify(labels_of(moved), grasps, INTRINSICS, HEIGHT)
    assert np.array_equal(index, kept)
    assert distance.max() < 1e-12 and np.allclose(shift, amount[kept], atol=1e-12)
    # the lift is the inverse of the projection
    assert np.allclose(tool.lift(labels_of(moved), INTRINSICS), moved.translation, atol=1e-12)
    # off its line by 3 mm along the approach axis: the same grasp, and the distance says so
    aside = moved.moved(moved.translation + 0.003 * moved.rotation[:, :, 0])
    index, distance, _ = tool.identify(labels_of(aside), grasps, INTRINSICS, HEIGHT)
    assert np.array_equal(index, kept) and np.allclose(distance, 0.003, atol=1e-6)
    assert not (distance < tool.ON_LINE).any()


def test_a_label_of_another_object_or_another_frame_is_no_annotated_grasp():
    rng = np.random.default_rng(1)
    grasps = grasp_set(rng, 50)
    labels = labels_of(grasps.take(np.arange(5)))
    labels["object_id"] = labels["object_id"] + 1000
    index, distance, shift = tool.identify(labels, grasps, INTRINSICS, HEIGHT)
    assert (index == -1).all() and np.isinf(distance).all() and np.isnan(shift).all()
    turned = labels_of(grasps.take(np.arange(5)))
    turned["gamma"] = turned["gamma"] + 0.01
    assert (tool.identify(turned, grasps, INTRINSICS, HEIGHT)[0] == -1).all()
    none = {name: values[:0] for name, values in labels.items()}
    assert len(tool.identify(none, grasps, INTRINSICS, HEIGHT)[0]) == 0
    assert (
        tool.identify(labels_of(grasps), grasps.take(np.arange(0)), INTRINSICS, HEIGHT)[0] == -1
    ).all()


def test_the_metric_width_inverts_the_stored_pixel_width():
    grasps = grasp_set(np.random.default_rng(2), 300)
    width = tool.metric_width(labels_of(grasps), grasps.rotation, INTRINSICS)
    # the stored width is a single-precision number of pixels: half a micron at the worst
    assert np.abs(width - grasps.width).max() < 5e-7


def test_close_pairs_are_those_of_the_double_loop():
    grasps = grasp_set(np.random.default_rng(3), 80, spread=0.02)
    distance, angle = tool.close_pairs(grasps.translation, grasps.rotation, 0.015)
    expected = []
    for first in range(len(grasps)):
        for second in range(first + 1, len(grasps)):
            apart = np.linalg.norm(grasps.translation[first] - grasps.translation[second])
            if apart < 0.015:
                trace = np.trace(grasps.rotation[first].T @ grasps.rotation[second])
                turn = math.degrees(math.acos(min(max((trace - 1) / 2, -1.0), 1.0)))
                expected.append((apart, turn))
    assert len(distance) == len(expected) > 10
    assert np.allclose(sorted(distance), sorted(pair[0] for pair in expected))
    assert np.allclose(sorted(angle), sorted(pair[1] for pair in expected), atol=1e-6)
    assert all(
        len(part) == 0
        for part in tool.close_pairs(grasps.translation[:1], grasps.rotation[:1], 1.0)
    )


def test_a_frame_tells_where_a_suppression_was_applied_and_what_two_sets_share():
    """Suppressed on the annotated points and refined afterwards, a set has no pair below
    both thresholds on those points and such pairs on its stored centres; suppressed after
    the refinement it is the other way round."""
    rng = np.random.default_rng(4)
    grasps = grasp_set(rng, 400, spread=0.03)
    amount = rng.uniform(-0.02, 0.02, len(grasps))
    refined = shifted(grasps, amount)
    order = rng.permutation(len(grasps))
    limit, turn = 0.02, 60.0
    before = np.sort(suppress(grasps, order, distance=limit, angle=math.radians(turn)))
    after = np.sort(suppress(refined, order, distance=limit, angle=math.radians(turn)))
    released = labels_of(refined.take(before))
    # a width that follows the centre, as the released files have it
    wider = GraspSet(
        **{**vars(refined.take(before)), "width": grasps.width[before] - 2 * amount[before]}
    )
    released["width"] = labels_of(wider)["width"]
    sets = {"released": released, "0.02,60": labels_of(refined.take(after))}
    sets["0.02,60#again"] = labels_of(refined.take(after[::2]))
    tally = tool.Tally()
    tally.merge(tool.frame_tally(sets, grasps, {"seed0": refined.translation}, INTRINSICS, HEIGHT))
    record = tool.summary(tally, [(limit, turn)], frames=1)

    theirs, (ours,) = record["released"], record["generated"]
    assert theirs["labels"] == theirs["identified"] == len(before)
    assert ours["labels"] == ours["identified"] == len(after)
    assert theirs["farthest_from_closing_line"] < 1e-12
    key = f"{limit:g}"
    assert theirs["close_pairs"]["annotated_centres"][key]["least_angle"] >= turn
    assert ours["close_pairs"]["stored_centres"][key]["least_angle"] >= turn
    assert theirs["close_pairs"]["stored_centres"]["0.03"]["least_angle"] < turn
    assert ours["close_pairs"]["annotated_centres"]["0.03"]["least_angle"] < turn
    assert theirs["close_pairs"]["annotated_centres"]["nearest_pair_within_60_degrees"] >= limit
    assert ours["close_pairs"]["stored_centres"]["nearest_pair_within_60_degrees"] >= limit
    # widths: kept as annotated here, less twice the shift in the other set
    assert ours["width_is_annotated_share"] == 1.0
    assert theirs["width_is_annotated_less_twice_shift_share"] == 1.0
    assert theirs["width_is_annotated_share"] < 0.1
    assert theirs["width_from_annotated"]["p100"] == pytest.approx(
        2 * np.abs(amount[before]).max(), abs=1e-5
    )
    assert theirs["shift_along_closing_axis"]["p100"] == pytest.approx(
        np.abs(amount[before]).max(), abs=1e-6
    )
    # shared grasps are counted by identity, and their centres are the same here
    assert ours["shared_with_released"] == len(np.intersect1d(before, after))
    assert ours["shared_centre_distance"]["p100"] < 1e-9
    assert ours["generated_again"]["labels"] == len(after[::2])
    assert ours["generated_again"]["shared"] == len(after[::2])
    assert record["same_grasp_centre"]["released_from_generated"]["p100"] < 1e-9
    assert theirs["largest_angle_difference"] < 1e-3
    assert record["candidates"] == len(grasps)


def test_labels_a_frame_are_those_of_whole_scenes_or_nothing():
    shards = {
        "scene_0000": {"grasps": 300, "frames": 2},
        "scene_0001": {"grasps": 100, "frames": 2},
        "scene_0007": {"grasps": 999, "frames": 2},
    }
    assert tool.labels_a_frame(shards, [0, 1]) == 100.0
    assert tool.labels_a_frame(shards, [1]) == 50.0
    assert tool.labels_a_frame(shards, [0, 1, 2]) is None  # scene 2 was never built
    assert tool.labels_a_frame(shards, []) is None


# ----------------------------------------------------------------- the recorded comparison

DIAGNOSTICS = REPO / "configs/hggd/diagnostics"


def recorded(name: str) -> tuple[dict, dict, dict, dict]:
    """A comparison record: the whole, the released set, the converter's density and the
    model zoo's."""
    record = json.loads((DIAGNOSTICS / name).read_text(encoding="utf-8"))
    by_density = {(row["nms_distance"], row["nms_angle"]): row for row in record["generated"]}
    return record, record["released"], by_density[0.02, 60.0], by_density[0.01, 30.0]


def nearest(row: dict, where: str, degrees: int) -> float:
    return row["close_pairs"][f"{where}_centres"][f"nearest_pair_within_{degrees}_degrees"]


def length(metres: float) -> str:
    """A distance as the pages print it: centimetres from a millimetre on."""
    if metres == 0:
        return "0"
    return f"{metres * 100:.2f} cm" if metres >= 1e-3 else f"{metres * 1000:.2f} mm"


def test_the_records_are_training_frames_with_every_label_set_identified():
    for name, camera in (
        ("released_labels.json", "realsense"),
        ("released_labels_kinect.json", "kinect"),
    ):
        record, released, converter, zoo = recorded(name)
        assert record["about"] == tool.ABOUT and record["camera"] == camera
        assert (record["split"], record["frame_step"], record["frames"]) == ("val_dev", 16, 160)
        # the labels generated here are annotated grasps by construction; the released ones
        # are, but for a handful
        for row in (converter, zoo):
            assert row["identified"] == row["total"]
            assert row["width_is_annotated_share"] > 0.999
        assert released["total"] - released["identified"] <= 8
        assert released["farthest_from_closing_line"] < 1e-12
        assert released["largest_angle_difference"] < 0.02
        # what tells the released files from the converter's output
        assert released["annotated_width"] == [0.04, 0.1]
        assert converter["annotated_width"] == zoo["annotated_width"] == [0.03, 0.1499]
        assert released["width_is_annotated_less_twice_shift_share"] > 0.999
        assert nearest(released, "annotated", 60) == pytest.approx(0.01, abs=5e-5)
        assert nearest(released, "stored", 60) < 1e-4
        assert nearest(converter, "stored", 60) == pytest.approx(0.02, abs=5e-5)
        assert nearest(zoo, "stored", 30) == pytest.approx(0.01, abs=5e-5)
        key = "0.01"
        assert released["close_pairs"]["annotated_centres"][key]["least_angle"] >= 60.0
        assert released["close_pairs"]["stored_centres"][key]["least_angle"] < 1.0
        # the same generator with another seed shares no more of its grasps than this
        for row in (converter, zoo):
            assert row["generated_again"]["shared"] < 0.2 * row["labels"]
            assert row["shared_with_released"] < 0.2 * row["labels"]


def test_the_pages_of_hggd_state_the_recorded_comparison():
    """The table of the label project and the sentences of both pages are those of
    ``configs/hggd/diagnostics/released_labels.json``."""
    record, released, converter, zoo = recorded("released_labels.json")
    whole = record["training_split"]
    whole_by = {
        (row["nms_distance"], row["nms_angle"]): row["labels"] for row in whole["generated"]
    }
    assert whole["frames"] == 25600
    project = (REPO / "projects/hggd_labels/README.md").read_text(encoding="utf-8")
    rows = {cells[0]: cells[1:] for cells in table_under(project, "**Compared grasp by grasp.**")}
    sets = (released, converter, zoo)

    def cm(interval: list[float]) -> str:
        return f"{interval[0] * 100:.1f} to {interval[1] * 100:.1f} cm"

    assert rows == {
        "Labels a frame, on the 160 frames": [f"{row['labels']:.0f}" for row in sets],
        "Labels a frame, on the training split": [
            f"{whole['released']:.0f}",
            f"{whole_by[0.02, 60.0]:.0f}",
            f"{whole_by[0.01, 30.0]:.0f}",
        ],
        "Width of the annotated grasps": [cm(row["annotated_width"]) for row in sets],
        "Labels whose stored width is the annotated one": [
            f"{100 * row['width_is_annotated_share']:.0f} %" for row in sets
        ],
        "Nearest two labels rotated by less than 60°, annotated points": [
            length(nearest(row, "annotated", 60)) for row in sets
        ],
        "Nearest two labels rotated by less than 60°, stored centres": [
            length(nearest(row, "stored", 60)) for row in sets
        ],
        "Nearest two labels rotated by less than 30°, stored centres": [
            length(nearest(row, "stored", 30)) for row in sets
        ],
        "Grasps shared with the released files, a frame": [
            "",
            f"{converter['shared_with_released']:.0f}",
            f"{zoo['shared_with_released']:.0f}",
        ],
        "Grasps shared with the same labels of another seed, a frame": [
            "",
            f"{converter['generated_again']['shared']:.0f}",
            f"{zoo['generated_again']['shared']:.0f}",
        ],
    }
    missing = released["total"] - released["identified"]
    width = released["width_from_annotated"]
    centre = record["same_grasp_centre"]
    _, kinect, kinect_converter, kinect_zoo = recorded("released_labels_kinect.json")
    flat = " ".join(project.split())
    for sentence in (
        f"All but {missing} of the {released['total']:,} released labels are such grasps",
        f"for {100 * released['width_is_annotated_less_twice_shift_share']:.2f} % of the labels",
        f"{width['p50'] * 100:.1f} cm from the annotated width at the median, "
        f"{width['p95'] * 100:.1f} cm at the 95th percentile, {width['p100'] * 100:.1f} cm at most",
        f"are {centre['released_from_generated']['p50'] * 1000:.2f} mm apart at the median and "
        f"{centre['released_from_generated']['p95'] * 1000:.1f} mm at the 95th percentile",
        f"are {centre['generated_from_generated_again']['p50'] * 1000:.2f} and "
        f"{centre['generated_from_generated_again']['p95'] * 1000:.2f} mm apart",
        f"share {zoo['shared_with_released']:.0f} grasps a frame with the released files, and "
        f"{zoo['generated_again']['shared']:.0f} with themselves",
        f"{kinect['labels']:.0f} released labels a frame against {kinect_converter['labels']:.0f} "
        f"and {kinect_zoo['labels']:.0f}",
    ):
        assert sentence in flat, sentence
    page = " ".join((REPO / "configs/hggd/README.md").read_text(encoding="utf-8").split())
    for sentence in (
        f"{whole['released']:.0f} labels a frame over the training split, against "
        f"{whole_by[0.02, 60.0]:.0f} at the converter's 2 cm and 60° and "
        f"{whole_by[0.01, 30.0]:.0f} at this config's 1 cm and 30°",
        "grasps annotated 4 to 10 cm wide, where the converter takes 3 to 15 cm",
        f"{width['p50'] * 100:.1f} cm from the annotated width at the median, "
        f"{width['p100'] * 100:.1f} cm at most",
        f"two labels lie as close as {length(nearest(released, 'stored', 60))}",
        f"All but {missing} of {released['total']:,} released labels",
        "that the checkpoint was trained on them is not proven",
    ):
        assert sentence in page, sentence
