"""Per-view grasp labels imported from released files (``source: legacy_import``).

The files are synthetic and in the layout of HGGD's release; the oracles (the digest, the
unit conversion) are written out here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import yaml

from grasppanda.cli.main import main
from grasppanda.config import Config, ConfigError, resolve_config_path
from grasppanda.datasets.assets import AssetError
from grasppanda.datasets.view_grasps import (
    FIELDS,
    RELEASED_ARRAYS,
    ViewGraspConfig,
    ViewGraspImport,
    ViewGrasps,
    import_released_view_grasps,
    read_released_labels,
    released_label_file,
    released_scene_digests,
    released_tree_digest,
    view_grasp_section,
)
from grasppanda.structures import ContractError, SampleKey

from .test_data_graspnet1b import FRAMES, TEST, TinyGraspNet, tree  # noqa: F401

DIGEST = "0123456789abcdef" * 4
PLAIN = [{"type": "DepthToCloud"}, {"type": "NoWorkspace"}]
SCENES = (0, 1, 2)  # every scene of the tiny manifest


def release(root, scenes=SCENES, frames=range(FRAMES), seed=0) -> dict:
    """Write label files in the released layout; return what each one holds."""
    rng = np.random.default_rng(seed)
    truth = {}
    for scene in scenes:
        for frame in frames:
            count = 0 if (scene, frame) == (1, 1) else int(rng.integers(3, 9))
            arrays = {
                "centers_2d": rng.uniform(1.0, 20.0, (count, 2)),
                "opens_2d": rng.uniform(1.0, 20.0, (count, 2)),  # in the files, not read
                "thetas_rad": rng.uniform(-3.1, 3.1, count).astype(np.float32),
                "gammas_rad": rng.uniform(-1.5, 1.5, count),
                "betas_rad": rng.uniform(-1.5, 1.5, count),
                "widths_2d": rng.uniform(5.0, 15.0, count).astype(np.float32),
                "heights_2d": rng.uniform(2.0, 4.0, count).astype(np.float32),
                "scores_from_6d": rng.choice(np.float32([1.0, 0.9]), count),
                "object_ids": rng.integers(0, 88, count).astype(np.int32),
                "center_z_depths": rng.uniform(400.0, 600.0, count),  # millimetres
            }
            file = released_label_file(root, scene, frame)
            file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(file, **arrays)
            truth[scene, frame] = arrays
    return truth


def digest_of(root, scenes=SCENES, frames=range(FRAMES)) -> str:
    """The oracle: SHA-256 over the SHA-256 of every file, scene by scene, frame by frame."""
    whole = hashlib.sha256()
    for scene in sorted(scenes):
        for frame in frames:
            file = root / "6d_dataset" / f"scene_{scene}" / "grasp_labels" / f"{frame}_view.npz"
            whole.update(hashlib.sha256(file.read_bytes()).digest())
    return whole.hexdigest()


def dataset(tree, digest, **overrides):  # noqa: F811
    arguments = {
        "camera": "realsense",
        "split": "train",
        "preprocess": PLAIN,
        "transforms": TEST,
        "root": str(tree["root"]),
        "seed": 0,
        "images": ["depth"],
        "object_labels": False,
        "view_grasps": {"source": "legacy_import", "reference_sha256": digest},
    }
    arguments.update(overrides)
    return TinyGraspNet(**arguments)


# ------------------------------------------------------------------------ the section


def test_a_section_is_the_generator_or_an_import_never_both():
    assert view_grasp_section({"nms_angle": 30.0}) == ViewGraspConfig(nms_angle=30.0)
    assert view_grasp_section({}) == ViewGraspConfig()
    named = view_grasp_section({"source": "legacy_import", "reference_sha256": DIGEST})
    assert named == ViewGraspImport("legacy_import", DIGEST)
    assert view_grasp_section(named) is named
    with pytest.raises(ContractError, match=r"nms_angle, nms_distance belong to the generator"):
        view_grasp_section(
            {
                "source": "legacy_import",
                "reference_sha256": DIGEST,
                "nms_distance": 0.01,
                "nms_angle": 30.0,
            }
        )
    with pytest.raises(ContractError, match="needs `reference_sha256`"):
        view_grasp_section({"source": "legacy_import"})
    with pytest.raises(ContractError, match="source is 'native'; the only source to name"):
        view_grasp_section({"source": "native", "nms_angle": 30.0})


@pytest.mark.parametrize("digest", ["abc", DIGEST.upper(), DIGEST[:-1] + "g", 7])
def test_the_digest_of_an_import_is_64_lower_case_hex_digits(digest):
    with pytest.raises(ContractError, match="reference_sha256 must be the 64 lower-case hex"):
        ViewGraspImport("legacy_import", digest)
    with pytest.raises(ContractError, match="source must be 'legacy_import'"):
        ViewGraspImport("native", DIGEST)


def test_an_import_is_identified_by_camera_and_digest_and_marked_as_one():
    spec = ViewGrasps.spec("graspnet1b", "realsense", ViewGraspImport("legacy_import", DIGEST), "x")
    assert spec.kind == "view_grasps" and spec.provenance == "legacy-import"
    assert spec.generator == "unknown (released label files)"
    assert spec.parameters == {
        "camera": "realsense",
        "reference_sha256": DIGEST,
        "dtype": "float64",
    }
    assert spec.inputs == {"dataset": "graspnet1b"} and not spec.uses_ground_truth
    # the dense labels do not enter: nothing is derived from them
    other = ViewGrasps.spec(
        "graspnet1b", "realsense", ViewGraspImport("legacy_import", DIGEST), "y"
    )
    assert other.hash == spec.hash
    different = {
        ViewGrasps.spec("graspnet1b", "kinect", ViewGraspImport("legacy_import", DIGEST), "x").hash,
        ViewGrasps.spec(
            "graspnet1b", "realsense", ViewGraspImport("legacy_import", DIGEST[::-1]), "x"
        ).hash,
        ViewGrasps.spec("graspnet1b", "realsense", ViewGraspConfig(), "x").hash,
        spec.hash,
    }
    assert len(different) == 4
    # the labels generated here keep their identity: the parameters of the generator
    native = ViewGrasps.spec("graspnet1b", "realsense", ViewGraspConfig(), "x")
    assert native.parameters == {"camera": "realsense", **asdict(ViewGraspConfig())}
    assert native.provenance == "native" and native.generator == "grasppanda.view_grasps"


# -------------------------------------------------------------------------- the files


def test_a_released_file_is_read_value_for_value_with_the_depth_in_metres(tmp_path):
    truth = release(tmp_path, scenes=(4,), frames=(7,))[4, 7]
    file = tmp_path / "6d_dataset" / "scene_4" / "grasp_labels" / "7_view.npz"
    assert released_label_file(tmp_path, 4, 7) == file
    labels = read_released_labels(file)
    assert tuple(labels) == FIELDS == tuple(RELEASED_ARRAYS)
    for field, (name, _) in RELEASED_ARRAYS.items():
        expected = truth[name].astype(np.int64 if field == "object_id" else np.float64)
        if field == "depth":
            expected = expected * 1e-3
        assert labels[field].dtype == expected.dtype
        assert np.array_equal(labels[field], expected), field
    assert labels["centers"].shape == (len(labels["score"]), 2)
    assert labels["depth"].min() >= 0.4 and labels["depth"].max() <= 0.6


def test_a_file_of_another_kind_is_refused(tmp_path):
    with pytest.raises(AssetError, match="does not exist"):
        read_released_labels(tmp_path / "absent.npz")
    truth = release(tmp_path, scenes=(0,), frames=(0,))[0, 0]
    partial = tmp_path / "partial.npz"
    np.savez(partial, **{k: v for k, v in truth.items() if k not in ("gammas_rad", "widths_2d")})
    with pytest.raises(AssetError, match="it lacks gammas_rad, widths_2d"):
        read_released_labels(partial)
    ragged = tmp_path / "ragged.npz"
    np.savez(ragged, **{**truth, "betas_rad": truth["betas_rad"][:-1]})
    count = len(truth["scores_from_6d"])
    with pytest.raises(AssetError, match=rf"`betas_rad` has shape \({count - 1},\) for {count}"):
        read_released_labels(ragged)
    text = tmp_path / "text.npz"
    text.write_text("not an archive")
    with pytest.raises(AssetError, match="cannot be read as a released view-grasp file"):
        read_released_labels(text)


def test_the_digest_is_a_function_of_the_file_bytes_in_scene_and_frame_order(tmp_path):
    release(tmp_path)
    frames = range(FRAMES)
    parts = {scene: released_scene_digests(tmp_path, scene, frames) for scene in SCENES}
    assert all(len(part) == 32 * FRAMES for part in parts.values())
    assert released_tree_digest(parts) == digest_of(tmp_path)
    # the order of the mapping does not matter, the content of every file does
    assert released_tree_digest(dict(reversed(parts.items()))) == digest_of(tmp_path)
    assert released_tree_digest({s: parts[s] for s in (0, 1)}) == digest_of(tmp_path, (0, 1))
    file = released_label_file(tmp_path, 2, 1)
    content = bytearray(file.read_bytes())
    content[-1] ^= 1
    file.write_bytes(bytes(content))
    changed = {**parts, 2: released_scene_digests(tmp_path, 2, frames)}
    assert released_tree_digest(changed) != released_tree_digest(parts)
    file.unlink()
    with pytest.raises(AssetError, match=r"(?s)2/grasp_labels/1_view.npz does not exist.*complete"):
        released_scene_digests(tmp_path, 2, frames)


# ------------------------------------------------------------------------- the import


def test_a_scene_is_imported_row_for_row_and_rows_without_a_value_are_dropped(tree, tmp_path):  # noqa: F811
    files = tmp_path / "release"
    truth = release(files)
    broken = released_label_file(files, 0, 2)
    arrays = dict(truth[0, 2])
    arrays["center_z_depths"] = arrays["center_z_depths"].copy()
    arrays["center_z_depths"][1] = np.inf
    np.savez(broken, **arrays)
    digest = digest_of(files)
    reader = dataset(tree, digest, check_assets=False)
    store = reader.view_grasps
    store.asset.create()
    record = import_released_view_grasps(files, store, 0, range(FRAMES))
    kept = sum(len(truth[0, frame]["scores_from_6d"]) for frame in range(FRAMES)) - 1
    assert record == {
        "frames": FRAMES,
        "grasps": kept,
        "degenerate": 1,
        "source_sha256": hashlib.sha256(
            released_scene_digests(files, 0, range(FRAMES))
        ).hexdigest(),
    }
    store.mark_complete(0, record)
    for frame in range(FRAMES):
        stored = store.read(SampleKey("tinygraspnet", 0, "realsense", frame))
        source = read_released_labels(released_label_file(files, 0, frame))
        keep = np.ones(len(source["score"]), dtype=bool)
        if frame == 2:
            keep[1] = False
        for field in FIELDS:
            assert stored[field].dtype == source[field].dtype
            assert np.array_equal(stored[field], source[field][keep]), (frame, field)


@pytest.fixture
def config(tree, tmp_path):  # noqa: F811
    """Released files, and a dataset config that names them by their digest."""
    files = tmp_path / "release"
    truth = release(files)
    digest = digest_of(files)
    node = {
        "type": "TinyGraspNet",
        "camera": "realsense",
        "split": "train",
        "root": str(tree["root"]),
        "preprocess": PLAIN,
        "transforms": TEST,
        "images": ["depth"],
        "object_labels": False,
        "view_grasps": {"source": "legacy_import", "reference_sha256": digest},
    }
    file = tmp_path / "tiny_released.yaml"
    document = {
        "custom_imports": ["tests.unit.test_data_graspnet1b"],
        "data": {"train": {"dataset": node}},
    }
    file.write_text(yaml.safe_dump(document))
    return {"file": str(file), "files": files, "digest": digest, "truth": truth, "node": node}


def test_prepare_imports_a_release_and_the_dataset_serves_it(tree, config, capsys):  # noqa: F811
    base = ["prepare", "tinygraspnet", "--config", config["file"]]
    files = str(config["files"])
    assert main([*base, "--check"]) == 1
    out = capsys.readouterr().out
    assert "view grasps 0/2 scenes" in out
    assert (
        "grasppanda prepare tinygraspnet --view-grasps --import-legacy --view-grasps-dir "
        f"<released label files> --camera realsense --config {config['file']}" in out
    )
    # the two flags go together with the section
    with pytest.raises(SystemExit, match="pass --import-legacy --view-grasps-dir"):
        main([*base, "--view-grasps"])
    with pytest.raises(SystemExit, match="--view-grasps --import-legacy needs --view-grasps-dir"):
        main([*base, "--view-grasps", "--import-legacy"])
    with pytest.raises(AssetError, match="--import-legacy --view-grasps-dir <released label"):
        dataset(tree, config["digest"])

    args = [*base, "--view-grasps", "--import-legacy", "--view-grasps-dir", files, "--workers", "1"]
    assert main([*args, "--scenes", "0"]) == 0
    out = capsys.readouterr().out
    assert "(legacy-import)" in out and "0 of 1 scenes already present" in out
    assert "1 scenes imported" in out and "the files have the digest the configuration names" in out
    assert main(args) == 0  # resumes: scene 1 only
    assert "1 of 2 scenes already present" in capsys.readouterr().out
    assert main(args) == 0
    assert "nothing to do" in capsys.readouterr().out
    assert main([*base, "--check"]) == 0
    out = capsys.readouterr().out
    assert "view grasps 2/2 scenes" in out
    assert "grasp labels 0/5 shards" in out and "which this config does not read" in out

    # no dense label was converted: the import needs none
    reader = dataset(tree, config["digest"])
    assert not reader.label_store.asset.exists()
    for index, key in enumerate(reader.keys):
        truth = config["truth"][key.scene, key.frame]
        (served,) = reader[index].supervision.extras["view_grasps"]
        assert tuple(served) == FIELDS and reader[index].supervision.objects == [[]]
        assert torch.equal(served["centers"], torch.from_numpy(truth["centers_2d"]))
        assert torch.equal(served["depth"], torch.from_numpy(truth["center_z_depths"] * 1e-3))
        assert torch.equal(served["theta"], torch.from_numpy(truth["thetas_rad"]).double())
        assert torch.equal(served["object_id"], torch.from_numpy(truth["object_ids"]).long())
    (record,) = reader.asset_records()
    assert record["kind"] == "view_grasps" and record["provenance"] == "legacy-import"
    assert record["generator"] == "unknown (released label files)@1"
    assert not record["uses_ground_truth"]
    manifest = json.loads((reader.view_grasps.asset.path / "manifest.json").read_text())
    assert manifest["parameters"]["reference_sha256"] == config["digest"]
    assert sorted(manifest["shards"]) == ["scene_0000", "scene_0001"]
    shard = manifest["shards"]["scene_0001"]
    assert shard["frames"] == FRAMES and shard["degenerate"] == 0 and shard["bytes"] > 0
    assert (
        shard["source_sha256"]
        == hashlib.sha256(released_scene_digests(files, 1, range(FRAMES))).hexdigest()
    )
    # a frame without labels in the release is a frame without labels here
    empty = reader.view_grasps.read(SampleKey("tinygraspnet", 1, "realsense", 1))
    assert all(len(empty[field]) == 0 for field in FIELDS)


def test_prepare_in_worker_processes_imports_the_same(tree, config, capsys):  # noqa: F811
    base = ["prepare", "tinygraspnet", "--config", config["file"], "--view-grasps"]
    files = str(config["files"])
    assert main([*base, "--import-legacy", "--view-grasps-dir", files, "--workers", "2"]) == 0
    assert "2 scenes imported" in capsys.readouterr().out
    reader = dataset(tree, config["digest"])
    for key in reader.keys:
        stored = reader.view_grasps.read(key)
        source = read_released_labels(released_label_file(files, key.scene, key.frame))
        assert all(np.array_equal(stored[field], source[field]) for field in FIELDS)


def test_other_files_than_the_named_release_are_refused(tree, config, capsys):  # noqa: F811
    base = ["prepare", "tinygraspnet", "--config", config["file"], "--view-grasps"]
    # a file of a scene that is not imported now (scene 2 is the test scene) still counts
    file = released_label_file(config["files"], 2, 0)
    arrays = dict(config["truth"][2, 0])
    arrays["widths_2d"] = arrays["widths_2d"] + np.float32(1.0)
    np.savez(file, **arrays)
    changed = digest_of(config["files"])
    assert changed != config["digest"]
    args = [*base, "--import-legacy", "--view-grasps-dir", str(config["files"]), "--workers", "1"]
    assert main(args) == 1
    error = capsys.readouterr().err
    assert (
        f"have the digest {changed}" in error and f"names the release {config['digest']}" in error
    )
    reader = dataset(tree, config["digest"], check_assets=False)
    assert not reader.view_grasps.asset.exists()  # nothing was created for the wrong files
    file.unlink()
    assert main(args) == 1
    assert "is not a complete release" in capsys.readouterr().err


def test_generated_labels_are_not_imported_and_imports_are_not_generated(tree, config, tmp_path):  # noqa: F811
    node = {**config["node"], "view_grasps": {"intrinsics": "frame", "model_points": 60}}
    native = tmp_path / "tiny_generated.yaml"
    native.write_text(
        yaml.safe_dump(
            {
                "custom_imports": ["tests.unit.test_data_graspnet1b"],
                "data": {"train": {"dataset": node}},
            }
        )
    )
    with pytest.raises(SystemExit, match="this one holds the parameters of the generator"):
        main(
            [
                "prepare", "tinygraspnet", "--config", str(native), "--view-grasps",
                "--import-legacy", "--view-grasps-dir", str(config["files"]),
            ]
        )  # fmt: skip
    assert main(["prepare", "tinygraspnet", "--config", str(native), "--import-legacy"]) == 2


# ------------------------------------------------------------------------- the config


def test_a_config_is_filled_as_the_form_its_section_names(config):
    loaded = Config.load(config["file"])
    section = {"source": "legacy_import", "reference_sha256": config["digest"]}
    assert loaded.resolved()["data"]["train"]["dataset"]["view_grasps"] == section
    generated = Config.load(
        config["file"],
        overrides=["data.train.dataset.view_grasps={_delete_: true, nms_angle: 30.0}"],
    )
    filled = generated.resolved()["data"]["train"]["dataset"]["view_grasps"]
    assert filled == {**asdict(ViewGraspConfig()), "nms_angle": 30.0}
    assert generated.digest() != loaded.digest()
    other = Config.load(
        config["file"], overrides=[f"data.train.dataset.view_grasps.reference_sha256={DIGEST}"]
    )
    assert other.digest() != loaded.digest()


def test_a_section_that_mixes_the_two_forms_is_refused_with_the_key_at_fault(config):
    """A section that names a release is read as one, so the stray key is what is reported."""
    with pytest.raises(ConfigError) as caught:
        Config.load(config["file"], overrides=["data.train.dataset.view_grasps.nms_angle=30.0"])
    message = str(caught.value)
    assert "unknown key 'nms_angle'" in message and "source, reference_sha256" in message
    assert "unknown key 'source'" not in message
    with pytest.raises(ConfigError, match="missing required key 'reference_sha256'"):
        Config.load(
            config["file"],
            overrides=["data.train.dataset.view_grasps={_delete_: true, source: legacy_import}"],
        )
    # an override merges into the section it finds: the generator's keys stay beside it
    name = resolve_config_path("hggd/hggd_r34w8_g1b-realsense_15e")
    section = f"{{source: legacy_import, reference_sha256: {DIGEST}}}"
    with pytest.raises(ConfigError, match="unknown key 'nms_distance'"):
        Config.load(name, overrides=[f"data.train.dataset.view_grasps={section}"])


def test_the_shipped_config_of_hggd_trains_on_a_release_with_one_override():
    name = resolve_config_path("hggd/hggd_r34w8_g1b-realsense_15e")
    shipped = Config.load(name)
    released = Config.load(
        name,
        overrides=[
            "data.train.dataset.view_grasps="
            f"{{_delete_: true, source: legacy_import, reference_sha256: {DIGEST}}}"
        ],
    )
    assert released.select("data.train.dataset.view_grasps") == {
        "source": "legacy_import",
        "reference_sha256": DIGEST,
    }
    before, after = shipped.resolved(), released.resolved()
    assert "source" not in before["data"]["train"]["dataset"]["view_grasps"]
    assert before["data"]["train"]["dataset"]["view_grasps"]["nms_angle"] == 30.0
    del before["data"]["train"]["dataset"]["view_grasps"]
    del after["data"]["train"]["dataset"]["view_grasps"]
    assert before == after  # nothing but the labels differs
    assert shipped.digest() != released.digest()
