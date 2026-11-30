"""Every measured number of the model zoo has its evidence, for all methods.

A row of a ``configs/<method>/metafile.yaml`` with provenance ``author-ckpt`` or
``reproduced`` names a result record. This file holds every such row to it: the record
is committed, covers the whole test split of its protocol, was produced by clean code
with hashed weights, and its per-scene values give exactly the numbers of the row. The
arithmetic is written out here, independent of ``tools/record_result.py``, and the tool
is then held to the same numbers.

``test_zoo_pages.py`` compares the pages that show these numbers with the metafiles.
"""

from __future__ import annotations

import json
import re

import pytest

from grasppanda.hub import load_metafiles
from tools import record_result

from .conftest import REPO

#: Per protocol: the dataset, and scenes x frames per scene of its whole test split.
WHOLE_SPLIT = {
    "graspnet1b-sv-v1": ("graspnet1b", 90, 256),
    "graspclutter6d-sv-v1": ("graspclutter6d", 235, 13),
}
#: The scenes behind the three numbers of a GraspNet-1Billion row.
G1B_SCENES = {"seen": range(100, 130), "similar": range(130, 160), "novel": range(160, 190)}
FRICTION = {"AP0.8": 0.8, "AP0.4": 0.4}
WEIGHT_SOURCE = {"author-ckpt": "author", "reproduced": "grasppanda"}
#: Records stored under another name than ``<model>_<provenance>_<split>_<variant>.json``
#: (``tools/record_result.py --name``), as the row names them, each with its reason.
NAMED_OTHERWISE: dict[str, str] = {}
METAFILES = load_metafiles()
MEASURED = [
    (meta, model, result)
    for meta in METAFILES
    for model in meta.models
    for result in model.results
    if result.provenance != "reported"
]


def variant_of(result) -> str:
    return "cd" if result.collision_filter else "raw"


@pytest.mark.parametrize(
    ("meta", "model", "result"),
    [
        pytest.param(*row, id=f"{row[1].name}:{row[2].provenance}:{variant_of(row[2])}")
        for row in MEASURED
    ],
)
def test_every_measured_row_has_a_whole_split_record_that_gives_its_numbers(meta, model, result):
    record = json.loads((meta.path.parent / result.record).read_text(encoding="utf-8"))
    dataset, scenes, frames = WHOLE_SPLIT[model.protocol]

    # the record is of this model's protocol and camera, and of the evaluator the row names
    assert record["schema"] == 1 and record["protocol"] == model.protocol
    assert record["dataset"] == dataset and record["cameras"] == [model.camera]
    assert record["evaluator"]["type"] == result.evaluator

    # the whole test split, every frame scored
    assert record["split"] == "test" and record["partial"] is False and record["missing"] == []
    assert record["scored"] == record["requested"] == scenes * frames
    assert all(key.startswith(f"{model.camera}/scene_") for key in record["per_scene"])
    per_scene = {int(key[-4:]): entry for key, entry in record["per_scene"].items()}
    assert len(per_scene) == scenes and {entry["frames"] for entry in per_scene.values()} == {
        frames
    }

    # clean code, hashed weights that loaded without a mismatch
    assert record["code"]["dirty"] is False and re.fullmatch(
        r"[0-9a-f]{40}", record["code"]["commit"]
    )
    assert re.fullmatch(r"[0-9a-f]{64}", record["weights"]["sha256"])
    assert record["weights"]["clean_load"] is True
    # the model lists the weights of this kind of row (trained here, or the authors' file)
    weights = model.backing(result.provenance)
    assert weights is not None and weights.source == WEIGHT_SOURCE[result.provenance]
    if result.provenance == "reproduced":  # the released file is the evaluated file
        assert weights is model.weights and weights.sha256 == record["weights"]["sha256"]

    # the row says what the record says about post-processing and ground-truth inputs
    filtered = any("Collision" in step["type"] for step in record["postprocessing"])
    assert result.collision_filter is filtered and (record["variant"] == "raw") is not filtered
    assert f"(gt_assisted: {', '.join(record['gt_assisted']) or 'none'})" in result.inputs

    # exactly the numbers of the row: the mean over the scenes of each split, in percent
    groups = G1B_SCENES if model.protocol == "graspnet1b-sv-v1" else {"test": sorted(per_scene)}
    frictions = record["evaluator"]["info"]["constants"]["frictions"]
    for metric, stated in result.numbers().items():
        assert set(stated) == set(groups), f"{metric} must be stated for every split"
        for split, number in stated.items():
            entries = [per_scene[scene] for scene in groups[split]]
            values = [
                entry["mean_precision"]
                if metric == "AP"
                else entry["per_column"][frictions.index(FRICTION[metric])]
                for entry in entries
            ]
            assert round(100 * sum(values) / len(values), 2) == number, (metric, split)
    overall = sum(entry["mean_precision"] for entry in per_scene.values()) / scenes
    assert record["metrics"]["AP"] == pytest.approx(overall, abs=1e-12)

    # the systematic name, and the tool that wrote the file computes the same row
    name = f"{model.name}_{result.provenance}_{record['split']}_{record['variant']}.json"
    assert result.record == f"records/{name}" or result.record in NAMED_OTHERWISE
    assert record_result.headline(record) == result.numbers()
    assert record_result.collision_filter(record) is result.collision_filter


def test_records_and_rows_correspond_one_to_one_and_hold_no_machine_path():
    named = [(meta.path.parent / result.record) for meta, _, result in MEASURED]
    assert len(set(named)) == len(named), "two rows name one record"
    committed = sorted((REPO / "configs").glob("*/records/*"))
    assert sorted(named) == committed, "a record without a row, or a row without a record"
    for path in committed:
        text = path.read_text(encoding="utf-8")
        record = json.loads(text)
        assert record_result.absolute_paths(record) == [], path.name
        assert record["weights"]["path"].startswith("$GRASPPANDA_"), path.name
        assert text == json.dumps(record, indent=2, sort_keys=True) + "\n", path.name


#: Whole-split records that stand beside the rows of the zoo, per directory of a method.
BESIDE_THE_ZOO = {
    "repeats": "the config of a zoo row trained again: other weights",
    "variants": "the weights of a zoo row under a changed option: another config hash",
}


@pytest.mark.parametrize("kind", list(BESIDE_THE_ZOO))
def test_a_record_beside_the_zoo_belongs_to_a_zoo_model_and_its_readme_states_it(kind):
    """``configs/<method>/repeats/`` and ``variants/`` hold records no zoo row states: a
    second training, or the same weights with one option changed. Each is the whole split
    of a zoo row; the method's README states its numbers and links it."""
    for path in sorted((REPO / "configs").glob(f"*/{kind}/*")):
        text = path.read_text(encoding="utf-8")
        record = json.loads(text)
        assert record_result.absolute_paths(record) == [], path.name
        assert text == json.dumps(record, indent=2, sort_keys=True) + "\n", path.name
        assert not record["partial"] and record["scored"] == record["requested"], path.name
        meta = next(meta for meta in METAFILES if meta.path.parent == path.parent.parent)
        model = max(
            (model for model in meta.models if path.name.startswith(f"{model.name}_")),
            key=lambda model: len(model.name),
        )
        rows = [
            json.loads((meta.path.parent / result.record).read_text(encoding="utf-8"))
            for result in model.results
            if result.provenance != "reported" and variant_of(result) == record["variant"]
        ]
        for key in ("protocol", "split", "cameras", "seed", "gt_assisted", "scored"):
            assert record[key] == rows[0][key], (path.name, key)
        same_weights = [
            row for row in rows if row["weights"]["sha256"] == record["weights"]["sha256"]
        ]
        if kind == "repeats":
            assert not same_weights, path.name
        else:
            assert len(same_weights) == 1, path.name
            assert same_weights[0]["config_hash"] != record["config_hash"], path.name
            assert same_weights[0]["code"]["commit"] == record["code"]["commit"], path.name
        readme = (path.parent.parent / "README.md").read_text(encoding="utf-8")
        assert f"({kind}/{path.name})" in readme, path.name
        for metric in record_result.headline(record).values():
            for number in metric.values():
                assert f"{number:.2f}" in readme, (path.name, number)


def test_the_rows_of_one_kind_of_a_model_are_one_per_variant_from_one_run():
    """A model states the rows of one run per kind of weights: the authors' checkpoint
    (``author-ckpt``) and, where it was trained here, the weights of that training
    (``reproduced``)."""
    for meta in METAFILES:
        for model in meta.models:
            for provenance in ("author-ckpt", "reproduced"):
                rows = [result for result in model.results if result.provenance == provenance]
                if not rows:
                    continue
                where = (model.name, provenance)
                assert sorted(variant_of(result) for result in rows) == ["cd", "raw"], where
                records = [json.loads((meta.path.parent / r.record).read_text()) for r in rows]
                for key in ("config_hash", "seed", "split", "cameras", "gt_assisted"):
                    assert records[0][key] == records[1][key], (*where, key)
                assert records[0]["weights"]["sha256"] == records[1]["weights"]["sha256"], where
                assert records[0]["code"]["commit"] == records[1]["code"]["commit"], where


#: Records measured before the first published commit and not scored again since, by the
#: published commit that first held them. Their own commit cannot be checked out, and each
#: record says so.
BEFORE_PUBLICATION: dict[str, list[str]] = {}
#: Records of scoring a checkpoint again at a published commit, which replaced a record
#: measured before the first published commit.
SCORED_AGAIN = [
    "economicgrasp/records/economicgrasp_sunet14_g1b-kinect_10e_author-ckpt_test",
    "economicgrasp/records/economicgrasp_sunet14_g1b-realsense_10e_author-ckpt_test",
    "economicgrasp/records/economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_test",
    "finegrasp/records/finegrasp_sunet14_g1b-realsense_10e_author-ckpt_test",
    "gsnet/records/gsnet_sunet14_g1b-realsense_10e_reproduced_test",
    "gsnet/records/gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test",
]


def annotated(key: str) -> dict[str, str]:
    """Record file below ``configs`` → what its ``code`` says under ``key``."""
    found = {}
    for path in sorted((REPO / "configs").glob("*/*/*.json")):
        code = json.loads(path.read_text(encoding="utf-8")).get("code")
        if isinstance(code, dict) and key in code:
            found[path.relative_to(REPO / "configs").as_posix()] = code[key]
    return found


def test_a_record_of_an_unpublished_commit_says_so_and_names_where_it_was_published():
    """A record may cite a commit that is not part of the published history only with a
    note that says so and names the first published commit that holds the record; the
    method's README and metafile name that commit as well."""
    noted = annotated("note")
    expected = {
        f"{stem}_{variant}.json": first
        for first, stems in BEFORE_PUBLICATION.items()
        for stem in stems
        for variant in ("raw", "cd")
    }
    assert set(noted) == set(expected)
    for name, first in expected.items():
        assert noted[name] == (
            "This commit predates the published history and is not part of it. The first "
            f"published commit that holds this record is {first}."
        ), name
        folder = REPO / "configs" / name.split("/")[0]
        for page in ("README.md", "metafile.yaml"):
            assert first in (folder / page).read_text(encoding="utf-8"), (name, page)


def test_a_record_that_replaced_one_of_an_unpublished_commit_keeps_what_that_one_held():
    """Scored again at a published commit, a record replaces the earlier one and says in one
    line when that one was measured and what it held; the pages name the commit of the
    record, and the numbers of the earlier one are within 0.1 of those the pages print."""
    histories = annotated("history")
    assert set(histories) == {
        f"{stem}_{variant}.json" for stem in SCORED_AGAIN for variant in ("raw", "cd")
    }
    for name, history in histories.items():
        record = json.loads((REPO / "configs" / name).read_text(encoding="utf-8"))
        assert "note" not in record["code"] and record["code"]["dirty"] is False, name
        told = re.fullmatch(
            r"This record replaces one of 2026-10-1[23], measured at a commit before the "
            r"published history, which held (.+)\.",
            history,
        )
        assert told, name
        earlier = [float(number) for number in re.findall(r"\d+\.\d\d", told.group(1))]
        now = [
            value for metric in record_result.headline(record).values() for value in metric.values()
        ]
        assert len(earlier) == len(now) and all(abs(a - b) <= 0.1 for a, b in zip(earlier, now)), (
            name
        )
        folder = REPO / "configs" / name.split("/")[0]
        for page in ("README.md", "metafile.yaml"):
            assert record["code"]["commit"][:7] in (folder / page).read_text(encoding="utf-8"), (
                name,
                page,
            )
