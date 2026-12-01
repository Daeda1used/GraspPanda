"""The tables and notes of the project READMEs equal the result records committed with them."""

from __future__ import annotations

import json
import re

from grasppanda.sweep import load_sweep
from tools import record_result

from .conftest import REPO
from .test_zoo_pages import table_under

PROJECT = REPO / "projects/encoder_comparison"
#: Run of ``gsnet_encoders.yaml`` → stem of its two records (``_raw.json``, ``_cd.json``).
#: The run with the encoder of the method config is the third training of that config, so
#: its records are in ``configs/gsnet/repeats/``.
ENCODER_RECORDS = {
    "sunet14": "configs/gsnet/repeats/gsnet_sunet14_g1b-realsense_10e_run3_test",
    "spunet": "projects/encoder_comparison/records/spunet_test",
    "ptv3": "projects/encoder_comparison/records/ptv3_test",
    "litept": "projects/encoder_comparison/records/litept_test",
}
#: Encoder of a run of ``gsnet_recipe.yaml`` → stem of its two records.
RECIPE_RECORDS = {
    "sunet14": "projects/encoder_comparison/records/sunet14_adamw-onecycle_test",
    "ptv3": "projects/encoder_comparison/records/ptv3_adamw-onecycle_test",
    "litept": "projects/encoder_comparison/records/litept_adamw-onecycle_test",
}
ENCODERS = "### Scene encoders under GSNet"
RECIPES = "### Scene encoders and recipes under GSNet"
ECONOMICGRASP = "### PTv3 under EconomicGrasp"
BASELINE = "### Sparse U-Net under GraspNet-baseline"
#: Include of the page Trained combinations → table of the encoder comparison it repeats.
INCLUDES = {
    "trained_encoders.md": ENCODERS,
    "trained_recipes.md": RECIPES,
    "trained_economicgrasp.md": ECONOMICGRASP,
    "trained_baseline.md": BASELINE,
}


def readme(folder: str) -> str:
    return (REPO / "projects" / folder / "README.md").read_text(encoding="utf-8")


def flat(text: str) -> str:
    return " ".join(text.split())


def slashed(numbers: dict[str, float] | list[float]) -> str:
    values = numbers.values() if isinstance(numbers, dict) else numbers
    return " / ".join(f"{value:.2f}" for value in values)


def check_cells(cells: list[str], stem: str, *, seed: int = 0, epoch: int | None = None) -> dict:
    """The two AP cells of a row are the headlines of the two records of ``stem``, each
    the complete GraspNet-1Billion test split evaluated with ``seed``. Returns the record
    of the variant ``raw``."""
    found = {}
    for cell, variant in zip(cells, ("raw", "cd"), strict=True):
        path = REPO / f"{stem}_{variant}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["variant"] == variant and not record["partial"], path
        assert record["scored"] == record["requested"] == 23040, path
        assert record["seed"] == seed, path
        if epoch is not None:
            assert record["weights"]["epoch"] == epoch, path
        assert cell == slashed(record_result.headline(record)["AP"]), path
        found[variant] = record
    return found["raw"]


def variation_between_trainings() -> str:
    """The sentence of the notes on GSNet and EconomicGrasp trained three times."""
    from .test_repository import spread, trainings

    gsnet = trainings("gsnet", "gsnet_sunet14_g1b-realsense_10e")
    economic = trainings("economicgrasp", "economicgrasp_sunet14_g1b-realsense_10e")
    assert (len(gsnet), len(economic)) == (3, 3)
    return (
        f"Three trainings of GSNet with the same config and seed differ by up to "
        f"{spread(gsnet):.2f} AP. Three trainings of EconomicGrasp differ by up to "
        f"{spread(economic):.2f} AP."
    )


# ------------------------------------------------------------------ encoder comparison


def test_the_encoder_table_is_the_runs_of_the_sweep():
    """A row is a run of ``gsnet_encoders.yaml``: the AP of the row is the headline of the
    records of the run, its weights were trained in the work directory of the run, and its
    loss is that of the last of the ten epochs."""
    planned = {
        cell.choices["config"]: cell.config.select("runtime.work_dir")
        for cell in load_sweep(PROJECT / "gsnet_encoders.yaml").plan()
    }
    losses = json.loads((PROJECT / "records/training_loss.json").read_text(encoding="utf-8"))
    rows = {row[0].strip("`"): row for row in table_under(readme("encoder_comparison"), ENCODERS)}
    assert list(rows) == ["sunet14", "spunet", "ptv3", "litept"]
    assert set(rows) == set(planned) == set(ENCODER_RECORDS) == set(losses["runs"])
    for name, row in rows.items():
        record = check_cells(row[2:4], ENCODER_RECORDS[name], epoch=10)
        assert record["weights"]["path"].startswith(f"{planned[name]}/"), name
        assert record["gt_assisted"] == ["workspace"], name
        assert len(losses["runs"][name]) == losses["epochs"] == 10
        assert row[4] == f"{losses['runs'][name][-1]:.2f}", name


def test_the_recipe_table_is_the_runs_of_both_sweeps():
    """A row under the recipe of GSNet repeats the encoder table; a row under the preset is a
    run of ``gsnet_recipe.yaml``, with the weights of that run and the loss of its last
    epoch. The text above the table names the preset of the column."""
    planned = {
        cell.choices["config"]: cell.config.select("runtime.work_dir")
        for cell in load_sweep(PROJECT / "gsnet_recipe.yaml").plan()
    }
    text = readme("encoder_comparison")
    encoders = {row[0].strip("`"): row for row in table_under(text, ENCODERS)}
    losses = json.loads((PROJECT / "records/training_loss.json").read_text(encoding="utf-8"))
    assert set(losses["recipe_runs"]) == set(RECIPE_RECORDS) == set(planned)
    rows = table_under(text, RECIPES)
    assert [(row[0].strip("`"), row[1]) for row in rows] == [
        (name, recipe) for name in planned for recipe in ("GSNet's", "one-cycle")
    ]
    assert "recipe preset `adamw-onecycle` (`one-cycle`)" in text
    for row in rows:
        name, recipe = row[0].strip("`"), row[1]
        if recipe == "GSNet's":
            assert [row[0], *row[2:]] == [encoders[name][0], *encoders[name][2:]], name
            continue
        record = check_cells(row[2:4], RECIPE_RECORDS[name], epoch=10)
        assert record["weights"]["path"].startswith(f"{planned[name]}/"), name
        assert len(losses["recipe_runs"][name]) == losses["epochs"]
        assert row[4] == f"{losses['recipe_runs'][name][-1]:.2f}", name


#: Table → encoder → (config of the training, stem of its two records, epochs). The first
#: row of each is the retrained row of the model zoo.
SWAPS = {
    ECONOMICGRASP: {
        "sunet14": (
            "economicgrasp/economicgrasp_sunet14_g1b-realsense_10e",
            "configs/economicgrasp/records/economicgrasp_sunet14_g1b-realsense_10e_reproduced_test",
            10,
        ),
        "ptv3": (
            "experimental/economicgrasp_ptv3_g1b-realsense_10e",
            "projects/encoder_comparison/records/economicgrasp_ptv3_test",
            10,
        ),
    },
    BASELINE: {
        "pointnet2": (
            "graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e",
            "configs/graspnet_baseline/records/"
            "graspnet-baseline_pointnet2_g1b-realsense_18e_reproduced_test",
            18,
        ),
        "sunet14": (
            "experimental/graspnet-baseline_sunet14-fps_g1b-realsense_18e",
            "projects/encoder_comparison/records/graspnet-baseline_sunet14_test",
            18,
        ),
    },
}
#: Table → key of its losses in ``records/training_loss.json``.
SWAP_LOSSES = {ECONOMICGRASP: "economicgrasp_runs", BASELINE: "graspnet_baseline_runs"}


def test_the_swaps_under_economicgrasp_and_graspnet_baseline_print_their_records():
    """Each row is a config trained with seed 0 for the epochs of its recipe: the weights of
    a record were trained from the config of the row, and the loss is that of the last
    epoch."""
    from grasppanda.config import Config, resolve_config_path

    text = readme("encoder_comparison")
    losses = json.loads((PROJECT / "records/training_loss.json").read_text(encoding="utf-8"))
    for heading, runs in SWAPS.items():
        rows = {row[0].strip("`"): row for row in table_under(text, heading)}
        assert list(rows) == list(runs), heading
        recorded = losses[SWAP_LOSSES[heading]]
        assert set(recorded) == set(rows), heading
        for name, row in rows.items():
            config, stem, epochs = runs[name]
            record = check_cells(row[1:3], stem, epoch=epochs)
            trained = Config.load(resolve_config_path(config))
            assert trained.select("runtime.seed") == 0, config
            assert record["weights"]["config_hash"] == trained.digest(), config
            assert len(recorded[name]) == epochs, config
            assert row[3] == f"{recorded[name][-1]:.2f}", config
            # the line above the table names the config of the row
            assert f"[`{config.split('/')[1]}`]" in text, config
    # the training of EconomicGrasp is the training without a change of the ablation
    ablation = json.loads(
        (REPO / "projects/finegrasp_ablation/records/training_loss.json").read_text("utf-8")
    )
    assert losses["economicgrasp_runs"]["sunet14"] == ablation["runs"]["none"]


def test_the_trained_page_shows_the_tables_of_the_encoder_comparison():
    """Each table of the page Trained combinations is an include equal to a table of the
    README."""
    text = readme("encoder_comparison")
    page = (REPO / "docs/advanced_guides/trained_swaps.md").read_text(encoding="utf-8")
    for name, heading in INCLUDES.items():
        include = (REPO / "docs/includes" / name).read_text(encoding="utf-8")
        assert include.strip() in text, name
        assert table_under(include, "|") == table_under(text, heading), name
        assert page.count(f'--8<-- "docs/includes/{name}"') == 1, name


def test_the_notes_of_the_encoder_comparison_are_those_of_the_records():
    text = flat(readme("encoder_comparison"))
    assert variation_between_trainings() in text
    assert ENCODER_RECORDS["sunet14"].endswith("_run3_test") and "the training `run3`" in text
    losses = json.loads((PROJECT / "records/training_loss.json").read_text(encoding="utf-8"))
    about = losses["about"]
    assert "stopped after epoch 3" in about and "resumed from that checkpoint" in about
    assert "resumed from the checkpoint of epoch 3" in text


# ------------------------------------------------------------------ FineGrasp ablation

ABLATION = REPO / "projects/finegrasp_ablation"
#: Row of the results → stem of its two records. The row without a change is the retrained
#: EconomicGrasp row of the model zoo, with its two repeats.
ABLATION_RECORDS = {
    "none": "configs/economicgrasp/records/economicgrasp_sunet14_g1b-realsense_10e_reproduced_test",
    "none again": "configs/economicgrasp/repeats/economicgrasp_sunet14_g1b-realsense_10e_run2_test",
    "none third": "configs/economicgrasp/repeats/economicgrasp_sunet14_g1b-realsense_10e_run3_test",
    "graspness": "projects/finegrasp_ablation/records/graspness_test",
    "graspness again": "projects/finegrasp_ablation/records/graspness_run2_test",
    "normals": "projects/finegrasp_ablation/records/normals_test",
    "normals again": "projects/finegrasp_ablation/records/normals_run2_test",
    "multi-scale": "projects/finegrasp_ablation/records/multi-scale_test",
    "multi-scale again": "projects/finegrasp_ablation/records/multi-scale_run2_test",
    "graspness+multi-scale": "projects/finegrasp_ablation/records/graspness+multi-scale_test",
    "normals+multi-scale": "projects/finegrasp_ablation/records/normals+multi-scale_test",
    "all": "projects/finegrasp_ablation/records/all_test",
    "all again": "projects/finegrasp_ablation/records/all_run2_test",
}


def ablation_record(name: str, variant: str) -> dict:
    path = REPO / f"{ABLATION_RECORDS[name]}_{variant}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def ablation_rows() -> dict[str, list[str]]:
    """Rows of the results of the ablation by the name of the change."""
    rows = table_under((ABLATION / "README.md").read_text(encoding="utf-8"), "## Results")
    repeats = {", trained again": " again", ", trained a third time": " third"}

    def name(cell: str) -> str:
        cell = cell.partition(":")[0].replace("`", "")
        for words, suffix in repeats.items():
            cell = cell.replace(words, suffix)
        return cell

    return {name(row[0]): row for row in rows}


def ablation_planned() -> dict[str, str]:
    """Change → work directory of its run in ``changes.yaml``."""
    return {
        cell.choices["change"]: cell.config.select("runtime.work_dir")
        for cell in load_sweep(ABLATION / "changes.yaml").plan()
    }


def test_the_ablation_prints_what_its_records_hold():
    """Every row is a training evaluated on the complete test split with seed 0: the runs of
    the sweep by the weights in their work directory, the run without a change by the
    records of EconomicGrasp. A repeated training has its row below the first."""
    planned = ablation_planned()
    rows = ablation_rows()
    expected = [
        row
        for name in ("none", *planned)
        for row in (name, f"{name} again", f"{name} third")
        if row == name or row in ABLATION_RECORDS
    ]
    assert list(rows) == expected
    for name, row in rows.items():
        record = check_cells(row[1:3], ABLATION_RECORDS[name], epoch=10)
        assert record["gt_assisted"] == ["workspace"], name
        run = name.removesuffix(" again").removesuffix(" third")
        if run in planned:
            assert record["weights"]["path"].startswith(f"{planned[run]}/"), name


def test_the_changes_of_the_ablation_are_the_runs_of_the_sweep():
    text = (ABLATION / "README.md").read_text(encoding="utf-8")
    changes = [row[0].strip("`") for row in table_under(text, "| Change | Description |")]
    assert changes == list(ablation_planned())


def ablation_ap(name: str) -> list[float]:
    """AP of one training: seen, similar, novel without the collision filter, then with it."""
    return [
        value
        for variant in ("raw", "cd")
        for value in record_result.headline(ablation_record(name, variant))["AP"].values()
    ]


def trainings_of(name: str) -> list[str]:
    """The trainings of a row that have records: the row, then its repeats."""
    return [run for run in (name, f"{name} again", f"{name} third") if run in ABLATION_RECORDS]


def apart(name: str) -> list[float]:
    """Highest minus lowest over the trainings of a row."""
    runs = [ablation_ap(run) for run in trainings_of(name)]
    return [max(column) - min(column) for column in zip(*runs)]


def test_the_notes_of_the_ablation_state_the_variation_between_trainings():
    changes = ("graspness", "normals", "multi-scale", "all")
    assert [len(trainings_of(name)) for name in ("none", *changes)] == [3, 2, 2, 2, 2]
    text = flat((ABLATION / "README.md").read_text(encoding="utf-8"))
    assert (
        "Three trainings of EconomicGrasp with the same config and seed differ by up to "
        f"{max(apart('none')):.2f} AP." in text
    )
    assert f"{max(apart('none')):.2f} AP." in variation_between_trainings()
    each = [f"{max(apart(name)):.2f} AP for `{name}`" for name in changes]
    assert (
        f"Two trainings with the same config and seed differ by up to {each[0]}, {each[1]}, "
        f"{each[2]} and {each[3]}." in text
    )


def test_the_trained_page_shows_the_ablation_of_the_project():
    """Its table is the table of the project (an include): the rows that have records. The
    variation between trainings that its notes state is computed from the records."""
    include = (REPO / "docs/includes/trained_changes.md").read_text(encoding="utf-8")
    text = (ABLATION / "README.md").read_text(encoding="utf-8")
    scored = [
        row
        for row in table_under(text, "## Results")
        if any(character.isdigit() for cell in row[1:] for character in cell)
    ]
    assert table_under(include, "|") == scored
    assert include.strip() in text
    page = (REPO / "docs/advanced_guides/trained_swaps.md").read_text(encoding="utf-8")
    assert page.count('--8<-- "docs/includes/trained_changes.md"') == 1
    assert [len(trainings_of(change)) for change in ("multi-scale", "all")] == [2, 2]
    assert (
        f"Two trainings of `multi-scale` differ by up to {max(apart('multi-scale')):.2f} AP. "
        f"Two trainings of `all` differ by up to {max(apart('all')):.2f} AP." in flat(page)
    )
    # every change named in the table of changes is a run of the sweep
    changes = [row[0].strip("`") for row in table_under(page, "## FineGrasp changes")]
    assert changes and set(changes) <= set(ablation_planned())


# ------------------------------------------------------------------ HGGD labels

LABELS = REPO / "projects/hggd_labels"
HGGD = "configs/hggd/records/hggd_r34w8_g1b-realsense_15e"
#: Row of the RealSense table → stem of its two records, in the order of the table: the runs
#: of ``labels.yaml`` by name, ``zoo`` the retrained row of the model zoo (the config as
#: shipped), ``released`` the training on the released label files, ``checkpoint`` the
#: released weights.
LABEL_RECORDS = {
    "converter": "projects/hggd_labels/records/converter_test",
    "zoo": f"{HGGD}_reproduced_test",
    "unsuppressed": "projects/hggd_labels/records/unsuppressed_test",
    "released": "projects/hggd_labels/records/released_test",
    "checkpoint": f"{HGGD}_author-ckpt_test",
}
#: Suppression of a generated label set, as ``configs/hggd/diagnostics/label_fit.json`` keys
#: it, and as the table of label sets prints it.
LABEL_SUPPRESSION = {
    "converter": ((0.02, 60.0), "2 cm, 60°"),
    "zoo": ((0.01, 30.0), "1 cm, 30°"),
    "unsuppressed": ((1e-6, 1e-3), "none"),
}
#: The first cell of the rows that are not runs of the sweep.
LABEL_ROWS = {
    "zoo": "config default",
    "released": "released label files",
    "checkpoint": "not stated",
}
CONFIG = "hggd/hggd_r34w8_g1b-realsense_15e"


def label_cells() -> dict:
    return {cell.choices["labels"]: cell for cell in load_sweep(LABELS / "labels.yaml").plan()}


def first_cell(name: str) -> str:
    return LABEL_ROWS.get(name, f"`{name}`")


def released_overrides(text: str) -> list[str]:
    """The overrides of the training on the released label files, as the README runs it."""
    (labels,) = re.findall(r"^LABELS='([^']+)'$", text, re.M)
    train = 'grasppanda train hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS" runtime.seed=123'
    assert train in text
    return [labels, "runtime.seed=123"]


def trained_configs(text: str) -> dict:
    """Row → the config its weights were trained from."""
    from grasppanda.config import Config, resolve_config_path

    shipped = resolve_config_path(CONFIG)
    return {name: cell.config for name, cell in label_cells().items()} | {
        "zoo": Config.load(shipped),
        "released": Config.load(shipped, overrides=released_overrides(text)),
    }


def check_label_row(row: list[str], stem: str, trained) -> None:
    """A row of a table of the label project: weights, training seed and the two AP cells,
    or the AP / AP0.8 / AP0.4 cells on GraspClutter6D."""
    if trained is None:
        assert row[1:3] == ["released", "—"], row[0]
    else:
        assert row[1:3] == ["retrained", str(trained.select("runtime.seed"))], row[0]
    for cell, variant in zip(row[3:5], ("raw", "cd"), strict=True):
        path = REPO / f"{stem}_{variant}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["variant"] == variant and not record["partial"], path
        assert record["seed"] == 0 and record["gt_assisted"] == [], path
        if trained is not None:
            assert record["weights"]["config_hash"] == trained.digest(), path
            assert record["weights"]["epoch"] == 15, path
        headline = record_result.headline(record)
        if record["dataset"] == "graspclutter6d":
            assert record["scored"] == record["requested"] == 3055, path
            numbers = [next(iter(value.values())) for value in headline.values()]
        else:
            assert record["scored"] == record["requested"] == 23040, path
            numbers = list(headline["AP"].values())
        assert cell == slashed(numbers), path


def test_the_label_project_prints_what_its_records_hold():
    """Every row of the RealSense table is the complete test split evaluated with seed 0,
    with weights trained for 15 epochs from exactly the config of the row: a run of the
    sweep, the config as shipped, or the config with the released label files and training
    seed 123 as the README trains it."""
    text = (LABELS / "README.md").read_text(encoding="utf-8")
    cells = label_cells()
    assert set(cells) == {"converter", "unsuppressed"}
    trained = trained_configs(text)
    assert trained["released"].select("runtime.seed") == 123
    rows = table_under(text, "### GraspNet-1Billion, RealSense")
    assert [row[0] for row in rows] == [first_cell(name) for name in LABEL_RECORDS]
    for name, row in zip(LABEL_RECORDS, rows, strict=True):
        check_label_row(row, LABEL_RECORDS[name], trained.get(name))
        record = json.loads((REPO / f"{LABEL_RECORDS[name]}_raw.json").read_text("utf-8"))
        assert record["cameras"] == ["realsense"], name


def test_the_label_sets_are_those_of_the_label_records():
    """The table of label sets: the suppression of each generated set is that of its config,
    and the labels a frame are those that the label-fit records count on 160 frames."""
    text = (LABELS / "README.md").read_text(encoding="utf-8")
    trained = trained_configs(text)
    diagnostics = REPO / "configs/hggd/diagnostics"
    fit = json.loads((diagnostics / "label_fit.json").read_text(encoding="utf-8"))
    released = json.loads((diagnostics / "label_fit_released.json").read_text(encoding="utf-8"))
    counted = {(row["nms_distance"], row["nms_angle"]): row for row in fit["rows"]}
    (imported,) = (row for row in released["rows"] if "released" in row)
    rows = table_under(text, "| Label set |")
    assert [row[0] for row in rows] == [
        first_cell(name) for name in ("converter", "zoo", "unsuppressed", "released")
    ]
    for name, row in zip(("converter", "zoo", "unsuppressed"), rows[:3], strict=True):
        (distance, angle), shown = LABEL_SUPPRESSION[name]
        assert row[2] == shown, name
        assert counted[distance, angle]["frames"] == 160
        assert row[3] == f"{counted[distance, angle]['labels']:,.0f}", name
        node = trained[name].select("data.train.dataset.view_grasps")
        assert (node["nms_distance"], node["nms_angle"]) == (distance, angle), name
    assert rows[3][2] == "—" and rows[3][3] == f"{imported['labels']:,.0f}"
    assert imported["frames"] == 160
    node = trained["released"].select("data.train.dataset.view_grasps")
    assert node == {"source": "legacy_import", "reference_sha256": imported["released"]}
    for override in label_cells()["converter"].overrides[:2]:  # the README prepares this run
        assert override in text, override
    validation = json.loads((LABELS / "records/validation.json").read_text(encoding="utf-8"))
    assert set(validation["runs"]) == {"converter", "1cm-30deg", "unsuppressed"}
    assert validation["frames"] == 160
    assert all(len(values) == validation["epochs"] == 15 for values in validation["runs"].values())


#: Row of the Kinect table → stem of its two records, as for RealSense.
KINECT_RECORDS = {
    "converter": "projects/hggd_labels/records/kinect_converter_test",
    "zoo": "configs/hggd/records/hggd_r34w8_g1b-kinect_15e_reproduced_test",
    "checkpoint": "configs/hggd/records/hggd_r34w8_g1b-kinect_15e_author-ckpt_test",
}


def test_the_label_project_on_kinect_prints_what_its_records_hold():
    """The Kinect rows are the Kinect config of HGGD as shipped and with the two overrides
    of ``converter``, evaluated on the complete Kinect test split."""
    from grasppanda.config import Config, resolve_config_path

    text = (LABELS / "README.md").read_text(encoding="utf-8")
    rows = table_under(text, "### GraspNet-1Billion, Kinect")
    assert [row[0] for row in rows] == [first_cell(name) for name in KINECT_RECORDS]
    overrides = label_cells()["converter"].overrides[:2]
    kinect = resolve_config_path("hggd/hggd_r34w8_g1b-kinect_15e")
    trained = {
        "converter": Config.load(kinect, overrides=overrides),
        "zoo": Config.load(kinect),
    }
    for name, row in zip(KINECT_RECORDS, rows, strict=True):
        check_label_row(row, KINECT_RECORDS[name], trained.get(name))
        record = json.loads((REPO / f"{KINECT_RECORDS[name]}_raw.json").read_text("utf-8"))
        assert record["cameras"] == ["kinect"], name
    converter = 'CONVERTER="' + " ".join(overrides) + '"'
    assert converter in text


#: Row of the GraspClutter6D table → stem of its two records, as on GraspNet-1Billion.
GC6D_RECORDS = {
    "converter": "projects/hggd_labels/records/gc6d_converter_test",
    "zoo": "configs/hggd/records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_reproduced_test",
    "checkpoint": "configs/hggd/records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_author-ckpt_test",
}


def test_the_label_project_on_graspclutter6d_prints_what_its_records_hold():
    """The RealSense weights of ``converter`` and of the model zoo, evaluated on the complete
    GraspClutter6D test split; AP / AP0.8 / AP0.4 as the records hold them."""
    text = (LABELS / "README.md").read_text(encoding="utf-8")
    rows = table_under(text, "### GraspClutter6D")
    assert [row[0] for row in rows] == [first_cell(name) for name in GC6D_RECORDS]
    trained = trained_configs(text)
    for name, row in zip(GC6D_RECORDS, rows, strict=True):
        check_label_row(row, GC6D_RECORDS[name], trained.get(name))
        shown = json.loads((REPO / f"{GC6D_RECORDS[name]}_raw.json").read_text("utf-8"))
        assert shown["dataset"] == "graspclutter6d", name
        # the weights are those of the RealSense row of the same name
        source = json.loads((REPO / f"{LABEL_RECORDS[name]}_raw.json").read_text("utf-8"))
        assert shown["weights"]["sha256"] == source["weights"]["sha256"], name


def test_the_notes_of_the_label_project_are_those_of_the_records():
    text = flat((LABELS / "README.md").read_text(encoding="utf-8"))
    assert variation_between_trainings() in text


def test_the_pages_state_what_trainings_from_one_seed_differ_by():
    """The variation between trainings of one config and seed, as the page Trained
    combinations states it, is computed from the records."""
    page = flat((REPO / "docs/advanced_guides/trained_swaps.md").read_text(encoding="utf-8"))
    assert variation_between_trainings() in page
    # the rows under GSNet with its own encoder are one of those trainings
    assert ENCODER_RECORDS["sunet14"].endswith("_run3_test") and "training `run3`" in page
