"""The model zoo page, the config pages and the encoder page agree with the data.

``docs/model_zoo.md`` and ``configs/<method>/README.md`` are hand-written. The tests compare
their tables with ``configs/<method>/metafile.yaml``; ``test_zoo_records.py`` compares the
measured rows of the metafiles with the committed result records. A failure names the rows
that a page lacks and the rows without a metafile entry.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys

import pytest

from tools import record_result

from .conftest import REPO
from .test_zoo_records import G1B_SCENES, METAFILES


def numbers_text(result) -> str:
    """The values of a row in the form of the pages: ``a / b / c``.

    GraspNet-1Billion: AP on seen / similar / novel. GraspClutter6D: AP / AP0.8 / AP0.4.
    """
    numbers = result.numbers()
    if set(result.ap) == set(G1B_SCENES):
        values = [numbers["AP"][split] for split in G1B_SCENES]
    else:
        values = [numbers[metric]["test"] for metric in ("AP", "AP0.8", "AP0.4")]
    return " / ".join(f"{value:.2f}" for value in values)


def difference(measured: str, reported: str) -> str:
    """Measured minus reported, value by value, of two ``a / b / c`` texts."""
    pairs = zip(measured.split(" / "), reported.split(" / "))
    return " / ".join(f"{round(float(m) - float(r), 2):+.2f}".replace("-", "−") for m, r in pairs)


def table_under(page: str, heading: str) -> list[list[str]]:
    """The cells of the first Markdown table below ``heading``, without the two header lines
    (a table may be indented, inside a fold)."""
    lines = [line.strip() for line in page[page.index(heading) :].splitlines()]
    start = next(index for index, line in enumerate(lines) if line.startswith("|"))
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows[2:]


CAMERAS = {"realsense": "RealSense", "kinect": "Kinect", "realsense-d435": "RealSense D435"}


#: The provenances of the measured columns of the model zoo page, in column order:
#: released weights, retrained.
MEASURED_COLUMNS = ("author-ckpt", "reproduced")


def expected_rows(protocol: str) -> list[list[str]]:
    """The rows of the table of one benchmark on the model zoo page, from the metafiles.

    Per model with a measured row: one row per collision-filter setting (off, on) with the
    reported values of that setting, the values of the released weights and the values of
    the retrained model. Then one row per reported row whose source does not state the
    setting, without measured values.
    """
    lines = []
    for meta in METAFILES:
        for model in meta.models:
            rows: dict[tuple[str, bool | None], list] = {}
            for result in model.results:
                rows.setdefault((result.provenance, result.collision_filter), []).append(result)
            measured = any(provenance in MEASURED_COLUMNS for provenance, _ in rows)
            if model.protocol != protocol or not measured:
                continue
            head = [meta.method, CAMERAS[model.camera]]
            for state, word in ((False, "off"), (True, "on")):
                cells = []
                for provenance in ("reported", *MEASURED_COLUMNS):
                    found = rows.get((provenance, state), [])
                    assert len(found) <= 1, model.name
                    cells.append(numbers_text(found[0]) if found else "—")
                if set(cells) != {"—"}:
                    lines.append([*head, word, *cells])
            for result in rows.get(("reported", None), []):
                lines.append([*head, "not stated", numbers_text(result), "—", "—"])
    return lines


def expected_differences(protocol: str) -> list[list[str]]:
    """Measured minus reported, for each row whose reported value states the setting."""
    lines = []
    for *head, reported, author, trained in expected_rows(protocol):
        if reported == "—" or head[-1] == "not stated":
            continue
        cells = [difference(m, reported) if m != "—" else "—" for m in (author, trained)]
        lines.append([*head, *cells])
    return lines


def disagreement(shown: list[list[str]], expected: list[list[str]]) -> str:
    """The rows that a page lacks and the rows without a metafile entry, as Markdown."""
    missing = [line for line in expected if line not in shown]
    extra = [line for line in shown if line not in expected]
    if not missing and not extra and len(shown) == len(expected):
        return ""
    return (
        "The page and the metafiles differ.\nRows of the metafiles that the page lacks:\n"
        + "\n".join("| " + " | ".join(line) + " |" for line in missing)
        + "\nRows of the page without a metafile entry:\n"
        + "\n".join("| " + " | ".join(line) + " |" for line in extra)
    )


#: Heading of the table of each benchmark on the model zoo page → its protocol.
ZOO_TABLES = {
    "## GraspNet-1Billion\n": "graspnet1b-sv-v1",
    "## GraspClutter6D {#graspclutter6d-transfers}\n": "graspclutter6d-sv-v1",
}
#: The section of the model zoo page with the criterion, and its fold with the differences.
CRITERION = "## Reproduction criterion\n"
DIFFERENCES = '??? note "Measured minus reported"'


@pytest.mark.parametrize(("heading", "protocol"), ZOO_TABLES.items())
def test_the_zoo_page_shows_exactly_the_rows_of_the_metafiles(heading, protocol):
    """One row per model and collision-filter setting: reported, released weights, retrained.

    A benchmark with one camera names the camera above its table and has no camera column.
    """
    page = (REPO / "docs" / "model_zoo.md").read_text(encoding="utf-8")
    expected = expected_rows(protocol)
    cameras = {line[1] for line in expected}
    if len(cameras) == 1:
        start = page.index(heading)
        assert cameras.pop() in " ".join(page[start : page.index("\n|", start)].split()), heading
        expected = [[line[0], *line[2:]] for line in expected]
    problem = disagreement(table_under(page, heading), expected)
    assert not problem, problem


def test_the_differences_on_the_zoo_page_are_measured_minus_reported():
    """The fold of the section "Reproduction criterion", computed from the rows of the
    GraspNet-1Billion table. No GraspClutter6D value is reported with its collision-filter
    setting."""
    page = (REPO / "docs" / "model_zoo.md").read_text(encoding="utf-8")
    assert page.count(DIFFERENCES) == 1
    assert page.index(CRITERION) < page.index(DIFFERENCES) < page.index("\n## Recording a result")
    expected = expected_differences("graspnet1b-sv-v1")
    problem = disagreement(table_under(page, DIFFERENCES), expected)
    assert not problem, problem
    assert expected_differences("graspclutter6d-sv-v1") == []


def test_every_number_on_the_zoo_page_is_stated_by_a_metafile():
    page = (REPO / "docs" / "model_zoo.md").read_text(encoding="utf-8")
    stated = {
        numbers_text(result)
        for meta in METAFILES
        for model in meta.models
        for result in model.results
    }
    shown = set(re.findall(r"\d+\.\d\d / \d+\.\d\d / \d+\.\d\d", page))
    assert shown <= stated, f"values on the page that no metafile states: {sorted(shown - stated)}"


def test_the_zoo_page_states_the_spread_of_the_repeated_trainings():
    """The largest difference between the trainings of one config with one seed, over the
    splits and both collision-filter settings, from the records of ``repeats/``."""
    from .test_repository import spread, trainings

    gsnet = trainings("gsnet", "gsnet_sunet14_g1b-realsense_10e")
    economic = trainings("economicgrasp", "economicgrasp_sunet14_g1b-realsense_10e")
    assert (len(gsnet), len(economic)) == (3, 3)
    page = " ".join((REPO / "docs" / "model_zoo.md").read_text(encoding="utf-8").split())
    assert (
        "Three trainings of GSNet with the same config and seed differ by up to "
        f"{spread(gsnet):.2f} AP. Three trainings of EconomicGrasp differ by up to "
        f"{spread(economic):.2f} AP." in page
    )


def test_the_zoo_page_states_the_criterion_and_the_state_of_the_weights():
    """The criterion is a definition with a tolerance in AP, and the page says that the
    retrained weights are not released while a metafile lists weights without a url."""
    from .test_repository import gate

    page = (REPO / "docs" / "model_zoo.md").read_text(encoding="utf-8")
    assert gate() == 1.0
    sections = [line for line in page.splitlines() if line.startswith("## ")]
    assert sections == [
        "## Columns",
        "## GraspNet-1Billion",
        "## GraspClutter6D {#graspclutter6d-transfers}",
        "## Reproduction criterion",
        "## Recording a result",
    ]
    unreleased = any(
        model.weights is not None and not model.weights.published
        for meta in METAFILES
        for model in meta.models
        if model.weights is not None and model.weights.source == "grasppanda"
    )
    assert ("The retrained weights are not released." in page) is unreleased


# ------------------------------------------------------------------ the config pages

#: Heading of each result table of a config page → its protocol.
README_TABLES = {
    "### GraspNet-1Billion\n": "graspnet1b-sv-v1",
    "### GraspClutter6D\n": "graspclutter6d-sv-v1",
}
README_HEADER = {
    "graspnet1b-sv-v1": ["Test seen", "Test similar", "Test novel"],
    "graspclutter6d-sv-v1": ["AP", "AP0.8", "AP0.4"],
}
#: The sections of a config page, in order.
README_SECTIONS = ["## Results and models", "## Weights", "## Usage", "## Notes", "## Citation"]
FILTER_WORDS = {False: "off", True: "on", None: "not stated"}
WEIGHTS_WORDS = {"reported": "—", "author-ckpt": "released", "reproduced": "retrained"}


def readme_of(meta) -> str:
    return (meta.path.parent / "README.md").read_text(encoding="utf-8")


def readme_rows(meta, protocol: str) -> list[list[str]]:
    """The rows of a result table of a config page, from the metafile: config, collision
    filter, result, weights, three values, and the record link of a measured row."""
    rows = []
    for model in meta.models:
        if model.protocol != protocol:
            continue
        for result in model.results:
            measured = result.provenance != "reported"
            rows.append(
                [
                    model.name,
                    FILTER_WORDS[result.collision_filter],
                    "Measured" if measured else "Reported",
                    WEIGHTS_WORDS[result.provenance],
                    *numbers_text(result).split(" / "),
                    f"[record]({result.record})" if measured else "",
                ]
            )
    return rows


@pytest.mark.parametrize("meta", METAFILES, ids=lambda meta: meta.path.parent.name)
def test_the_result_tables_of_a_config_page_are_the_rows_of_its_metafile(meta):
    """Each result table holds exactly the rows of the metafile for its protocol. A measured
    row links its record, a reported row names its source, and the config of a row is the
    last one named above it."""
    readme = readme_of(meta)
    for heading, protocol in README_TABLES.items():
        start = readme.index(heading)
        header = next(line for line in readme[start:].splitlines() if line.startswith("|"))
        assert [cell.strip() for cell in header.strip("|").split("|")] == [
            "Config",
            "Collision filter",
            "Result",
            "Weights",
            *README_HEADER[protocol],
            "Source",
        ], (meta.method, protocol)
        shown, config = [], ""
        for cells in table_under(readme, heading):
            if cells[0]:
                name, target = re.fullmatch(r"\[`([^`]+)`\]\(([^)]+)\)", cells[0]).groups()
                assert target == f"{name}.yaml" and (meta.path.parent / target).is_file()
                config = name
            source = cells[-1]
            if cells[2] == "Reported":  # free text: the source of the value
                assert source and "](" not in source, cells
                source = ""
            shown.append([config, *cells[1:-1], source])
        problem = disagreement(shown, readme_rows(meta, protocol))
        assert not problem, f"configs/{meta.path.parent.name}/README.md: {problem}"


@pytest.mark.parametrize("meta", METAFILES, ids=lambda meta: meta.path.parent.name)
def test_each_table_row_of_a_config_page_with_a_record_states_the_values_of_the_record(meta):
    """A table row that links a record (``records/``, ``repeats/``, ``variants/``) states the
    values computed from the per-scene values of that record, and its collision-filter
    setting is that of the post-processing of the record."""
    readme = readme_of(meta)
    linked = 0
    for line in readme.splitlines():
        found = re.search(r"\[record\]\(([^)]+\.json)\)", line)
        if not line.startswith("|") or not found:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        record = json.loads((meta.path.parent / found.group(1)).read_text(encoding="utf-8"))
        values = [
            f"{value:.2f}"
            for metric in record_result.headline(record).values()
            for value in metric.values()
        ]
        assert [cell for cell in cells if re.fullmatch(r"\d+\.\d\d", cell)] == values, line
        assert ("on" if record_result.collision_filter(record) else "off") in cells, line
        linked += 1
    committed = [
        path
        for kind in ("records", "repeats", "variants")
        for path in (meta.path.parent / kind).glob("*.json")
    ]
    assert linked >= len(committed) > 0, meta.method
    for path in committed:
        assert f"({path.parent.name}/{path.name})" in readme, path.name


@pytest.mark.parametrize("meta", METAFILES, ids=lambda meta: meta.path.parent.name)
def test_a_config_page_has_its_sections_and_names_the_weights_of_its_metafile(meta):
    """Title, paper and venue, the sections of a config page in order, and for each released
    weights entry of the metafile its link, its SHA-256 and its conversion command."""
    readme = readme_of(meta)
    flat = " ".join(readme.replace("\\\n", " ").split())
    assert readme.startswith(f"# {meta.method}\n")
    head = readme.split("\n## ")[0]
    assert f"({meta.venue})" in " ".join(head.split())
    assert "](https://daeda1used.github.io/GraspPanda/methods/" in head
    assert [line for line in readme.splitlines() if line.startswith("## ")] == README_SECTIONS
    unreleased = False
    for model in meta.models:
        for weights in (model.weights, model.author_weights):
            if weights is None:
                continue
            if weights.source == "author":
                assert weights.url in readme and weights.sha256 in readme, model.name
                assert weights.convert in flat, model.name
            else:
                unreleased = unreleased or not weights.published
    section = readme.split("## Weights\n")[1].split("\n## ")[0]
    assert ("The retrained weights are not released." in section) is unreleased
    # a commit id on the page is the pinned commit of the official implementation
    for found in re.findall(r"`([0-9a-f]{7,40})`", readme):
        assert meta.upstream["commit"].startswith(found), (meta.method, found)
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", readme), meta.method


def test_the_comments_of_the_metafiles_name_no_commit_and_no_date():
    """A metafile comment describes its entry. The commit of an evaluation is in the result
    record (``code.commit``)."""
    for meta in METAFILES:
        comments = [
            line.split("#", 1)[1]
            for line in meta.path.read_text(encoding="utf-8").splitlines()
            if line.lstrip().startswith("#")
        ]
        assert comments, meta.method
        for comment in comments:
            assert "commit" not in comment, (meta.method, comment)
            assert not re.search(r"\b20\d\d-\d\d-\d\d\b", comment), (meta.method, comment)


# ------------------------------------------------------------------ the encoder page

#: The heading of the table of encoders on the encoder page (``tools/make_combination_docs.py``
#: reads the table below it).
ENCODERS_TABLE = "## Encoders\n"
#: Status cell of an encoder → the status of its class in the registry.
ENCODER_LEVELS = {
    "`weights-verified`": "weights-verified",
    "`tested` + parity": "tested",
    "`tested`": "tested",
}


def _tool(name: str):
    """A module of ``tools/``, loaded by path (the directory is not a package on sys.path)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_encoder_page_gives_each_encoder_the_level_of_its_class():
    """Each row of the table of encoders names a registered scene encoder and one of the
    levels that the page defines, and the level agrees with the status of the class. The
    generator of the combination pages reads the same table."""
    from grasppanda.registry import BACKBONES

    page = (REPO / "docs" / "model_zoo_backbones.md").read_text(encoding="utf-8")
    assert page.startswith("# Encoder verification\n")
    defined = {row[0] for row in table_under(page, "## Verification levels\n")}
    assert defined == set(ENCODER_LEVELS)
    by_status: dict[str, list[str]] = {}
    for row in table_under(page, ENCODERS_TABLE):
        name = row[0].strip("`")
        assert row[3] in ENCODER_LEVELS, row
        assert BACKBONES.get(name).status == ENCODER_LEVELS[row[3]], row
        by_status.setdefault(row[3], []).append(name)
    assert set(by_status) == set(ENCODER_LEVELS)
    generator = _tool("make_combination_docs")
    assert set(generator.ENCODER_CHECKS) == set(ENCODER_LEVELS)
    assert generator.encoder_checks() == {s: by_status[s] for s in generator.ENCODER_CHECKS}
