"""Tests of ``docs/benchmarks/graspnet1b.md`` (``tools/make_benchmark_pages.py``).

Covered: the page is current, each result of a metafile and each result of a ``results.json``
on GraspNet-1Billion or GraspClutter6D is on the page, the order of the rows, the navigation
and the budget of the page.
"""

from __future__ import annotations

import importlib.util
import re
import sys

import yaml

from grasppanda.hub import load_metafiles

from .conftest import REPO


def tool(name: str):
    """Load a module of ``tools/`` from its file (``tools/`` is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BENCH = tool("make_benchmark_pages")
PAGES = tool("make_reproduction_pages")
PAGE = "docs/benchmarks/graspnet1b.md"
DASH = PAGES.DASH
#: Columns of a table of the page.
METHOD, VENUE, IMPLEMENTATION, WEIGHTS, FILTER, SETTING, REPORTED, MEASURED, SOURCE = range(9)
SPLITS = ("seen", "similar", "novel")
METRICS = ("AP", "AP0.8", "AP0.4")


def text() -> str:
    return (REPO / PAGE).read_text(encoding="utf-8")


def plain(cell: str) -> str:
    """A cell without its HTML tags."""
    return re.sub(r"<[^>]+>", "", cell).strip()


def tables() -> dict[str, list[list[str]]]:
    """Table of :data:`BENCH.TABLES` → the cells of its rows."""
    page = text()
    found = {}
    for table, (heading, _, _) in BENCH.TABLES.items():
        lines = page.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0].splitlines()
        rows = [line for line in lines if line.startswith("|")][2:]
        found[table] = [[cell.strip() for cell in row.strip("|").split(" | ")] for row in rows]
    return found


def value_at(cell: str, position: int | None) -> str | None:
    """The value of a Reported or Measured cell at the position of a split or metric, or the
    single value of a cell without positions."""
    shown = plain(cell)
    if shown == DASH:
        return DASH
    values = shown.split(" / ")
    if position is None:
        return shown if len(values) == 1 else None
    return values[position] if len(values) == 3 else None


def test_the_page_is_current():
    assert not BENCH.stale(), "stale: run `python -m tools.make_benchmark_pages`."
    assert BENCH.main(["--check"]) == 0


def test_every_result_of_a_metafile_is_on_the_page():
    """A measured result has one row of its method with its weights and collision-filter
    setting, the record as its source and the reported result of the setting. A reported
    result is the Reported cell of a row of its method and setting."""
    found = tables()
    checked = 0
    for meta in load_metafiles():
        link = f"](../methods/{meta.path.parent.name}.md)"
        for model in meta.models:
            (table,) = [
                key
                for key, (_, protocol, camera) in BENCH.TABLES.items()
                if (protocol, camera) == (model.protocol, model.camera)
            ]
            rows = [cells for cells in found[table] if link in cells[METHOD]]
            for result in model.results:
                numbers = result.numbers()
                if model.protocol == "graspclutter6d-sv-v1":
                    values = [numbers[metric]["test"] for metric in METRICS]
                else:
                    values = [numbers["AP"][split] for split in SPLITS]
                shown = " / ".join(f"{value:.2f}" for value in values)
                setting = {False: "off", True: "on", None: "not stated"}[result.collision_filter]
                same = [cells for cells in rows if plain(cells[FILTER]) == setting]
                if result.provenance == "reported":
                    assert any(plain(cells[REPORTED]) == shown for cells in same), (
                        meta.method,
                        model.name,
                        shown,
                    )
                    checked += 1
                    continue
                weights = {"author-ckpt": "released", "reproduced": "retrained"}[result.provenance]
                matches = [
                    cells
                    for cells in same
                    if cells[WEIGHTS] == weights and plain(cells[MEASURED]) == shown
                ]
                assert len(matches) == 1, (meta.method, model.name, weights, setting, shown)
                (cells,) = matches
                assert cells[IMPLEMENTATION] == "GraspPanda"
                assert cells[SOURCE].endswith(f"/configs/{meta.path.parent.name}/{result.record})")
                checked += 1
    assert checked > 50


def official_entries() -> list[tuple[object, dict, str]]:
    """``(method, entry, table)`` of each entry of a family whose benchmarks include
    GraspNet-1Billion, on the test split of GraspNet-1Billion or of GraspClutter6D."""
    found = []
    for family, benchmarks in PAGES.BENCHMARKS.items():
        if "GraspNet-1Billion" not in benchmarks:
            continue
        for method in PAGES.methods(family):
            for entry in method.entries:
                benchmark = entry["benchmark"]
                camera = re.search(r"\b(RealSense|Kinect)\b", benchmark)
                if benchmark.startswith("GraspClutter6D test split"):
                    found.append((method, entry, "graspclutter6d"))
                elif benchmark.startswith("GraspNet-1Billion test split"):
                    assert camera, entry["name"]
                    found.append((method, entry, camera.group(1).lower()))
    return found


def test_every_result_of_a_reproduction_is_on_the_page():
    """Each measured value of an entry on the test split of GraspNet-1Billion (AP, or the
    metric of an entry without AP) or of GraspClutter6D (AP, AP0.8, AP0.4) is in a row of its
    method in the table of its camera, at the position of its split or metric, with its
    reported value. An entry without measured values has a row with its status."""
    found = tables()
    entries = official_entries()
    assert {method.id for method, _, _ in entries} >= {"pcr", "m2t2", "grare", "gsnet"}
    checked = 0
    for method, entry, table in entries:
        link = f"](../reproductions/{method.family}.md#{method.id})"
        rows = [cells for cells in found[table] if link in cells[METHOD]]
        assert rows and all(cells[IMPLEMENTATION] == "official" for cells in rows), method.id
        assert all(cells[SOURCE].endswith(f"/{method.where}/results.json)") for cells in rows)
        if entry["status"] != "measured":
            assert any(plain(cells[MEASURED]) == entry["status"] for cells in rows), method.id
            continue
        metrics = [row["metric"] for row in entry["results"]]
        metric = "AP" if "AP" in metrics else metrics[0]
        for row in entry["results"]:
            if row["measured"] is None:
                continue
            if table == "graspclutter6d":
                position = METRICS.index(row["metric"])
            elif row["metric"] != metric:
                continue
            else:
                split = re.match(r"test (seen|similar|novel)\b", row["setting"])
                position = SPLITS.index(split.group(1)) if split else None
            reported, measured = PAGES.result_cells(entry, row)
            assert any(
                value_at(cells[MEASURED], position) == measured
                and value_at(cells[REPORTED], position) == reported
                for cells in rows
            ), (method.id, entry["name"], row["setting"], row["metric"])
            checked += 1
    assert checked > 50


def test_a_row_with_a_setting_names_it():
    """A row of a result whose setting is not a test split (an aggregate) or that restricts a
    split names that setting, and a row with one value names its aggregate."""
    found = tables()
    settings = [plain(cells[SETTING]) for rows in found.values() for cells in rows]
    for expected in (
        "test novel, 29 scenes (scene 187 excluded)",
        "width 0.08 m",
        "mean of the three test splits",
    ):
        assert any(expected in setting for setting in settings), expected
    for rows in found.values():
        for cells in rows:
            if len(plain(cells[MEASURED]).split(" / ")) == 1 and plain(cells[MEASURED]) not in (
                DASH,
                "pending",
                "unavailable",
            ):
                assert "mean" in plain(cells[SETTING]), cells


def test_the_rows_are_sorted_by_method_with_the_library_first():
    lines = BENCH.lines()
    order = [(line.name.casefold(), not line.library) for line in lines]
    assert order == sorted(order)
    found = tables()
    assert [len(rows) for rows in found.values()] == [
        sum(line.table == table for line in lines) for table in BENCH.TABLES
    ]
    for rows in found.values():
        assert all(len(cells) == len(BENCH.HEADERS) for cells in rows)


def test_the_page_is_the_first_page_of_the_benchmarks():
    """Its title is its label in the navigation, and it has a kind in the page budgets."""
    config = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    nav = yaml.safe_load("nav:\n" + config.split("\nnav:\n", 1)[1])["nav"]
    (section,) = [item["Benchmarks"] for item in nav if "Benchmarks" in item]
    assert section[0] == {"GraspNet-1Billion": "benchmarks/graspnet1b.md"}
    page = text()
    assert page.startswith("---\ntitle: GraspNet-1Billion\n")
    assert "\n# GraspNet-1Billion\n" in page
    headings = re.findall(r"^## (.+)$", page, re.M)
    assert headings == [
        "Columns",
        *(heading for heading, _, _ in BENCH.TABLES.values()),
        "Notes",
        "Related pages",
    ]
    assert tool("check_page_budgets").KINDS["benchmarks/graspnet1b.md"] == "benchmark"
