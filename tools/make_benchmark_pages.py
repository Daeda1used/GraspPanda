"""Generate the GraspNet-1Billion page of the documentation.

``docs/benchmarks/graspnet1b.md`` lists every result on GraspNet-1Billion (one table per
camera) and on GraspClutter6D:

* Library rows, from ``configs/*/metafile.yaml`` (:mod:`grasppanda.hub`): one row per model,
  weights and collision-filter setting, with the reported result of the same setting. A
  reported result without a measured row of its setting has a row of its own.
* Official rows, from the ``results.json`` of the families whose benchmarks include
  GraspNet-1Billion (``tools/make_reproduction_pages.py``): one row per entry and setting group
  (:func:`entry_lines`).

Rows are sorted by method name. Within a method, the library rows come first.
``tools/make_readme.py`` takes the official rows of its GraspNet-1Billion table from
:func:`official_lines`.

    python -m tools.make_benchmark_pages           # write the page
    python -m tools.make_benchmark_pages --check   # exit 1 if the page is stale

``tests/unit/test_benchmark_pages.py`` runs the check.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from grasppanda.hub import PROTOCOL_SPLITS, Metafile, ModelEntry, Result, load_metafiles  # noqa: E402

PAGE = REPO / "docs" / "benchmarks" / "graspnet1b.md"
#: Table → ``(heading, protocol, camera of the metafiles)``, in page order.
TABLES: dict[str, tuple[str, str, str]] = {
    "realsense": ("RealSense", "graspnet1b-sv-v1", "realsense"),
    "kinect": ("Kinect", "graspnet1b-sv-v1", "kinect"),
    "graspclutter6d": ("GraspClutter6D", "graspclutter6d-sv-v1", "realsense-d435"),
}
#: Datasets that the ``benchmark`` of an entry names first.
DATASETS = ("GraspNet-1Billion", "GraspClutter6D")
#: Values of a row: the test splits of GraspNet-1Billion, the metrics of GraspClutter6D.
SPLITS = ("seen", "similar", "novel")
METRICS = ("AP", "AP0.8", "AP0.4")
HEADERS = [
    "Method",
    "Venue",
    "Implementation",
    "Weights",
    "Collision filter",
    "Setting",
    "Reported",
    "Measured",
    "Source",
]
LIBRARY, OFFICIAL = "GraspPanda", "official"
NOT_STATED = "not stated"
WEIGHTS = {"author-ckpt": "released", "reproduced": "retrained"}
FILTER = {False: "off", True: "on", None: NOT_STATED}
#: ``evaluator`` of an entry → the Setting that names it. The evaluator of GraspPanda is the
#: default and is not named.
EVALUATORS = {
    None: "",
    "GraspPanda (equal to graspnetAPI)": "",
    "official": "evaluator of the official implementation",
}
#: ``gt_assisted`` of a library config → what the input of its rows is.
GT_ASSISTED = {
    "workspace": "crop the input to the workspace with the segmentation masks of the dataset",
    "none": "read the full image",
}
SPLIT = re.compile(r"test (seen|similar|novel)(?:, (.+))?")
SWITCH = re.compile(r"collision filter (on|off)(?: \([^()]*\))?")
CAMERA = re.compile(r"(RealSense|Kinect)(?: D435)?\b")


def tool(name: str) -> Any:
    """Load a module of ``tools/`` from its file (``tools/`` is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pages() -> Any:
    """``tools/make_reproduction_pages.py``: method folders, Markdown and number helpers."""
    return tool("make_reproduction_pages")


# ------------------------------------------------------------------------- rows


@dataclass(frozen=True)
class Line:
    """One row of a table of the page.

    Attributes:
        table: Key of :data:`TABLES`.
        name: Method name, the sort key.
        library: Whether the row comes from a metafile.
        method: Text of the method cell: the method name, or for an official row the name of
            its entry without the camera, after the method name if it does not start with it.
        link: Target of the method link, relative to ``docs/``.
        venue: Venue of the paper.
        implementation: ``GraspPanda``, ``official`` or a dash for a reported value only.
        weights: ``released``, ``retrained``, ``none`` or a dash.
        collision_filter: ``off``, ``on``, ``not stated`` or the filter named by the setting.
        setting: Settings of the row that differ from the complete test split, or ``""``.
        split_setting: The part of ``setting`` that comes from the settings of the result rows.
        metric: Metric of the values (``AP`` for GraspNet-1Billion rows of the library).
        reported: Reported values, one per split or one for an aggregate; a dash where absent.
        measured: Measured values, as ``reported``.
        status: ``measured``, ``pending`` or ``unavailable``.
        source: ``(label, URL)`` of the record, metafile or ``results.json``.
    """

    table: str
    name: str
    library: bool
    method: str
    link: str
    venue: str
    implementation: str
    weights: str
    collision_filter: str
    setting: str
    split_setting: str
    metric: str
    reported: tuple[str, ...]
    measured: tuple[str, ...]
    status: str
    source: tuple[str, str]

    @property
    def triple(self) -> bool:
        """Whether the row has a measured value for each of its three splits or metrics."""
        dash = pages().DASH
        return len(self.measured) == 3 and dash not in self.measured


def parts(value: str) -> list[str]:
    """The comma-separated parts of a text outside parentheses."""
    found, depth, start = [], 0, 0
    for index, char in enumerate(value):
        depth += (char == "(") - (char == ")")
        if char == "," and depth == 0:
            found.append(value[start:index])
            start = index + 1
    found.append(value[start:])
    return [part.strip() for part in found if part.strip()]


def joined(*texts: str) -> str:
    """Non-empty texts joined by semicolons."""
    return "; ".join(text for text in texts if text)


def number(value: float) -> str:
    return f"{value:.2f}"


# ------------------------------------------------------------------------- library rows


def _values(result: Result, protocol: str) -> tuple[str, ...]:
    """AP on the splits of GraspNet-1Billion, or AP, AP0.8 and AP0.4 of GraspClutter6D."""
    if protocol == "graspclutter6d-sv-v1":
        found = result.numbers()
        return tuple(number(found[metric]["test"]) for metric in METRICS)
    return tuple(number(result.ap[split]) for split in PROTOCOL_SPLITS[protocol])


def gt_assisted(result: Result) -> str | None:
    """``gt_assisted`` that the ``inputs`` of a measured result names, if any."""
    found = re.search(r"\(gt_assisted: (\w+)\)", result.inputs)
    return found.group(1) if found else None


def model_lines(meta: Metafile, model: ModelEntry, table: str) -> list[Line]:
    """Rows of one model: per collision-filter setting the released and the retrained
    result with the reported result of the setting, then each reported result without a
    measured result of its setting."""
    folder = meta.path.parent.name
    dash = pages().DASH
    github = f"{pages().GITHUB}/blob/main/configs/{folder}"
    reported: dict[bool | None, list[Result]] = {}
    for result in model.results:
        if result.provenance == "reported":
            reported.setdefault(result.collision_filter, []).append(result)
    for setting, found in reported.items():
        if setting is not None and len(found) > 1:
            raise SystemExit(
                f"{meta.path}: {model.name} has two reported results with the "
                f"collision filter {FILTER[setting]}"
            )

    def line(result: Result, paired: Result | None) -> Line:
        measured = result.provenance in WEIGHTS
        return Line(
            table=table,
            name=meta.method,
            library=True,
            method=meta.method,
            link=f"methods/{folder}.md",
            venue=meta.venue,
            implementation=LIBRARY if measured else dash,
            weights=WEIGHTS[result.provenance] if measured else dash,
            collision_filter=FILTER[result.collision_filter],
            setting="",
            split_setting="",
            metric="AP",
            reported=_values(paired, model.protocol) if paired else (dash,) * 3,
            measured=_values(result, model.protocol) if measured else (dash,) * 3,
            status="measured",
            source=("record", f"{github}/{result.record}")
            if measured
            else ("metafile", f"{github}/metafile.yaml"),
        )

    found: list[Line] = []
    used: set[int] = set()
    for setting in (False, True):
        for provenance in WEIGHTS:
            for result in model.results:
                if result.provenance == provenance and result.collision_filter is setting:
                    paired = (reported.get(setting) or [None])[0]
                    if paired is not None:
                        used.add(id(paired))
                    found.append(line(result, paired))
    for result in model.results:
        if result.provenance == "reported" and id(result) not in used:
            found.append(line(result, result))
    return found


def library_lines() -> list[Line]:
    """Rows of the library methods in every table."""
    found = []
    for meta in load_metafiles():
        for model in meta.models:
            for table, (_, protocol, camera) in TABLES.items():
                if model.protocol == protocol and model.camera == camera:
                    found += model_lines(meta, model, table)
    return found


# ------------------------------------------------------------------------- official rows


@dataclass
class _Group:
    """Result rows of one setting of an entry.

    Attributes:
        qualifier: The setting of the rows without the split (GraspNet-1Billion) or the whole
            setting (GraspClutter6D); ``None`` for rows of a bare split.
        rows: Split or metric → result row. A group of one value has the key ``""``.
        settings: The settings of the rows, in row order.
        single: Whether the group is one row without a split (an aggregate).
        merged: The settings of the rows that complete the splits of the group.
    """

    qualifier: str | None
    rows: dict[str, dict[str, Any]]
    settings: list[str]
    single: bool = False
    merged: list[str] = field(default_factory=list)


def benchmark_of(entry: dict[str, Any]) -> tuple[str, str | None, list[str]]:
    """``(table, collision filter, other settings)`` of the ``benchmark`` of an entry, or
    ``("", None, [])`` for an entry on another benchmark.

    The first part of the benchmark names the dataset, a part that starts with the camera
    names the camera, and a part ``collision filter on|off`` the collision-filter setting of
    every row. The other parts are settings of the entry."""
    first, *rest = parts(entry["benchmark"])
    dataset = next((name for name in DATASETS if first.startswith(f"{name} ")), None)
    if dataset is None:
        return "", None, []
    cameras = [found.group(1) for part in rest if (found := CAMERA.match(part))]
    switches = [found.group(1) for part in rest if (found := SWITCH.fullmatch(part))]
    other = [part for part in rest if not CAMERA.match(part) and not part.startswith("collision")]
    if dataset == "GraspClutter6D":
        table = "graspclutter6d"
    elif cameras:
        table = cameras[0].lower()
    else:
        raise SystemExit(f"{entry['name']}: the benchmark names no camera")
    return table, (switches or [None])[0], other


def _groups(entry: dict[str, Any], table: str, metric: str) -> list[_Group]:
    """Setting groups of the result rows of ``metric`` (GraspNet-1Billion) or of the three
    metrics (GraspClutter6D), in the order of the rows.

    A GraspNet-1Billion row ``test <split>, <qualifier>`` joins the group of its qualifier. A
    row without a split forms a group of one value. A group of the splits without qualifier
    that lacks some splits takes the first group that holds exactly the missing splits."""
    groups: dict[str | None, _Group] = {}
    singles: list[_Group] = []
    for row in entry["results"]:
        if table == "graspclutter6d":
            if row["metric"] not in METRICS:
                continue
            key, qualifier = row["metric"], row["setting"]
        else:
            if row["metric"] != metric:
                continue
            split = SPLIT.fullmatch(row["setting"])
            if split is None:
                singles.append(_Group(row["setting"], {"": row}, [row["setting"]], True))
                continue
            key, qualifier = split.group(1), split.group(2)
        group = groups.setdefault(qualifier, _Group(qualifier, {}, []))
        if key in group.rows:
            raise SystemExit(f"{entry['name']}: two rows for {key!r} of {row['setting']!r}")
        group.rows[key] = row
        group.settings.append(row["setting"])
    base = groups.get(None)
    if base is not None and table != "graspclutter6d":
        missing = {split for split in SPLITS if split not in base.rows}
        for qualifier, group in list(groups.items()):
            if missing and qualifier is not None and set(group.rows) == missing:
                base.rows.update(group.rows)
                base.merged = list(dict.fromkeys(group.settings))
                del groups[qualifier]
                break
    return [*groups.values(), *singles]


def _filter_and_setting(group: _Group, switch: str | None, complete: bool) -> tuple[str, str]:
    """Collision filter and Setting of a group (see :func:`entry_lines`)."""
    if group.single:
        return switch or NOT_STATED, group.settings[0]
    found = parts(group.qualifier or "")
    switches = [match.group(1) for part in found if (match := SWITCH.fullmatch(part))]
    rest = [part for part in found if not SWITCH.fullmatch(part)]
    if switches:
        collision = switches[0]
    elif switch:
        collision = switch
    elif rest:
        collision, rest = ", ".join(rest), []
    else:
        collision = NOT_STATED
    if group.merged:
        return collision, joined(*group.merged)
    if not complete:
        texts = (", ".join(p for p in parts(s) if not SWITCH.fullmatch(p)) for s in group.settings)
        return collision, joined(*dict.fromkeys(texts))
    return collision, ", ".join(rest)


def entry_lines(method: Any, entry: dict[str, Any]) -> list[Line]:
    """Rows of one entry of a ``results.json``: one per setting group.

    The collision filter of a group is the ``collision filter on|off`` of its rows or of the
    benchmark. Without either, the qualifier of the rows names the filter (``NMS only``), and
    rows without qualifier have ``not stated``. The Setting holds the other parts of the
    benchmark, the settings of the rows that are not the split or the collision filter, the
    metric if it is not AP, and the evaluator if it is not the evaluator of GraspPanda."""
    helpers = pages()
    table, switch, other = benchmark_of(entry)
    if not table:
        return []
    metrics = [row["metric"] for row in entry["results"]]
    metric = "AP" if "AP" in metrics or table == "graspclutter6d" else metrics[0]
    keys = METRICS if table == "graspclutter6d" else SPLITS
    if entry["evaluator"] not in EVALUATORS:
        raise SystemExit(f"{entry['name']}: add a text for {entry['evaluator']!r} to EVALUATORS")
    evaluator = EVALUATORS[entry["evaluator"]]
    name = ", ".join(part for part in parts(entry["name"]) if not CAMERA.fullmatch(part))
    base = helpers._base(method.name)
    if not re.match(re.escape(base) + r"(?![A-Za-z0-9])", name):
        name = f"{base} · {name}"
    found = []
    for group in _groups(entry, table, metric):
        order = [""] if group.single else list(keys)
        complete = group.single or all(key in group.rows for key in order)
        collision, split_setting = _filter_and_setting(group, switch, complete)
        reported, measured = [], []
        for key in order:
            row = group.rows.get(key)
            cells = helpers.result_cells(entry, row) if row else (helpers.DASH, helpers.DASH)
            reported.append(cells[0])
            measured.append(cells[1] if entry["status"] == "measured" else helpers.DASH)
        found.append(
            Line(
                table=table,
                name=base,
                library=False,
                method=name,
                link=f"reproductions/{method.family}.md#{method.id}",
                venue=method.data["paper"]["venue"],
                implementation=OFFICIAL,
                weights=entry["weights"],
                collision_filter=collision,
                setting=joined(
                    ", ".join(other),
                    split_setting,
                    "" if metric == "AP" else f"{metric} (%)",
                    evaluator,
                ),
                split_setting=split_setting,
                metric=metric,
                reported=tuple(reported),
                measured=tuple(measured),
                status=entry["status"],
                source=("results.json", f"{helpers.GITHUB}/blob/main/{method.where}/results.json"),
            )
        )
    return found


def families() -> list[str]:
    """Families whose benchmarks include GraspNet-1Billion."""
    return [
        family
        for family, benchmarks in pages().BENCHMARKS.items()
        if "GraspNet-1Billion" in benchmarks
    ]


def official_methods() -> list[Any]:
    """Method folders of :func:`families`."""
    return [method for family in families() for method in pages().methods(family)]


def official_lines() -> list[Line]:
    """Rows of every entry of :func:`official_methods` on GraspNet-1Billion or
    GraspClutter6D."""
    return [
        line
        for method in official_methods()
        for entry in method.entries
        for line in entry_lines(method, entry)
    ]


def lines() -> list[Line]:
    """Every row of the page, sorted by method name, library rows first within a method."""
    found = [*library_lines(), *official_lines()]
    order = {id(line): index for index, line in enumerate(found)}
    return sorted(found, key=lambda line: (line.name.casefold(), not line.library, order[id(line)]))


# ------------------------------------------------------------------------- page


def values_cell(values: tuple[str, ...]) -> str:
    """``a / b / c`` on one line, or a dash if every value is absent."""
    dash = pages().DASH
    if all(value == dash for value in values):
        return dash
    shown = " / ".join(values)
    return f'<span class="gp-nowrap">{shown}</span>' if len(values) > 1 else shown


def cells(line: Line) -> list[str]:
    """Markdown cells of a row, with links relative to ``docs/benchmarks/``."""
    helpers = pages()
    method = f"[{helpers.text(line.method, table=True)}](../{line.link})"
    measured = (
        values_cell(line.measured)
        if line.status == "measured"
        else helpers.status_cell(line.status, site=True)
    )
    label, url = line.source
    return [
        method,
        helpers.short_cell(helpers.text(line.venue, table=True), True),
        line.implementation,
        line.weights,
        helpers.short_cell(helpers.text(line.collision_filter, table=True), True),
        helpers.text(line.setting, table=True) if line.setting else helpers.DASH,
        values_cell(line.reported),
        measured,
        f"[{label}]({url})",
    ]


def names(found: list[str]) -> str:
    """``a, b and c``."""
    return found[0] if len(found) == 1 else ", ".join(found[:-1]) + " and " + found[-1]


def notes() -> list[str]:
    """Notes of the page: the evaluators of the library rows and of the official rows, and
    the input of the library rows."""
    evaluators: dict[str, dict[str, None]] = {}
    inputs: dict[str, dict[str, None]] = {}
    for meta in load_metafiles():
        for model in meta.models:
            gc6d = model.protocol == TABLES["graspclutter6d"][1]
            dataset = "GraspClutter6D" if gc6d else "GraspNet-1Billion"
            for result in model.results:
                if result.provenance not in WEIGHTS:
                    continue
                evaluators.setdefault(dataset, {})[f"`{result.evaluator}`"] = None
                if (key := gt_assisted(result)) is not None:
                    inputs.setdefault(key, {})[meta.method] = None
    listed = [f"{dataset} with {names(list(found))}" for dataset, found in evaluators.items()]
    found = [
        "- Library rows are evaluated with `grasppanda test` on every frame of the test split, "
        f"{names(listed)}. Each measured value has a result record.",
    ]
    for key, methods in inputs.items():
        if key not in GT_ASSISTED:
            raise SystemExit(f"gt_assisted: {key!r} has no text in GT_ASSISTED")
        found.append(
            f"- The library rows of {names(list(methods))} {GT_ASSISTED[key]} "
            f"(`gt_assisted: {key}`)."
        )
    found += [
        "- Official rows are evaluated with the evaluator named in their `results.json`. It is "
        "the evaluator of GraspPanda unless the Setting names another.",
        "- The section of each official row on "
        "[Parallel-jaw grasp detection in clutter](../reproductions/parallel_jaw.md) gives its "
        "benchmark, its differences from the paper, and AP0.8 and AP0.4.",
    ]
    return found


INTRO = (
    "AP (%) of the library methods and of the official implementations of published methods on "
    "GraspNet-1Billion and GraspClutter6D, one row per result."
)
COLUMNS = [
    "- **Implementation**: `GraspPanda` is a model of the library, evaluated with "
    "`grasppanda test`. `official` is the official implementation, run by the `run.sh` of its "
    "folder under `reproductions/`.",
    "- **Weights**: `released` are the weights published with the method. `retrained` are "
    "weights trained with the config of the library or with the `train` stage of `run.sh`. "
    "`none`: the method has no weights, or none are released.",
    "- **Collision filter**: `off` is the output of the model. `on` is the output after the "
    "collision filter. `not stated` marks a value whose source does not state the setting. "
    "Another text names the filter of the row.",
    "- **Setting**: input, protocol, frames, metric or evaluator of the row where they differ "
    "from the default. The default is every frame of the complete test split, AP and the "
    "evaluator of GraspPanda. `—` marks the default.",
    "- **Reported**: value from the paper or from the README of the official implementation.",
    "- **Measured**: value measured with the implementation of the row. `pending`: the run has "
    "not finished. `unavailable`: a required file, weight or tool is not publicly released.",
    "- **Source**: `record` is the result record of the measured value. `metafile` is the "
    "metafile row of a reported value. `results.json` holds the results of a reproduction.",
]
#: Table → the sentence above it.
CAPTIONS = {
    "realsense": "AP on test seen / test similar / test novel, RealSense camera. A row with one "
    "value names its aggregate in Setting.",
    "kinect": "AP on test seen / test similar / test novel, Kinect camera.",
    "graspclutter6d": "AP / AP0.8 / AP0.4 on the test split of GraspClutter6D, RealSense D435. "
    "The library rows evaluate models trained on GraspNet-1Billion, RealSense.",
}
RELATED = [
    "- [Model zoo](../model_zoo.md)",
    "- [Library methods](../methods/index.md)",
    "- [Parallel-jaw grasp detection in clutter](../reproductions/parallel_jaw.md)",
    "- [Running a reproduction](../reproductions/run.md)",
    "- [Cross-dataset evaluation](../user_guides/cross_dataset.md)",
]


def page() -> str:
    """``docs/benchmarks/graspnet1b.md``."""
    helpers = pages()
    found = lines()
    out = [
        "---",
        "title: GraspNet-1Billion",  # MkDocs takes no title from a heading below a comment
        "hide:",
        "  - toc",  # the tables use the width of the table of contents
        "---",
        "",
        "<!-- Generated by tools/make_benchmark_pages.py from configs/*/metafile.yaml and",
        f"     {' and '.join(f'reproductions/{family}/*/results.json' for family in families())}.",
        "     Do not edit by hand. -->",
        "",
        "# GraspNet-1Billion",
        "",
        INTRO,
        "",
        "## Columns",
        "",
        *COLUMNS,
        "",
    ]
    for table, (heading, _, _) in TABLES.items():
        rows = [cells(line) for line in found if line.table == table]
        out += [
            f"## {heading}",
            "",
            CAPTIONS[table],
            "",
            '<div class="gp-results" markdown>',
            "",
            *helpers.table(HEADERS, rows),
            "",
            "</div>",
            "",
        ]
    out += ["## Notes", "", *notes(), "", "## Related pages", "", *RELATED]
    return "\n".join(out) + "\n"


def stale() -> bool:
    return not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != page()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 if the page is stale, without writing",
    )
    args = parser.parse_args(argv)
    relative = PAGE.relative_to(REPO)
    if args.check:
        if stale():
            print(f"stale: {relative} (run python -m tools.make_benchmark_pages)")
            return 1
        return 0
    content = page()
    changed = not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != content
    if changed:
        PAGE.parent.mkdir(parents=True, exist_ok=True)
        PAGE.write_text(content, encoding="utf-8")
    print(f"{'wrote' if changed else 'unchanged'} {relative}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
