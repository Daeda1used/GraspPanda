"""Generate the pages of the reproductions from the method folders.

Inputs: every ``reproductions/<family>/<method>/results.json``, the first heading of each method
README and the header of ``reproductions/common.sh``. A folder without ``results.json`` holds
shared data and is not a method. Outputs:

* ``reproductions/README.md``: task families, usage, requirements, environment variables and
  one results table per family.
* ``reproductions/<family>/README.md``: the description and the results table of the family.
* The block between ``<!-- results:start -->`` and ``<!-- results:end -->`` of each method
  README: one table per entry with setting, metric, reported and measured value.
* ``docs/reproductions/``: ``index.md``, ``run.md`` and one page per family with the results,
  the differences from the paper and the notes of each method.

A table row is one entry of a ``results.json``. The Measured cell holds the number, ``pending``
or ``unavailable``. Numbers are printed with the decimals of their source (:func:`shown`), and
``results.json`` keeps the recorded values.

    python -m tools.make_reproduction_pages                          # write the pages
    python -m tools.make_reproduction_pages --check                  # exit 1 if a page is stale
    python -m tools.make_reproduction_pages --validate [folder ...]  # schema and markers only

``--validate`` checks the schema of ``results.json`` and the markers of the method README in
the given method or family folders (default: all) and writes nothing.
``tests/unit/test_reproductions.py`` runs both checks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
REPRO = REPO / "reproductions"
COMMON = REPRO / "common.sh"
INDEX = REPRO / "README.md"
DOCS = REPO / "docs" / "reproductions"
#: Pages of the library methods, linked from the section of the method with the same name.
METHOD_PAGES = REPO / "docs" / "methods"
GITHUB = "https://github.com/Daeda1used/GraspPanda"
SITE = "https://daeda1used.github.io/GraspPanda/"
#: Markers of the generated block of a method README.
START, END = "<!-- results:start -->", "<!-- results:end -->"
#: Figure of tools/render_reproduction_figure.py, shown in the README and on the overview page.
FIGURE = "reproductions-{}.png"
FIGURE_ALT = (
    "Measured against reported headline metric of each entry, as a difference in percent of "
    "the reported value, grouped by task family."
)

#: Folder → (title, description), in page order.
FAMILIES: dict[str, tuple[str, str]] = {
    "parallel_jaw": (
        "Parallel-jaw grasp detection in clutter",
        "Methods that predict 6-DoF parallel-jaw grasps in cluttered scenes from depth or RGB-D "
        "images. The benchmarks are the test splits of GraspNet-1Billion (test seen, test "
        "similar, test novel) and GraspClutter6D. The metric is average precision (AP, %) as "
        "defined by GraspNet-1Billion.",
    ),
    "clutter_removal": (
        "Clutter removal in simulation",
        "Methods that plan grasps from depth observations and remove objects one at a time from "
        "packed and pile scenes in PyBullet. The metrics are grasp success rate (successful "
        "grasps per attempt, %) and declutter rate (removed objects, %). Camera views, depth "
        "noise and number of rounds follow the protocol named in each method README (VGN, GIGA, "
        "EdgeGrasp, OrbitGrasp or TARGO).",
    ),
    "grasp_generation": (
        "Object-level grasp generation",
        "Generative models that sample grasps for a single object. The benchmarks use objects "
        "of ACRONYM and DA2. The metrics include grasp success rate in simulation (Isaac Gym, "
        "PyBullet or Isaac Sim), earth mover's distance (EMD) to reference grasps and "
        "precision-coverage AUC.",
    ),
    "suction": (
        "Suction grasping",
        "Methods that predict suction grasps (contact point, direction and score) from RGB-D or "
        "depth images of cluttered scenes. The benchmark is the RealSense test split of "
        "SuctionNet-1Billion with test seen, test similar and test novel. The metrics are top-50 "
        "AP and top-1 AP (%) of the SuctionNet-1Billion evaluator.",
    ),
    "dexterous": (
        "Dexterous grasping",
        "Methods that predict grasps for multi-fingered hands from an observation of a scene or "
        "an object. The metric is the success rate (%) of a lift test in a physics simulator. "
        "Scenes, hands and simulator follow each paper, for example the DexGraspNet 2.0 "
        "benchmark in Isaac Gym.",
    ),
    "planar_language": (
        "Planar and language-conditioned grasping",
        "Methods that predict planar grasps (oriented rectangles in the image) from RGB or RGB-D "
        "images, and methods that condition the grasp on a language instruction. The benchmarks "
        "are Cornell, Jacquard, OCID-Grasp, OCID-VLG, Grasp-Anything, Grasp-Anything++, "
        "Grasp-Anything-6D, VCoT-GraspSet and PRISM. The main metric is grasp accuracy under the "
        "rectangle metric (angle difference and Jaccard index).",
    ),
    "depth_restoration": (
        "Depth restoration for transparent objects",
        "Methods that restore the depth of transparent and specular objects from RGB-D or stereo "
        "images. The benchmarks are ClearGrasp, TransCG, STD, DREDS, HISS and HAMMER. The metrics "
        "are RMSE, MAE and REL against ground-truth depth, and the share of pixels within a "
        "ratio δ of the ground truth.",
    ),
}
#: Folder → benchmarks of the family. Each name occurs in the benchmark of an entry.
BENCHMARKS: dict[str, tuple[str, ...]] = {
    "parallel_jaw": ("GraspNet-1Billion", "GraspClutter6D"),
    "clutter_removal": ("VGN", "GIGA", "EdgeGrasp", "OrbitGrasp", "TARGO"),
    "grasp_generation": ("ACRONYM", "DA2"),
    "suction": ("SuctionNet-1Billion",),
    "dexterous": ("DexGraspNet 2.0", "T(R,O) Grasp++"),
    "planar_language": (
        "Cornell",
        "Jacquard",
        "OCID-Grasp",
        "OCID-VLG",
        "Grasp-Anything",
        "Grasp-Anything++",
        "Grasp-Anything-6D",
        "VCoT-GraspSet",
        "PRISM",
    ),
    "depth_restoration": ("ClearGrasp", "TransCG", "STD", "DREDS", "HISS", "HAMMER"),
}
#: Values of ``status`` and ``weights`` of an entry.
STATUSES = ("measured", "pending", "unavailable")
WEIGHTS = ("released", "retrained", "none")
#: Chip class of a status in a Measured cell of the site (docs/stylesheets/extra.css).
CHIPS = {"pending": "gp-chip--warn", "unavailable": "gp-chip--muted"}
#: Significant digits from which a number counts as an unrounded float (see :func:`shown`).
LONG = 7
DASH = "—"
TABLE = ["Method", "Venue", "Weights", "Headline metric", "Reported", "Measured"]
RESULTS = ["Setting", "Metric", "Reported", "Measured"]

# Keys of ``results.json``, in file order.
TOP = (
    "schema",
    "id",
    "family",
    "method",
    "paper",
    "code",
    "entries",
    "compute",
    "deviations",
    "notes",
)
PAPER = ("title", "venue", "url")
CODE = ("repository", "commit", "license", "patch")
ENTRY = (
    "name",
    "weights",
    "weights_source",
    "benchmark",
    "evaluator",
    "status",
    "status_note",
    "measured_on",
    "reported_source",
    "headline",
    "results",
)
HEADLINE = ("label", "higher_is_better", "reported", "measured")
RESULT = ("setting", "metric", "unit", "higher_is_better", "reported", "measured")
COMPUTE = ("gpu", "peak_gpu_memory_gb", "time")
EVALUATOR = re.compile(r"official|from: .+|written from .+|GraspPanda \(equal to graspnetAPI\)")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


# ------------------------------------------------------------------------- method folders


@dataclass(frozen=True)
class Method:
    """One method folder: its ``results.json`` (numbers as :class:`~decimal.Decimal`) and the
    first heading of its README."""

    path: Path
    data: dict[str, Any]
    title: str

    @property
    def id(self) -> str:
        return self.path.name

    @property
    def family(self) -> str:
        return self.path.parent.name

    @property
    def name(self) -> str:
        return self.data["method"]

    @property
    def entries(self) -> list[dict[str, Any]]:
        return self.data["entries"]

    @property
    def where(self) -> str:
        """Folder path relative to the repository."""
        return self.path.relative_to(REPO).as_posix()


def heading(readme: Path) -> str | None:
    """First ``# `` heading of a README."""
    if not readme.is_file():
        return None
    for line in readme.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def load(path: Path) -> dict[str, Any]:
    """Parse a ``results.json`` with every number as written: ``92.0`` keeps its decimal."""
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    family, folder = path.parent.parent.name, path.parent.name
    if family not in FAMILIES:
        raise SystemExit(f"{path.relative_to(REPO)}: {family!r} is not a family of FAMILIES")
    if data.get("family") != family or data.get("id") != folder:
        raise SystemExit(f"{path.relative_to(REPO)}: family and id do not match the folders")
    return data


def methods(family: str | None = None) -> list[Method]:
    """Method folders sorted by family in the order of :data:`FAMILIES`, then by method name
    (the row order of tools/render_reproduction_figure.py)."""
    found = []
    for results in sorted(REPRO.glob("*/*/results.json")):
        if family is not None and results.parent.parent.name != family:
            continue
        data = load(results)
        title = heading(results.parent / "README.md") or data["method"]
        found.append(Method(results.parent, data, title))
    order = list(FAMILIES)
    return sorted(found, key=lambda m: (order.index(m.family), m.name.casefold(), m.id))


def other_folders(family: str) -> list[tuple[str, str]]:
    """``(folder, title)`` of the folders of a family without ``results.json`` (shared data)."""
    found = []
    for folder in sorted((REPRO / family).iterdir()):
        if folder.is_dir() and not (folder / "results.json").is_file():
            title = heading(folder / "README.md")
            if title:
                found.append((folder.name, title))
    return found


def library_pages() -> dict[str, str]:
    """Method name → page of the library method (``docs/methods/<page>.md``)."""
    found = {}
    for page in sorted(METHOD_PAGES.glob("*.md")):
        if page.name != "index.md" and (title := heading(page)):
            found[title] = page.name
    return found


def environment() -> tuple[list[tuple[str, str, str]], str]:
    """Variables in the header of ``common.sh`` as ``(name, description, default)``, and the
    sentence that follows them."""
    lines = COMMON.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# Environment"))
    rows: list[tuple[str, str, str]] = []
    after: list[str] = []
    for line in lines[start + 1 :]:
        match = re.match(r"#\s{2,}([A-Z][A-Z0-9_]*)\s+(.+?)\s+default:\s*(.+?)\s*$", line)
        if match and not after:
            rows.append((match.group(1), match.group(2), match.group(3)))
        elif line.startswith("# ") and rows:
            after.append(line[2:].strip())
        else:
            break
    if not rows:
        raise SystemExit("reproductions/common.sh: no variables under '# Environment'")
    return rows, " ".join(after)


# ------------------------------------------------------------------------- Markdown

_SPAN = re.compile(r"`[^`\n]+`|https?://[^\s<>`]+")


def _escape(part: str, table: bool) -> str:
    part = part.replace("\\", "\\\\")
    part = re.sub(r"&(?=#?\w+;)", "&amp;", part)
    part = part.replace("<", "&lt;").replace(">", "&gt;")
    part = re.sub(r"([*\[\]{}])", r"\\\1", part)
    part = re.sub(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])", r"\\_", part)
    return part.replace("|", "\\|") if table else part


def _url(token: str) -> tuple[str, str]:
    """Split a URL found in text from trailing punctuation."""
    url = token.rstrip(".,;:!?'\"")
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    return url, token[len(url) :]


def text(value: str, table: bool = False) -> str:
    """Convert plain text of a ``results.json`` to Markdown that GitHub and the site render
    literally: code spans are kept, URLs are linked, Markdown syntax is escaped."""
    out, last = [], 0
    for match in _SPAN.finditer(value):
        out.append(_escape(value[last : match.start()], table))
        token = match.group(0)
        if token.startswith("`"):
            out.append(token.replace("|", "\\|") if table else token)
        else:
            url, rest = _url(token)
            out.append(f"<{url}>" + _escape(rest, table))
        last = match.end()
    out.append(_escape(value[last:], table))
    return "".join(out)


def sentence(value: str) -> str:
    """Add a final period to a text without closing punctuation."""
    value = value.strip()
    return value if value.endswith((".", "!", "?")) else value + "."


def code_names(value: str, found: list[str]) -> str:
    """Markdown of ``value`` with each name of ``found`` as a code span."""
    pattern = "|".join(re.escape(name) for name in sorted(found, key=len, reverse=True))
    pieces = re.split(rf"\b({pattern})\b", value) if found else [value]
    return "".join(f"`{piece}`" if piece in found else text(piece) for piece in pieces)


#: Columns of numbers, aligned to the right.
NUMBERS = ("Reported", "Measured")


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table. The cells are Markdown."""
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "".join("---:|" if name in NUMBERS else "---|" for name in headers),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def indent(lines: list[str], by: str = "    ") -> list[str]:
    return [by + line if line else "" for line in lines]


def fold(title: str, body: list[str]) -> list[str]:
    """A collapsed block of the site around ``body``."""
    while body and not body[-1]:
        body = body[:-1]
    return [f'??? note "{title}"', "", *indent(body), ""]


def generated(sources: str) -> str:
    """The comment at the top of a generated page."""
    return (
        f"<!-- Generated by tools/make_reproduction_pages.py from {sources}.\n"
        "     Do not edit by hand. -->"
    )


def anchor(title: str) -> str:
    """Anchor that GitHub derives from a heading."""
    return re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")


# ------------------------------------------------------------------------- numbers


def _shape(value: int | Decimal) -> tuple[int, int]:
    """``(decimals, significant digits)`` of a number as written in ``results.json``."""
    _, digits, exponent = Decimal(value).as_tuple()
    assert isinstance(exponent, int), value
    return max(0, -exponent), len(digits)


def _number(value: Any) -> bool:
    return isinstance(value, int | Decimal) and not isinstance(value, bool)


def _fixed(value: int | Decimal, places: int) -> str:
    rounded = Decimal(value).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{rounded:f}"


def _significant(value: int | Decimal, digits: int) -> str:
    exact = Decimal(value)
    if exact == 0:
        return "0"
    return _fixed(exact, max(0, digits - 1 - exact.adjusted()))


#: Extra decimals of a measured value beyond the reported one from which an entry is printed
#: with the decimals of the reported values (:func:`at_paper_precision`).
EXTRA = 3


@dataclass(frozen=True)
class Places:
    """Decimals of one metric of an entry: the maximum over its reported values and over its
    measured values. JSON drops trailing zeros, so the maximum restores them. Unrounded floats
    are excluded."""

    reported: int | None
    measured: int | None

    @classmethod
    def of(cls, rows: list[dict[str, Any]]) -> Places:
        def most(key: str) -> int | None:
            shapes = [_shape(row[key]) for row in rows if _number(row.get(key))]
            return max((places for places, digits in shapes if digits < LONG), default=None)

        return cls(most("reported"), most("measured"))


def groups(entry: dict[str, Any]) -> dict[tuple[str, Any], Places]:
    """Decimals of each metric of an entry: ``(metric, unit)`` → :class:`Places`."""
    rows: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for row in entry["results"]:
        rows.setdefault((row["metric"], row.get("unit")), []).append(row)
    return {key: Places.of(members) for key, members in rows.items()}


def at_paper_precision(entry: dict[str, Any]) -> bool:
    """Whether an entry has a measured value that is an unrounded float or has :data:`EXTRA`
    or more decimals beyond the reported values of its metric."""
    places = groups(entry)
    for row in entry["results"]:
        value = row["measured"]
        if not _number(value):
            continue
        decimals, digits = _shape(value)
        paper = places[(row["metric"], row.get("unit"))].reported
        if digits >= LONG or (paper is not None and decimals >= paper + EXTRA):
            return True
    return False


def shown(value: Any, own: int | None, paper: int | None, at_paper: bool = False) -> str:
    """Format a number for a page.

    A value is printed as recorded, padded to the decimals of its column (``own``). With
    ``at_paper`` (see :func:`at_paper_precision`) a measured value is rounded to the decimals of
    the reported values (``paper``). An unrounded float is rounded to ``paper`` decimals, or to
    four significant digits if the metric has no reported value.
    """
    if not _number(value):
        return DASH
    places, digits = _shape(value)
    if paper is not None and (at_paper or digits >= LONG):
        return _fixed(value, paper)
    if digits >= LONG:
        return _significant(value, 4) if own is None else _fixed(value, own)
    return _fixed(value, max(places, own or 0))


def result_cells(entry: dict[str, Any], row: dict[str, Any]) -> tuple[str, str]:
    """Reported and measured value of one result row."""
    places = groups(entry)[(row["metric"], row.get("unit"))]
    return (
        shown(row["reported"], places.reported, places.reported),
        shown(row["measured"], places.measured, places.reported, at_paper_precision(entry)),
    )


def headline_cells(entry: dict[str, Any]) -> tuple[str, str, str]:
    """Label, reported and measured value of the headline of an entry. An entry without a
    headline returns three dashes."""
    head = entry.get("headline")
    if not head:
        return DASH, DASH, DASH
    for row in entry["results"]:
        if row["reported"] == head["reported"] and row["measured"] == head["measured"]:
            reported, measured = result_cells(entry, row)
            break
    else:
        places = Places.of([head])
        reported = shown(head["reported"], places.reported, places.reported)
        measured = shown(head["measured"], places.measured, places.reported)
    return text(head["label"], table=True), reported, measured


def metric(row: dict[str, Any]) -> str:
    """``grasp success rate`` in ``%`` → ``Grasp success rate (%)``. ``mAP`` is kept."""
    name = row["metric"]
    if re.match(r"[a-z](?![A-Z])", name):
        name = name[0].upper() + name[1:]
    unit = row.get("unit")
    return text(f"{name} ({unit})" if unit else name, table=True)


# ------------------------------------------------------------------------- tables


def _base(name: str) -> str:
    """Method name without a trailing parenthesis: ``PCR (Generalizing-Grasp)`` → ``PCR``."""
    return re.sub(r"\s+\([^()]*\)$", "", name)


def method_cell(method: Method, entry: dict[str, Any] | None, link: str) -> str:
    """Linked method cell of a row: the entry name if it starts with the method name, otherwise
    the method name followed by the entry name."""
    name = entry["name"] if entry else method.name
    base = _base(method.name)
    if re.match(re.escape(base) + r"(?![A-Za-z0-9])", name):
        return f"[{text(name, table=True)}]({link})"
    return f"[{text(method.name, table=True)}]({link}) · {text(name, table=True)}"


def status_cell(status: str, site: bool = False) -> str:
    """Measured cell of an entry without a measured value: ``pending`` or ``unavailable``."""
    return f'<span class="gp-chip {CHIPS[status]}">{status}</span>' if site else status


def short_cell(words: str, site: bool) -> str:
    """A short cell (venue, weights) that the site keeps on one line."""
    return f'<span class="gp-nowrap">{words}</span>' if site and " " in words else words


def family_rows(family: str, link: Callable[[Method], str], site: bool = False) -> list[list[str]]:
    """One row per entry of every method of a family. ``link(method)`` is the target of the
    method name. A method without an entry has one row with the status ``pending``. With
    ``site``, a status is a chip and a venue stays on one line."""
    rows = []
    for method in methods(family):
        venue = short_cell(text(method.data["paper"]["venue"], table=True), site)
        if not method.entries:
            cell = method_cell(method, None, link(method))
            rows.append([cell, venue, DASH, DASH, DASH, status_cell("pending", site)])
            continue
        for entry in method.entries:
            label, reported, measured = headline_cells(entry)
            if entry["status"] != "measured":
                measured = status_cell(entry["status"], site)
            rows.append(
                [
                    method_cell(method, entry, link(method)),
                    venue,
                    short_cell(entry["weights"], site),
                    label,
                    reported,
                    measured,
                ]
            )
    return rows


def results_table(entry: dict[str, Any]) -> list[str]:
    """Setting, metric, reported and measured value of every result of an entry. The Measured
    cells of an entry without measured values hold its status."""
    rows = []
    for row in entry["results"]:
        reported, measured = result_cells(entry, row)
        if entry["status"] != "measured":
            measured = entry["status"]
        rows.append([text(row["setting"], table=True), metric(row), reported, measured])
    return table(RESULTS, rows) if rows else []


def status_note(entry: dict[str, Any]) -> list[str]:
    """The status note of an entry that is not measured, as a sentence."""
    if entry["status"] == "measured" or not entry.get("status_note"):
        return []
    return [text(sentence(entry["status_note"]))]


def results_block(method: Method) -> list[str]:
    """Content between the markers of a method README: for each entry its name (if the method
    has several entries), its results table and its status note."""
    lines: list[str] = []
    several = len(method.entries) > 1
    for entry in method.entries:
        if several:
            lines += [f"**{text(entry['name'])}**", ""]
        if body := results_table(entry):
            lines += [*body, ""]
        if note := status_note(entry):
            lines += [*note, ""]
    return lines[:-1]


def marker_problem(page: str) -> str | None:
    """The problem with the result markers of a method README, if any."""
    if page.count(START) != 1 or page.count(END) != 1 or page.index(START) > page.index(END):
        return f"expected one {START} followed by one {END}"
    return None


def with_block(readme: Path, block: list[str]) -> str:
    """A method README with its results block replaced."""
    page = readme.read_text(encoding="utf-8")
    if problem := marker_problem(page):
        raise SystemExit(f"{readme.relative_to(REPO)}: {problem}")
    head, rest = page.split(START, 1)
    _, tail = rest.split(END, 1)
    inner = "\n".join([START, "", *block, "", END]) if block else f"{START}\n{END}"
    return f"{head}{inner}{tail}"


# ------------------------------------------------------------------------- shared texts

INTRO = (
    "Scripts that run the official implementation of published grasping methods at a pinned "
    "commit. Each script creates its environment, downloads the released weights or trains the "
    "model, and runs the evaluation. The measured results are recorded next to the reported ones."
)

RUN_COMMANDS = [
    "cd reproductions/<family>/<method>",
    "bash run.sh help       # stages, data, run time, GPU memory, options",
    "bash run.sh check      # resolved paths and missing requirements, writes nothing",
    "bash run.sh all        # all stages in order",
    "bash run.sh <stage>    # one stage",
]


def column_notes() -> list[str]:
    """Definitions of the columns of a family table."""
    rows = [
        [
            "Method",
            "One row per entry of a method's `results.json`. A method with several checkpoints, "
            "cameras or settings has several rows.",
        ],
        [
            "Weights",
            "`released`: publicly released weights. `retrained`: weights trained by the `train` "
            "stage of `run.sh`. `none`: the method has no weights, or none are released.",
        ],
        [
            "Headline metric",
            "Main metric of the entry on its main split. The method README lists all metrics.",
        ],
        [
            "Reported",
            "Value from the paper or from the source named in the method README. A dash "
            f"({DASH}) marks a value that the source does not report.",
        ],
        [
            "Measured",
            "Value measured with `run.sh`. `pending`: the run has not finished. `unavailable`: "
            "a required file, weight or tool is not publicly released.",
        ],
    ]
    return [
        *table(["Column", "Content"], rows),
        "",
        "Reported values have the decimals of their source, and measured values the decimals "
        "of the evaluation output. If that output is an unrounded float or has three or more "
        "decimals beyond the source, the measured values of the entry are rounded to the "
        "decimals of the source. Each `results.json` stores the values as recorded.",
    ]


def env_table() -> list[str]:
    """Table of the variables of ``common.sh``, followed by the note below them in its header."""
    variables, after = environment()
    rows = []
    for name, what, default in variables:
        prose = re.fullmatch(r"[a-z]+(?: [a-z]+)+", default)
        shown_default = text(default, table=True) if prose else f"`{default}`"
        rows.append([f"`{name}`", shown_default, text(what[0].upper() + what[1:], table=True)])
    lines = table(["Variable", "Default", "Description"], rows)
    if after:
        lines += ["", code_names(sentence(after), [name for name, _, _ in variables])]
    return lines


def requirements(isaac: str) -> list[str]:
    """Requirements of the scripts as a list. ``isaac`` is the link to the Isaac Gym section."""
    return [
        "- Linux with an NVIDIA GPU and its driver. Run times and GPU memory in the method "
        "READMEs refer to one RTX 3090.",
        "- `git`, `curl` and `conda`. Each script creates its conda environments.",
        "- A CUDA toolkit for the scripts that compile CUDA extensions. `bash run.sh help` "
        "names the version, and `CUDA_HOME` selects the toolkit.",
        "- The datasets listed in the method README, one folder per dataset under "
        "`GRASPPANDA_DATA`.",
        "- GraspPanda installed in the active environment with `pip install -e .` from the "
        "repository root, for the methods evaluated with the GraspPanda evaluator.",
        f"- Isaac Gym Preview 4 for the methods listed under [Isaac Gym]({isaac}).",
    ]


def isaac_methods() -> list[Method]:
    """Methods whose script reads ``ISAACGYM_TAR``."""
    return [
        method
        for method in methods()
        if (method.path / "run.sh").is_file()
        and "ISAACGYM_TAR" in (method.path / "run.sh").read_text(encoding="utf-8")
    ]


def names(found: list[str]) -> str:
    """``a, b and c``, each name once, in the given order."""
    unique = list(dict.fromkeys(found))
    return unique[0] if len(unique) == 1 else ", ".join(unique[:-1]) + " and " + unique[-1]


def family_names(family: str) -> str:
    """Method names of a family, separated by commas."""
    return ", ".join(dict.fromkeys(text(_base(method.name)) for method in methods(family)))


def other_line(family: str, prefix: str = "") -> list[str]:
    """Line that links the folders of a family without ``results.json``."""
    others = other_folders(family)
    if not others:
        return []
    listed = ", ".join(f"[{text(name)}]({prefix}{folder}/)" for folder, name in others)
    return [f"Shared data: {listed}.", ""]


# ------------------------------------------------------------------------- READMEs


def index_readme() -> str:
    """``reproductions/README.md``."""
    families = [
        [
            f"[{title}]({family}/)",
            ", ".join(BENCHMARKS[family]),
            f"[table](#{anchor(title)}) · [documentation]({SITE}reproductions/{family}/)",
        ]
        for family, (title, _) in FAMILIES.items()
    ]
    files = [
        [
            "`run.sh`",
            "Stages that create the conda environment, clone the implementation at the pinned "
            "commit, fetch the weights and run the evaluation. Optional if every entry is "
            "`unavailable`.",
        ],
        [
            "`README.md`",
            "Results, usage, requirements, differences from the paper and citation.",
        ],
        [
            "`results.json`",
            "Reported and measured values, weights, benchmark and evaluator of each entry.",
        ],
        [
            "`code.patch`",
            "Changes applied to the cloned implementation. Present if the implementation "
            "requires changes.",
        ],
    ]
    lines = [
        generated("reproductions/*/*/results.json and reproductions/common.sh"),
        "",
        "# Reproductions",
        "",
        INTRO,
        "",
        "<picture>",
        f'  <source media="(prefers-color-scheme: dark)" srcset="../resources/{FIGURE.format("dark")}">',
        f'  <img src="../resources/{FIGURE.format("light")}" alt="{FIGURE_ALT}" width="820">',
        "</picture>",
        "",
        "## Task families",
        "",
        *table(["Family", "Benchmarks", "Results"], families),
        "",
        "## Method folders",
        "",
        "Each method has a folder `reproductions/<family>/<method>/`.",
        "",
        *table(["File", "Content"], files),
        "",
        "## Usage",
        "",
        "```bash",
        *RUN_COMMANDS,
        "```",
        "",
        f"Stages, outputs, Isaac Gym and licenses: [Running a reproduction]({SITE}reproductions/run/).",
        "",
        "## Requirements",
        "",
        *requirements(f"{SITE}reproductions/run/#isaac-gym"),
        "",
        "## Environment variables",
        "",
        *env_table(),
        "",
        "`bash run.sh help` lists the variables of a script.",
        "",
        "## Results",
        "",
        "### Columns",
        "",
        *column_notes(),
        "",
    ]
    for family, (title, _) in FAMILIES.items():
        rows = family_rows(family, lambda method: f"{method.family}/{method.id}/")
        lines += [
            f"### {title}",
            "",
            f"[`{family}/`]({family}/) · [documentation]({SITE}reproductions/{family}/)",
            "",
            *table(TABLE, rows),
            "",
            *other_line(family, f"{family}/"),
        ]
    lines += [
        "## Adding a method",
        "",
        "1. Create `reproductions/<family>/<method>/` with `run.sh`, `README.md` and "
        "`results.json`. Add `code.patch` if the implementation requires changes.",
        '2. In `run.sh`, source `../../common.sh`, call `repro_init <method> "$@"`, set '
        "`STAGES` to the stage names, call `repro_common_stages`, and name conda environments "
        "with `repro_env`. [`common.sh`](common.sh) documents the functions and the environment "
        "variables.",
        f"3. In `README.md`, place the markers `{START}` and `{END}` at the position of the "
        "results table.",
        "4. Fill `results.json`. Its fields are listed in "
        f"[Results format]({SITE}reproductions/run/#results-format).",
        "5. From the repository root, validate the folder, regenerate the pages and the figure, "
        "and run the tests:",
        "",
        "```bash",
        "python -m tools.make_reproduction_pages --validate reproductions/<family>/<method>",
        "python -m tools.make_reproduction_pages",
        "python -m tools.make_benchmark_pages          # the GraspNet-1Billion page",
        "python -m tools.make_readme",
        "python -m tools.render_reproduction_figure    # requires matplotlib and brotli",
        "pytest tests/unit/test_reproductions.py tests/unit/test_benchmark_pages.py",
        "```",
    ]
    return "\n".join(lines).rstrip() + "\n"


def family_readme(family: str) -> str:
    """``reproductions/<family>/README.md``."""
    title, description = FAMILIES[family]
    lines = [
        generated(f"reproductions/{family}/*/results.json"),
        "",
        f"# {title}",
        "",
        description,
        "",
        *table(TABLE, family_rows(family, lambda method: f"{method.id}/")),
        "",
        *other_line(family),
        "- Usage, requirements and table columns: [`reproductions/README.md`](../README.md)",
        "- All metrics, differences from the paper and notes of each method: "
        f"[documentation]({SITE}reproductions/{family}/)",
    ]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------------- site


def _evaluator(value: str | None) -> str | None:
    """Evaluator of an entry as shown on the site."""
    if not value:
        return None
    if value == "official":
        return "official implementation"
    return text(value.removeprefix("from: "))


def _weights(entry: dict[str, Any]) -> str:
    """Weights of an entry. A source that starts with a URL becomes the link target."""
    found, source = entry["weights"], entry.get("weights_source")
    if not source:
        return found
    if match := re.match(r"https?://[^\s<>`]+", source):
        url, rest = _url(match.group(0))
        rest += source[match.end() :]
        return f"[{found}]({url})" + (f" {text(rest.strip())}" if rest.strip() else "")
    return f"{found}, {text(source)}"


def entry_lines(entry: dict[str, Any]) -> list[str]:
    """One entry in the results block of a method section."""
    facts = [f"- Weights: {_weights(entry)}", f"- Benchmark: {text(entry['benchmark'])}"]
    if evaluator := _evaluator(entry.get("evaluator")):
        facts.append(f"- Evaluator: {evaluator}")
    if entry.get("reported_source"):
        facts.append(f"- Reported values: {text(entry['reported_source'])}")
    lines = [f"**{text(entry['name'])}**", "", *facts, ""]
    if body := results_table(entry):
        lines += [*body, ""]
    if note := status_note(entry):
        lines += [*note, ""]
    return lines


def compute_line(compute: dict[str, Any]) -> list[str]:
    """GPU, peak GPU memory and run time of a method on one line."""
    parts = []
    if compute.get("gpu"):
        parts.append(f"GPU: {text(compute['gpu'])}")
    peak = compute.get("peak_gpu_memory_gb")
    if _number(peak) and peak > 0:
        parts.append(f"peak GPU memory: {peak} GB")
    if compute.get("time"):
        parts.append(f"run time: {text(compute['time'])}")
    return [" · ".join(parts), ""] if parts else []


def _repository(url: str) -> str:
    """``https://github.com/<owner>/<repository>`` → ``<owner>/<repository>``."""
    return re.sub(r"^https?://(?:www\.)?github\.com/", "", url).rstrip("/")


def _license(value: str) -> str:
    return "no license file" if value == "none found" else text(value)


def method_section(method: Method, library: dict[str, str]) -> list[str]:
    """Section of a method on the page of its family."""
    paper, code = method.data["paper"], method.data["code"]
    facts = [
        f"[{text(paper['title'])}]({paper['url']}) ({text(paper['venue'])})",
        f"[{text(_repository(code['repository']))}]({code['repository']}) at "
        f"`{code['commit'][:7]}`",
        _license(code["license"]),
    ]
    if code.get("patch"):
        where = (method.path / code["patch"]).resolve().relative_to(REPO).as_posix()
        facts.append(f"[`{Path(code['patch']).name}`]({GITHUB}/blob/main/{where})")
    facts.append(f"[`{method.where}`]({GITHUB}/tree/main/{method.where})")
    if method.name in library:
        facts.append(f"library method: [{text(method.name)}](../methods/{library[method.name]})")
    lines = [f"## {text(method.title)} {{#{method.id}}}", "", " · ".join(facts), ""]
    results: list[str] = []
    for entry in method.entries:
        results += entry_lines(entry)
    if not method.entries:
        results += ["Measured: pending.", ""]
    results += compute_line(method.data.get("compute") or {})
    lines += fold("Results", results)
    if method.data.get("deviations"):
        lines += fold(
            "Differences from the paper",
            [f"- {text(sentence(item))}" for item in method.data["deviations"]],
        )
    if method.data.get("notes"):
        lines += fold("Notes", [f"- {text(sentence(item))}" for item in method.data["notes"]])
    return lines


def family_page(family: str) -> str:
    """``docs/reproductions/<family>.md``."""
    title, description = FAMILIES[family]
    library = library_pages()
    lines = [
        "---",
        f"title: {title}",  # MkDocs takes no title from a heading below a comment
        "hide:",
        "  - toc",  # the table uses the width of the table of contents and links every section
        "---",
        "",
        generated(f"reproductions/{family}/*/results.json"),
        "",
        f"# {title}",
        "",
        description,
        "",
        *table(TABLE, family_rows(family, lambda method: f"#{method.id}", site=True)),
        "",
        "- Column definitions: [Table columns](index.md#table-columns)",
        f"- Scripts: [`reproductions/{family}`]({GITHUB}/tree/main/reproductions/{family})",
        "- Requirements and commands: [Running a reproduction](run.md)",
        *(
            [
                "- Results of the library methods and of the official implementations: "
                "[GraspNet-1Billion](../benchmarks/graspnet1b.md)"
            ]
            if "GraspNet-1Billion" in BENCHMARKS[family]
            else []
        ),
        "",
    ]
    for method in methods(family):
        lines += method_section(method, library)
    return "\n".join(lines).rstrip() + "\n"


def index_page() -> str:
    """``docs/reproductions/index.md``."""
    lines = [
        "---",
        "title: Reproductions",
        "---",
        "",
        generated("reproductions/*/*/results.json"),
        "",
        "# Reproductions",
        "",
        INTRO,
        "",
        f"Each method has a folder under [`reproductions/`]({GITHUB}/tree/main/reproductions) "
        "with `run.sh`, `README.md` and `results.json`.",
        "",
        "## Task families",
        "",
        '<div class="grid cards" markdown>',
        "",
    ]
    for family, (title, _) in FAMILIES.items():
        lines += [
            f"-   **[{title}]({family}.md)**",
            "",
            "    ---",
            "",
            f"    Benchmarks: {text(', '.join(BENCHMARKS[family]))}",
            "",
            f"    Methods: {family_names(family)}",
            "",
        ]
    lines += [
        "</div>",
        "",
        "## Comparison with reported values",
        "",
        f"![{FIGURE_ALT}](../assets/{FIGURE.format('light')}#only-light)",
        f"![{FIGURE_ALT}](../assets/{FIGURE.format('dark')}#only-dark)",
        "",
        "Headline metric of each entry with a reported and a measured value. The family pages "
        "list all entries.",
        "",
        "## Table columns",
        "",
        *column_notes(),
        "",
        "## Usage",
        "",
        "Requirements, commands, environment variables, stages and licenses: "
        "[Running a reproduction](run.md).",
        "",
        "## Library methods",
        "",
        "A reproduction runs the official implementation in its own conda environment. The "
        "[methods of the library](../methods/index.md) are implemented in GraspPanda, with "
        "results in the [model zoo](../model_zoo.md). The "
        "[GraspNet-1Billion](../benchmarks/graspnet1b.md) page lists the results of the library "
        "methods and of the official implementations.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def licenses() -> list[str]:
    """License of each cloned repository as a list by license. A method name with folders
    under different licenses is followed by the repository."""
    found: dict[str, set[str]] = {}
    for method in methods():
        found.setdefault(_base(method.name), set()).add(method.data["code"]["license"])
    by: dict[str, set[str]] = {}
    for method in methods():
        name, code = _base(method.name), method.data["code"]
        if len(found[name]) > 1:
            name = f"{name} ({_repository(code['repository'])})"
        by.setdefault(code["license"], set()).add(name)
    order = sorted(
        by, key=lambda key: (key == "none found", key.startswith("LicenseRef-"), key.casefold())
    )
    lines = []
    for key in order:
        label = "No license file" if key == "none found" else f"`{key}`"
        listed = sorted(by[key], key=str.casefold)
        lines.append(f"- {label}: {names([text(name) for name in listed])}.")
    return lines


def options(values: tuple[str, ...]) -> str:
    """``a``, ``b`` or ``c`` as code spans."""
    return ", ".join(f"`{value}`" for value in values[:-1]) + f" or `{values[-1]}`"


#: Fields of ``results.json`` and their content, for the usage page.
FIELDS = [
    ["`schema`", "Version of the format: `1`."],
    ["`id`, `family`", "Names of the method folder and of the family folder."],
    ["`method`", "Name of the method."],
    ["`paper`", "`title`, `venue`, `url`."],
    [
        "`code`",
        "`repository`, `commit` (40 hexadecimal digits), `license` (SPDX identifier or "
        "`none found`), `patch` (path of the patch or `null`).",
    ],
    ["`entries`", "One entry per set of weights, camera or setting."],
    ["`entries[].name`", "Name of the entry."],
    ["`entries[].weights`", f"{options(WEIGHTS)}."],
    ["`entries[].weights_source`", "URL of the released weights."],
    ["`entries[].benchmark`", "Dataset, split and protocol."],
    [
        "`entries[].evaluator`",
        "`official`, `from: <source>`, `written from <source>` or "
        "`GraspPanda (equal to graspnetAPI)`.",
    ],
    ["`entries[].status`", f"{options(STATUSES)}."],
    [
        "`entries[].status_note`",
        "Missing public resource of an `unavailable` entry. `null` for a `measured` entry.",
    ],
    ["`entries[].measured_on`", "Date of the measurement, `YYYY-MM-DD`."],
    ["`entries[].reported_source`", "Source of the reported values."],
    [
        "`entries[].headline`",
        "`label`, `higher_is_better`, `reported`, `measured` of the main metric. `null` unless "
        "the entry is `measured`.",
    ],
    [
        "`entries[].results`",
        "Rows with `setting`, `metric`, `unit`, `higher_is_better`, `reported`, `measured`.",
    ],
    ["`compute`", "`gpu`, `peak_gpu_memory_gb`, `time`."],
    ["`deviations`", "Differences from the paper."],
    ["`notes`", "Facts required to run the script or to interpret the values."],
]


def run_page() -> str:
    """``docs/reproductions/run.md``."""
    isaac = names(sorted((text(_base(m.name)) for m in isaac_methods()), key=str.casefold))
    stages = [
        [
            "`help`",
            "Prints the header of the script: stages, data, run time, GPU memory and options.",
        ],
        [
            "`check`",
            "Prints the resolved folders and each required tool, file and dataset as `found` or "
            "`missing`. Writes nothing. The exit status is 1 if anything is missing.",
        ],
        ["`env`", "Creates the conda environment."],
        ["`code`", "Clones the repository at the pinned commit and applies `code.patch`."],
        ["`weights`, `data`", "Download the released weights and the data."],
        ["`train`", "Trains the model. Present for entries with `retrained` weights."],
        ["`eval`", "Runs the evaluation. Some scripts split it into `infer` and `score`."],
        ["`all`", "Runs every stage in order."],
    ]
    lines = [
        "---",
        "title: Running a reproduction",
        "---",
        "",
        generated("reproductions/common.sh and the method folders"),
        "",
        "# Running a reproduction",
        "",
        f"Each method folder under [`reproductions/`]({GITHUB}/tree/main/reproductions) contains "
        "a `run.sh` that runs the method with the settings of its recorded results. The scripts "
        "run from a clone of this repository.",
        "",
        "## Requirements",
        "",
        *requirements("#isaac-gym"),
        "",
        "## Commands",
        "",
        "```bash",
        *RUN_COMMANDS,
        "```",
        "",
        "## Environment variables",
        "",
        *env_table(),
        "",
        "`bash run.sh help` lists the variables of a script, for example the camera, the "
        "checkpoint or a subset of the test split.",
        "",
        "## Stages",
        "",
        *table(["Stage", "Action"], stages),
        "",
        "Stage names differ between scripts. `bash run.sh help` lists the stages of a script.",
        "",
        "## Outputs",
        "",
        "A script writes to `$GRASPPANDA_REPRO/<method>/`. The common subfolders are `code/` "
        "(clone of the implementation), `weights/` (released weights) and `out/` (predictions, "
        "logs, evaluation output).",
        "",
        "Conda environments are named `${REPRO_ENV_PREFIX:-repro-}<stack>`. Methods with the "
        "same software stack share an environment, and `bash run.sh help` names the script "
        "that creates it.",
        "",
        "## Isaac Gym",
        "",
        "Isaac Gym Preview 4 is distributed by NVIDIA under its own license and is not "
        "redistributed in this repository. Download `IsaacGym_Preview_4_Package.tar.gz` from "
        "<https://developer.nvidia.com/isaac-gym> and set `ISAACGYM_TAR` to its path. The first "
        "stage that requires it extracts the archive to `$GRASPPANDA_REPRO/_isaacgym`.",
        "",
        f"Methods that require Isaac Gym: {isaac}.",
        "",
        "## Licenses",
        "",
        "The implementations are not redistributed in this repository. `run.sh` clones each "
        "repository at its pinned commit and applies `code.patch`. Code, weights and datasets "
        "that a script downloads are subject to the terms of their owners.",
        "",
        "License of each repository at the pinned commit:",
        "",
        *licenses(),
        "",
        "## Results format",
        "",
        "Each method folder stores its results in `results.json`. "
        "`python -m tools.make_reproduction_pages` generates the tables of the READMEs and of "
        "the documentation from these files, and `python -m tools.render_reproduction_figure` "
        "renders the figure. With `--check` the generator exits with status 1 if a page is "
        "stale, and with `--validate` it checks the schema without writing.",
        "",
        *fold(
            "Fields of results.json",
            [*table(["Field", "Content"], FIELDS), "", "An unknown value is `null`."],
        ),
    ]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------------- validation


def _words(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value.strip() == value


def _numeric(value: Any) -> bool:
    return isinstance(value, int | float | Decimal) and not isinstance(value, bool)


def _optional(check: Callable[[Any], bool], value: Any) -> bool:
    return value is None or check(value)


def _keys(value: Any, keys: tuple[str, ...]) -> bool:
    return isinstance(value, dict) and tuple(value) == keys


def _entry_problems(entry: Any) -> list[str]:
    """Schema problems of one entry of a ``results.json``."""
    if not _keys(entry, ENTRY):
        return [f"keys must be {', '.join(ENTRY)}, in this order"]
    found: list[str] = []

    def need(ok: Any, message: str) -> bool:
        if not ok:
            found.append(message)
        return bool(ok)

    status, head, rows = entry["status"], entry["headline"], entry["results"]
    need(_words(entry["name"]), "name: expected text")
    need(_words(entry["benchmark"]), "benchmark: expected text")
    need(entry["weights"] in WEIGHTS, f"weights: expected one of {', '.join(WEIGHTS)}")
    need(status in STATUSES, f"status: expected one of {', '.join(STATUSES)}")
    for key in ("weights_source", "status_note", "reported_source"):
        need(_optional(_words, entry[key]), f"{key}: expected text or null")
    if entry["weights"] == "released":
        need(entry["weights_source"], "weights_source: required for released weights")
    evaluator = entry["evaluator"]
    need(
        evaluator is None or (isinstance(evaluator, str) and EVALUATOR.fullmatch(evaluator)),
        "evaluator: expected official, 'from: <source>', 'written from <source>', "
        "'GraspPanda (equal to graspnetAPI)' or null",
    )
    need(
        entry["measured_on"] is None
        or (isinstance(entry["measured_on"], str) and DATE.fullmatch(entry["measured_on"])),
        "measured_on: expected YYYY-MM-DD or null",
    )
    if not need(isinstance(rows, list) and rows, "results: expected a list with at least one row"):
        return found
    for index, row in enumerate(rows):
        where = f"results[{index}]"
        if not need(_keys(row, RESULT), f"{where}: keys must be {', '.join(RESULT)}"):
            return found
        need(_words(row["setting"]) and _words(row["metric"]), f"{where}: setting and metric")
        need(_optional(_words, row["unit"]), f"{where}.unit: expected text or null")
        need(isinstance(row["higher_is_better"], bool), f"{where}.higher_is_better: boolean")
        need(
            _optional(_numeric, row["reported"]) and _optional(_numeric, row["measured"]),
            f"{where}: reported and measured are numbers or null",
        )
    if head is not None:
        if not need(_keys(head, HEADLINE), f"headline: keys must be {', '.join(HEADLINE)}"):
            return found
        need(_words(head["label"]), "headline.label: expected text")
        need(isinstance(head["higher_is_better"], bool), "headline.higher_is_better: boolean")
        need(
            _optional(_numeric, head["reported"]) and _optional(_numeric, head["measured"]),
            "headline: reported and measured are numbers or null",
        )
        pairs = [(row["reported"], row["measured"]) for row in rows]
        need((head["reported"], head["measured"]) in pairs, "headline: not a row of results")
    if status == "measured":
        need(entry["measured_on"], "measured_on: required for a measured entry")
        need(entry["status_note"] is None, "status_note: must be null for a measured entry")
        need(
            head is not None and head["measured"] is not None,
            "headline: a measured entry requires a headline with a measured value",
        )
    elif status in STATUSES:
        if status == "unavailable":
            need(entry["status_note"], "status_note: required for an unavailable entry")
        need(head is None, "headline: must be null unless the entry is measured")
        need(
            all(row["measured"] is None for row in rows),
            "results: measured must be null in every row unless the entry is measured",
        )
    return found


def _results_problems(folder: Path) -> list[str]:
    """Schema problems of the ``results.json`` of a method folder."""
    path = folder / "results.json"
    if not path.is_file():
        return ["file not found"]
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw, parse_float=Decimal)
    except json.JSONDecodeError as error:
        return [f"invalid JSON ({error})"]
    found: list[str] = []

    def need(ok: Any, message: str) -> bool:
        if not ok:
            found.append(message)
        return bool(ok)

    need(
        raw.startswith('{\n  "schema": 1,\n') and raw.endswith("}\n"),
        'expected JSON with 2-space indentation, "schema": 1 first and a final newline',
    )
    if not need(_keys(data, TOP), f"top-level keys must be {', '.join(TOP)}, in this order"):
        return found
    need(data["id"] == folder.name, f"id: expected the folder name {folder.name!r}")
    need(
        data["family"] == folder.parent.name and data["family"] in FAMILIES,
        f"family: expected the family folder {folder.parent.name!r}, a key of FAMILIES",
    )
    need(_words(data["method"]), "method: expected text")
    paper, code, compute = data["paper"], data["code"], data["compute"]
    if need(_keys(paper, PAPER), f"paper: keys must be {', '.join(PAPER)}"):
        need(all(_words(paper[key]) for key in PAPER), "paper: expected text in every field")
        need(str(paper["url"]).startswith("https://"), "paper.url: expected an https URL")
    if need(_keys(code, CODE), f"code: keys must be {', '.join(CODE)}"):
        need(str(code["repository"]).startswith("https://"), "code.repository: https URL")
        need(
            isinstance(code["commit"], str) and re.fullmatch(r"[0-9a-f]{40}", code["commit"]),
            "code.commit: expected 40 hexadecimal digits",
        )
        need(_words(code["license"]), "code.license: expected text")
        if code["patch"] is not None:
            patch = (folder / str(code["patch"])).resolve()
            need(
                isinstance(code["patch"], str) and patch.is_file() and REPRO in patch.parents,
                f"code.patch: {code['patch']!r} is not a file under reproductions/",
            )
    if need(_keys(compute, COMPUTE), f"compute: keys must be {', '.join(COMPUTE)}"):
        need(_optional(_words, compute["gpu"]), "compute.gpu: expected text or null")
        need(
            _optional(_numeric, compute["peak_gpu_memory_gb"]),
            "compute.peak_gpu_memory_gb: expected a number or null",
        )
        need(_optional(_words, compute["time"]), "compute.time: expected text or null")
    for key in ("deviations", "notes"):
        need(
            isinstance(data[key], list) and all(_words(item) for item in data[key]),
            f"{key}: expected a list of texts",
        )
    if need(isinstance(data["entries"], list), "entries: expected a list"):
        for index, entry in enumerate(data["entries"]):
            found += [f"entries[{index}]: {problem}" for problem in _entry_problems(entry)]
    return found


def validate(folder: Path) -> list[str]:
    """Problems of one method folder: the schema of ``results.json`` and the markers of
    ``README.md``. Each problem starts with the path of the file."""
    where = folder.relative_to(REPO).as_posix() if REPO in folder.parents else str(folder)
    found = [f"{where}/results.json: {problem}" for problem in _results_problems(folder)]
    readme = folder / "README.md"
    if not readme.is_file():
        found.append(f"{where}/README.md: file not found")
    elif problem := marker_problem(readme.read_text(encoding="utf-8")):
        found.append(f"{where}/README.md: {problem}")
    return found


def method_folders(arguments: list[str]) -> tuple[list[Path], list[str]]:
    """Method folders named by ``arguments``, and a message for each argument that names none.

    An argument is a method folder, a family folder or ``reproductions``, relative to the
    working directory, to the repository or to ``reproductions/``. Without arguments, every
    method folder is returned."""
    if not arguments:
        return sorted(path.parent for path in REPRO.glob("*/*/results.json")), []
    found: list[Path] = []
    problems: list[str] = []
    for argument in arguments:
        candidates = [Path(argument).resolve(), REPO / argument, REPRO / argument]
        folder = next((path.resolve() for path in candidates if path.is_dir()), None)
        if folder is None or (folder != REPRO and REPRO not in folder.parents):
            problems.append(f"{argument}: not a folder under reproductions/")
            continue
        depth = len(folder.relative_to(REPRO).parts)
        pattern = "*/" * (2 - depth) + "results.json"
        inside = sorted(path.parent for path in folder.glob(pattern)) if depth <= 2 else []
        if not inside:
            problems.append(f"{argument}: no results.json (not a method folder)")
        found += inside
    return list(dict.fromkeys(found)), problems


# ------------------------------------------------------------------------- writing


def expected() -> dict[Path, str]:
    """All pages written by this tool, with their content."""
    found: dict[Path, str] = {INDEX: index_readme()}
    for family in FAMILIES:
        found[REPRO / family / "README.md"] = family_readme(family)
        found[DOCS / f"{family}.md"] = family_page(family)
    for method in methods():
        readme = method.path / "README.md"
        found[readme] = with_block(readme, results_block(method))
    found[DOCS / "index.md"] = index_page()
    found[DOCS / "run.md"] = run_page()
    return found


def stale() -> list[Path]:
    """Generated pages that are missing or differ from :func:`expected`."""
    return [
        path
        for path, content in expected().items()
        if not path.is_file() or path.read_text(encoding="utf-8") != content
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 if a generated page is stale, without writing",
    )
    mode.add_argument(
        "--validate",
        nargs="*",
        metavar="FOLDER",
        help="validate the schema of results.json and the README markers of the given method "
        "or family folders (default: all), without writing, and exit with status 1 on a problem",
    )
    args = parser.parse_args(argv)
    folders, problems = method_folders(args.validate or [])
    for folder in folders:
        problems += validate(folder)
    for problem in problems:
        print(problem)
    if args.validate is not None:
        print(f"{len(folders)} method folder(s) validated, {len(problems)} problem(s)")
    if problems or args.validate is not None:
        return 1 if problems else 0
    if args.check:
        outdated = stale()
        for path in outdated:
            print(f"stale: {path.relative_to(REPO)} (run python -m tools.make_reproduction_pages)")
        return 1 if outdated else 0
    DOCS.mkdir(parents=True, exist_ok=True)
    for path, content in expected().items():
        changed = not path.is_file() or path.read_text(encoding="utf-8") != content
        path.write_text(content, encoding="utf-8")
        print(f"{'wrote' if changed else 'unchanged'} {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
