"""Draw the overview figure of the README: the library and the reproductions.

The left column shows the library: the datasets, the stages of a detector, the commands for
training, evaluation and inference, and the methods of the model zoo. The right column shows
the reproductions: one tile per task family with its benchmarks. Both columns share one grid
of rows.

    python -m tools.make_overview_figure            # requires matplotlib and brotli
    python -m tools.make_overview_figure --list     # print the content and write nothing
    python -m tools.make_overview_figure --check    # exit 1 if a picture is stale

writes ``resources/overview-{light,dark}.png``, 820 px wide at 2x (1640 px). The content is read
from the repository:

* datasets: the titles of the dataset classes of the package (``grasppanda.registry.DATASETS``);
* stages and methods: the slots of the seed-based skeleton and the ported methods
  (``tools/docs_chips.py``);
* commands: the subcommands of ``grasppanda`` (``grasppanda.cli.main.build_parser``);
* task families and benchmarks: ``FAMILIES`` and ``BENCHMARKS`` of
  ``tools/make_reproduction_pages.py``. A benchmark is drawn if the ``benchmark`` text of an
  entry of a ``results.json`` of the family contains it.

Dependencies: ``pip install matplotlib brotli``, in addition to Pillow, NumPy and fontTools.
matplotlib 3.11 or later applies the kerning of the fonts. Fonts, colors and the PNG writer are
those of ``tools/render_reproduction_figure.py``. The command exits with 1, after writing, if
two texts overlap or a text leaves its tile.

Each picture stores the SHA-256 of its content in the PNG text chunk ``Data-SHA256``.
``--check`` compares that value with the repository and requires Pillow only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import render_reproduction_figure as figure  # noqa: E402

TARGETS = {variant: REPO / "resources" / f"overview-{variant}.png" for variant in figure.VARIANTS}

LIBRARY = ("Library", "6-DoF grasp detection in clutter", "grasppanda/")
REPRODUCTIONS = (
    "Reproductions",
    "Published methods by task family and benchmark",
    "reproductions/",
)
DATASETS, STAGES, ZOO = "Datasets", "Detector stages", "Model zoo"
#: Title of a box and the subcommand of ``grasppanda`` it names.
COMMANDS = (("Training", "train"), ("Evaluation", "test"), ("Inference", "demo"))
#: ``name`` of the dataset classes in the order they are drawn. Other datasets follow by title.
DATASET_ORDER = ("graspnet1b", "graspclutter6d")
#: Texts of the figure that are not read from the repository.
TEXTS = (*LIBRARY, *REPRODUCTIONS, DATASETS, STAGES, ZOO, *(title for title, _ in COMMANDS))

# ------------------------------------------------------------------------------ data


@dataclass(frozen=True)
class Content:
    """Content of the figure, read from the repository."""

    datasets: tuple[str, ...]
    skeleton: str  # name of the detector structure the stages belong to
    stages: tuple[str, ...]
    commands: tuple[tuple[str, str], ...]  # title of the box, command line
    methods: tuple[str, ...]
    families: tuple[tuple[str, tuple[str, ...]], ...]  # title, benchmarks


def _datasets() -> tuple[str, ...]:
    from grasppanda.registry import DATASETS as registry

    found = [registry.get(name) for name in registry.names()]
    found = [dataset for dataset in found if dataset.__module__.startswith("grasppanda.")]
    rank = {name: index for index, name in enumerate(DATASET_ORDER)}
    found.sort(key=lambda dataset: (rank.get(dataset.name, len(rank)), dataset.title))
    return tuple(dataset.title for dataset in found)


def _commands() -> tuple[tuple[str, str], ...]:
    from grasppanda.cli.main import build_parser

    parser = build_parser()
    known = {name for action in parser._subparsers._group_actions for name in action.choices}
    missing = [command for _, command in COMMANDS if command not in known]
    if missing:
        raise SystemExit(f"grasppanda has no command {', '.join(missing)}")
    return tuple((title, f"{parser.prog} {command}") for title, command in COMMANDS)


def _families() -> tuple[tuple[str, tuple[str, ...]], ...]:
    from tools import make_reproduction_pages as pages

    found = []
    for family, (title, _) in pages.FAMILIES.items():
        texts = " ".join(
            entry["benchmark"]
            for path in sorted((REPO / "reproductions" / family).glob("*/results.json"))
            for entry in json.loads(path.read_text(encoding="utf-8"))["entries"]
        )
        missing = [name for name in pages.BENCHMARKS[family] if name not in texts]
        if missing:
            raise SystemExit(f"reproductions/{family}: no entry names {', '.join(missing)}")
        found.append((title, tuple(pages.BENCHMARKS[family])))
    return tuple(found)


def content() -> Content:
    """Read the content of the figure from the repository."""
    from tools import docs_chips

    stages = tuple(
        docs_chips.SLOT_TITLES[slot]
        for slot in docs_chips.SLOT_ORDER
        if slot not in ("recipe", "loss") and docs_chips.scope(slot) == "seed-based"
    )
    for folder in (LIBRARY[2], REPRODUCTIONS[2]):
        if not (REPO / folder).is_dir():
            raise SystemExit(f"{folder} is not a folder of the repository")
    return Content(
        datasets=_datasets(),
        skeleton=docs_chips.FAMILY_NAMES["seed-based"],
        stages=stages,
        commands=_commands(),
        methods=tuple(info.name for info in docs_chips.methods()),
        families=_families(),
    )


def digest(found: Content) -> str:
    """SHA-256 of the texts and the content of the figure."""
    data = json.dumps([TEXTS, asdict(found)], ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def stale(found: Content | None = None) -> list[Path]:
    """Pictures that are missing or were drawn from other content."""
    from PIL import Image

    want = digest(found or content())
    old = []
    for path in TARGETS.values():
        if not path.is_file():
            old.append(path)
            continue
        with Image.open(path) as image:
            if image.text.get(figure.DIGEST) != want:
                old.append(path)
    return old


def _series(items: list[str]) -> str:
    """``a, b and c``."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def alt_text(found: Content | None = None) -> str:
    """The figure in words, for the ``alt`` attribute of the pages that show it."""
    found = found or content()
    stages = _series([stage.lower() for stage in found.stages])
    commands = _series([title.lower() for title, _ in found.commands])
    families = ", ".join(title[0].lower() + title[1:] for title, _ in found.families)
    return (
        f"Structure of GraspPanda in two columns. The library column lists the datasets "
        f"{_series(list(found.datasets))}, the detector stages {stages}, the commands for "
        f"{commands}, and the model zoo. The reproductions column lists the task families "
        f"with their benchmarks: {families}."
    )


# ---------------------------------------------------------------------------- layout

WIDTH, PAD = figure.WIDTH, figure.PAD
GUTTER = 28  # between the two columns
COLUMN = (WIDTH - 2 * PAD - GUTTER) // 2
HEAD = 52  # from the top margin to the first tile of a column
RADIUS = 8
GAP = 6  # between two tiles
INSET = 14  # from the edge of a tile to its content
TITLE, LINE = 17, 15  # from the title of a tile to its first line, and between two lines
EDGE = 7  # least distance from the text of a tile to its top and bottom
STAGES_ROWS = 2  # rows of the grid that the tile of the stages takes
STAGE = 52  # widest line of the name of a stage


def spread(items: list[str], room: float, width: Callable[[str], float]) -> list[str]:
    """``items`` joined by commas on the fewest lines no wider than ``room``. With more than
    one line, the breaks that make the longest line shortest are taken."""
    words = [f"{item}," for item in items[:-1]] + items[-1:]

    def line(start: int, end: int) -> str:
        return " ".join(words[start:end])

    for count in range(1, len(words) + 1):
        best: dict[tuple[int, int], tuple[float, list[int]]] = {}
        for end in range(1, len(words) + 1):
            if width(line(0, end)) <= room:
                best[(end, 1)] = (width(line(0, end)), [])
        for lines in range(2, count + 1):
            for end in range(lines, len(words) + 1):
                for start in range(lines - 1, end):
                    if (start, lines - 1) not in best or width(line(start, end)) > room:
                        continue
                    longest = max(best[(start, lines - 1)][0], width(line(start, end)))
                    if (end, lines) not in best or longest < best[(end, lines)][0]:
                        best[(end, lines)] = (longest, [*best[(start, lines - 1)][1], start])
        if (len(words), count) in best:
            breaks = [0, *best[(len(words), count)][1], len(words)]
            return [line(a, b) for a, b in itertools.pairwise(breaks)]
    raise SystemExit(f"{items[0]!r} does not fit in {room:.0f} px")


@dataclass(frozen=True)
class Tile:
    """One tile: its title, the lines under it and the rows of the grid it takes."""

    title: str
    lines: tuple[str, ...] = ()
    code: bool = False  # the lines are a command
    cells: tuple[str, ...] = ()  # a row of components under the title
    rows: int = 1


def draw(found: Content, theme: figure.Theme, faces: figure.Faces) -> tuple[bytes, list[str]]:
    """The figure of ``found`` in ``theme`` as PNG bytes, and the problems of its layout."""
    import matplotlib

    with matplotlib.rc_context({"text.hinting": "no_hinting", "text.antialiased": True}):
        canvas = _draw(found, theme, faces)
        return canvas.png({figure.DIGEST: digest(found)}), canvas.overlaps()


def _draw(found: Content, theme: figure.Theme, faces: figure.Faces) -> figure.Canvas:
    t = theme
    probe = figure.Canvas(100, theme, faces)  # measures text before the height is known
    room = COLUMN - 2 * INSET

    def lines(items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(spread(list(items), room, lambda words: probe.width(words, "regular", 11)))

    # the two columns share one grid of rows: a tile takes one row, the stages take the rows
    # that the other tiles of the library leave, and at least two
    families = [Tile(title, lines(benchmarks)) for title, benchmarks in found.families]
    library = [
        Tile(DATASETS, lines(found.datasets)),
        *(Tile(title, (command,), code=True) for title, command in found.commands),
        Tile(ZOO, lines(found.methods)),
    ]
    spare = max(STAGES_ROWS, len(families) - len(library))
    library.insert(1, Tile(STAGES, (found.skeleton,), cells=found.stages, rows=spare))
    columns = (library, families)
    rows = sum(tile.rows for tile in library)
    tallest = max(len(tile.lines) for column in columns for tile in column)
    row = 9 + TITLE + LINE * (tallest - 1) + 3 + 2 * EDGE  # cap height, lines, descender
    inner = rows * row + (rows - 1) * GAP
    top = PAD + HEAD
    canvas = figure.Canvas(math.ceil(top + inner + PAD), theme, faces)
    canvas.card()

    def head(x: float, title: str, words: str, path: str) -> None:
        canvas.text(x, PAD + 15, title, "semibold", 17, t.ink)
        canvas.text(x + COLUMN, PAD + 15, path, "mono", 11, t.muted, "right")
        canvas.text(x, PAD + 35, words, "regular", 12, t.muted)

    def stages(x: float, y: float, w: float, h: float, cells: tuple[str, ...]) -> None:
        """A bar with the stages in the order of the data, an arrow between two stages. The
        distance between two stages is the same along the bar."""

        def measure(part: str) -> float:
            return probe.width(part, "medium", 11)

        canvas.rect(x, y, w, h, t.card, RADIUS - 2, t.card_line, z=2)
        parts = [
            figure.wrap(words, max(STAGE, *map(measure, words.split())), measure) for words in cells
        ]
        widths = [max(measure(part) for part in lines) for lines in parts]
        between = (w - 2 * INSET - sum(widths)) / (len(cells) - 1)
        if between < 14:
            raise SystemExit(f"the stages leave {between:.0f} px between two of them")
        middle = y + h / 2
        at = x + INSET
        for i, (lines, wide) in enumerate(zip(parts, widths)):
            if i:
                tip = at - between / 2 + 2
                canvas.line(
                    (tip - 4, tip, tip - 4), (middle - 4, middle, middle + 4), t.muted, 1.2, 4
                )
            first = middle + 4 - (len(lines) - 1) * 7.5
            for j, part in enumerate(lines):
                canvas.text(at + wide / 2, first + j * 15, part, "medium", 11, t.ink, "center")
            at += wide + between

    for x, heading, column in zip((PAD, PAD + COLUMN + GUTTER), (LIBRARY, REPRODUCTIONS), columns):
        head(x, *heading)
        y = float(top)
        used = sum(tile.rows for tile in column)
        for index, tile in enumerate(column):
            h = tile.rows * row + (tile.rows - 1) * GAP
            if used < rows:  # fewer tiles than rows: the tiles share the height of the column
                bottom = top + round((inner + GAP) * (index + 1) / len(column)) - GAP
                h = bottom - y
            canvas.rect(x, y, COLUMN, h, t.band, RADIUS, t.card_line, z=1)
            frame = (x + INSET - 2, y + 2, x + COLUMN - INSET + 2, y + h - 2)
            if tile.cells:
                first = y + INSET + 9
                canvas.text(x + INSET, first, tile.title, "semibold", 12.5, t.ink, inside=frame)
                for i, words in enumerate(tile.lines):
                    at = first + TITLE + i * LINE
                    canvas.text(x + INSET, at, words, "regular", 11, t.muted, inside=frame)
                bar = first + TITLE + LINE * (len(tile.lines) - 1) + 3 + 10
                stages(x + INSET, bar, room, y + h - INSET - bar, tile.cells)
            else:
                block = 9 + TITLE + LINE * (len(tile.lines) - 1) + 3
                first = y + (h - block) / 2 + 9
                canvas.text(x + INSET, first, tile.title, "semibold", 12.5, t.ink, inside=frame)
                for i, words in enumerate(tile.lines):
                    at = first + TITLE + i * LINE
                    cut, size, color = (
                        ("mono", 10.5, t.accent) if tile.code else ("regular", 11, t.muted)
                    )
                    canvas.text(x + INSET, at, words, cut, size, color, inside=frame)
            y += h + GAP
    return canvas


# ------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print the content and write nothing")
    parser.add_argument("--check", action="store_true", help="exit 1 if a picture is stale")
    args = parser.parse_args(argv)
    found = content()
    if args.check:
        old = stale(found)
        for path in old:
            print(f"stale: {path.relative_to(REPO)}; run `python -m tools.make_overview_figure`")
        return 1 if old else 0
    if args.list:
        print(f"datasets: {', '.join(found.datasets)}")
        print(f"stages ({found.skeleton}): {', '.join(found.stages)}")
        print(f"commands: {', '.join(command for _, command in found.commands)}")
        print(f"methods: {', '.join(found.methods)}")
        for title, benchmarks in found.families:
            print(f"{title}: {', '.join(benchmarks)}")
        print(f"alt: {alt_text(found)}")
        return 0
    missing = [name for name in ("matplotlib", "brotli") if importlib.util.find_spec(name) is None]
    if missing:
        print(
            f"not installed: {', '.join(missing)} (pip install matplotlib brotli)", file=sys.stderr
        )
        return 2
    problems = []
    with tempfile.TemporaryDirectory() as folder:
        faces = figure.Faces(Path(folder))
        for theme in figure.THEMES:
            png, issues = draw(found, theme, faces)
            problems += [f"{theme.name}: {issue}" for issue in issues]
            TARGETS[theme.name].write_bytes(png)
            print(f"wrote {TARGETS[theme.name].relative_to(REPO)} ({len(png) // 1024} KB)")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
