"""Draw the figures of the reproductions: measured headline values against reported ones.

Each entry of a ``reproductions/<family>/<method>/results.json`` whose headline has a reported
and a measured value is one mark at

    (measured - reported) / |reported| * 100

with the sign reversed where lower is better (``higher_is_better: false``). A positive value is
better than reported. A filled circle marks released weights, a ring retrained weights and a
diamond a method without weights. An entry without both values is not plotted.

Two figures are drawn, each in a light and a dark variant, 820 px wide at 2x (1640 px):

* ``resources/benchmark-{light,dark}.png``: one row per task family, a linear axis from -100 to
  +100. An entry outside the axis is drawn at the edge with an arrow and its value. Entries of
  a family that are closer than one mark are placed on a hexagonal grid: each moves along the
  axis by less than the radius of a mark.
* ``resources/reproductions-{light,dark}.png`` and the same files under ``docs/assets/``: one row
  per entry, grouped by family in the order of the reproduction pages and sorted by method name.

    python -m tools.render_reproduction_figure            # requires matplotlib and brotli
    python -m tools.render_reproduction_figure --compact  # the benchmark figure only
    python -m tools.render_reproduction_figure --list     # print the rows and write nothing
    python -m tools.render_reproduction_figure --check    # exit 1 if a picture is stale

Dependencies: ``pip install matplotlib brotli``, in addition to Pillow, NumPy and fontTools.
matplotlib 3.11 or later applies the kerning of the fonts. The text is set in Inter and
JetBrains Mono from ``docs/assets/fonts``. Static instances of the variable fonts are cut with
fontTools into a temporary folder, so the output is independent of the fonts installed on the
machine. The command exits with 1, after writing, if two texts overlap, a mark covers a text or
a text leaves the card.

Each picture stores the SHA-256 of its rows and texts in the PNG text chunk ``Data-SHA256``.
``--check`` compares that value with the results files and requires Pillow only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "reproductions"
FONTS = REPO / "docs" / "assets" / "fonts"
VARIANTS = ("light", "dark")
#: Kind of figure → variant → files that hold it.
TARGETS = {
    "full": {
        variant: (
            REPO / "resources" / f"reproductions-{variant}.png",
            REPO / "docs" / "assets" / f"reproductions-{variant}.png",
        )
        for variant in VARIANTS
    },
    "compact": {
        variant: (REPO / "resources" / f"benchmark-{variant}.png",) for variant in VARIANTS
    },
}


def _families() -> tuple[tuple[str, str], ...]:
    """Folder and title of each task family, from ``tools/make_reproduction_pages.py``."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools import make_reproduction_pages

    return tuple((family, title) for family, (title, _) in make_reproduction_pages.FAMILIES.items())


#: Task families in the order of the reproduction pages: folder and title.
FAMILIES = _families()

#: Value of ``weights`` of an entry → its words in the legend.
WEIGHTS = {"released": "released weights", "retrained": "retrained", "none": "no weights"}

TITLE = "Measured against reported"
SUBTITLE = (
    "Difference between the measured and the reported headline value of each entry, "
    "in % of the reported value."
)
COMPACT_TITLE = "Measured against reported"
COMPACT_SUBTITLE = (
    "Headline metric of each entry, one row per task family. "
    "The sign is reversed for metrics where lower is better."
)
WORSE = "\N{LEFTWARDS ARROW} worse than reported"
BETTER = "better than reported \N{RIGHTWARDS ARROW}"
AXIS = "Difference from reported, in % of the reported value"
OUTSIDE = "outside the axis, value shown"
CAPTION = (
    "The sign is reversed for metrics where lower is better. "
    "Entries without a reported or a measured value are not plotted."
)
#: Texts of each kind of figure. A change of a text makes the committed pictures stale.
TEXTS = {
    "full": (TITLE, SUBTITLE, WORSE, BETTER, AXIS, CAPTION, *WEIGHTS.values()),
    "compact": (COMPACT_TITLE, COMPACT_SUBTITLE, WORSE, BETTER, AXIS, OUTSIDE, *WEIGHTS.values()),
}
MINUS = "\N{MINUS SIGN}"
DIGEST = "Data-SHA256"  # PNG text chunk that holds :func:`digest`
#: Ends of the axis of the compact figure, in %.
LIMIT = 100.0

# ------------------------------------------------------------------------------ data


@dataclass(frozen=True)
class Entry:
    """Headline of one entry of a ``results.json``."""

    family: str
    folder: str
    method: str
    name: str
    weights: str
    setting: str  # benchmark setting of the headline: its label up to the first comma
    reported: float
    measured: float
    higher_is_better: bool

    @property
    def difference(self) -> float:
        """Measured against reported, in % of the reported value. Positive is better."""
        sign = 1.0 if self.higher_is_better else -1.0
        return sign * (self.measured - self.reported) / abs(self.reported) * 100.0


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def load(root: Path = ROOT) -> tuple[list[Entry], list[str]]:
    """Entries to plot, and ``<folder>: <entry>`` of each entry that is not plotted."""
    families = dict(FAMILIES)
    plotted: list[Entry] = []
    skipped: list[str] = []
    for path in sorted(root.glob("*/*/results.json")):
        where = path.relative_to(root.parent)
        data = json.loads(path.read_text(encoding="utf-8"))
        family = data["family"]
        if family not in families or path.parent.parent.name != family:
            raise SystemExit(f"{where}: family {family!r} is not a folder of FAMILIES")
        for entry in data["entries"]:
            head = entry.get("headline") or {}
            reported, measured = head.get("reported"), head.get("measured")
            if not (_number(reported) and _number(measured)):
                skipped.append(f"{path.parent.name}: {entry['name']}")
                continue
            if reported == 0:
                raise SystemExit(f"{where}: {entry['name']}: no % of a reported 0")
            if not isinstance(head.get("higher_is_better"), bool):
                raise SystemExit(f"{where}: {entry['name']}: headline.higher_is_better unset")
            if entry["weights"] not in WEIGHTS:
                raise SystemExit(f"{where}: {entry['name']}: weights {entry['weights']!r}")
            plotted.append(
                Entry(
                    family=family,
                    folder=path.parent.name,
                    method=data["method"],
                    name=entry["name"],
                    weights=entry["weights"],
                    setting=split_top(head.get("label") or "")[0],
                    reported=float(reported),
                    measured=float(measured),
                    higher_is_better=head["higher_is_better"],
                )
            )
    return plotted, skipped


# ---------------------------------------------------------------------------- labels


def split_top(text: str, separator: str = ", ") -> list[str]:
    """``text`` split at ``separator`` outside parentheses, each part stripped."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(text):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, i):
            parts.append(text[start:i])
            start = i = i + len(separator)
            continue
        i += 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()] or [""]


def _groups(text: str) -> list[tuple[int, int]]:
    """Start and end of each top-level parenthesized group of ``text``."""
    found, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char == "(":
            if depth == 0:
                start = i
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0:
                found.append((start, i + 1))
    return found


#: Characters of a parenthesized group that names a file, a checkpoint, an issue or a value.
_IDENTIFIER = re.compile(r"[_#=/.\d]")


def _plain(part: str) -> str:
    """``part`` without the parenthesized groups that name files, checkpoints or values."""
    for start, end in reversed(_groups(part)):
        if _IDENTIFIER.search(part[start + 1 : end - 1]):
            part = part[:start].rstrip() + part[end:]
    return part.strip()


def short_method(method: str) -> str:
    """Method name without a parenthesized part at its end:
    ``PCR (Generalizing-Grasp)`` gives ``PCR``; ``T(R,O) Grasp++`` stays."""
    groups = _groups(method)
    if groups and groups[-1][1] == len(method) and method[groups[-1][0] - 1] == " ":
        return method[: groups[-1][0]].strip()
    return method


def qualifiers(entries: list[Entry]) -> list[tuple[str, bool]]:
    """Words that tell apart the plotted entries of one method: the parts of their names that
    they do not share, then the benchmark setting of the headline where it differs. The flag
    is set where the name of the entry has no part equal to the method name and begins with
    it: those words name the entry by themselves (``GraRe on RNGNet``)."""
    method = entries[0].method
    core = short_method(method)
    names: list[list[str]] = []
    named: list[bool] = []
    for entry in entries:
        parts = []
        whole = not any(part in (method, core) for part in split_top(entry.name))
        whole = whole and split_top(entry.name)[0].startswith(core + " ")
        for part in split_top(entry.name):
            for prefix in (method, core):  # "GIGA (single view)" gives "single view"
                if part.startswith(prefix + " (") and part.endswith(")"):
                    part = part[len(prefix) + 2 : -1]
                    break
            if part in (method, core):
                continue
            part = _plain(part)
            if part and not ("_" in part and " " not in part):  # file name of a checkpoint
                parts.append(part)
        names.append(parts)
        named.append(whole)
    common = set.intersection(*(set(parts) for parts in names))
    names = [[part for part in parts if part not in common] for parts in names]
    words = [", ".join(parts) for parts in names]
    settings = [entry.setting for entry in entries]
    if len(set(settings)) > 1 and ("" in words or len(set(words)) < len(words)):
        names = [
            parts if setting in parts else [*parts, setting]
            for parts, setting in zip(names, settings)
        ]
        words = [", ".join(parts) for parts in names]
    if len(set(words)) < len(words):  # last resort: the folders
        words = [", ".join(filter(None, (word, e.folder))) for word, e in zip(words, entries)]
    return [(word, whole and word.startswith(core + " ")) for word, whole in zip(words, named)]


@dataclass(frozen=True)
class Row:
    """One row of the full figure: an entry and the three parts of its label."""

    entry: Entry
    name: str  # method without a parenthesized end, or the words that name the entry
    aside: str  # parenthesized end of the method name, or ""
    qualifier: str  # words that tell the entry from the other plotted entries of its method

    @property
    def label(self) -> str:
        words = " ".join(filter(None, (self.name, self.aside)))
        return f"{words} \N{MIDDLE DOT} {self.qualifier}" if self.qualifier else words


def rows_of(entries: list[Entry]) -> dict[str, list[Row]]:
    """Rows of each family with a plotted entry, in the order of :data:`FAMILIES`. In a family
    the rows are sorted by method name, and the entries of a method keep the order of its file."""
    found: dict[str, list[Row]] = {}
    for family, _ in FAMILIES:
        members = sorted(
            (entry for entry in entries if entry.family == family),
            key=lambda entry: (entry.method.casefold(), entry.folder),
        )
        rows: list[Row] = []
        for method in dict.fromkeys(entry.method for entry in members):
            group = [entry for entry in members if entry.method == method]
            words = qualifiers(group) if len(group) > 1 else [("", False)]
            core = short_method(method)
            for entry, (word, whole) in zip(group, words):
                if whole:
                    rows.append(Row(entry, word, "", ""))
                else:
                    rows.append(Row(entry, core, method[len(core) :].strip(), word))
        if rows:
            found[family] = rows
    return found


def digest(entries: list[Entry], kind: str = "full") -> str:
    """SHA-256 of the content of a figure: its texts and, in order, the rows it draws. The full
    figure has the family, label, weights and difference of each row. The compact figure has
    the title of each family with the weights and difference of each of its entries."""
    if kind == "full":
        rows: list[Any] = [
            [family, row.label, row.entry.weights, row.entry.difference]
            for family, members in rows_of(entries).items()
            for row in members
        ]
    else:
        rows = [
            [title, sorted([e.weights, e.difference] for e in entries if e.family == family)]
            for family, title in FAMILIES
        ]
    content = json.dumps([kind, TEXTS[kind], rows], ensure_ascii=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def stale(entries: list[Entry], kinds: tuple[str, ...] = ("full", "compact")) -> list[Path]:
    """Pictures that are missing or were drawn from other rows or texts."""
    from PIL import Image

    found = []
    for kind in kinds:
        want = digest(entries, kind)
        for path in (path for paths in TARGETS[kind].values() for path in paths):
            if not path.is_file():
                found.append(path)
                continue
            with Image.open(path) as image:
                if image.text.get(DIGEST) != want:
                    found.append(path)
    return found


def value_text(value: float) -> str:
    """``+1.5``, ``−0.2``, ``0.0``: one decimal and a minus sign."""
    if abs(value) < 0.05:
        return "0.0"
    return f"{value:+.1f}".replace("-", MINUS)


def tick_text(value: float) -> str:
    return "0" if value == 0 else f"{value:+g}".replace("-", MINUS)


def ticks(low: float, high: float, room: float) -> tuple[list[float], float, float]:
    """Round ticks at least :data:`TICK_SPACING` px apart over ``room`` px, and the ends of
    the axis: the multiples of half the step that enclose ``low``, ``high`` and zero."""
    low, high = min(low, 0.0), max(high, 0.0)
    if high - low < 1e-9:
        low, high = -1.0, 1.0
    for exponent in range(-3, 6):
        for mantissa in (1, 2, 2.5, 5):
            step = mantissa * 10.0**exponent
            half = step / 2
            start, end = half * math.floor(low / half), half * math.ceil(high / half)
            if step * room / (end - start) >= TICK_SPACING:
                first, last = math.ceil(start / step - 1e-9), math.floor(end / step + 1e-9)
                return [k * step for k in range(first, last + 1)], start, end
    raise ValueError(f"no tick step for {low} to {high}")


def wrap(words: str, room: float, width: Any, lines: int = 2) -> list[str]:
    """``words`` on at most ``lines`` lines no wider than ``room``, broken after spaces and
    hyphens so that the longest line is as short as possible. ``width`` measures a text."""
    pieces = re.findall(r"\S+?(?:-(?=\S)|\s+|$)", words)
    best: tuple[float, list[str]] | None = None

    def search(start: int, done: list[str]) -> None:
        nonlocal best
        rest = "".join(pieces[start:]).strip()
        if width(rest) <= room:
            longest = max(width(line) for line in [*done, rest])
            if best is None or (len(done) + 1, longest) < (len(best[1]), best[0]):
                best = (longest, [*done, rest])
        if len(done) + 1 >= lines:
            return
        for end in range(start + 1, len(pieces)):
            line = "".join(pieces[start:end]).strip()
            if width(line) > room:
                break
            search(end, [*done, line])

    search(0, [])
    if best is None:
        raise SystemExit(f"{words!r} does not fit on {lines} lines of {room:.0f} px")
    return best[1]


# ----------------------------------------------------------------------------- style


@dataclass(frozen=True)
class Theme:
    """Colors of one variant: the palette of the logo on the grays of the documentation site."""

    name: str
    card: str  # ground of the figure
    card_line: str  # outline of the card and of a box
    ink: str
    muted: str
    grid: str
    band: str  # ground of every other row, and of a box
    zero: str
    mark: str  # marks: the ink, so that the color of a mark states no result
    accent: str  # text set as code: the green of the logo

    def stem(self, ground: str) -> str:
        """Color of a stem on ``ground``: the color of the marks at 55 %, made opaque."""
        mark, under = _rgb(self.mark), _rgb(ground)
        return "#" + "".join(f"{round(0.55 * a + 0.45 * b):02x}" for a, b in zip(mark, under))

    def colors(self) -> list[str]:
        """Each color the figures fill a region or draw a line with, the card first."""
        flat = [self.card, self.card_line, self.ink, self.muted, self.grid]
        flat += [self.band, self.zero, self.mark, self.stem(self.card), self.stem(self.band)]
        return list(dict.fromkeys([*flat, self.accent]))


def _rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


LIGHT = Theme(
    name="light",
    card="#ffffff",
    card_line="#d0d7de",
    ink="#1f2328",
    muted="#59636e",
    grid="#e6eaef",
    band="#f6f8fa",
    zero="#59636e",
    mark="#1f2328",
    accent="#1a7f37",
)
DARK = Theme(
    name="dark",
    card="#0d1117",
    card_line="#3d444d",
    ink="#e6edf3",
    muted="#9198a1",
    grid="#262c36",
    band="#151b23",
    zero="#9198a1",
    mark="#e6edf3",
    accent="#3fb950",
)
THEMES = (LIGHT, DARK)

#: Design units are the CSS pixels of the README, where a picture is 820 px wide. The PNG has
#: two pixels for each. 128 dots per inch keep every size exact in binary.
WIDTH, SCALE, DPI = 820, 2, 128
PAD = 28  # margin inside the card
INDENT = 12  # rows under the name of their family
ROW = 17  # height of a row of the full figure
HEAD = 32  # height of the name of a family, with the space above it
MARK = 4.25  # radius of a mark of the full figure
STEM = 1  # width of the line from zero to a mark
TEXT = 12  # size of the text of the rows
TICK_SPACING = 56  # least distance between two ticks

#: Cuts of the fonts of ``docs/assets/fonts``: file and the values of its axes (Inter at
#: optical size 14, the text size).
CUTS = {
    "regular": ("Inter.var.woff2", (("opsz", 14), ("wght", 400))),
    "medium": ("Inter.var.woff2", (("opsz", 14), ("wght", 500))),
    "semibold": ("Inter.var.woff2", (("opsz", 14), ("wght", 600))),
    "mono": ("JetBrainsMono.var.woff2", (("wght", 400),)),
    "mono-medium": ("JetBrainsMono.var.woff2", (("wght", 500),)),
}


def points(px: float) -> float:
    """A length of the design in typographic points."""
    return px * SCALE * 72 / DPI


class Faces:
    """Static instances of the :data:`CUTS`, loaded with the font manager of matplotlib."""

    def __init__(self, folder: Path) -> None:
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer
        from matplotlib import font_manager

        self.paths: dict[str, Path] = {}
        for cut, (source, axes) in CUTS.items():
            font = instancer.instantiateVariableFont(TTFont(FONTS / source), dict(axes))
            font.flavor = None
            self.paths[cut] = folder / f"{cut}.ttf"
            font.save(self.paths[cut])
            font_manager.fontManager.addfont(str(self.paths[cut]))
        self._properties = font_manager.FontProperties

    def __call__(self, cut: str, size: float) -> Any:
        """Font properties of ``cut`` at ``size`` design pixels."""
        return self._properties(fname=str(self.paths[cut]), size=points(size))


# ---------------------------------------------------------------------------- canvas


class Canvas:
    """A figure whose data coordinates are design pixels, y downwards. It keeps the box of
    each text and mark, so that :meth:`overlaps` can check the layout."""

    def __init__(self, height: int, theme: Theme, faces: Faces) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.theme, self.faces, self.height = theme, faces, height
        size = (WIDTH * SCALE / DPI, height * SCALE / DPI)
        self.figure = Figure(figsize=size, dpi=DPI, facecolor="none")
        self.agg = FigureCanvasAgg(self.figure)
        self.axes = self.figure.add_axes((0, 0, 1, 1))
        self.axes.set_xlim(0, WIDTH)
        self.axes.set_ylim(height, 0)
        self.axes.set_axis_off()
        self.renderer = self.agg.get_renderer()
        self.texts: list[Any] = []
        self.marks: list[tuple[float, float, float, float]] = []
        self.frames: list[tuple[Any, tuple[float, float, float, float]]] = []

    def width(self, words: str, cut: str, size: float) -> float:
        """Advance of ``words`` in design pixels."""
        width, _, _ = self.renderer.get_text_width_height_descent(
            words, self.faces(cut, size), ismath=False
        )
        return width / SCALE

    def text(
        self,
        x: float,
        y: float,
        words: str,
        cut: str,
        size: float,
        color: str,
        align: str = "left",
        inside: tuple[float, float, float, float] | None = None,
    ) -> float:
        """Set ``words`` on the baseline ``y`` and return the x where they end. ``inside`` is
        a box ``(x0, y0, x1, y1)`` the text has to stay in."""
        artist = self.axes.text(
            x,
            y,
            words,
            fontproperties=self.faces(cut, size),
            color=color,
            ha=align,
            va="baseline",
            parse_math=False,
            zorder=6,
        )
        self.texts.append(artist)
        if inside is not None:
            self.frames.append((artist, inside))
        return x + self.width(words, cut, size) if align == "left" else x

    def line(
        self, xs: tuple[float, ...], ys: tuple[float, ...], color: str, px: float, z: int
    ) -> None:
        self.axes.plot(
            xs,
            ys,
            color=color,
            linewidth=points(px),
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=z,
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        color: str,
        radius: float,
        line: str | None = None,
        px: float = 1.0,
        z: int = 1,
    ) -> None:
        """A rounded box. With ``line`` it has an outline of ``px`` inside its bounds."""
        from matplotlib.patches import FancyBboxPatch

        inset = px / 2 if line else 0.0
        style = f"round,pad=0,rounding_size={max(radius - inset, 0.01)}"
        self.axes.add_patch(
            FancyBboxPatch(
                (x + inset, y + inset),
                w - 2 * inset,
                h - 2 * inset,
                boxstyle=style,
                facecolor=color,
                edgecolor=line or "none",
                linewidth=points(px) if line else 0,
                zorder=z,
            )
        )

    def polygon(self, corners: list[tuple[float, float]], color: str, z: int = 4) -> None:
        from matplotlib.patches import Polygon

        self.axes.add_patch(
            Polygon(corners, closed=True, facecolor=color, edgecolor="none", zorder=z)
        )

    def mark(self, x: float, y: float, weights: str, ground: str, radius: float = MARK) -> None:
        """Mark of ``weights``: a disc for released weights, a ring for retrained weights, a
        diamond of the same area for a method without weights. ``ground`` is the color under
        the mark, which fills the ring."""
        from matplotlib.patches import Circle, RegularPolygon

        color = self.theme.mark
        if weights == "released":
            shape = Circle((x, y), radius, facecolor=color, edgecolor="none")
        elif weights == "retrained":
            ring = 0.38 * radius
            shape = Circle(
                (x, y), radius - ring / 2, facecolor=ground, edgecolor=color, linewidth=points(ring)
            )
        else:
            shape = RegularPolygon(
                (x, y), numVertices=4, radius=radius * 1.25, facecolor=color, edgecolor="none"
            )
        shape.set_zorder(5)
        self.axes.add_patch(shape)
        self.marks.append((x - radius, y - radius, x + radius, y + radius))

    def card(self) -> None:
        self.rect(0, 0, WIDTH, self.height, self.theme.card, 12, self.theme.card_line, z=0)

    def overlaps(self) -> list[str]:
        """Each pair of texts whose boxes overlap, each mark on a text, each text off the card
        or outside the box it has to stay in."""
        boxes = []
        for artist in self.texts:
            box = artist.get_window_extent(self.renderer)  # PNG pixels, y upwards
            top, bottom = self.height - box.y1 / SCALE, self.height - box.y0 / SCALE
            boxes.append((artist.get_text(), box.x0 / SCALE, top, box.x1 / SCALE, bottom))
        frames = {id(artist): frame for artist, frame in self.frames}
        found = []
        for i, (words, x0, y0, x1, y1) in enumerate(boxes):
            if x0 < PAD / 2 or x1 > WIDTH - PAD / 2 or y0 < PAD / 2 or y1 > self.height - PAD / 2:
                found.append(f"off the card: {words!r}")
            frame = frames.get(id(self.texts[i]))
            if frame and (x0 < frame[0] or y0 < frame[1] or x1 > frame[2] or y1 > frame[3]):
                found.append(f"outside its box: {words!r}")
            for other, u0, v0, u1, v1 in boxes[i + 1 :]:
                if x0 < u1 and u0 < x1 and y0 < v1 and v0 < y1:
                    found.append(f"{words!r} overlaps {other!r}")
            for u0, v0, u1, v1 in self.marks:
                if x0 < u1 and u0 < x1 and y0 < v1 and v0 < y1:
                    found.append(f"a mark covers {words!r}")
        return found

    def png(self, text: dict[str, str]) -> bytes:
        """The picture as a PNG of 256 colors (:func:`palette_png`) with ``text``."""
        import numpy as np

        self.agg.draw()
        pixels = np.asarray(self.agg.buffer_rgba()).copy()
        return palette_png(pixels, self.theme.colors(), self.theme.card_line, text)


def palette_png(pixels: Any, exact: list[str], edge: str, text: dict[str, str]) -> bytes:
    """``pixels`` (height × width × RGBA) as a PNG of 256 colors, a third of the size of the
    full-color file. The palette holds the ``exact`` colors, the colors a median cut finds
    for the anti-aliased edges, and 16 levels of transparency in ``edge`` for the outside of
    the rounded corners of the card. Each pixel takes the nearest color of the palette, so a
    region filled with an exact color keeps it. ``text`` goes into the text chunks of the PNG."""
    import numpy as np
    from PIL import Image, PngImagePlugin

    rgb = np.ascontiguousarray(pixels[..., :3])
    alpha = pixels[..., 3]
    clear = alpha < 255
    rgb[clear] = _rgb(exact[0])
    colors = [_rgb(color) for color in exact]
    found = Image.fromarray(rgb).quantize(
        240 - len(colors), Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    table = (found.getpalette() or [])[: 3 * (240 - len(colors))]
    colors += [tuple(table[i : i + 3]) for i in range(0, len(table), 3)]
    colors = list(dict.fromkeys(colors))
    palette = np.array(colors, dtype=np.int32)
    packed = rgb.astype(np.uint32) @ np.array([1 << 16, 1 << 8, 1], dtype=np.uint32)
    unique, inverse = np.unique(packed.ravel(), return_inverse=True)
    channels = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], axis=1)
    nearest = np.empty(len(unique), dtype=np.uint8)
    for i in range(0, len(unique), 4096):
        block = channels[i : i + 4096].astype(np.int32)
        distance = ((block[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
        nearest[i : i + 4096] = distance.argmin(axis=1)
    index = nearest[inverse].reshape(alpha.shape)
    index[clear] = 240 + np.round(alpha[clear] / 17).astype(np.uint8)
    flat = [c for color in colors for c in color]
    flat += list(colors[0]) * (240 - len(colors)) + list(_rgb(edge)) * 16
    image = Image.fromarray(index, mode="P")
    image.putpalette(flat)
    transparency = bytes([255] * 240 + [level * 17 for level in range(16)])
    chunks = PngImagePlugin.PngInfo()
    for key, value in text.items():
        chunks.add_text(key, value)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, transparency=transparency, pnginfo=chunks)
    return buffer.getvalue()


# ----------------------------------------------------------------------- full figure


def label_runs(row: Row, theme: Theme) -> list[tuple[str, str, str]]:
    """Label of ``row`` as ``(words, cut, color)`` runs: the method in ink, the rest muted,
    with typographic apostrophes."""
    runs = [(row.name, "regular", theme.ink)]
    if row.aside:
        runs.append((" " + row.aside, "regular", theme.muted))
    if row.qualifier:
        runs.append((f" \N{MIDDLE DOT} {row.qualifier}", "regular", theme.muted))
    return [(words.replace("'", "\N{RIGHT SINGLE QUOTATION MARK}"), c, k) for words, c, k in runs]


def legend(canvas: Canvas, x: float, y: float, kinds: list[str], radius: float) -> float:
    """Legend of the marks of ``kinds`` on the baseline ``y``. Returns the x where it ends."""
    for kind in kinds:
        canvas.mark(x + radius, y - 4.25, kind, canvas.theme.card, radius)
        words = WEIGHTS[kind]
        x = canvas.text(x + 2 * radius + 6, y, words, "regular", TEXT, canvas.theme.ink) + 20
    return x


def draw(entries: list[Entry], theme: Theme, faces: Faces, kind: str) -> tuple[bytes, list[str]]:
    """Figure ``kind`` of ``entries`` in ``theme`` as PNG bytes, and the problems that
    :meth:`Canvas.overlaps` found in it."""
    import matplotlib

    with matplotlib.rc_context({"text.hinting": "no_hinting", "text.antialiased": True}):
        canvas = _full(entries, theme, faces) if kind == "full" else _compact(entries, theme, faces)
        return canvas.png({DIGEST: digest(entries, kind)}), canvas.overlaps()


def _full(entries: list[Entry], theme: Theme, faces: Faces) -> Canvas:
    families = dict(FAMILIES)
    rows = rows_of(entries)
    values = [entry.difference for entry in entries]
    kinds = [kind for kind in WEIGHTS if any(entry.weights == kind for entry in entries)]
    t = theme

    title_y = PAD + 19
    subtitle_y = title_y + 25
    legend_y = subtitle_y + 27
    cue_y = legend_y + 30
    tick_y = cue_y + 19
    top = tick_y + 9
    bottom = top + sum(HEAD + ROW * len(members) for members in rows.values()) + 8
    foot_tick_y = bottom + 17
    axis_y = foot_tick_y + 20
    caption_y = axis_y + 27
    canvas = Canvas(math.ceil(caption_y + PAD - 4), theme, faces)
    canvas.card()

    # columns: labels, plot, values
    label_x = PAD + INDENT
    label_w = max(
        sum(canvas.width(words, cut, TEXT) for words, cut, _ in label_runs(row, t))
        for members in rows.values()
        for row in members
    )
    value_right = WIDTH - PAD - 8
    value_w = max(canvas.width(value_text(v), "mono", TEXT - 0.5) for v in values)
    plot_x0 = label_x + label_w + 24
    plot_x1 = value_right - value_w - 24
    if plot_x1 - plot_x0 < 240:
        raise SystemExit(f"the labels leave {plot_x1 - plot_x0:.0f} px to the plot; shorten them")
    found, low, high = ticks(min(values), max(values), plot_x1 - plot_x0)

    def x_of(value: float) -> float:
        return plot_x0 + (value - low) / (high - low) * (plot_x1 - plot_x0)

    # head: title, definition, legend
    canvas.text(PAD, title_y, TITLE, "semibold", 20, t.ink)
    canvas.text(PAD, subtitle_y, SUBTITLE, "regular", TEXT, t.muted)
    legend(canvas, PAD, legend_y, kinds, MARK)

    # axis: the direction, the grid with its ticks above and below, the zero line
    zero = round(x_of(0.0))
    canvas.text(zero - 8, cue_y, WORSE, "regular", 11, t.muted, align="right")
    canvas.text(zero + 8, cue_y, BETTER, "regular", 11, t.muted)
    for value in found:
        x = round(x_of(value))
        if value != 0:
            canvas.line((x, x), (top, bottom), t.grid, 1, z=2)
        for y in (tick_y, foot_tick_y):
            canvas.text(x, y, tick_text(value), "regular", 11, t.muted, align="center")
    canvas.line((zero, zero), (top, bottom), t.zero, 1, z=3)
    canvas.text((plot_x0 + plot_x1) / 2, axis_y, AXIS, "regular", 11.5, t.muted, align="center")

    # rows: a band under every other one, the label, the stem and the mark, the value
    y = top
    for family, members in rows.items():
        canvas.text(PAD, y + HEAD - 11, families[family], "semibold", 13, t.ink)
        y += HEAD
        for i, row in enumerate(members):
            ground = t.band if i % 2 == 0 else t.card
            if ground == t.band:
                canvas.rect(PAD, y, WIDTH - 2 * PAD, ROW, t.band, radius=4)
            center, baseline = y + ROW / 2, y + ROW / 2 + 4.25
            x = label_x
            for words, cut, color in label_runs(row, t):
                x = canvas.text(x, baseline, words, cut, TEXT, color)
            x = x_of(row.entry.difference)
            if abs(x - zero) > MARK:
                canvas.line((zero, x), (center, center), t.stem(ground), STEM, z=4)
            canvas.mark(x, center, row.entry.weights, ground)
            text = value_text(row.entry.difference)
            canvas.text(value_right, baseline, text, "mono", TEXT - 0.5, t.ink, align="right")
            y += ROW

    canvas.text(PAD, caption_y, CAPTION, "regular", TEXT, t.muted)
    return canvas


# -------------------------------------------------------------------- compact figure

BAND = 52  # height of the row of a family
DOTS = (3.25, 3.0, 2.75, 2.5)  # radius of a mark: the first with which every row holds its marks
GAP = 0.75  # least distance between the rims of two marks
LABELS = 136  # room for the name of a family
EDGE = 15  # distance between two entries drawn at an end of the axis


def _honeycomb(xs: list[float], apart: float) -> list[tuple[float, float]]:
    """Places on a hexagonal grid for marks that are too close along the axis. The columns of
    the grid are ``apart * sqrt(3) / 2`` apart, each mark goes to the nearest column, and the
    marks of a column are stacked around the middle of the row. Of all positions of the grid
    along the axis, the one with the lowest stack and then the least movement is taken."""
    pitch = apart * math.sqrt(3) / 2
    best: tuple[tuple[float, int, float, int, int], list[tuple[float, float]]] | None = None
    for step in range(math.ceil(pitch / 0.125)):
        phase = step * 0.125
        columns: dict[int, list[int]] = {}
        for i, x in enumerate(xs):
            columns.setdefault(round((x - phase) / pitch), []).append(i)
        for start in (0, 1):  # neighboring columns are half a step apart across the axis
            places: dict[int, tuple[float, float]] = {}
            lifted, turn = 0, 1
            for k in sorted(columns):
                members = columns[k]
                lift = 0.0
                if (len(members) + 1) % 2 != (start + k) % 2:
                    lift, turn, lifted = turn * apart / 2, -turn, lifted + 1
                for j, i in enumerate(members):
                    offset = (j - (len(members) - 1) / 2) * apart + lift
                    places[i] = (phase + k * pitch, offset)
            high = max(y for _, y in places.values())
            low = min(y for _, y in places.values())
            found = [(places[i][0], places[i][1] - (high + low) / 2) for i in range(len(xs))]
            moved = sum((place[0] - x) ** 2 for place, x in zip(found, xs))
            cost = (round((high - low) / 2, 6), lifted, round(moved, 6), step, start)
            if best is None or cost < best[0]:
                best = (cost, found)
    assert best is not None
    return best[1]


def swarm(xs: list[float], apart: float) -> list[tuple[float, float]]:
    """A place ``(x, offset across the axis)`` for each position ``xs`` along the axis, so that
    no two marks are closer than ``apart``. A mark keeps its position and lies on the axis
    unless another mark is closer than ``apart``. Marks that are too close share a hexagonal
    grid (:func:`_honeycomb`) and move along the axis by at most half the distance between
    two columns of that grid, which is less than the radius of a mark."""
    places = [(x, 0.0) for x in xs]
    groups = [[i] for i in sorted(range(len(xs)), key=lambda i: (xs[i], i))]
    while True:
        for group in groups:
            if len(group) > 1:
                found = _honeycomb([xs[i] for i in group], apart)
                for i, place in zip(group, found):
                    places[i] = place
        clash = next(
            (
                (a, b)
                for a in range(len(groups))
                for b in range(a + 1, len(groups))
                if any(
                    math.dist(places[i], places[j]) < apart - 1e-6
                    for i in groups[a]
                    for j in groups[b]
                )
            ),
            None,
        )
        if clash is None:
            return places
        a, b = clash
        groups[a] = sorted(groups[a] + groups.pop(b), key=lambda i: (xs[i], i))


def _compact(entries: list[Entry], theme: Theme, faces: Faces) -> Canvas:
    t = theme
    kinds = [kind for kind in WEIGHTS if any(entry.weights == kind for entry in entries)]
    beyond = any(abs(entry.difference) > LIMIT for entry in entries)

    title_y = PAD + 19
    subtitle_y = title_y + 25
    top = subtitle_y + 19
    bottom = top + BAND * len(FAMILIES)
    tick_y = bottom + 17
    axis_y = tick_y + 21
    canvas = Canvas(math.ceil(axis_y + PAD - 6), theme, faces)
    canvas.card()

    plot_x0 = PAD + LABELS + 22
    plot_x1 = WIDTH - PAD - 16

    def x_of(value: float) -> float:
        return plot_x0 + (value + LIMIT) / (2 * LIMIT) * (plot_x1 - plot_x0)

    # places of the marks: the largest radius with which every row holds its marks
    inside = [
        [e for e in entries if e.family == family and abs(e.difference) <= LIMIT]
        for family, _ in FAMILIES
    ]
    for dot in DOTS:
        swarms = [swarm([x_of(e.difference) for e in row], 2 * dot + GAP) for row in inside]
        if all(abs(y) <= BAND / 2 - dot - 3 for places in swarms for _, y in places):
            break
    else:
        raise SystemExit("a family has more entries at one value than a row can hold")

    # head: title and legend on one line, then the definition
    canvas.text(PAD, title_y, COMPACT_TITLE, "semibold", 20, t.ink)
    canvas.text(PAD, subtitle_y, COMPACT_SUBTITLE, "regular", TEXT, t.muted)
    items = [(kind, WEIGHTS[kind]) for kind in kinds] + ([("", OUTSIDE)] if beyond else [])
    x = (
        WIDTH
        - PAD
        - sum(2 * dot + 6 + canvas.width(words, "regular", TEXT) for _, words in items)
        - 18 * (len(items) - 1)
    )
    for kind, words in items:
        y = title_y - 4.25
        if kind:
            canvas.mark(x + dot, y, kind, t.card, dot)
        else:
            canvas.polygon([(x, y), (x + 2 * dot, y - 4), (x + 2 * dot, y + 4)], t.mark)
        x = canvas.text(x + 2 * dot + 6, title_y, words, "regular", TEXT, t.ink) + 18

    # axis: the grid, the zero line, the ticks, the direction and the title
    zero = round(x_of(0.0))
    for value in (-100.0, -50.0, 0.0, 50.0, 100.0):
        x = round(x_of(value))
        canvas.line((x, x), (top, bottom), t.zero if value == 0 else t.grid, 1, z=3)
        canvas.text(x, tick_y, tick_text(value), "regular", 11, t.muted, align="center")
    canvas.text(plot_x0, axis_y, WORSE, "regular", 11, t.muted)
    canvas.text(plot_x1, axis_y, BETTER, "regular", 11, t.muted, align="right")
    canvas.text(zero, axis_y, AXIS, "regular", 11.5, t.muted, align="center")

    # rows: a line between two families, the name, the marks
    for index, (family, title) in enumerate(FAMILIES):
        y = top + index * BAND
        center = y + BAND / 2
        canvas.line((PAD, WIDTH - PAD), (y, y), t.grid, 1, z=2)
        lines = wrap(title, LABELS, lambda words: canvas.width(words, "medium", 12.5))
        first = center + 4.5 - (len(lines) - 1) * 8
        for i, words in enumerate(lines):
            canvas.text(PAD, first + i * 16, words, "medium", 12.5, t.ink)
        for entry, (x, offset) in zip(inside[index], swarms[index]):
            canvas.mark(x, center + offset, entry.weights, t.card, dot)
        for low in (True, False):
            past = sorted(
                (e for e in entries if e.family == family and abs(e.difference) > LIMIT),
                key=lambda e: e.difference,
            )
            past = [e for e in past if (e.difference < 0) == low]
            x = plot_x0 if low else plot_x1
            side = -1 if low else 1
            for i, entry in enumerate(past):
                at = center + (i - (len(past) - 1) / 2) * EDGE
                canvas.mark(x, at, entry.weights, t.card, dot)
                tip = x + side * (dot + 9)
                canvas.polygon(
                    [(tip, at), (tip - side * 6, at - 4), (tip - side * 6, at + 4)], t.mark
                )
                canvas.text(
                    x - side * (dot + 6),
                    at + 4,
                    value_text(entry.difference),
                    "mono",
                    11,
                    t.ink,
                    align="left" if low else "right",
                )
    canvas.line((PAD, WIDTH - PAD), (bottom, bottom), t.grid, 1, z=2)
    return canvas


# ------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print the rows and write nothing")
    parser.add_argument("--check", action="store_true", help="exit 1 if a picture is stale")
    parser.add_argument("--compact", action="store_true", help="draw the benchmark figure only")
    args = parser.parse_args(argv)
    kinds = ("compact",) if args.compact else ("full", "compact")
    entries, skipped = load()
    if args.check:
        found = stale(entries, kinds)
        for path in found:
            print(
                f"stale: {path.relative_to(REPO)}; run `python -m tools.render_reproduction_figure`"
            )
        return 1 if found else 0
    if args.list:
        families = dict(FAMILIES)
        for family, members in rows_of(entries).items():
            print(families[family])
            for row in members:
                entry = row.entry
                print(
                    f"  {value_text(entry.difference):>7}  {row.label}  [{entry.weights}; "
                    f"reported {entry.reported:g}, measured {entry.measured:g}]"
                )
        print("not plotted:")
        for name in skipped:
            print(f"  {name}")
        return 0
    missing = [name for name in ("matplotlib", "brotli") if importlib.util.find_spec(name) is None]
    if missing:
        print(
            f"not installed: {', '.join(missing)} (pip install matplotlib brotli)", file=sys.stderr
        )
        return 2
    problems = []
    with tempfile.TemporaryDirectory() as folder:
        faces = Faces(Path(folder))
        for kind in kinds:
            for theme in THEMES:
                png, found = draw(entries, theme, faces, kind)
                problems += [f"{kind}, {theme.name}: {problem}" for problem in found]
                for target in TARGETS[kind][theme.name]:
                    target.write_bytes(png)
                    print(f"wrote {target.relative_to(REPO)} ({len(png) // 1024} KB)")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
