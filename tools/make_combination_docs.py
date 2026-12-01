"""Generate the pages of the component combinations from the presets and the measured grid.

* ``docs/advanced_guides/measured_combinations.md`` (*Measured combinations*) from
  ``docs/advanced_guides/measured_combinations.json``, the records of ``tools/probe_grid.py``:
  the protocol of a probe, the results per slot and method at each level, and per option the
  methods under which it reached each level, with the reasons of
  :mod:`grasppanda.combine.reach` (the words of the explorer and of
  ``grasppanda compose --list``). A method without a record is named as undecided.
* ``docs/evidence/index.md`` (*Component combinations*): the verification levels and the
  result values of each level, from :mod:`grasppanda.combine`.
* ``docs/slots/index.md`` (*Components*): the slots, their scope and their option counts.
* ``configs/experimental/*.yaml``: written by ``grasppanda compose`` from the command in their
  header.

Usage::

    python -m tools.make_combination_docs           # rewrite
    python -m tools.make_combination_docs --check   # exit 1 and name the stale files

``tests/unit/test_combine_grid.py`` runs the check.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from grasppanda.combine import options as option_lists
from grasppanda.combine.compose import recompose
from grasppanda.combine.grid import (
    FAMILIES,
    LOSS_NOT_PROBED,
    METHODS,
    STAGE_SLOTS,
    Cell,
    cells,
    loss_terms,
    needs_an_option,
    stage_variants,
)
from grasppanda.combine.levels import (
    BELOW_REFERENCE,
    LEVELS,
    NO,
    UNDECIDED,
    YES,
    CellLevels,
    OptionClass,
    refusal_kind,
)
from grasppanda.combine.presets import LOSS_SLOT, POST_SLOT, presets
from grasppanda.combine.probe import JUDGE, TREND_FLAGS
from grasppanda.combine.reach import UNDECIDED_WORDS
from grasppanda.combine.recipes import recipes

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "docs" / "advanced_guides" / "measured_combinations.json"
PAGE = REPO / "docs" / "advanced_guides" / "measured_combinations.md"
EXPERIMENTAL = REPO / "configs" / "experimental"
SLOTS_INDEX = REPO / "docs" / "slots" / "index.md"

#: Verdicts of a probe that ran and has numbers: built, trained and predicted.
WORKS = ("runs", "runs-empty", "runs-unstable")
VERDICT_ORDER = ("runs", "runs-empty", "runs-unstable", "refused", "fails")
SLOT_TITLES = {
    "backbone": "Scene encoders",
    "proposal": "Seed proposals",
    "view": "View stages",
    "assigner": "Assigners",
    "grouper": "Groupers",
    "head": "Head bundles",
}
GROUP_TITLES = {
    "reference": "the method configs",
    "encoder": "one scene encoder replaced",
    "stage": "one other stage replaced",
    "stage-set": "sets of stages",
    "family": "the method configs of other detector families",
    "family-slot": "one component of another detector family replaced",
    "post": "one post-processing step as the variant `post`",
    "loss": "one loss of one stage replaced",
    "recipe": "one recipe preset applied (optimizer, schedule, hooks, augmentation)",
    "cross": "options of several slots replaced together",
}


@lru_cache(maxsize=1)
def _grid() -> tuple[Cell, ...]:
    return tuple(cells())


def _runner() -> Any:
    """``tools/probe_grid.py``: the fields of a record are defined there, once."""
    name = "probe_grid"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def grid(group: str | None = None) -> list[Cell]:
    """The cells of the grid (of one group), enumerated once per process."""
    return [cell for cell in _grid() if group is None or cell.group == group]


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows]
    return lines


def _indent(lines: list[str]) -> list[str]:
    return [f"    {line}".rstrip() for line in lines]


def _first_sentence(message: str) -> str:
    match = re.match(r"(.+?[.;])(?:\s|$)", message)
    return (match.group(1) if match else message).rstrip(";").rstrip(".") + "."


def measured() -> dict[str, Any]:
    return json.loads(DATA.read_text(encoding="utf-8"))


class Records:
    """The cells of the measured file, by id; a shared probe is looked up at its owner."""

    def __init__(self, records: Iterable[dict[str, Any]]) -> None:
        self.by_id = {record["id"]: record for record in records}
        self.measured = option_lists.Measured({"cells": list(self.by_id.values())})

    def get(self, cell_id: str) -> dict[str, Any] | None:
        return self.by_id.get(cell_id)

    def probed(self, record: dict[str, Any]) -> dict[str, Any]:
        """The record that holds the numbers of ``record``: itself, or the cell it names."""
        return self.by_id.get(record.get("probed_as", ""), record)

    def levels(self, record: dict[str, Any]) -> CellLevels:
        """The four levels of a cell (grasppanda.combine.levels)."""
        return self.measured.levels(record)

    def classes(self, slot: str, name: str) -> dict[str, OptionClass]:
        """Level → the class of an option (a loss preset for ``slot == "loss"``)."""
        return option_lists.classes(slot, name, self.measured)

    def own(self, record: dict[str, Any] | None) -> bool:
        """Whether a cell is the method's own configuration: the config as shipped."""
        if record is None or not record.get("config_hash"):
            return False
        reference = self.by_id.get(f"reference/{record['method']}")
        return reference is not None and record["config_hash"] == reference.get("config_hash")


# ------------------------------------------------------------------------ cell texts


def reason(record: dict[str, Any]) -> str:
    """Why a cell was refused or failed, as one line."""
    if record["verdict"] == "refused":
        return " ".join(_first_sentence(message) for message in record.get("refusal", []))
    failure = record.get("failure") or {}
    where = failure.get("phase", "?")
    if failure.get("component"):
        where += f", in the {failure['component']}"
    return f"at {where}: {failure.get('error', '')}: {_first_sentence(failure.get('message', ''))}"


class Notes:
    """Numbered reasons below a table; the same reason gets the same number."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def number(self, text: str) -> int:
        if text not in self.items:
            self.items.append(text)
        return self.items.index(text) + 1

    def lines(self) -> list[str]:
        return [f"{index}. {text}" for index, text in enumerate(self.items, start=1)]


#: The mark of a verdict in a table cell.
MARKS = {"runs": "✓", "runs-empty": "∅", "runs-unstable": "≈"}


def no_grasp(record: dict[str, Any]) -> bool:
    """Whether a probe predicted no grasp on any of its frames."""
    grasps = record.get("grasps_per_frame") or []
    return bool(grasps) and not any(grasps)


def grey(text: str) -> str:
    """A cell of a probe that predicted no grasp: greyed on the page (extra.css)."""
    return f'<span class="gp-nograsp">{text}</span>'


def fall_text(record: dict[str, Any]) -> str:
    """The fall of every loss term of a record of judge 2, in a few words; empty for one
    of the first judge, which has no trend."""
    trend = record.get("trend") or {}
    falls = [
        values[2]
        for term, values in trend.items()
        if term.startswith("loss/") and values[2] is not None
    ]
    if record.get("judge", 1) < JUDGE or not falls:
        return ""
    low, high = min(falls), max(falls)
    return (
        f"fall {low * 100:.0f} to {high * 100:.0f} %" if low != high else f"fall {low * 100:.0f} %"
    )


def _level_notes(levels: CellLevels, notes: Notes) -> list[str]:
    """``learns ✗ (n)`` for every level a probed cell did not reach, with the reason below."""
    return [
        f"{level} ✗ ({notes.number(f'{level}: ' + '; '.join(levels.why[level]))})"
        for level in ("learns", "predicts")
        if levels.states.get(level) == NO and levels.why.get(level)
    ]


def verdict_text(
    record: dict[str, Any] | None, own: bool, notes: Notes, records: Records | None = None
) -> str:
    """One table cell: what was measured for this component under this method; for a
    probe, the grasps per frame and (judge 2) the fall of the loss terms below the mark.
    A probe that predicted no grasp is greyed."""
    if record is None:
        return "not probed"
    verdict = record["verdict"]
    adapter = f" in `{record['adapter']}`" if record.get("adapter") else ""
    fitted = "†" if any("_channels" in item for item in record.get("fitted", [])) else ""
    if verdict in MARKS:
        text = MARKS[verdict] + (" own" if own else f"{adapter}{fitted}")
        if verdict == "runs-unstable":
            text += f" ({notes.number(record.get('unstable', ''))})"
        if records is None:
            return text
        numbers = records.probed(record)
        grasps = numbers.get("grasps_per_frame") or []
        lines = [text]
        if grasps:
            lines.append(" · ".join(map(str, grasps)))
        lines += [part for part in [fall_text(numbers)] if part]
        lines += _level_notes(records.levels(record), notes)
        text = "<br>".join(lines)
        return grey(text) if no_grasp(numbers) else text
    if verdict == "refused":
        kind = refusal_kind(record)
        return f"✗ ({notes.number(reason(record))})" + (f"<br>{kind}" if kind else "")
    if verdict == "fails":
        return f"**fails** ({notes.number(reason(record))})"
    return verdict


# ---------------------------------------------------------------------------- tables


def _rows(slot: str, group: str) -> dict[tuple[str, str], list[Cell]]:
    """The cells of one slot, by ``(component, variant)`` in the order of the grid."""
    found: dict[tuple[str, str], list[Cell]] = {}
    for cell in grid(group):
        if cell.slot == slot:
            found.setdefault((cell.component, cell.variant), []).append(cell)
    return found


def bare_components() -> list[tuple[str, str]]:
    """``(slot, component)`` of every stage variant that is a component named by its type
    and lacks an option only a preset supplies: it has no cell (``needs_an_option``)."""
    from grasppanda.models.detectors.seed_based import STAGE_REGISTRIES

    return [
        (slot, component)
        for slot in STAGE_SLOTS
        for choice, component in stage_variants(slot)
        if _in_tree_module(STAGE_REGISTRIES[slot].get(component))
        and needs_an_option(slot, choice, component)
    ]


def _bare_sentence() -> str:
    bare = bare_components()
    if not bare:
        return ""
    named = ", ".join(f"`{component}`" for _, component in bare)
    return (
        f"{named} have cells under their presets only. Each requires an option that only a "
        "preset supplies."
    )


def schedule_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """``schedule`` of a record → the number of probes on the page with it (``""`` for a
    record without the field)."""
    probed = [record for record in records if "probe" in record and "refusal" not in record]
    return dict(Counter(str(record.get("schedule", "")) for record in probed))


def slot_classes(
    slot: str, records: Records, group: str
) -> list[tuple[str, str, dict[str, OptionClass]]]:
    """``(component, variant, level → class)`` of every row of a slot. A cell without a
    record is ``not probed``: it is named after the class, never counted as a failure."""
    return [
        (component, variant, records.classes(slot, variant))
        for component, variant in _rows(slot, group)
    ]


#: What a record without ``judge: 2`` shows at `learns` and `predicts`: it holds neither.
NOT_CHECKED = "no loss trend in the record"


#: What a cell of the grid without a record shows.
NOT_YET = "no record"


# ------------------------------------------------------------ where an option works
#
# The measured page and the evidence index say where an option works with the fractions
# and tails of grasppanda.combine.reach, the words of the explorer and of `grasppanda
# compose --list`; the methods, the scopes and the chips come from tools/docs_chips.py.

EVIDENCE_INDEX = REPO / "docs" / "evidence" / "index.md"
#: The caveat every evidence page carries once.
CAVEAT_SNIPPET = '--8<-- "docs/includes/caveat_probe.md"'
#: The levels a probe decides after `composes`, in the order of the columns.
SHOWN_LEVELS = ("runs", "learns", "predicts")
#: The slots of the training recipe, one section of the measured page.
RECIPE_SLOTS = ("optimizer", "schedule", "hooks", "augment", "recipe")
#: Section of the measured page → (its anchor, the slots it holds). The slot pages link the
#: anchors of the scene encoders, the losses and the training recipe.
SECTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Image encoders": ("image-encoders", ("image_encoder",)),
    SLOT_TITLES["backbone"]: ("scene-encoders", ("backbone",)),
    SLOT_TITLES["proposal"]: ("seed-proposals", ("proposal",)),
    SLOT_TITLES["view"]: ("view-stages", ("view",)),
    SLOT_TITLES["assigner"]: ("assigners", ("assigner",)),
    SLOT_TITLES["grouper"]: ("groupers", ("grouper",)),
    SLOT_TITLES["head"]: ("head-bundles", ("head",)),
    "Losses": ("losses", (LOSS_SLOT,)),
    "Post-processing": ("post-processing", (POST_SLOT,)),
    "Training recipe": ("the-training-recipe", RECIPE_SLOTS),
}
#: Slot → the anchor of its section on the measured page.
SECTION_OF = {slot: anchor for anchor, slots in SECTIONS.values() for slot in slots}
#: The columns of the table of a section; the last is level 2 (``docs_chips.LEVEL2_HEADER``).
OPTION_HEADERS = ["Option", "Runs", "Learns", "Predicts", "Training check"]
#: The words that introduce the list under a table: the levels each option did not reach.
LEFT_OUT = "Levels not reached, by option:"


def _tool(name: str) -> Any:
    """A module of ``tools/``, loaded by path (``tools`` is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _chips() -> Any:
    """``tools/docs_chips.py``: the methods, scopes, chips and words every page shares."""
    return _tool("docs_chips")


def explorer_link(slot: str, depth: str = "../../") -> str:
    """A link that opens the explorer's comparison of ``slot`` under every method. Raw HTML,
    with the path as the site serves it (a page is a folder): the hash is the explorer's
    state, not a heading the link check could find."""
    return f'<a href="{depth}explorer/#grid={slot}">Open in the explorer</a>'


class Reached(NamedTuple):
    """Where one option of one slot works.

    Attributes:
        slot: The slot (``loss`` for a loss preset).
        name: The option.
        levels: Level → its :class:`grasppanda.combine.reach.Reach`, for :data:`SHOWN_LEVELS`.
        level2: Its :class:`grasppanda.combine.reach.Level2`.
    """

    slot: str
    name: str
    levels: dict[str, Any]
    level2: Any


def _reached(records: Records, slot: str, name: str) -> Reached:
    from grasppanda.combine import reach as reaching

    levels = {level: reaching.reach(slot, name, level, records.measured) for level in SHOWN_LEVELS}
    return Reached(slot, name, levels, reaching.level2(slot, name, records.measured))


def where_options_work(records: Records) -> dict[str, list[Reached]]:
    """Slot → every option of the slot a user can ``--set`` (``docs_chips.options_of``: what
    every page counts) with where it reached each level and how it trained beside each
    method's own component; slots in page order, options in the order of the records."""
    chips = _chips()
    found = {
        slot: [_reached(records, slot, name) for name in chips.options_of(slot)]
        for slot in chips.SLOT_ORDER
    }
    return {slot: rows for slot, rows in found.items() if rows}


def not_options(records: Records) -> dict[str, list[Reached]]:
    """Slot → what the grid lists in the slot that is not an option a user can ``--set``: the
    adapters compose inserts and the point-painting wrappers. Each says, in its reach note,
    where it was measured (an adapter: in how many cells compose inserted it)."""
    chips = _chips()
    found: dict[str, list[Reached]] = {}
    for slot, name in option_lists._class_index():
        if slot in chips.SLOT_ORDER and name not in chips.options_of(slot):
            found.setdefault(slot, []).append(_reached(records, slot, name))
    return found


def chip_of(found: Any) -> str:
    """The chip of a reach or a level-2 result, its tail as the tooltip."""
    return _chips().chip(found.fraction, found.tone, found.tail or getattr(found, "none", ""))


def _parts(tail: str) -> list[str]:
    """The parts of a tail: split at ``; `` outside brackets."""
    parts, depth, start = [], 0, 0
    for index, char in enumerate(tail):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == ";" and depth == 0 and tail[index + 1 : index + 2] == " ":
            parts.append(tail[start:index])
            start = index + 2
    parts.append(tail[start:])
    return [part for part in parts if part]


def named_parts(found: Any) -> list[str]:
    """The parts of the tail of a reach, each naming the methods it is about: a tail leaves
    them out where the fraction says it (every swap missed for one reason, or the one method
    an option applies to), and a table cell in words names them all the same. The note of an
    option measured inside another one is not a part: the row says it once."""
    tail = found.tail
    if found.note and tail.startswith(found.note):
        tail = tail[len(found.note) :].removeprefix("; ")
    parts = _parts(tail)
    reasons = set(found.missed.values())
    if len(reasons) == 1 and not found.reached and not found.undecided:
        reason = next(iter(reasons))
        missed = ", ".join(found.missed)
        parts = [f"not {missed} ({reason})" if part == reason else part for part in parts]
    if len(found.applies) == 1 and found.undecided:
        method = found.applies[0]
        parts = [f"{method} {part}" if part.startswith("undecided (") else part for part in parts]
    return parts


def left_out(row: Reached) -> str:
    """Who the chips of a row leave out, and why, in words: what each level adds to the
    level before it, then the level-2 outcomes that are not on a par. An entry without a
    record says why; an option measured inside another one says so first."""
    runs = row.levels["runs"]
    if runs.note and not runs.applies:
        return runs.note
    seen: set[str] = set()
    shown = [runs.note] if runs.note else []
    for level in SHOWN_LEVELS:
        new = [part for part in named_parts(row.levels[level]) if part not in seen]
        seen.update(new)
        if new:
            shown.append(f"*{level}*: " + "; ".join(new))
    if not row.level2.none and row.level2.tail:
        shown.append(f"*{_chips().LEVEL2_NAME}*: " + row.level2.tail)
    return " · ".join(shown) or "—"


def option_label(slot: str, name: str) -> str:
    """An option as a reader writes it after ``--set``; a stage component without a preset
    is built with its constructor defaults."""
    if slot in RECIPE_SLOTS:
        return f"`{slot}={name}`"
    if slot in ("backbone", *STAGE_SLOTS) and name not in presets().get(slot, {}):
        return f"`{name}` (defaults)"
    return f"`{name}`"


def row_label(slot: str, name: str) -> str:
    """An option as the first cell of a table row: plain text, which wraps at its hyphens in
    a narrow column where code would break anywhere."""
    return option_label(slot, name).replace("`", "")


def option_rows(rows: list[Reached]) -> list[list[str]]:
    return [
        [
            row_label(row.slot, row.name),
            *(chip_of(row.levels[level]) for level in SHOWN_LEVELS),
            chip_of(row.level2),
        ]
        for row in rows
    ]


def left_out_list(rows: list[Reached]) -> list[str]:
    """Under a table, one item per option that leaves a method out: who, and why. A list,
    so the table stays narrow enough to read without scrolling."""
    items = [(row, left_out(row)) for row in rows]
    shown = [f"- {option_label(row.slot, row.name)}: {text}" for row, text in items if text != "—"]
    return [LEFT_OUT, "", *shown] if shown else []


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def answer_matrix(found: dict[str, list[Reached]], level: str) -> list[str]:
    """Slot × method: the options that reached ``level``, out of those that replace a
    component of the method; the options that did not reach it as the tooltip."""
    chips = _chips()
    names = [info.name for info in chips.methods()]
    rows = []
    for slot, members in found.items():
        under = chips.slot_methods(slot)
        cells = []
        for method in names:
            if method not in under:
                cells.append("—")
                continue
            tried = [row for row in members if method in row.levels[level].swaps]
            missed = [row.name for row in tried if method not in row.levels[level].reached]
            if not tried:
                cells.append(chips.chip("default only", "muted"))
                continue
            reached = len(tried) - len(missed)
            tone = "ok" if not missed else "warn" if reached else "no"
            title = ""
            if missed:
                title = "not reached: " + ", ".join(missed[:6])
                title += f" and {len(missed) - 6} more" if len(missed) > 6 else ""
            cells.append(chips.chip(f"{reached}/{len(tried)}", tone, title))
        title = chips.SLOT_TITLES[slot].replace(" ", "\u00a0")  # one line per slot
        label = f"[{title}](#{SECTION_OF[slot]})"
        rows.append([label, *cells])
    return _table(["Slot", *names], rows)


def matrix(lines: list[str]) -> list[str]:
    """A slot × method table in the wrapper that lets its columns narrow (extra.css)."""
    return ['<div class="gp-matrix" markdown>', "", *lines, "", "</div>"]


def answer_tabs(found: dict[str, list[Reached]]) -> list[str]:
    """The answer matrix at each level, one content tab per level."""
    lines: list[str] = []
    for level in SHOWN_LEVELS:
        lines += [f'=== "{level}"', "", *_indent(matrix(answer_matrix(found, level))), ""]
    return lines


def _section_notes(slots: tuple[str, ...]) -> list[str]:
    """What a section's table does not show: options without a cell, and why."""
    from grasppanda.combine.grid import RECIPE_ENCODER_PRESETS

    notes = []
    bare = [component for slot, component in bare_components() if slot in slots]
    if bare:
        notes.append(
            ", ".join(f"`{name}`" for name in bare) + " have rows under their presets only. "
            "Each requires an option that only a preset supplies."
        )
    if LOSS_SLOT in slots:
        shown = _chips().options_of(LOSS_SLOT)  # a row of its own says where it was measured
        notes += [
            f"`{name}` has no cell of its own: {why}."
            for name, why in LOSS_NOT_PROBED.items()
            if name not in shown
        ]
    encoder = [name for name in RECIPE_ENCODER_PRESETS if name.split("/")[0] in slots]
    if encoder:
        notes.append(
            ", ".join(f"`{name.replace('/', '=')}`" for name in encoder)
            + " name the scene encoder and apply to the seed-based methods only."
        )
    return notes


def loss_terms_table() -> list[str]:
    """The term a loss cell replaces: one per kind of term and method, the last of that kind
    in the order of the pipeline."""
    from grasppanda.models.losses.terms import TERM_KINDS

    terms = {method: loss_terms(method) for method in METHODS}
    kinds = [kind for kind in TERM_KINDS if any(kind in found for found in terms.values())]
    rows = [
        [method, *(f"`{terms[method][kind]}`" if kind in terms[method] else "—" for kind in kinds)]
        for method in METHODS
    ]
    return [
        "A loss cell replaces one term per kind and method: the last term of that kind in the "
        "order proposal, view, head.",
        "",
        *_table(["Method", *(f"`{kind}` term" for kind in kinds)], rows),
        "",
    ]


#: The words that introduce what a section lists that is not an option.
NOT_OPTIONS = "Entries that are not options:"


def not_options_list(extra: list[Reached]) -> list[str]:
    """What a section lists that is not an option (adapters, point-painting wrappers), each
    with its reach note: where it was measured, or why it has no record."""
    if not extra:
        return []
    items = [f"- `{row.name}`: {row.levels['runs'].note or left_out(row)}." for row in extra]
    return [NOT_OPTIONS, "", *items]


def option_section(
    title: str,
    anchor: str,
    slots: tuple[str, ...],
    rows: list[Reached],
    extra: list[Reached] | None = None,
) -> list[str]:
    """One section of the measured page: every option in a fold, with the levels each did
    not reach below the table; then the entries that are not options, each with where it
    was measured."""
    options = sum(_chips().option_count(slot) for slot in slots)
    fold = [explorer_link(slots[0]), ""]
    fold += ["<div data-search-exclude markdown>", "", *_table(OPTION_HEADERS, option_rows(rows))]
    fold += ["", *left_out_list(rows), "", "</div>"]
    before = loss_terms_table() if LOSS_SLOT in slots else []
    notes = _section_notes(slots)
    after = not_options_list(extra or [])
    return [
        f"### {title} {{#{anchor}}}",
        "",
        f'??? note "{title}: {_plural(options, "option")}"',
        "",
        *_indent(
            [
                *before,
                *fold,
                *(["", *after] if after else []),
                *(["", *notes] if notes else []),
            ]
        ),
        "",
    ]


def level_cell(record: dict[str, Any], levels: CellLevels, level: str) -> str:
    """Whether a probe reached ``level``: a chip, with what kept it from the level beside it;
    :data:`NOT_CHECKED` for a record without ``judge: 2``."""
    if record.get("judge", 1) < JUDGE:
        return NOT_CHECKED
    state = levels.states.get(level, "")
    if state == YES:
        return _chips().chip("✓", "ok")
    if state == NO:
        why = "; ".join(levels.why.get(level, []))
        return _chips().chip("✗", "no", why) + (f" {why}" if why else "")
    return state or "—"


def references_section(records: Records) -> list[str]:
    """Every method config: its probe result, its grasps and the levels it reached."""
    rows = []
    for info in _chips().methods():
        record = records.measured.reference(info.name)
        if record is None:
            rows.append([info.name, NOT_YET, "—", "—", "—"])
            continue
        numbers, levels = records.probed(record), records.levels(record)
        grasps = "\u00a0·\u00a0".join(str(count) for count in numbers.get("grasps_per_frame") or [])
        rows.append(
            [
                f"[{info.name}](../{info.page})",
                f"`{record['verdict']}`",
                grasps or "—",
                level_cell(numbers, levels, "learns"),
                level_cell(numbers, levels, "predicts"),
            ]
        )
    return [
        "The method configs, probed with the settings of the [protocol](#protocol). A level "
        "that the method config does not reach is undecided for every option under that "
        f"method (*{UNDECIDED_WORDS[BELOW_REFERENCE]}*).",
        "",
        *_table(["Method", "Result", "Grasps per frame", "Learns", "Predicts"], rows),
        "",
    ]


#: Every set of registered stage classes the contract rules accept, written by
#: ``tools/make_component_docs.py`` for *Composition rules*.
STAGE_SETS = REPO / "docs" / "advanced_guides" / "stage_sets.json"


def registered_sets() -> int:
    """How many sets of registered stage classes the contract rules accept: the count of
    *Composition rules* (``stage_sets.json``). The grid counts stage options per kind of encoder
    output instead, so its number differs."""
    return int(json.loads(STAGE_SETS.read_text(encoding="utf-8"))["count"])


def stage_sets_section(records: Records) -> list[str]:
    """The sets of stages: how many the rules accept, how many have a record, their results."""
    wanted = grid("stage-set")
    recorded = [cell for cell in wanted if records.get(cell.id) is not None]
    if not recorded:
        return [
            f"The contract rules accept {len(wanted)} sets of stage options (counted per kind "
            "of encoder output). No set has a record.",
            "",
        ]

    def variants(members: list[Cell]) -> set[tuple[str, str]]:
        """``(kind of encoder, slot=choice)`` of every stage variant in some of the sets."""
        return {(cell.variant, item) for cell in members for item in cell.sets[1:]}

    listed, seen = variants(wanted), variants(recorded)
    verdict = {cell.id: records.get(cell.id)["verdict"] for cell in recorded}
    used = [name for name in VERDICT_ORDER if name in verdict.values()]
    rows = []
    for method in METHODS:
        members = [cell for cell in recorded if cell.method == method]
        if not members:
            continue
        counts = Counter(verdict[cell.id] for cell in members)
        rows.append(
            [
                method,
                str(len(members)),
                *(str(counts[name]) if counts[name] else "—" for name in used),
            ]
        )
    counts = Counter(verdict.values())
    return [
        "A set replaces the scene encoder and every stage. The contract rules accept "
        f"{len(wanted)} sets of stage options (counted per kind of encoder output); "
        f"{len(recorded)} have a record ("
        + ", ".join(f"{counts[name]} `{name}`" for name in used)
        + f"). The records cover {len(seen)} of the {len(listed)} pairs of a stage variant and "
        "a kind of encoder. [Composition rules](swapping.md#every-legal-set-of-stages) counts "
        f"the sets of registered classes: {registered_sets()}.",
        "",
        '??? note "Sets of stages by data recipe"',
        "",
        *_indent(
            [
                *_table(["Data recipe of", "Sets", *(f"`{name}`" for name in used)], rows),
                "",
                "Each set, with its request and its result, is in the "
                "[records](measured_combinations.json) (group `stage-set`).",
            ]
        ),
        "",
    ]


def cross_section(records: Records) -> list[str]:
    """Requests that replace options of several slots at once."""
    wanted = grid("cross")
    recorded = [cell for cell in wanted if records.get(cell.id) is not None]
    if not recorded:
        return ["No request that replaces several slots has a record.", ""]
    verdict = {cell.id: records.get(cell.id)["verdict"] for cell in recorded}
    used = [name for name in VERDICT_ORDER if name in verdict.values()]
    rows, requests = [], []
    for info in _chips().methods():
        members = [cell for cell in recorded if cell.method == info.name]
        if not members:
            continue
        counts = Counter(verdict[cell.id] for cell in members)
        rows.append(
            [
                info.name,
                str(len(members)),
                *(str(counts[name]) if counts[name] else "—" for name in used),
            ]
        )
        requests += [
            [info.name, " ".join(f"`--set {item}`" for item in cell.sets), f"`{verdict[cell.id]}`"]
            for cell in members
        ]
    counts = Counter(verdict.values())
    return [
        "Requests that replace a scene encoder (HGGD: the image encoder) and options of other "
        f"slots in one command: {len(recorded)} requests, at least two per method ("
        + ", ".join(f"{counts[name]} `{name}`" for name in used)
        + ").",
        "",
        '??? note "Requests by method"',
        "",
        *_indent(
            [
                *_table(["Method", "Requests", *(f"`{name}`" for name in used)], rows),
                "",
                *_table(["Method", "Request", "Result"], requests),
            ]
        ),
        "",
    ]


def findings_section(records: list[dict[str, Any]]) -> list[str]:
    """Cells that passed the config check and failed afterwards, grouped by reason."""
    failed = [record for record in records if record["verdict"] == "fails"]
    if not failed:
        return ["No cell has the result `fails`.", ""]
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in failed:
        groups.setdefault(re.sub(r"\b\d+\b", "N", reason(record)), []).append(record)
    rows = [
        [_cell(key), ", ".join(f"`{record['id']}`" for record in members)]
        for key, members in groups.items()
    ]
    return [
        "Cells with the result `fails`: the config check accepted the config, and the probe "
        "raised an exception. *N* is a number that differs between cells.",
        "",
        *_table(["Error", "Cells"], rows),
        "",
    ]


def counts_section(records: list[dict[str, Any]]) -> list[str]:
    """Cells and results per group of the grid."""
    rows = []
    every = grid()
    for group, title in GROUP_TITLES.items():
        members = [record for record in records if record["group"] == group]
        counts = Counter(record["verdict"] for record in members)
        total = sum(cell.group == group for cell in every)
        rows.append(
            [
                f"`{group}`: {title}",
                f"{len(members)} of {total}",
                *(str(counts[verdict]) if counts[verdict] else "—" for verdict in VERDICT_ORDER),
            ]
        )
    counts = Counter(record["verdict"] for record in records)
    rows.append(
        [
            "**all**",
            f"**{len(records)} of {len(every)}**",
            *(f"**{counts[verdict]}**" for verdict in VERDICT_ORDER),
        ]
    )
    return _table(["Group", "Records", *(f"`{v}`" for v in VERDICT_ORDER)], rows)


def _runs(about: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    """One item per environment (GPU model, PyTorch, Python) of the records, with the number
    of its cells."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for record in records:
        run = about["runs"][record["run"]]
        gpu = re.sub(r"^NVIDIA (GeForce )?", "", run["gpu"])
        counts[gpu, run["torch"], run["python"]] += 1
    return [
        f"one {gpu}, PyTorch {torch}, Python {python} ({count} cells)"
        for (gpu, torch, python), count in counts.most_common()
    ]


def predicted_frames(records: Records) -> int:
    """How many frames a probe predicts: those of the first method config's record."""
    reference = records.measured.reference(_chips().methods()[0].name) or {}
    return len(reference.get("grasps_per_frame") or []) or 2


def protocol_section(about: dict[str, Any], cells_: list[dict[str, Any]]) -> list[str]:
    """The settings of a probe, as the records hold them."""
    records = Records(cells_)
    iterations, frames = about["probe"]["iterations"], about["probe"]["frames"]
    shared = sum("probed_as" in record for record in cells_)
    schedules = schedule_counts(cells_)
    return [
        f"Each cell is one probe: {iterations} training iterations on {frames} frames of "
        f"GraspNet-1Billion, then prediction on {predicted_frames(records)} of them.",
        "",
        "- **Cell**: one option under one method. `grasppanda compose <method config> --set "
        "<slot>=<option>` writes the config, with the adapters and fitted options that compose "
        "adds.",
        f"- **Probe**: `grasppanda probe <composed config> --iters {iterations} --frames "
        f"{frames} --schedule constant`, with the trainer and the recipe of the method config.",
        "- **Data**: GraspNet-1Billion, RealSense, split `sample` (scene 0, frames 0, 32, …, 224).",
        "- **Seed**: 0. One probe per cell.",
        "- **Learning rate**: the peak rate of the recipe, scaled by the ratio of the batch "
        "sizes when the probe batch is smaller (FineGrasp: 0.008 for 32 frames, 0.002 for 8).",
        "- **Batch-norm momentum**: a momentum that `BNMomentumHook` decays per epoch stays at "
        "its first-epoch value.",
        f"- **Schedule**: `schedule: constant` ({schedules.get('constant', 0)} probes), the peak "
        "rate at every iteration. `schedule: recipe` "
        f"({schedules.get('recipe', 0)} probes), the schedule of a request that sets one (a "
        "schedule preset, a schedule-free optimizer, a recipe preset) over the epochs of the "
        "probe.",
        "- **Width histogram**: configs that read the width histogram of Scale-Balanced-Grasp "
        "use the histogram of the official implementation (`scale_statistic.source: "
        "legacy_import`).",
        "- **Shared probes**: a cell that composes to the config of another cell (the same "
        f"config hash) shares its probe ({shared} of {len(cells_)} cells). A cell that "
        "composes to the method config counts as the method config.",
        "- **Coverage**: every option under every method it applies to. Without a cell of "
        f"their own: {without_record(where_options_work(records), not_options(records))}.",
        *([f"- **Components named by type**: {_bare_sentence()}"] if _bare_sentence() else []),
        "- **Environment**: " + "; ".join(_runs(about, cells_)) + ".",
        "",
    ]


def columns_section() -> list[str]:
    """The definitions of the columns of the option tables."""
    return [
        "- **Runs**, **Learns**, **Predicts**: methods under which the option reached the "
        "level, out of the methods under which it replaces a component "
        "([levels](../evidence/index.md#levels)). `HGGD ✓`, `HGGD ✗`, `HGGD ?`: the option "
        "applies to one method; `?` marks an undecided level. `default only`: the option is "
        "the default of every method it applies to. `no record`: the option has no cell.",
        f"- **{_chips().LEVEL2_HEADER}**: outcomes on [Training comparison]"
        "(learns_like_reference.md), counted over the methods compared. `not compared`: no "
        "outcome counts. `—`: the slot has no training check.",
        f"- **{LEFT_OUT.removesuffix(':')}**: the list under each table. It names the methods "
        "under which the option did not reach a level, or under which the level is "
        "undecided, with the reason.",
        "",
        '??? note "Flags of a loss term in the reasons"',
        "",
        "    An iteration is *active* for a term when the term is reported, finite and not 0.",
        "",
        *_indent([f"- `{name}`: {meaning}." for name, meaning in TREND_FLAGS.items()]),
        "",
    ]


def records_section(about: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    """The files of the records, the fields of judge 2, the cells per group and how a new
    component gets its cells."""
    second = sum(record.get("judge", 1) >= JUDGE for record in records)
    unjudged = sum(
        record.get("judge", 1) < JUDGE and record["verdict"] in WORKS for record in records
    )
    side = DATA.with_suffix("") / _runner().SERIES_NAME
    series = f"measured_combinations/{side.name}"
    where = f"[{series}]({series})" if side.is_file() else f"`{series}`"
    return [
        "- [measured_combinations.json](measured_combinations.json): every cell with its two "
        "commands, its result, the refusal or failure message and the probe values.",
        f"- {where}: every loss term at every iteration of the probes with `judge: {JUDGE}`.",
        f"- `judge: {JUDGE}` ({second} of {len(records)} records): the trend and flags of "
        "every loss term, the units without a gradient, the unchanged parts and the score "
        "quantiles."
        + (
            f" {unjudged} records of probes that ran hold none of these, and their `learns` "
            f"and `predicts` are undecided (*{NOT_CHECKED}*)."
            if unjudged
            else ""
        ),
        "- [Explorer](../explorer/index.md): any selection of the records, with the command.",
        "",
        '??? note "Records by group"',
        "",
        *_indent(counts_section(records)),
        "",
        '??? note "Adding a component to the grid"',
        "",
        "    A registered scene encoder or stage has cells in the grid. "
        "`tests/unit/test_combine_grid.py` fails while a cell of a registered component has "
        "no record. A component whose options cannot be inferred needs a preset "
        "([Config composition](../user_guides/combinations.md)).",
        "",
        "    ```bash",
        "    python -m tools.probe_grid run --only 'encoder/*/MyEncoder' 'stage/*/*/my-preset'",
        "    python -m tools.probe_grid export",
        "    python -m tools.make_combination_docs",
        "    ```",
    ]


# ------------------------------------------------------------------------------ page

#: What the reach note of an entry without a record of its own starts with → how a sentence
#: counts such entries (one, several).
NO_RECORD_KINDS = {
    "an adapter": ("adapter that compose inserts", "adapters that compose inserts"),
    "point painting": ("point-painting wrapper", "point-painting wrappers"),
}


def without_record(found: dict[str, list[Reached]], extra: dict[str, list[Reached]]) -> str:
    """The entries of the grid without a record of their own, in words: ``two adapters
    that compose inserts, two point-painting wrappers, `post=target-mask` and
    `loss=distribution-focal`, measured inside `decoupled-grid-bins```, counted from the
    reach notes (the adapters and wrappers are not options; an option without a cell is
    named, and so is a loss measured inside a head bundle, last)."""
    from grasppanda.combine.reach import LOSS_INSIDE

    kinds: dict[str, int] = {}
    named: list[str] = []
    for rows in extra.values():
        for row in rows:
            kind = row.levels["runs"].note.split(":")[0]
            if kind in NO_RECORD_KINDS:
                kinds[kind] = kinds.get(kind, 0) + 1
            else:
                named.append(f"`{row.slot}={row.name}`")
    for rows in found.values():
        named += [
            f"`{row.slot}={row.name}`" for row in rows if row.levels["runs"].fraction == "no record"
        ]
    named += [
        f"`{LOSS_SLOT}={row.name}`, measured inside `{LOSS_INSIDE[row.name][0]}`"
        for row in found.get(LOSS_SLOT, [])
        if row.name in LOSS_INSIDE
    ]
    words = [
        f"{_number(count)} {NO_RECORD_KINDS[kind][count != 1]}" for kind, count in kinds.items()
    ]
    return _join_words([*words, *named])


def page() -> str:
    """``docs/advanced_guides/measured_combinations.md``: *Measured combinations*."""
    data = measured()
    about, cells_ = data["about"], data["cells"]
    records = Records(cells_)
    found = where_options_work(records)
    extra = not_options(records)
    chips = _chips()
    lines = [
        "<!-- Generated by tools/make_combination_docs.py from measured_combinations.json.",
        "     Do not edit by hand: probe (python -m tools.probe_grid), export, regenerate. -->",
        "",
        "# Measured combinations",
        "",
        "Config check and probe results of every component option under every method it "
        "applies to. Levels and result values: [Component combinations](../evidence/index.md).",
        "",
        CAVEAT_SNIPPET,
        "",
        "## Protocol {#protocol}",
        "",
        *protocol_section(about, cells_),
        "## Columns {#columns}",
        "",
        *columns_section(),
        "## Results by slot {#the-answer}",
        "",
        "Options of the slot that reached the level under the method, out of the options that "
        "replace a component of the method. The tooltip of a cell names the options that did "
        "not reach the level. `—`: the method has no such slot.",
        "",
        *answer_tabs(found),
        "## Results by option {#measured-classes}",
        "",
        f"Per slot: the options ({chips.option_count()} in all), the options that reach `runs` "
        "under every method where they replace a component, and the options with the training "
        "check outcome `on a par` under every method compared. The sections below list every "
        "option.",
        "",
        *matrix(per_slot_summary(found, "#")),
        "",
    ]
    for title, (anchor, slots) in SECTIONS.items():
        rows = [row for slot in slots for row in found.get(slot, [])]
        if rows:
            more = [row for slot in slots for row in extra.get(slot, [])]
            lines += option_section(title, anchor, slots, rows, more)
    lines += ["## Method configs {#method-configs}", "", *references_section(records)]
    lines += ["## Sets of stages {#sets-of-stages}", "", *stage_sets_section(records)]
    lines += [
        "## Requests over several slots {#several-slots-at-once}",
        "",
        *cross_section(records),
    ]
    lines += ["## Failures after the config check {#failures}", "", *findings_section(cells_)]
    lines += ["## Records {#the-records}", "", *records_section(about, cells_)]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------ the evidence index

#: The results of a probe (``grasppanda.combine.probe.VERDICTS``), each with its definition.
VERDICT_LINES = {
    "runs": (
        "the detector was built, every training iteration ran with finite losses, every part "
        "with trainable parameters received a gradient, and at least one predicted frame has "
        "a grasp"
    ),
    "runs-empty": "as `runs`, with no grasp on any predicted frame",
    "runs-unstable": (
        "a loss or a weight became non-finite, an iteration had no seed, or a part with "
        "trainable parameters received no gradient"
    ),
    "fails": (
        "the probe raised an exception after the config check; the record names the phase "
        "and the component"
    ),
    "refused": "the config check refused the config; nothing was built",
    "wired": "built, trained and predicted on a synthetic scene; no real frame read",
}
#: The outcomes of a training check (``grasppanda.combine.reach.LEVEL2_ORDER`` in the words
#: of ``LEVEL2_WORDS``), best first, each with its definition.
LEVEL2_LINES = {
    "on a par": (
        "the ratio of every comparable loss term to the method config is within the "
        "tolerance, no term rises, every value is finite and a frame has a grasp"
    ),
    "worse": (
        "the ratio of a comparable loss term exceeds the tolerance, or a part with trainable "
        "parameters receives no gradient"
    ),
    "not comparable": "the option redefines every loss term of the method config",
    "diverging": (
        "a loss term rises over the last half of the run, a value becomes non-finite, or no "
        "frame has a grasp"
    ),
    "did not train": "the run ended before its last iteration (record value `fails`)",
}
#: Refusal kind (``grasppanda.config.REFUSAL_KINDS``) → its definition on the page.
REFUSAL_LINES = {
    "structural": "the components cannot work together with any options",
    "not-implemented": "no code joins the two components; the message names the missing part",
    "fixed-by-compose": (
        "an adapter or an option lifts the refusal, and `grasppanda compose` adds it"
    ),
    "not-a-combination": "a component lacks a required option, or two options disagree",
    "policy": ("the option loads code from a model hub and requires `accept_remote_code: true`"),
}
#: The page *Encoder verification* and the heading of its table of encoders.
BACKBONES_PAGE = REPO / "docs" / "model_zoo_backbones.md"
BACKBONES_TABLE = "## Encoders"
#: The status of an encoder in that table → (the name of the level on that page, the
#: words for that many encoders).
ENCODER_CHECKS = {
    "`weights-verified`": ("Weights verified", "with released weights loaded and outputs compared"),
    "`tested` + parity": ("Compared on synthetic weights", "compared on synthetic weights"),
    "`tested`": ("Unit-tested only", "unit-tested only"),
}


def encoder_checks(text: str | None = None) -> dict[str, list[str]]:
    """Status → the encoders of that status, in the order of the table of the encoders' page
    (``docs/model_zoo_backbones.md``, under :data:`BACKBONES_TABLE`).

    Raises:
        ValueError: For a status :data:`ENCODER_CHECKS` does not know.
    """
    text = BACKBONES_PAGE.read_text(encoding="utf-8") if text is None else text
    lines = [line.strip() for line in text.split(BACKBONES_TABLE, 1)[1].splitlines()]
    start = next(index for index, line in enumerate(lines) if line.startswith("|"))
    found: dict[str, list[str]] = {status: [] for status in ENCODER_CHECKS}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        name, status = cells[0].strip("`"), cells[3]
        if status not in found:
            raise ValueError(f"{name}: status {status!r} is none of {list(ENCODER_CHECKS)}")
        found[status].append(name)
    return found


#: The headers of the table of the options per slot on the measured page.
PER_SLOT_HEADERS = [
    "Slot",
    "Options",
    "Runs under every method",
    "Training check on a par under every method",
]
#: Why a slot of the per-slot table has no training check, in a few words: a slot of
#: ``reach.LEVEL2_NONE``, or the reason ``reach.LEVEL2_EXCLUDED`` gives for every option of
#: the slot.
NOTHING_COMPARED = {
    "post": "no training",
    "schedule": "fixed schedule",
    "excluded:schedule": "own schedules",
    "excluded:runs": "probe did not complete",
}


def nothing_compared(slot: str, members: list[Reached]) -> str:
    """``— (why)``: the training-check cell of a slot with nothing compared."""
    from grasppanda.combine.reach import LEVEL2_EXCLUDED, LEVEL2_NONE

    if slot in LEVEL2_NONE:
        return f"— ({NOTHING_COMPARED[slot]})"
    kinds = {text: kind for kind, text in LEVEL2_EXCLUDED.items()}
    shared = set(LEVEL2_EXCLUDED)
    for row in members:
        shared &= {kinds[text] for text in row.level2.excluded.values() if text in kinds}
    reasons = [NOTHING_COMPARED[f"excluded:{kind}"] for kind in LEVEL2_EXCLUDED if kind in shared]
    return f"— ({'; '.join(reasons)})" if reasons else "— (nothing compared)"


def per_slot_summary(found: dict[str, list[Reached]], link: str = "#") -> list[str]:
    """Slot → its options (``docs_chips.option_count``), how many run under every method
    they replace a component of, how many are on a par in the training check under every
    method compared (``grasppanda.combine.reach``); ``— (why)`` where nothing was compared.
    ``link`` is the prefix of the links to the sections of the measured page."""
    chips = _chips()
    rows = []
    for slot, members in found.items():
        tried = [row for row in members if row.levels["runs"].swaps]
        everywhere = sum(row.levels["runs"].tone == "ok" for row in tried)
        compared = [row for row in members if row.level2.compared]
        par = sum(len(row.level2.on_a_par) == len(row.level2.compared) for row in compared)
        title = chips.SLOT_TITLES[slot].replace(" ", "\u00a0")  # one line per slot
        rows.append(
            [
                f"[{title}]({link}{SECTION_OF[slot]})",
                str(chips.option_count(slot)),
                f"{everywhere} of {len(tried)}",
                f"{par} of {len(compared)}" if compared else nothing_compared(slot, members),
            ]
        )
    return _table(PER_SLOT_HEADERS, rows)


#: The pages of the levels, from ``docs/evidence/``.
MEASURED_LINK = "[Measured combinations](../advanced_guides/measured_combinations.md)"
LEVEL2_LINK = "[Training comparison](../advanced_guides/learns_like_reference.md)"
TRAINED_LINK = "[Trained combinations](../advanced_guides/trained_swaps.md)"


def levels_table(records: Records, settings: dict[str, Any]) -> list[str]:
    """The four verification levels: what each runs, on which data, what it reports."""
    reference = records.measured.reference(_chips().methods()[0].name) or {}
    iterations = int(reference.get("iterations", 20))
    frames = int(reference.get("frames", 8))
    predicted = predicted_frames(records)
    rows = [
        [
            "Config check",
            "`grasppanda compose <method config> --set <slot>=<option>`: the contract rules "
            "and the config check",
            "none",
            "`composes`, or a refusal with its kind",
            MEASURED_LINK,
        ],
        [
            "Probe",
            f"`grasppanda probe`: {iterations} training iterations with seed 0, prediction on "
            f"{predicted} frames",
            f"{frames} RealSense frames of one GraspNet-1Billion scene",
            "result; levels `runs`, `learns`, `predicts`",
            MEASURED_LINK,
        ],
        [
            "Training check",
            f"{settings.get('iterations', 250)} training iterations with seed 0 of the "
            "composed config and of the method config, prediction on "
            f"{settings.get('predict_frames', 4)} frames",
            "the frames of the probe",
            "outcome; ratio of every loss term to the method config",
            LEVEL2_LINK,
        ],
        [
            "Full training",
            "the recipe of the method config: `grasppanda train`, then `grasppanda test`",
            "GraspNet-1Billion, RealSense: training split, complete test split",
            "AP on test seen, test similar and test novel",
            TRAINED_LINK,
        ],
    ]
    return _table(["Level", "Procedure", "Data", "Reports", "Page"], rows)


def evidence_index() -> str:
    """``docs/evidence/index.md``: *Component combinations*."""
    from grasppanda.combine.reach import LEVEL2_EXCLUDED, LEVEL2_NONE, REFUSAL_WORDS

    data = measured()
    records = Records(data["cells"])
    chips = _chips()
    level2 = json.loads(chips.LEVEL2.read_text(encoding="utf-8")) if chips.LEVEL2.is_file() else {}
    settings = (level2.get("about") or {}).get("settings") or {}
    refusals = [["`composes`", "—", "`grasppanda compose` writes the composed config"]]
    refusals += [[words, f"`{kind}`", REFUSAL_LINES[kind]] for kind, words in REFUSAL_WORDS.items()]
    outcomes = [[f"`{name}`", text] for name, text in LEVEL2_LINES.items()]
    outcomes.append(
        [
            "`not compared`",
            f"{LEVEL2_EXCLUDED['runs']}, or {LEVEL2_EXCLUDED['schedule']}. Post-processing "
            f"and schedules have no training check: {LEVEL2_NONE['post']}; "
            f"{LEVEL2_NONE['schedule']}",
        ]
    )
    lines = [
        "---",
        "title: Component combinations",  # an index page: the browser tab needs a title
        "---",
        "",
        "<!-- Generated by tools/make_combination_docs.py from the measured records and",
        "     grasppanda.combine. Do not edit by hand. -->",
        "",
        "# Component combinations",
        "",
        "A component option replaces one component of a method config: `grasppanda compose "
        "<method config> --set <slot>=<option>`. Each combination of an option and a method "
        "has results at the verification levels below.",
        "",
        CAVEAT_SNIPPET,
        "",
        "## Verification levels {#levels}",
        "",
        *matrix(levels_table(records, settings)),
        "",
        "## Results",
        "",
        "### Config check {#refusals}",
        "",
        *_table(["Result", "Refusal kind", "Definition"], refusals),
        "",
        "### Probe {#probe}",
        "",
        *_table(["Result", "Definition"], [[f"`{k}`", v] for k, v in VERDICT_LINES.items()]),
        "",
        "A cell reaches the levels below in order; each level requires the one before it.",
        "",
        *_table(["Level", "Reached when"], [[f"`{k}`", v] for k, v in LEVELS.items()]),
        "",
        "A level is undecided for the reasons below. The reason follows *undecided* in the "
        "tables of the results.",
        "",
        *_table(
            ["Reason", "Definition"],
            [[UNDECIDED_WORDS[key], text] for key, text in UNDECIDED.items()],
        ),
        "",
        "### Training check {#level-2}",
        "",
        *_table(["Outcome", "Definition"], outcomes),
        "",
        "### Full training {#full-training}",
        "",
        "AP (%) on test seen, test similar and test novel of GraspNet-1Billion, RealSense, "
        "with the collision filter off and on.",
        "",
        "## Related pages",
        "",
        "- [Composition rules](../advanced_guides/swapping.md)",
        "- [Model zoo](../model_zoo.md)",
        "- [Encoder verification](../model_zoo_backbones.md)",
        "- [Explorer](../explorer/index.md)",
    ]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------ the slot index
#
# The first page of the components, docs/slots/index.md, and the option lists that
# tools/make_method_pages.py writes into the slot pages. Their text is written here; nothing
# measured is: an option is a preset (or a component a method lists without one), the scope
# of a slot and where an option works come from tools/docs_chips.py, which reads
# grasppanda.combine.reach, so the index, the slot pages, the explorer and
# `grasppanda compose --list` cannot disagree.


def _chips() -> Any:
    """``tools/docs_chips.py``: methods, slot scopes and chips, the vocabulary of every page."""
    name = "docs_chips"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


#: The registry whose components a slot holds (a recipe slot may name several).
SLOT_REGISTRIES = {
    "image_encoder": ("IMAGE_ENCODERS",),
    "backbone": ("BACKBONES",),
    "proposal": ("PROPOSALS",),
    "view": ("VIEWS",),
    "assigner": ("ASSIGNERS",),
    "grouper": ("GROUPERS",),
    "head": ("HEADS",),
    LOSS_SLOT: ("LOSSES",),
    POST_SLOT: ("POSTPROCESSORS",),
    "optimizer": ("OPTIMIZERS",),
    "schedule": ("SCHEDULERS",),
    "hooks": ("HOOKS",),
    "augment": ("TRANSFORMS",),
    "recipe": ("OPTIMIZERS", "SCHEDULERS", "HOOKS", "TRANSFORMS"),
}
#: What follows ``--set`` for a slot whose key is not its name.
CLI_KEYS = {LOSS_SLOT: "<stage>.<term>_loss"}
#: What an option of a slot is called in a count ("38 options", "17 optimizers").
OPTION_WORDS = {
    "head": ("head bundle", "head bundles"),
    "assigner": ("assigner", "assigners"),
    "optimizer": ("optimizer", "optimizers"),
    "schedule": ("schedule", "schedules"),
    "hooks": ("hook", "hooks"),
    "augment": ("augmentation", "augmentations"),
    "recipe": ("whole recipe", "whole recipes"),
}


@dataclass(frozen=True)
class SlotOption:
    """One option of a slot as the pages list it.

    Attributes:
        slot: The slot (``grasppanda.combine.options.SLOT_KEYS``).
        name: What is written after ``--set <slot>=`` (a loss preset for ``loss``).
        component: The component type(s) it puts there.
        summary: The first paragraph of the preset's header, or the first sentence of the
            component's docstring for a component without a preset.
        source: Where it comes from: the paragraph ``Source: …`` of the preset's header
            when it has one (a preset that is one work's setting of a generic component,
            such as Pointcept's factor written as a ``ParamGroups`` pattern), else the
            catalogue's ``source`` of its component.
        extras: The optional libraries it needs.
        preset: Whether it is a preset (else a component with its constructor defaults).
    """

    slot: str
    name: str
    component: str
    summary: str
    source: str
    extras: tuple[str, ...]
    preset: bool


@lru_cache(maxsize=1)
def _catalogue() -> dict[tuple[str, str], Any]:
    from grasppanda.cli.components import collect

    return {(entry.registry, entry.name): entry for entry in collect()}


def _entry(slot: str, component: str) -> Any:
    """The catalogue entry of a component type, in the registries of ``slot`` first."""
    catalogue = _catalogue()
    for registry in SLOT_REGISTRIES.get(slot, ()):
        if (registry, component) in catalogue:
            return catalogue[registry, component]
    return next((entry for (_, name), entry in catalogue.items() if name == component), None)


#: How a preset header names its own source: a paragraph that starts with these words.
SOURCE_PARAGRAPH = "Source: "


def declared_source(preset: Any) -> str:
    """The paragraph ``Source: …`` of a preset's header, without the label and the final
    full stop; ``""`` when the header has none."""
    for paragraph in getattr(preset, "about", ()):
        if paragraph.startswith(SOURCE_PARAGRAPH):
            return paragraph[len(SOURCE_PARAGRAPH) :].strip().removesuffix(".")
    return ""


@lru_cache(maxsize=32)
def slot_options(slot: str) -> tuple[SlotOption, ...]:
    """Every option of ``slot``, sorted by name: its presets (a recipe preset for a recipe
    slot, a loss preset for ``loss``) and every component a method lists without a preset."""
    found: dict[str, SlotOption] = {}
    members = {**presets().get(slot, {}), **recipes().get(slot, {})}
    for name, preset in members.items():
        parts = preset.type.split(", ")
        entries = [entry for entry in (_entry(slot, part) for part in parts) if entry]
        extras = sorted({extra for entry in entries for extra in entry.extras})
        found[name] = SlotOption(
            slot,
            name,
            preset.type,
            preset.summary,
            declared_source(preset) or (entries[0].source if entries else ""),
            tuple(extras),
            True,
        )
    if slot != LOSS_SLOT:
        for method in option_lists.methods():
            for option in option_lists.options(method, slot):
                if option.name in found:
                    continue
                entry = _entry(slot, option.component)
                found[option.name] = SlotOption(
                    slot,
                    option.name,
                    option.component,
                    entry.summary if entry else "",
                    entry.source if entry else "",
                    tuple(entry.extras) if entry else (),
                    option.preset,
                )
    return tuple(sorted(found.values(), key=lambda option: option.name.lower()))


def option_count(slot: str) -> str:
    """``38 options``, ``17 optimizers``: how many options a slot has, in words. The count
    is ``docs_chips.option_count``, the one every page and the explorer use: what a user
    can ``--set`` (the adapters compose inserts and the point-painting wrappers are not
    counted, though the overview of the scene encoders lists them)."""
    one, many = OPTION_WORDS.get(slot, ("option", "options"))
    count = _chips().option_count(slot)
    return f"{count} {one if count == 1 else many}"


class Card(NamedTuple):
    """One card of the slot index: a slot page and the slots it documents."""

    title: str
    page: str
    slots: tuple[str, ...]
    icon: str
    task: str
    more: tuple[tuple[str, str], ...] = ()


#: The cards of the slot index, in the order data flows, then the training recipe. The task
#: of a card is its one sentence; everything else on the card is computed.
SLOTS: dict[str, Card] = {
    "image_encoder": Card(
        "Image encoder",
        "image_encoders.md",
        ("image_encoder",),
        "image-outline",
        "Computes feature maps from the color image. HGGD predicts its grasp heatmap from them.",
    ),
    "backbone": Card(
        "Scene encoder",
        "scene_encoders.md",
        ("backbone",),
        "cube-scan",
        "Computes one feature vector per point of the depth point cloud.",
        (
            ("point-based", "scene_encoders_point.md"),
            ("sparse-voxel", "scene_encoders_sparse.md"),
            ("transformers", "scene_encoders_transformer.md"),
        ),
    ),
    "proposal": Card(
        "Seed proposal",
        "proposal.md",
        ("proposal",),
        "target",
        "Selects the seed points at which grasps are predicted.",
    ),
    "view": Card(
        "View",
        "view.md",
        ("view",),
        "compass-outline",
        "Chooses the approach direction of every seed.",
    ),
    "grouper": Card(
        "Grouper",
        "grouper.md",
        ("grouper",),
        "select-group",
        "Pools the points around each seed into the input feature of the head.",
    ),
    "head": Card(
        "Heads and assigners",
        "head_loss.md",
        ("head", "assigner"),
        "crosshairs-gps",
        "The head predicts the grasp parameters at each seed. The assigner matches seeds to "
        "grasp labels during training.",
    ),
    LOSS_SLOT: Card(
        "Losses",
        "losses.md",
        (LOSS_SLOT,),
        "chart-bell-curve",
        "Replaces one loss term of a stage.",
    ),
    POST_SLOT: Card(
        "Post-processing",
        "post.md",
        (POST_SLOT,),
        "filter-outline",
        "Filters, selects and corrects predicted grasps.",
    ),
    "recipe": Card(
        "Training recipe",
        "recipe.md",
        ("optimizer", "schedule", "hooks", "augment", "recipe"),
        "tune-variant",
        "Optimizer, learning-rate schedule, training hooks and data augmentation.",
    ),
}


def method_page(method: str) -> str:
    """The stem of the page of a method under ``docs/methods/``: its config directory."""
    return {**METHODS, **FAMILIES}[method].split("/")[0]


def _in_tree_module(cls: Any) -> bool:
    return cls.__module__.split(".")[0] == "grasppanda"


def seeds_per_frame() -> str:
    """How many seeds the seed-based methods pick per frame, read from their configs."""
    from grasppanda.config import Config

    found = {
        Config.load(config)["model"]["proposal"].get("num_seeds") for config in METHODS.values()
    }
    counts = sorted(str(count) for count in found if count)
    if len(counts) == 1:
        return f"{counts[0]} per frame in every seed-based method"
    return f"{' to '.join([counts[0], counts[-1]])} per frame in the seed-based methods"


def _card(card: Card) -> list[str]:
    chips = _chips()
    scopes = list(dict.fromkeys(chips.scope_chip(slot) for slot in card.slots))
    keys = " ".join(f"`--set {CLI_KEYS.get(slot, slot)}=`" for slot in card.slots[:2])
    counts = " · ".join(option_count(slot) for slot in card.slots)
    more = " · ".join(f"[{label}]({page})" for label, page in card.more)
    return [
        f"-   :material-{card.icon}:{{ .lg .middle }} **[{card.title}]({card.page})**",
        "",
        "    ---",
        "",
        f"    {card.task}" + (f" By family: {more}." if more else ""),
        "",
        f"    {' '.join(scopes)} {counts}",
        "",
        f"    {keys}" + (" …" if len(card.slots) > 2 else ""),
        "",
    ]


def slots_index(records: Records | None = None) -> str:
    """docs/slots/index.md. It shows no measured value, so ``records`` changes nothing."""
    del records
    chips = _chips()
    infos = chips.methods()
    own = [info.name for info in infos if info.family != "seed-based"]
    total = chips.option_count()
    scopes = {key: {chips.scope(slot) for slot in card.slots} for key, card in SLOTS.items()}
    for_all = [card.title for key, card in SLOTS.items() if scopes[key] == {"all"}]
    for_all = [for_all[0], *[f"the {title.lower()}" for title in for_all[1:]]]
    hggd = [card.title.lower() for key, card in SLOTS.items() if scopes[key] == {"hggd"}]
    links = " · ".join(f"[{info.name}](../{info.page}#the-slots)" for info in infos)
    lines = [
        "---",
        "hide: [toc]",
        "---",
        "",
        # The title first: mkdocs takes a page's title from a heading only when it leads.
        "# Components",
        "",
        "<!-- Generated by tools/make_combination_docs.py from the presets, the option lists of",
        "     the methods and tools/docs_chips.py. Do not edit by hand. -->",
        "",
        "A grasp detector in GraspPanda is a sequence of stages. Each stage is a **slot**, a "
        "config entry that `--set <slot>=<option>` replaces with another component. The "
        f"slots hold {total} options.",
        "",
        f"The seed-based methods share one skeleton and its slots. {' and '.join(own)} reads "
        f"images and has one slot of its own, the {' and the '.join(hggd)}. "
        f"{_join_words(for_all)} apply to every method.",
        "",
        *pipeline_figure(),
        "",
        "## Slots by method",
        "",
        *scope_table(),
        "",
        "## Slots",
        "",
        '<div class="grid cards" markdown>',
        "",
        *[line for card in SLOTS.values() for line in _card(card)],
        "</div>",
        "",
        "## Related pages",
        "",
        "- [Explorer](../explorer/index.md): probe and training check results of every option "
        "under every method, with the command.",
        "- [Component combinations](../evidence/index.md): verification levels and result values.",
        f"- Slots of each method: {links}.",
        "",
        "## Terms",
        "",
        '??? note "Seed, preset, contract, adapter, label set"',
        "",
        "    - **Seed**: a point of the scene at which a grasp is predicted. The seed proposal "
        f"selects the seeds ({seeds_per_frame()}).",
        "    - **Preset**: a YAML file with a component and its settings for table-top depth "
        "point clouds. Its name follows `--set <slot>=`.",
        "    - **Contract**: the input and output that a component declares. `grasppanda "
        "compose` compares contracts before it builds anything and refuses a mismatch with a "
        "fix.",
        "    - **Adapter**: a wrapper that `grasppanda compose` puts around a scene encoder to "
        "match the input of the next stage.",
        "    - **Label set**: the grasp labels a head trains on, *dense* (every view, angle and "
        "depth of a labeled point) or *compact* (the best grasp per view). A head, its "
        "assigner and the dataset section use the same label set.",
    ]
    return "\n".join(lines).rstrip() + "\n"


#: The pipeline figure of ``tools/make_brand_assets.py``, one file per color scheme.
PIPELINE = ("../assets/pipeline.png", "../assets/pipeline-dark.png")
PIPELINE_ALT = (
    "Pipeline of the two detector families on GraspNet-1Billion and GraspClutter6D: the slots "
    "of the seed-based skeleton, the image encoder and fixed stages of HGGD, and the "
    "post-processing and training recipe of all methods"
)


def pipeline_figure() -> list[str]:
    """The pipeline in the reader's color scheme, each image a link to itself at full size."""
    light, dark = PIPELINE
    return [
        f"[![{PIPELINE_ALT}]({light}#only-light)]({light})",
        f"[![{PIPELINE_ALT}]({dark}#only-dark)]({dark})",
        "",
        f"<small>Open the figure at full size: [light]({light}) · [dark]({dark}).</small>",
    ]


def _number(count: int) -> str:
    """A small count in words, as a sentence writes it."""
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    return words[count] if 0 <= count < len(words) else str(count)


def scope_table() -> list[str]:
    """``docs_chips.scope_matrix`` without its column "Applies to": the marks under the six
    methods say it, every card names the scope as a chip, and eight columns do not fit the
    width of a page."""

    def without_scope(line: str) -> str:
        cells = line.split("|")
        return "|".join([*cells[:2], *cells[3:]])

    return [without_scope(line) for line in _chips().scope_matrix("../")]


def _join_words(words: list[str]) -> str:
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


# ------------------------------------------------------------------------- staleness


def experimental() -> dict[Path, str]:
    """Every composed config under ``configs/experimental`` → what compose writes for it."""
    return {path: recompose(path).text(path) for path in sorted(EXPERIMENTAL.glob("*.yaml"))}


def expected() -> dict[Path, str]:
    pages = experimental()
    if DATA.is_file():
        pages[PAGE] = page()
        pages[EVIDENCE_INDEX] = evidence_index()
        pages[SLOTS_INDEX] = slots_index(Records(measured()["cells"]))
    return pages


def stale() -> list[Path]:
    return [
        path
        for path, content in expected().items()
        if not path.is_file() or path.read_text(encoding="utf-8") != content
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 when stale")
    args = parser.parse_args(argv)
    if args.check:
        outdated = stale()
        for path in outdated:
            print(f"stale: {path.relative_to(REPO)} (run python -m tools.make_combination_docs)")
        return 1 if outdated else 0
    for path, content in expected().items():
        changed = not path.is_file() or path.read_text(encoding="utf-8") != content
        path.write_text(content, encoding="utf-8")
        print(f"{'wrote' if changed else 'unchanged'} {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
