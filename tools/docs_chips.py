"""Shared vocabulary of the documentation generators.

The generators take method lists, slot scopes, chips and the names of the verification
columns from this module, so that the pages, the explorer and ``grasppanda compose --list``
(which reads :mod:`grasppanda.combine.reach`) use the same terms.

* methods: :func:`methods` (page order: the seed-based methods by year, then HGGD; venue
  and title from ``configs/<method>/metafile.yaml``);
* scope of a slot: :func:`scope` / :func:`scope_chip` (``All methods``,
  ``Seed-based methods``, ``HGGD only``) and :func:`scope_matrix` (slot × method);
* results of an option: :func:`reach_chip` (probe) and :func:`level2_chip` (training
  check), with the detail text as tooltip;
* pages and titles: :data:`SLOT_TITLES`, :data:`SLOT_PAGES`;
* protocol of the records: :func:`measured_on`.
"""

from __future__ import annotations

import functools
import html
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from grasppanda.combine import reach as reaching

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ROOT / "docs" / "advanced_guides" / "measured_combinations.json"
LEVEL2 = ROOT / "docs" / "advanced_guides" / "learns_like_reference.json"

#: Family → its name on the pages.
FAMILY_NAMES = {"seed-based": "Seed-based skeleton", "own": "Own family"}
#: Scope key → chip text.
SCOPE_TEXT = {
    "all": "All methods",
    "seed-based": "Seed-based methods",
    "hggd": "HGGD only",
}
#: Slot → its title on the pages.
SLOT_TITLES = {
    "image_encoder": "Image encoder",
    "backbone": "Scene encoder",
    "proposal": "Seed proposal",
    "view": "View",
    "assigner": "Assigner",
    "grouper": "Grouper",
    "head": "Head bundle",
    "loss": "Loss",
    "post": "Post-processing",
    "optimizer": "Optimizer",
    "schedule": "Schedule",
    "hooks": "Hooks",
    "augment": "Augmentation",
    "recipe": "Recipe",
}
#: Slot → the page that documents its options (relative to ``docs/``).
SLOT_PAGES = {
    "image_encoder": "slots/image_encoders.md",
    "backbone": "slots/scene_encoders.md",
    "proposal": "slots/proposal.md",
    "view": "slots/view.md",
    "assigner": "slots/head_loss.md",
    "grouper": "slots/grouper.md",
    "head": "slots/head_loss.md",
    "loss": "slots/losses.md",
    "post": "slots/post.md",
    "optimizer": "slots/recipe.md",
    "schedule": "slots/recipe.md",
    "hooks": "slots/recipe.md",
    "augment": "slots/recipe.md",
    "recipe": "slots/recipe.md",
}
#: The slots in the order of the data flow, followed by the training recipe.
SLOT_ORDER = tuple(SLOT_TITLES)


@dataclass(frozen=True)
class MethodInfo:
    """A method of the library.

    Attributes:
        name: The name used in tables (``GraspNet-baseline``).
        config: The method config, relative to ``configs/``, without ``.yaml``.
        folder: The folder under ``configs/`` and the stem of ``docs/methods/<stem>.md``.
        family: ``seed-based`` or ``own``.
        venue: The venue of the metafile (``CVPR 2020``).
        year: The year of the venue.
        title: The paper title.
        inputs: ``depth`` or ``RGB-D``.
    """

    name: str
    config: str
    folder: str
    family: str
    venue: str
    year: int
    title: str
    inputs: str

    @property
    def page(self) -> str:
        """The method page, relative to ``docs/``."""
        return f"methods/{self.folder}.md"


@functools.lru_cache(maxsize=1)
def methods() -> tuple[MethodInfo, ...]:
    """The methods in page order: the seed-based methods by year, then HGGD."""
    from grasppanda.combine.grid import FAMILIES, METHODS

    found = []
    for name, config in [*METHODS.items(), *FAMILIES.items()]:
        folder = config.split("/")[0]
        meta = yaml.safe_load((ROOT / "configs" / folder / "metafile.yaml").read_text())
        venue = str(meta["venue"])
        found.append(
            MethodInfo(
                name=name,
                config=config,
                folder=folder,
                family="seed-based" if name in METHODS else "own",
                venue=venue,
                year=int(venue.split()[-1]),
                title=str(meta.get("title", name)),
                inputs="RGB-D" if name in FAMILIES else "depth",
            )
        )
    return tuple(found)


def method(name: str) -> MethodInfo:
    return next(info for info in methods() if info.name == name)


@functools.cache
def slot_methods(slot: str) -> tuple[str, ...]:
    """The methods that have ``slot``, in page order."""
    from grasppanda.combine.options import method_slots

    return tuple(info.name for info in methods() if slot in method_slots(info.name))


def scope(slot: str) -> str:
    """``all``, ``seed-based`` or ``hggd``: the set of methods that have ``slot``.

    Raises:
        ValueError: For a slot whose methods are none of these sets.
    """
    under = set(slot_methods(slot))
    every = {info.name for info in methods()}
    seed = {info.name for info in methods() if info.family == "seed-based"}
    for key, members in (("all", every), ("seed-based", seed), ("hggd", every - seed)):
        if under == members:
            return key
    raise ValueError(f"slot {slot!r} applies to {sorted(under)}, which is not a known scope")


def chip(text: str, tone: str = "", title: str = "") -> str:
    """A chip: ``<span class="gp-chip gp-chip--ok">5/5</span>`` (tone ``ok``, ``warn``,
    ``no``, ``muted`` or none); ``title`` becomes its tooltip."""
    kind = f"gp-chip gp-chip--{tone}" if tone else "gp-chip"
    tip = f' title="{html.escape(title, quote=True)}"' if title else ""
    return f'<span class="{kind}"{tip}>{html.escape(text)}</span>'


def scope_chip(slot: str) -> str:
    return chip(SCOPE_TEXT[scope(slot)])


def reach(slot: str, name: str, level: str = "runs") -> reaching.Reach:
    """The methods under which option ``name`` of ``slot`` reached ``level``
    (:mod:`grasppanda.combine.reach`)."""
    return reaching.reach(slot, name, level)


def reach_chip(slot: str, name: str, level: str = "runs") -> str:
    """The fraction of methods as a chip, with the excluded methods and their reasons as
    tooltip."""
    found = reach(slot, name, level)
    return chip(found.fraction, found.tone, found.tail)


def level2(slot: str, name: str) -> reaching.Level2:
    return reaching.level2(slot, name)


def level2_chip(slot: str, name: str) -> str:
    found = level2(slot, name)
    return chip(found.fraction, found.tone, found.tail)


def scope_matrix(link: str = "") -> list[str]:
    """Markdown lines of the slot × method table.

    Args:
        link: Path prefix from the page to ``docs/`` (``../`` for a page one level down)
            for links to the component pages; ``""`` for no links.
    """
    names = [info.name for info in methods()]
    header = ["Slot", "Applies to", *names]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for slot in SLOT_ORDER:
        if not slot_methods(slot):
            continue
        title = SLOT_TITLES[slot]
        label = f"[{title}]({link}{SLOT_PAGES[slot]})" if link else title
        marks = ["✓" if name in slot_methods(slot) else "—" for name in names]
        lines.append("| " + " | ".join([label, SCOPE_TEXT[scope(slot)], *marks]) + " |")
    return lines


@functools.lru_cache(maxsize=1)
def _level2_settings() -> dict:
    if not LEVEL2.is_file():
        return {}
    return dict(json.loads(LEVEL2.read_text()).get("about", {}).get("settings", {}))


def measured_on(level: int = 1) -> str:
    """The protocol of the records as a noun phrase.

    Level 1: one probe (iterations and frames of the reference records). Level 2: one
    training check (the settings of ``learns_like_reference.json``).
    """
    if level == 2:
        settings = _level2_settings()
        return (
            f"{settings.get('iterations', 250)} training iterations on "
            f"{settings.get('frames', 8)} RealSense frames of one GraspNet-1Billion scene, seed "
            f"{settings.get('seed', 0)}, constant learning rate (FineGrasp: the warm-up of its "
            "config), compared with two runs of the unmodified method config under the same "
            "settings"
        )
    from grasppanda.combine.options import measured

    reference = measured().reference(methods()[0].name) or {}
    return (
        f"{reference.get('iterations', 20)} training iterations on "
        f"{reference.get('frames', 8)} RealSense frames of one GraspNet-1Billion scene, "
        "seed 0, one run per combination"
    )


#: Name and column header of the level-2 result, and the definition of its outcome
#: ``on a par``.
LEVEL2_NAME = "training check"
LEVEL2_HEADER = "Training check"
LEVEL2_MEANING = "every comparable loss term decreases as with the default component of the method"
#: ``Option.reason`` prefixes of entries that are not options: the adapters that compose
#: inserts and the point-painting wrappers.
_NOT_OPTIONS = ("an encoder adapter", "a wrapper around the encoder of the method")


@functools.cache
def options_of(slot: str) -> tuple[str, ...]:
    """Every option of ``slot`` that ``--set`` accepts, in the order of the records.
    Adapters and point-painting wrappers are excluded. A loss preset that is probed inside
    a head bundle is included."""
    from grasppanda.combine.options import _class_index, _extra_options

    skipped = {
        (option.slot, option.name)
        for _, option in _extra_options()
        if option.reason.startswith(_NOT_OPTIONS)
    }
    names = [name for key_slot, name in _class_index() if key_slot == slot]
    names = [name for name in names if (slot, name) not in skipped]
    if slot == "loss":
        names += [name for name in reaching.LOSS_INSIDE if name not in names]
    return tuple(dict.fromkeys(names))


def option_count(slot: str | None = None) -> int:
    """The number of options of ``slot`` (:func:`options_of`); of all slots for ``None``."""
    if slot is not None:
        return len(options_of(slot))
    return sum(len(options_of(name)) for name in SLOT_ORDER)
