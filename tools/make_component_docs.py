"""Generate the registered-class catalogue and the composition tables of the documentation.

The pages are read from the registries, the contract rules and the configs under ``configs/``:

* ``docs/components.md`` (*Registered classes*) is written whole: per registry, the config
  key it fills and, folded, every registered class with its contract attributes, status,
  source and the configs that use it (the page form of ``grasppanda components``).
* ``docs/advanced_guides/swapping.md`` (*Composition rules*) is hand-written text with
  generated regions between ``<!-- generated:NAME:begin -->`` and
  ``<!-- generated:NAME:end -->`` markers: the refusal kinds, the placement of each scene
  encoder under each seed-based method, the stage pairs that the rules accept, the number
  of legal sets of stages and the composed configs under ``configs/experimental/``.
* ``docs/advanced_guides/stage_sets.json`` holds every legal set of stages, one per line.

Run it after adding or changing a component, a contract attribute or a config::

    python -m tools.make_component_docs           # rewrite
    python -m tools.make_component_docs --check   # exit 1 and name what is stale

``tests/unit/test_components_catalogue.py`` runs the check.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from grasppanda.cli.components import (
    CONTRACT_FIELDS,
    SLOTS,
    Entry,
    collect,
    render_value,
)
from grasppanda.config import Config, ConfigError
from grasppanda.models.base import configured_width
from grasppanda.models.detectors.seed_based import (
    STAGE_REGISTRIES,
    SeedGraspDetector,
    stage_contract_problems,
)
from grasppanda.registry import BACKBONES, DETECTORS, GROUPERS, INJECTED, component_parameters

REPO = Path(__file__).resolve().parents[1]
COMPONENTS_PAGE = REPO / "docs" / "components.md"
SWAPPING_PAGE = REPO / "docs" / "advanced_guides" / "swapping.md"

TITLES = {
    "DETECTORS": "Detectors",
    "BACKBONES": "Scene encoders",
    "IMAGE_ENCODERS": "Image encoders",
    "PROPOSALS": "Seed proposals",
    "SAMPLERS": "Seed samplers",
    "VIEWS": "View stages",
    "ASSIGNERS": "Assigners",
    "GROUPERS": "Groupers",
    "HEADS": "Head bundles",
    "LOSSES": "Primitive losses",
    "POSTPROCESSORS": "Post-processors",
    "DATASETS": "Datasets",
    "TRANSFORMS": "Transforms",
    "EVALUATORS": "Evaluators",
    "HOOKS": "Hooks",
    "OPTIMIZERS": "Optimizers",
    "SCHEDULERS": "Schedulers",
}
YES, NO = "✓", "✗"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _needs(extras: tuple[str, ...]) -> str:
    """Extras as they are named in `pip install -e ".[<extra>]"`; a library with one
    extra per build shows the first and says that there are others."""
    from grasppanda.utils.imports import EXTRA_BUILDS

    cells = []
    for extra in extras:
        builds = EXTRA_BUILDS.get(extra)
        cells.append(f"`{builds[0]}` (or another `{extra}-*` build)" if builds else f"`{extra}`")
    return ", ".join(cells) or "—"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows]
    return lines


def _code(value: Any) -> str:
    text = render_value(value)
    return text if text == "—" else f"`{text}`"


# ------------------------------------------------------------------ components page


def _chips() -> Any:
    """``tools/docs_chips.py``: the scopes and the chips every page shares."""
    name = "docs_chips"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


#: Registry → the slot whose options it holds. A registry of the toolbox itself (detectors,
#: datasets, transforms, evaluators) has none, and so no scope chip.
REGISTRY_SLOTS = {
    "BACKBONES": "backbone",
    "IMAGE_ENCODERS": "image_encoder",
    "PROPOSALS": "proposal",
    "SAMPLERS": "proposal",
    "VIEWS": "view",
    "ASSIGNERS": "assigner",
    "GROUPERS": "grouper",
    "HEADS": "head",
    "LOSSES": "loss",
    "POSTPROCESSORS": "post",
    "HOOKS": "hooks",
    "OPTIMIZERS": "optimizer",
    "SCHEDULERS": "schedule",
}


def _indent(lines: list[str]) -> list[str]:
    return [f"    {line}".rstrip() for line in lines]


#: Registry → (config key, what its classes do), as the page states it.
REGISTRY_TEXT = {
    "DETECTORS": ("model", "A complete method. A seed-based detector holds the six stages below."),
    "BACKBONES": ("model.backbone", "Point cloud to features, on every point or on a subsample."),
    "IMAGE_ENCODERS": ("model.image_encoder", "RGB or RGB-D image to feature maps."),
    "PROPOSALS": ("model.proposal", "Scene features to seed points."),
    "SAMPLERS": (
        "model.proposal.sampler",
        "Selection of the seeds among the candidate points of a proposal.",
    ),
    "VIEWS": ("model.view", "One approach direction per seed."),
    "ASSIGNERS": ("model.assigner", "Matching of seeds and views to grasp labels, in training."),
    "GROUPERS": ("model.grouper", "One local crop per seed, aligned with its approach direction."),
    "HEADS": ("model.head", "Prediction layers, target encoder, loss and decoder as one unit."),
    "LOSSES": ("<stage>.<name>_loss", "Loss of one predicted quantity of a stage."),
    "POSTPROCESSORS": (
        "evaluation.variants.<name>[i]",
        "Filtering and reordering of the predicted grasps at inference.",
    ),
    "DATASETS": ("data.<split>.dataset", "Frames with optional supervision."),
    "TRANSFORMS": (
        "data.<split>.dataset.preprocess[i]",
        "Preprocessing and augmentation steps of a dataset, also under `transforms[i]`.",
    ),
    "EVALUATORS": ("evaluation.evaluator", "Benchmark protocol from prediction files to scores."),
    "HOOKS": ("hooks[i]", "Actions around the training loop."),
    "OPTIMIZERS": ("optimizer", "The optimizers of `torch.optim`, by class name."),
    "SCHEDULERS": ("scheduler", "The schedulers of `torch.optim.lr_scheduler`, by class name."),
}
#: Contract attribute → its definition on the page.
FIELD_TEXT = {
    "required_inputs": "Observation fields that the detector reads. The dataset provides them.",
    "needs_supervision": (
        "Fields of the training supervision that the component reads, each with the option "
        "that enables it (`objects` are the dense label grids). The config check compares "
        "them with the fields that the training dataset serves."
    ),
    "output": (
        "Location of the returned features: `dense` on every input point, `subsampled` on a "
        "furthest-point subsample. A proposal reads one kind."
    ),
    "requires": "Kind of scene features that the proposal reads: `dense`, `subsampled` or `any`.",
    "seed_scores": (
        "Per-seed scores that the stage predicts and supervises. Each score has one owner per "
        "detector."
    ),
    "needs": (
        "Inputs of the sampler besides the coordinates: `scores` (one value per candidate), "
        "`feats` (the scene features). The proposal provides them."
    ),
    "label_formats": "Kinds of matched labels from which the view stage computes its targets.",
    "needs_matched": (
        "Optional fields of the matched labels that the stage reads. The assigner returns them."
    ),
    "applies_seed_weights": (
        "Whether the losses apply the per-seed weight of the assigner. A stage without it "
        "gives a warning next to an assigner that returns weights."
    ),
    "label_format": (
        "Kind of matched labels: `dense` (angle × depth grids per view) or `compact` (one "
        "grasp per point and view). Assigner and head bundle use the same kind."
    ),
    "optional_outputs": (
        "Optional fields of the matched labels that the assigner returns, each with the "
        "option that enables it."
    ),
    "support": (
        "Points that a crop gathers: `seeds` (the seeds with their learned features) or "
        "`scene` (raw scene coordinates)."
    ),
    "out_axes": "Named axes of the crop features. They equal `in_axes` of the head bundle.",
    "in_axes": "Named axes of the crop features that the head bundle reads.",
    "score_kind": (
        "Meaning of the decoded grasp score. Scores of different kinds are not comparable."
    ),
    "accepts": (
        "Kinds of loss term that the loss fits: `class` (logits against class indices), "
        "`unit` (a target in [0, 1]), `value` (an unbounded target), `bins` (logits against "
        "a fractional bin position)."
    ),
    "prediction": "Form in which the loss reads a `unit` term: `value` or `logit`.",
}
assert set(REGISTRY_TEXT) == set(SLOTS), "a registry without its text on the page"
assert {name for fields in CONTRACT_FIELDS.values() for name in fields} <= set(FIELD_TEXT)
#: Verification level → its definition, in the order of the page.
STATUS_TEXT = {
    "weights-verified": (
        "Released weights load with strict key matching, and the outputs match the official "
        "implementation ([Encoder verification](model_zoo_backbones.md))."
    ),
    "tested": "Unit tests on the CPU cover the contract and the behavior of the class.",
    "bridge": (
        "Adapter around a library of an optional extra. The unit tests cover the adapter: "
        "contract, shapes, gradients."
    ),
    "—": "The class declares no status.",
}


def _registry_head(registry: str) -> str:
    """The line under a registry's heading: its config key, what its classes do, the
    methods its slot applies to and the page of its options."""
    where, role = REGISTRY_TEXT[registry]
    text = f"Config key: `{where}`. {role}"
    slot = REGISTRY_SLOTS.get(registry)
    if slot is None:
        return text
    chips = _chips()
    # the chip and the link stay together when the sentence fills the line
    scope = f"{chips.scope_chip(slot)} [Options]({chips.SLOT_PAGES[slot]})"
    return f'{text} <span class="gp-nowrap">{scope}</span>'


def components_page() -> str:
    entries = collect(in_tree_only=False)
    by_registry: dict[str, list[Entry]] = {}
    for entry in entries:
        if entry.in_tree or entry.registry in ("OPTIMIZERS", "SCHEDULERS"):
            by_registry.setdefault(entry.registry, []).append(entry)
    statuses = {entry.status or "—" for members in by_registry.values() for entry in members}
    if statuses - set(STATUS_TEXT):
        raise SystemExit(f"status without a definition: {sorted(statuses - set(STATUS_TEXT))}")
    lines = [
        "<!-- Generated by tools/make_component_docs.py from the registries. Do not edit by",
        "     hand: run `python -m tools.make_component_docs` after changing a component. -->",
        "",
        "# Registered classes",
        "",
        "The classes that a config names with `type:`, by registry. The tables are generated "
        "from the registries, the contract attributes of each class and the configs under "
        "`configs/`.",
        "",
        "```bash",
        "grasppanda components                    # every registry",
        "grasppanda components --slot backbones   # one registry",
        "grasppanda components PTv3               # one class with its options and configs",
        "grasppanda components --json             # JSON output",
        "```",
        "",
        "[Composition rules](advanced_guides/swapping.md) lists the rules that compare the "
        "contract attributes. [Measured combinations](advanced_guides/measured_combinations.md) "
        "lists the probe results of each option under each method.",
        "",
        "## Columns",
        "",
        "- **Class**: The registered name, the value of `type:`.",
        "- **Contract attributes**: The class attributes that the contract rules compare. "
        "Each registry defines its own.",
        "- **Status**: The verification level of the class ([Status](#status)).",
        "- **Source**: The paper, method or library that the class implements, and the origin "
        "of the code. Third-party code is listed in `THIRD_PARTY_NOTICES.md`.",
        "- **Description**: The first sentence of the class docstring.",
        '- **Extras**: Optional dependencies, installed with `pip install -e ".[<extra>]"`.',
        "- **Configs**: The configs under `configs/` whose resolved tree names the class.",
        "",
        "## Status",
        "",
        *(f"- `{value}`: {text}" for value, text in STATUS_TEXT.items()),
        "",
        "A status carries no information on grasp-detection AP.",
        "",
    ]
    for registry in [name for name in SLOTS if name in by_registry]:
        members = by_registry[registry]
        lines += [f"## {TITLES[registry]}", "", _registry_head(registry), ""]
        if registry in ("OPTIMIZERS", "SCHEDULERS"):  # library classes by name, ours in a table
            # Which classes exist depends on the installed PyTorch, so the page does not
            # list them: it would differ from one environment to the next.
            lines += [
                "Any class of the installed PyTorch, by name. "
                f"`grasppanda components --slot {registry.lower()}` lists them.",
                "",
            ]
            members = [entry for entry in members if entry.in_tree]
            if not members:
                continue
        fields = CONTRACT_FIELDS.get(registry, ())
        with_needs = any(entry.extras for entry in members)
        headers = ["Class", *(f"`{name}`" for name in fields), "Status", "Source"]
        headers += ["Description"] + (["Extras"] if with_needs else []) + ["Configs"]
        rows = []
        for entry in members:
            row = [f"`{entry.name}`"]
            row += [_code(entry.contract[f]) if f in entry.contract else "—" for f in fields]
            row += [f"`{entry.status}`" if entry.status else "—", entry.source or "—"]
            row += [entry.summary]
            if with_needs:
                row += [_needs(entry.extras)]
            row += ["<br>".join(f"`{config}`" for config in entry.used_by) or "—"]
            rows.append(row)
        body = [f"- `{name}`: {FIELD_TEXT[name]}" for name in fields] + ([""] if fields else [])
        body += ["<div data-search-exclude markdown>", "", *_table(headers, rows), "", "</div>"]
        lines += ['??? note "Classes"', "", *_indent(body), ""]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------- compatibility data


def in_tree(registry_name: str) -> list[str]:
    return [entry.name for entry in collect([registry_name], in_tree_only=True)]


def reference_models() -> dict[str, dict[str, Any]]:
    """Detector type -> model node of its shipped reference model, seed-based only."""
    models = {}
    for path in sorted((REPO / "configs" / "_base_" / "models").glob("*.yaml")):
        model = Config.load(path, validate=False).to_dict().get("model") or {}
        if model.get("type") in DETECTORS and issubclass(
            DETECTORS.get(model["type"]), SeedGraspDetector
        ):
            models[model["type"]] = model
    return models


def _wraps(name: str) -> bool:
    """Whether a registered backbone wraps another backbone."""
    params, _ = component_parameters(BACKBONES.get(name))
    return "backbone" in params


def adapters() -> dict[str, str]:
    """Output kind an adapter produces -> its name. An adapter wraps another backbone.

    Wrappers that no contract asks for (point painting, ``compose_inserts = False``) are
    not adapters in this sense: nothing inserts them.
    """
    found = {}
    for name in in_tree("BACKBONES"):
        if _wraps(name) and getattr(BACKBONES.get(name), "compose_inserts", True):
            found[BACKBONES.get(name).output] = name
    return found


def _refusal(model: dict[str, Any]) -> list[str]:
    """Messages of the config check for a model, the width of the seed features aside.

    The tables are about kinds of features and labels. Whether an encoder's width fits a
    grouper that adds the seed features to its crops depends on options, and `compose`
    settles it (an `out_channels` option, or the grouper's `seed_projection`).
    """
    try:
        Config.from_dict({"model": model})
    except ConfigError as error:
        width = set()
        if all(isinstance(model.get(slot), dict) for slot in ("backbone", "grouper")):
            width = set(
                stage_contract_problems(backbone=model["backbone"], grouper=model["grouper"])
            )
        return [issue.message for issue in error.issues if issue.message not in width]
    return []


def encoder_verdicts() -> dict[str, dict[str, str]]:
    """Encoder -> detector type -> "" (its kind fits as is), an adapter name, or "refused"."""
    wrap, models = adapters(), reference_models()
    verdicts: dict[str, dict[str, str]] = {}
    for name in in_tree("BACKBONES"):
        if _wraps(name):
            continue
        verdicts[name] = {}
        for detector, model in models.items():
            if not _refusal({**model, "backbone": {"type": name}}):
                verdicts[name][detector] = ""
                continue
            verdicts[name][detector] = "refused"
            for adapter in wrap.values():
                wrapped = {"type": adapter, "backbone": {"type": name}}
                if not _refusal({**model, "backbone": wrapped}):
                    verdicts[name][detector] = adapter
    return verdicts


def assigner_variants() -> dict[str, dict[str, Any]]:
    """Label -> assigner node: every assigner as is, and with its optional fields on."""
    variants: dict[str, dict[str, Any]] = {}
    registry = STAGE_REGISTRIES["assigner"]
    for name in in_tree("ASSIGNERS"):
        variants[name] = {"type": name}
        params, _ = component_parameters(registry.get(name))
        switches = {
            option: value
            for switch in getattr(registry.get(name), "optional_outputs", {}).values()
            if switch is not None
            for option, value in [switch]
            if option in params and params[option].default != value
        }
        if switches:
            spelled = ", ".join(
                f"{option}: {str(value).lower() if isinstance(value, bool) else value}"
                for option, value in switches.items()
            )
            variants[f"{name} ({spelled})"] = {"type": name, **switches}
    return variants


def proposal_variants() -> dict[str, dict[str, Any]]:
    """Label -> proposal node: every proposal as is, and with the option that leaves a
    seed score to another stage where it has one (``without_seed_score``)."""
    variants: dict[str, dict[str, Any]] = {}
    registry = STAGE_REGISTRIES["proposal"]
    for name in in_tree("PROPOSALS"):
        variants[name] = {"type": name}
        cls = registry.get(name)
        params, _ = component_parameters(cls)
        defaults = {
            key: param.default
            for key, param in params.items()
            if param.default is not param.empty and param.default is not INJECTED
        }
        for score in cls.seed_scores:
            leave = cls.without_seed_score(defaults, score)
            if not isinstance(leave, dict) or leave.get("type", name) != name:
                continue
            switches = {k: v for k, v in leave.items() if k != "type" and defaults.get(k) != v}
            spelled = ", ".join(f"{option}: {value}" for option, value in switches.items())
            variants[f"{name} ({spelled})"] = {"type": name, **switches}
    return variants


class _Kind:
    """Stand-in for "any encoder of this output kind" in a contract check."""

    def __init__(self, output: str) -> None:
        self.cls = type(f"a {output} encoder", (), {"output": output})


def stage_variants() -> dict[str, dict[str, Any]]:
    """Slot -> label -> what to hand to the contract rules."""
    variants: dict[str, dict[str, Any]] = {
        "backbone": {kind: _Kind(kind).cls for kind in ("dense", "subsampled")},
        "assigner": assigner_variants(),
        "proposal": proposal_variants(),
    }
    for slot, registry in (
        ("view", "VIEWS"),
        ("grouper", "GROUPERS"),
        ("head", "HEADS"),
    ):
        variants[slot] = {name: {"type": name} for name in in_tree(registry)}
    return variants


def legal_stage_sets() -> list[dict[str, str]]:
    """Every combination of stage variants the contract rules accept, by label."""
    variants = stage_variants()
    slots = ["backbone", "proposal", "view", "assigner", "grouper", "head"]
    legal = []
    for labels in itertools.product(*(variants[slot] for slot in slots)):
        chosen = {slot: variants[slot][label] for slot, label in zip(slots, labels)}
        if not stage_contract_problems(**chosen):
            legal.append(dict(zip(slots, labels)))
    return legal


def _first_sentence(message: str) -> str:
    match = re.match(r"(.+?\.)(?:\s|$)", message)
    return match.group(1) if match else message


def pair_table(row_slot: str, column_slot: str) -> Iterator[str]:
    """A Markdown table of pairwise results with the reasons numbered below it."""
    variants = stage_variants()
    reasons: list[str] = []
    rows = []
    for row_label, row in variants[row_slot].items():
        cells = [f"`{row_label}`"]
        for column in variants[column_slot].values():
            problems = stage_contract_problems(**{row_slot: row, column_slot: column})
            if not problems:
                cells.append(YES)
                continue
            # Each reason is the first sentence of the error, after the kind of refusal.
            reason = " ".join(
                f"[{getattr(problem, 'kind', 'unclassified')}] {_first_sentence(problem)}"
                for problem in problems
            )
            if reason not in reasons:
                reasons.append(reason)
            cells.append(f"{NO} ({reasons.index(reason) + 1})")
        rows.append(cells)
    head = f"{row_slot} ↓ · {column_slot} →"
    yield from _table([head, *(f"`{label}`" for label in variants[column_slot])], rows)
    if reasons:
        yield ""
        yield from (f"{index}. {reason}" for index, reason in enumerate(reasons, start=1))


# ------------------------------------------------------------------ swapping regions


def method_models() -> dict[str, dict[str, Any]]:
    """Seed-based method → the model node of its shipped config, in page order."""
    from grasppanda.combine.grid import METHODS

    return {
        name: Config.load(REPO / "configs" / f"{config}.yaml", validate=False).to_dict()["model"]
        for name, config in METHODS.items()
    }


def method_encoder_verdicts() -> dict[str, dict[str, str]]:
    """Encoder → method → "" (its kind fits as is), an adapter name, or "refused": the
    results of :func:`encoder_verdicts` on the shipped model of each method."""
    wrap, models = adapters(), method_models()
    verdicts: dict[str, dict[str, str]] = {}
    for name in in_tree("BACKBONES"):
        if _wraps(name):
            continue
        verdicts[name] = {}
        for method, model in models.items():
            if not _refusal({**model, "backbone": {"type": name}}):
                verdicts[name][method] = ""
                continue
            verdicts[name][method] = "refused"
            for adapter in wrap.values():
                wrapped = {"type": adapter, "backbone": {"type": name}}
                if not _refusal({**model, "backbone": wrapped}):
                    verdicts[name][method] = adapter
    return verdicts


def _encoders_region() -> str:
    verdicts = method_encoder_verdicts()
    methods = list(method_models())
    entries = {entry.name: entry for entry in collect(["BACKBONES"], in_tree_only=True)}
    headers = ["Encoder", "`output`", "Width", "Status", "Extras", *methods]
    rows = []
    for name, per_method in verdicts.items():
        entry = entries[name]
        settable = "out_channels" in component_parameters(BACKBONES.get(name))[0]
        declared = configured_width({"type": name})
        width = ("once built" if declared is None else f"{declared}") + (
            " (`out_channels`)" if settable else ""
        )
        row = [f"`{name}`", f"`{entry.contract['output']}`", width, f"`{entry.status}`"]
        row += [_needs(entry.extras)]
        for method in methods:
            verdict = per_method[method]
            row.append(YES if not verdict else NO if verdict == "refused" else f"in `{verdict}`")
        rows.append(row)
    kinds = Counter(entries[name].contract["output"] for name in verdicts)
    refused = sorted(
        {name for name, per_method in verdicts.items() if "refused" in per_method.values()}
    )
    summary = (
        f"The registry holds {len(verdicts)} scene encoders besides adapters and wrappers: "
        + ", ".join(f"{count} return `{kind}` features" for kind, count in sorted(kinds.items()))
        + ". "
    )
    if refused:
        summary += (
            "Refused under at least one method, also inside an adapter: "
            + ", ".join(f"`{name}`" for name in refused)
            + "."
        )
    else:
        summary += (
            "The rules accept each encoder under each seed-based method, alone or inside "
            "the adapter that `grasppanda compose` inserts."
        )
    widths = method_seed_widths()
    legend = [
        f"- {YES}: the encoder output is the kind of features that the proposal of the "
        "method reads.",
        "- in `<adapter>`: the rules refuse the encoder alone and accept "
        "`{type: <adapter>, backbone: {type: <encoder>}}`.",
        "- Width: the output channels with the constructor defaults "
        "(`Backbone.output_channels`). `(out_channels)` marks an encoder with an option of "
        "that name. `once built`: the width is known after the encoder is built.",
        "- Status: the verification level ([Registered classes](../components.md#status)).",
    ]
    legend += [
        f"- `{grouper}` of {method} adds the seed features to its crop features and "
        f"requires an encoder width of {width} channels. `grasppanda compose` sets "
        "`out_channels` of the encoder or selects the projected variant of the grouper."
        for method, (width, grouper) in widths.items()
    ]
    return "\n".join(
        [
            summary,
            "",
            '??? note "Scene encoders under each method"',
            "",
            *_indent(
                [
                    "<div data-search-exclude markdown>",
                    "",
                    *_table(headers, rows),
                    "",
                    "</div>",
                    "",
                    *legend,
                ]
            ),
        ]
    )


def method_seed_widths() -> dict[str, tuple[int, str]]:
    """Method → (seed width its shipped grouper fixes, the grouper), for the methods whose
    grouper fixes one (``Grouper.required_seed_channels``)."""
    found = {}
    for method, model in method_models().items():
        cls = GROUPERS.get(model["grouper"]["type"])
        params, _ = component_parameters(cls)
        defaults = {name: param.default for name, param in params.items()}
        width = cls.required_seed_channels({**defaults, **model["grouper"]})
        if width is not None:
            found[method] = (width, cls.__name__)
    return found


#: The pair tables of the swapping page: (row slot, column slot, title).
PAIRS = (
    ("backbone", "proposal", "Encoder output and proposal"),
    ("proposal", "view", "Proposal and view stage"),
    ("view", "assigner", "View stage and assigner"),
    ("assigner", "head", "Assigner and head bundle"),
    ("grouper", "head", "Grouper and head bundle"),
    ("view", "head", "View stage and head bundle"),
)


def _pairs_region() -> str:
    lines: list[str] = []
    for row_slot, column_slot, title in PAIRS:
        table = list(pair_table(row_slot, column_slot))
        rows = [line for line in table[2:] if line.startswith("|")]
        refused = sum(line.count(f"{NO} (") for line in rows)
        total = refused + sum(line.count(f"| {YES} ") for line in rows)
        title = f"{title}: {refused} of {total} pairs refused"
        lines += [f'??? note "{title}"', "", *_indent(table), ""]
    return "\n".join(lines).rstrip()


SLOT_ORDER = ("backbone", "proposal", "view", "assigner", "grouper", "head")
#: Where the list of every legal set of stages is published, beside the swapping page.
STAGE_SETS = REPO / "docs" / "advanced_guides" / "stage_sets.json"


def _labels(model: dict[str, Any]) -> tuple[str, ...]:
    """A shipped model as a set of stage variants (labels in :data:`SLOT_ORDER`)."""
    registry = STAGE_REGISTRIES["assigner"]
    labels = {slot: model[slot]["type"] for slot in SLOT_ORDER}
    labels["backbone"] = BACKBONES.get(model["backbone"]["type"]).output
    # An assigner with its optional fields switched on is a variant of its own.
    params, _ = component_parameters(registry.get(model["assigner"]["type"]))
    resolved = {name: param.default for name, param in params.items()} | model["assigner"]
    for label, variant in assigner_variants().items():
        if len(variant) > 1 and all(resolved.get(k) == v for k, v in variant.items()):
            labels["assigner"] = label
    return tuple(labels[slot] for slot in SLOT_ORDER)


def method_stage_sets() -> dict[str, tuple[str, ...]]:
    """Method → the set of stage variants of its shipped model, in page order."""
    return {method: _labels(model) for method, model in method_models().items()}


def _stage_sets_region() -> str:
    legal = legal_stage_sets()
    variants = stage_variants()
    total = 1
    for slot in variants:
        total *= len(variants[slot])
    keys = {tuple(chosen[slot] for slot in SLOT_ORDER) for chosen in legal}
    shipped = method_stage_sets()
    outside = {method: key for method, key in shipped.items() if key not in keys}
    if outside:  # a model the contracts would refuse cannot be shipped
        raise SystemExit(f"methods outside the legal stage sets: {outside}")
    kinds = list(variants["backbone"])
    counts = Counter((chosen["head"], chosen["backbone"]) for chosen in legal)
    rows = [
        [
            f"`{head}`",
            *(str(counts[head, kind]) for kind in kinds),
            ", ".join(method for method, key in shipped.items() if key[-1] == head) or "—",
        ]
        for head in variants["head"]
    ]
    return "\n".join(
        [
            f"The rules accept **{len(legal)} of {total}** combinations of the registered "
            "stage classes. An assigner with options that enable optional fields counts as "
            "two variants. A proposal with an option that leaves a seed score to the view "
            "stage counts as two variants.",
            "",
            *_table(["Head bundle", *(f"`{kind}` encoder" for kind in kinds), "Methods"], rows),
            "",
            f"[{STAGE_SETS.name}]({STAGE_SETS.name}) lists every set, one per line, as indices "
            "into `variants`. `methods` holds the set of each method config. "
            "[Sets of stages](measured_combinations.md#sets-of-stages) lists the probe results "
            "of a sample of the sets.",
        ]
    )


def stage_sets_json() -> str:
    """Every legal set of stages as a file: the variants of each slot once, and every set as
    the indices of its variants, one set per line."""
    legal = legal_stage_sets()
    variants = {slot: list(stage_variants()[slot]) for slot in SLOT_ORDER}
    index = {
        slot: {label: i for i, label in enumerate(labels)} for slot, labels in variants.items()
    }
    head = {
        "about": (
            "Combinations of stage variants of the seed-based methods that the contract rules "
            "accept. Each set holds the index of its variant in `variants`, slot by slot in "
            "the order of `slots`. Generated by tools/make_component_docs.py. Probe results of "
            "a sample: docs/advanced_guides/measured_combinations.json."
        ),
        "slots": list(SLOT_ORDER),
        "variants": variants,
        "methods": {
            method: [index[slot][label] for slot, label in zip(SLOT_ORDER, key, strict=True)]
            for method, key in method_stage_sets().items()
        },
        "count": len(legal),
    }
    body = json.dumps(head, indent=2, ensure_ascii=False)
    sets = [json.dumps([index[slot][chosen[slot]] for slot in SLOT_ORDER]) for chosen in legal]
    return (
        body[:-2] + ',\n  "sets": [\n' + ",\n".join(f"    {item}" for item in sets) + "\n  ]\n}\n"
    )


#: Refusal kind → (meaning, resolution), in the order of ``REFUSAL_KINDS``.
KIND_TEXT = {
    "structural": (
        "The components do not work together with any options.",
        "Select another component for one of the two slots.",
    ),
    "not-implemented": (
        "No registered component joins the two stages.",
        "Select another component for one of the two slots.",
    ),
    "fixed-by-compose": (
        "An adapter or an option that the config does not contain resolves the refusal.",
        "Compose the config with `grasppanda compose`, or add the adapter or option that the "
        "message names.",
    ),
    "not-a-combination": (
        "Two options of the config disagree, or an option is missing.",
        "Set the option that the message names, or select the preset of the component.",
    ),
    "policy": (
        "The component runs model code from a hub repository.",
        "Set `accept_remote_code: true` in the node of the component.",
    ),
}


def _refusals_region() -> str:
    from grasppanda.combine.reach import REFUSAL_WORDS
    from grasppanda.config.errors import REFUSAL_KINDS

    if set(KIND_TEXT) != set(REFUSAL_KINDS) or set(REFUSAL_WORDS) != set(REFUSAL_KINDS):
        raise SystemExit(f"refusal kinds without a text: {sorted(REFUSAL_KINDS)}")
    rows = [[f"`{kind}`", REFUSAL_WORDS[kind], *KIND_TEXT[kind]] for kind in REFUSAL_KINDS]
    return "\n".join(_table(["Kind", "Label", "Meaning", "Resolution"], rows))


#: Composed configs of the repository, beside the method configs.
EXPERIMENTAL = REPO / "configs" / "experimental"


def experimental_configs() -> list[tuple[str, str, str]]:
    """(method, config name, request) of every composed config in ``configs/experimental/``,
    read from the header that ``grasppanda compose`` writes."""
    found = []
    for path in sorted(EXPERIMENTAL.glob("*.yaml")):
        header: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("#"):
                break
            match = re.match(r"#\s+(base|set)\s+(.+)$", line)
            if match and match.group(1) not in header:
                header[match.group(1)] = match.group(2).strip()
        if "base" not in header or "set" not in header:
            raise SystemExit(f"{path}: no compose header (base, set)")
        method = re.search(r"\(([^;)]+)", header["base"])
        found.append((method.group(1) if method else "—", path.stem, header["set"]))
    return found


def _configs_region() -> str:
    rows = []
    for method, name, request in experimental_configs():
        pairs = re.findall(r"(\S+) `([^`]+)`", request)
        sets = ", ".join(f"`{slot}={option}`" for slot, option in pairs) or request
        rows.append([method, f"`experimental/{name}`", sets])
    return "\n".join(_table(["Method", "Config", "`--set`"], rows))


def swapping_regions() -> dict[str, str]:
    return {
        "refusals": _refusals_region(),
        "encoders": _encoders_region(),
        "pairs": _pairs_region(),
        "stage-sets": _stage_sets_region(),
        "configs": _configs_region(),
    }


def apply_regions(text: str, regions: dict[str, str]) -> str:
    """Replace every generated region of a page; a missing marker is an error."""
    for name, body in regions.items():
        begin, end = f"<!-- generated:{name}:begin -->", f"<!-- generated:{name}:end -->"
        if begin not in text or end not in text:
            raise SystemExit(f"{SWAPPING_PAGE}: markers of region '{name}' not found")
        head, rest = text.split(begin, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{begin}\n{body}\n{end}{tail}"
    return text


def expected() -> dict[Path, str]:
    """Path -> content each generated page should have."""
    pages = {COMPONENTS_PAGE: components_page(), STAGE_SETS: stage_sets_json()}
    if SWAPPING_PAGE.is_file():
        current = SWAPPING_PAGE.read_text(encoding="utf-8")
        pages[SWAPPING_PAGE] = apply_regions(current, swapping_regions())
    return pages


def stale() -> list[Path]:
    """Generated pages whose content on disk is not what the code produces."""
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
            print(f"stale: {path.relative_to(REPO)} (run python -m tools.make_component_docs)")
        return 1 if outdated else 0
    for path, content in expected().items():
        changed = not path.is_file() or path.read_text(encoding="utf-8") != content
        path.write_text(content, encoding="utf-8")
        print(f"{'wrote' if changed else 'unchanged'} {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
