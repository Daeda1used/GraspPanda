"""``grasppanda compose``: turn "this method with that component" into a checked config.

    grasppanda compose --list                          # every slot: the methods it applies
                                                       # to, its presets, where each ran
    grasppanda compose economicgrasp/economicgrasp_sunet14_g1b-realsense_10e --list view
                                                       # the options of EconomicGrasp's view
                                                       # slot, with what was measured for each
    grasppanda compose --show backbone=ptv3            # one preset, with its notes
    grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \\
        --set backbone=ptv3 -o my_config.yaml
    grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e --set image_encoder=convnextv2-tiny

The command builds the combination from the base config and the presets, fits a new
encoder to what the method feeds and expects, inserts the encoder adapter the contracts
ask for (and lists it), runs the config check and prints the result of the contract rules
stage by stage. An accepted combination is written as a child config whose header holds
the command and the inserted settings; a refused one prints the conflict and the fix, and
nothing is written.

Exit status: 0 accepted, 1 refused by the contracts or the config check, 2 the request
itself is wrong (unknown slot, preset or component; a detector without slots; a base that
cannot be inherited from; an output file that exists).
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

from grasppanda.utils.console import style, table

__all__ = ["register"]


EPILOG = """\
slots, by the methods they apply to (in the order data flows, then the training recipe):
  HGGD only                image_encoder
  Seed-based methods       backbone  proposal  view  assigner  grouper  head  loss
  All methods              post  optimizer  schedule  hooks  augment  recipe
The seed-based methods are GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp
and FineGrasp. The five recipe presets written for the scene encoder (`model.backbone`)
apply to them only; compose refuses them under HGGD. A loss goes into a loss option of a
stage (`--set head.score_loss=focal`).
A choice is a preset (`grasppanda compose --list`) or a registered component by its type
(`grasppanda components --slot groupers`), which is then built with its own defaults.
`--set labels=dense|compact` sets the label set of the training data (by default the
head bundle's), `--unset key.path` puts an option back to the default of its component.

compose inserts the settings that resolve a refusal and lists them in its report: an
encoder adapter, an axis adapter between grouper and head, the projected grouper, the
assigner options a stage reads, graspness only for a proposal next to a view stage that
owns objectness, the decode option of a head, the label set of the head in the data
recipe. `--no-adapter` inserts none of these. Each refusal names its kind in brackets
(`refusal_kinds` in --json): structural (incompatible by design), not-implemented (not
supported), fixed-by-compose (requires a setting that compose adds), not-a-combination
(requires the settings of a preset) or policy (requires consent).

examples (one per method):
  grasppanda compose graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e --list view
  grasppanda compose gsnet/gsnet_sunet14_g1b-realsense_10e --set head.score_loss=quality-focal
  grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \\
      --set backbone=ptv3 -o sbg_ptv3.yaml
  grasppanda compose economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \\
      --set grouper=multi-scale --opts train.epochs=20 -o mine.yaml
  grasppanda compose mine.yaml --set view=healpix-768 -o mine2.yaml    # again from its base
  grasppanda compose finegrasp/finegrasp_sunet14_g1b-realsense_10e --set hooks=ema
  grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e --set image_encoder=convnextv2-tiny \\
      -o hggd_convnextv2.yaml

the base is a config that inherits fragments only, like the method configs under configs/
(a chain is two levels deep). A config that was composed is composed again from its own
base with both requests merged. Without -o the report is printed and no file is written.

exit status:
  0  accepted (and written, with -o)
  1  refused by the contract rules or the config check; nothing is written
  2  the request is wrong: unknown slot, preset or component, a detector without slots,
     a base that cannot be inherited from, or an output file that exists (see --force)

next: grasppanda probe <the composed config>
"""


def register(commands: Any) -> None:
    from grasppanda.combine.compose import command_parser

    parser = commands.add_parser(
        "compose",
        help="compose a config from a base config and presets, and check it",
        description=(
            "Compose a child config from a base config and one preset or registered component\n"
            "per --set. The contract rules and the config check decide whether the config is\n"
            "written."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command_parser(parser)
    parser.add_argument(
        "-o", "--output", metavar="FILE", help="file to write the composed config to"
    )
    parser.add_argument("--force", action="store_true", help="with -o: replace FILE when it exists")
    parser.add_argument(
        "--list",
        dest="list_presets",
        nargs="?",
        const="all",
        metavar="SLOT",
        help="list the presets of one slot (or of all slots) and the components without a "
        "preset; after a method config, list the options of its slots with the recorded "
        "results of each",
    )
    parser.add_argument("--show", metavar="SLOT=PRESET", help="print one preset file")
    parser.add_argument("--json", action="store_true", help="machine-readable report")
    parser.set_defaults(handler=run)


# ---------------------------------------------------------------------------- listings


def _stage_slots() -> dict[str, Any]:
    from grasppanda.models.detectors.seed_based import STAGE_REGISTRIES

    return dict(STAGE_REGISTRIES)


def _slot(name: str) -> str | None:
    """A slot by its name or by the plural `grasppanda components --slot` uses."""
    registries = _stage_slots()
    plural = {registry.name.lower(): slot for slot, registry in registries.items()}
    name = name.strip().lower()
    return name if name in registries else plural.get(name)


#: The component slot of the image-based family (HGGD).
IMAGE_SLOT = "image_encoder"
#: What the global listing says above its tables.
LIST_HEADER = (
    "Slots and their presets. Each slot names the methods it applies to. `runs under`: the\n"
    "methods the preset ran under on real frames, of those it is a swap under (a method that\n"
    "ships it is not counted; one short probe per method on GraspNet-1Billion RealSense).\n"
    "The options of one method, with every verification level:\n"
    "grasppanda compose <method config> --list."
)


def _list(which: str) -> int:
    from grasppanda.combine import options
    from grasppanda.combine.presets import LOSS_SLOT, POST_SLOT, presets
    from grasppanda.combine.reach import reach
    from grasppanda.combine.recipes import RECIPE_SLOTS, recipes
    from grasppanda.registry import IMAGE_ENCODERS, LOSSES, POSTPROCESSORS

    registries = {
        **_stage_slots(),
        IMAGE_SLOT: IMAGE_ENCODERS,  # the slot of HGGD, a detector family of its own
        LOSS_SLOT: LOSSES,
        POST_SLOT: POSTPROCESSORS,
    }
    found = presets()
    wanted = _slot(which) or which.strip()
    order = [slot for slot in options.SLOT_ORDER if slot in registries or slot in RECIPE_SLOTS]
    chosen = [slot for slot in order if which == "all" or slot == wanted]
    if not chosen:
        known = ", ".join(order)
        print(f"unknown slot '{which}'. Slots: {known}", file=sys.stderr)
        return 2
    color = sys.stdout.isatty()
    if which == "all":
        print(LIST_HEADER)
        print()
    for slot in chosen:
        scope = style(options.scope(slot), "gray", enabled=color)
        if slot in RECIPE_SLOTS:
            members = recipes().get(slot, {})
            several = " (several: a+b)" if slot in ("hooks", "augment") else ""
            head = f"  --set {slot}=<preset>{several}"
            columns = ["preset", "sets", "runs under", "what it is"]
        else:
            members = found.get(slot, {})
            target = "<stage>.<loss option>" if slot == LOSS_SLOT else slot
            head = f"  --set {target}=<preset or component>"
            columns = ["preset", "component", "runs under", "what it is"]
        print(style(slot, "bold", "cyan", enabled=color) + head + f"   · {scope}")
        if slot in RECIPE_SLOTS and any(f"{slot}/{name}" in _encoder_recipes() for name in members):
            print("  presets that name the scene encoder (`model.backbone`): seed-based only")
        if slot == IMAGE_SLOT:
            print(
                "  under a seed-based method an image encoder goes into the point-painting "
                "wrapper, written by hand\n  (backbone preset `image-painted`; no probe record)"
            )
        rows = [
            [name, preset.type, reach(slot, name).fraction, _short(preset.summary, 80)]
            for name, preset in members.items()
        ]
        if rows:
            print(table(columns, rows, enabled=color))
        if slot not in RECIPE_SLOTS:
            covered = {preset.type for preset in members.values()}
            bare = [name for name in registries[slot].names() if name not in covered]
            if bare:
                words = f"components without a preset: {', '.join(bare)}"
                print(textwrap.fill(words, 96, initial_indent="  ", subsequent_indent="    "))
        print()
    slots = [slot for slot in chosen if slot not in RECIPE_SLOTS]
    if not slots:
        print("One preset with its notes: grasppanda compose --show <slot>=<preset>.")
        return 0
    if LOSS_SLOT in slots:
        print(
            "a loss goes into a loss option of a stage and keeps the weight of the loss it\n"
            "replaces, e.g.\n"
            "  --set head.score_loss=quality-focal --set proposal.objectness_loss=focal\n"
            "The config check refuses a loss in a term of another kind and names those that fit.\n"
        )
    if POST_SLOT in slots:
        print(
            "post is a chain: join steps with `+` and set a main option with `=`, e.g.\n"
            "  --set post=collision+nms+top-k=50      (also: --post ... of test, infer, demo)\n"
        )
    print(
        "A component can also be named by its type (`--set grouper=CylinderGroup`): it is then\n"
        "built with its constructor defaults, which `grasppanda components <type>` lists.\n"
        "One preset with its notes: grasppanda compose --show <slot>=<preset>."
    )
    return 0


def _encoder_recipes() -> dict[str, tuple[str, ...]]:
    """Recipe presets that name the scene encoder → the methods they apply to."""
    from grasppanda.combine.grid import RECIPE_ENCODER_PRESETS

    return dict(RECIPE_ENCODER_PRESETS)


def _method_list(base: str, which: str, as_json: bool) -> int:
    """``compose <method config> --list [<slot>]``: the options of the method's slots."""
    from grasppanda.combine import options

    try:
        method, note = options.method_of(base)
        slot = None if which == "all" else (_slot(which) or which.strip())
        found = options.report(method, slot, note) if as_json else options.listing(method, slot)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    if as_json:
        print(json.dumps(found, indent=2, ensure_ascii=False))
    else:
        print(options.render(found, color=sys.stdout.isatty(), note=note))
    return 0


def _short(summary: str, limit: int = 96) -> str:
    """A summary cut at a word boundary, for a table in a terminal."""
    if len(summary) <= limit:
        return summary
    return summary[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"


def _show(text: str) -> int:
    from grasppanda.combine import recipes
    from grasppanda.combine.presets import PresetError, find, presets

    slot, separator, name = text.partition("=")
    known = {*presets(), *recipes.RECIPE_SLOTS}
    if not separator or (_slot(slot) is None and slot.strip() not in known):
        print(
            f"--show takes `slot=preset`, for example `backbone=ptv3`; got '{text}'. "
            f"Slots: {', '.join(dict.fromkeys([*_stage_slots(), *sorted(known)]))}. "
            "`grasppanda compose --list` shows the presets.",
            file=sys.stderr,
        )
        return 2
    try:
        if slot.strip() in recipes.RECIPE_SLOTS:
            preset = recipes.find(slot.strip(), name.strip())
        else:
            preset = find(_slot(slot) or slot.strip(), name.strip())
    except PresetError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"# {preset.location}")
    sys.stdout.write(preset.path.read_text(encoding="utf-8"))
    return 0


# ------------------------------------------------------------------------------ report


def _paragraph(mark: str, text: str) -> None:
    """Print ``text`` after ``mark``, wrapped, with the following lines indented under it."""
    lines = textwrap.wrap(text, 96, break_long_words=False, break_on_hyphens=False) or [""]
    print(f"  {mark} {lines[0]}")
    for line in lines[1:]:
        print(f"    {line}")


def _kind(refusal: Any) -> str:
    """The kind of a refusal (a contract problem or an issue of the config check)."""
    return getattr(refusal, "kind", None) or "unclassified"


def _report(composition: Any, written: Path | None, color: bool) -> None:
    ok = style("✓", "bold", "green", enabled=color)
    bad = style("✗", "bold", "red", enabled=color)
    print(style(composition.command, "bold", enabled=color))
    print()
    if composition.stages:
        rows = [
            [slot, name, composition.origins[slot]] for slot, name in composition.stages.items()
        ]
        print(table(["slot", "component", "from"], rows, enabled=color))
        print()
    if composition.actions:
        print(style("changes made by compose", "bold", enabled=color))
        for action in composition.actions:
            _paragraph("•", action)
        print()
    if composition.seed_based:
        print(style("contracts", "bold", enabled=color))
        shown: set[str] = set()
        for verdict in composition.verdicts:
            label = " · ".join(verdict.slots)
            new = [problem for problem in verdict.problems if problem not in shown]
            if not verdict.problems:
                print(f"  {ok} {label}")
            elif new:
                for problem in new:
                    _paragraph(bad, f"{label} [{_kind(problem)}]: {problem}")
            else:
                print(f"  {bad} {label}: as above")
            shown.update(verdict.problems)
        for problem in composition.problems:
            if problem not in shown:
                _paragraph(bad, f"whole stage set [{_kind(problem)}]: {problem}")
        for warning in composition.warnings:
            _paragraph(style("!", "bold", "yellow", enabled=color), f"warning: {warning}")
    else:
        _paragraph(
            "-",
            f"contracts: {composition.detector} is not built on the seed-based skeleton and "
            "has no stage contracts; the config check below decides.",
        )
    print()
    print(style("config check", "bold", enabled=color))
    if composition.accepted:
        print(f"  {ok} valid  (hash {composition.config_hash[:12]})")
    else:
        for issue in composition.issues:
            _paragraph(bad, f"{issue.path or '<file>'} [{_kind(issue)}]: {issue.message}")
        if not composition.issues:
            print(f"  {bad} refused by the contracts above")
    print()
    if not composition.accepted:
        print(
            f"{bad} refused: nothing was written. The messages above name the conflict and a fix."
        )
        for hint in composition.hints:
            _paragraph("→", hint)
    elif written is not None:
        print(f"{ok} written {written}")
        print(f"  next: grasppanda probe {written}")
    else:
        print(f"{ok} accepted. Pass -o FILE to write the config, or copy it from --json.")


def _json(composition: Any, written: Path | None, text: str) -> dict[str, Any]:
    return {
        "command": composition.command,
        "base": composition.base,
        "detector": composition.detector,
        "accepted": composition.accepted,
        "adapter": composition.adapter,
        "stages": composition.stages,
        "origins": composition.origins,
        "actions": composition.actions,
        "contracts": [
            {
                "slots": list(verdict.slots),
                "problems": list(verdict.problems),
                "kinds": [getattr(problem, "kind", None) for problem in verdict.problems],
            }
            for verdict in composition.verdicts
        ],
        "problems": composition.problems,
        "issues": [
            {"path": issue.path, "message": issue.message, "kind": issue.kind}
            for issue in composition.issues
        ],
        # Every reason the config is refused (problems, then issues as `path: message`),
        # and the kind of each: structural, not-implemented, fixed-by-compose,
        # not-a-combination or policy (grasppanda.config.errors.REFUSAL_KINDS).
        "refusal": composition.refusal(),
        "refusal_kinds": composition.refusal_kinds(),
        "warnings": composition.warnings,
        "hints": composition.hints,
        "config_hash": composition.config_hash,
        "output": None if written is None else str(written),
        "config": text,
    }


def _output_problem(composition: Any, target: Path, force: bool) -> str:
    """Why the composed config may not be written to ``target``; empty when it may."""
    from grasppanda.config import Config

    inherited = {path.resolve() for path in Config.load(composition.base_path).sources}
    if target.resolve() in inherited:
        return (
            f"{target} is the base config or a file it inherits from: writing the composed "
            "config there would make it inherit from itself. Choose another name for -o."
        )
    if target.exists() and not force:
        return f"{target} exists. Choose another name for -o, or pass --force to replace it."
    return ""


def run(args: argparse.Namespace) -> int:
    from grasppanda.combine.compose import ComposeError, compose
    from grasppanda.config import Config

    if args.list_presets:
        if args.base:
            return _method_list(args.base, args.list_presets, args.json)
        return _list(args.list_presets)
    if args.show:
        return _show(args.show)
    if not args.base:
        from grasppanda.combine.options import methods

        configs = "\n".join(f"  {config}" for config in methods().values())
        print(
            "compose needs a base config (or --list / --show): a config file, or one of "
            f"the method configs\n{configs}\n"
            "and one --set per slot: grasppanda compose <method config> --set <slot>=<option>. "
            "The slots and their options: grasppanda compose --list.",
            file=sys.stderr,
        )
        return 2

    def wrong(message: str) -> int:
        mark = style("✗", "bold", "red", enabled=sys.stderr.isatty())
        lines = textwrap.wrap(message, 96, break_long_words=False, break_on_hyphens=False)
        print(f"{mark} " + "\n  ".join(lines), file=sys.stderr)
        return 2

    try:
        composition = compose(
            args.base, args.sets, args.opts, adapters=args.adapters, unsets=args.unsets
        )
    except ComposeError as error:
        return wrong(str(error))
    written = None
    if composition.accepted and args.output:
        written = Path(args.output)
        problem = _output_problem(composition, written, args.force)
        if problem:
            return wrong(problem)
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(composition.text(written), encoding="utf-8")
        # The checks ran on a scratch copy; the file the user gets must load to the same config.
        if Config.load(written).digest() != composition.config_hash:
            written.unlink()
            return wrong(
                f"the file written to {written} does not load to the config that was checked; "
                "it was removed. Report this as a bug, with the command."
            )
    text = composition.text(written)
    if args.json:
        print(json.dumps(_json(composition, written, text), indent=2, ensure_ascii=False))
    else:
        _report(composition, written, sys.stdout.isatty())
    return 0 if composition.accepted else 1
