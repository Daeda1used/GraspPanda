"""The options of every slot of a method: one list for the command line, the method pages
and the explorer (``grasppanda.combine.options``).

``grasppanda compose <method config> --list [<slot>]`` prints the list,
``tools/make_method_pages.py`` writes it into ``docs/methods/`` and the explorer shows it
per method. The tests compare the three with the grid and with each other, on the committed
records and on records of judge 2. The tests of the pages compare tables with the metafiles,
the configs and the records, and check the structure of the pages.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys

import pytest

from grasppanda.cli.main import main
from grasppanda.combine import options as option_lists
from grasppanda.combine import reach as reaching
from grasppanda.combine.grid import FAMILIES, METHODS, cells
from grasppanda.combine.levels import BELOW_REFERENCE, CAVEAT, LEVELS
from grasppanda.config import Config
from grasppanda.utils.imports import EXTRA_BUILDS

from .conftest import REPO
from .test_combine_levels import BALL, FINEGRASP_COLLISION, GSNET, POINTNEXT, TWO_VECTOR

MEASURED = REPO / "docs" / "advanced_guides" / "measured_combinations.json"
EXPLORER = REPO / "docs" / "explorer" / "explorer.json"
SINGLE = ("encoder", "stage", "family-slot", "post", "loss", "recipe")


def tool(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def measured() -> dict:
    return json.loads(MEASURED.read_text(encoding="utf-8"))


def judged(payload: dict) -> dict:
    """The committed records with the real probes of judge 2 in their cells (the cells of
    the grid the examples of ``test_combine_levels`` measured)."""
    found = copy.deepcopy(payload)
    by_id = {record["id"]: record for record in found["cells"]}
    for example in (GSNET, POINTNEXT, TWO_VECTOR, BALL):
        record = by_id[example["id"]]
        for key in ("judge", "iterations", "grasps_per_frame", "trend", "active", "flags"):
            record.pop(key, None)
        record.update(example)
        record.pop("probed_as", None)
    # A runs-unstable probe without a repeat, in place of the committed record of its cell
    # (or added, as an export would, when there is none).
    collision = {
        **FINEGRASP_COLLISION,
        "group": "post",
        "method": "FineGrasp",
        "sets": ["post=collision"],
        "slot": "post",
        "component": "ModelFreeCollisionFilter",
        "variant": "collision",
        "config_hash": "82615de6ee313879",
        "probe": "grasppanda probe post__FineGrasp__collision.yaml --iters 20 --frames 8",
        "run": next(iter(found["about"]["runs"])),
    }
    found["cells"] = [record for record in found["cells"] if record["id"] != collision["id"]]
    found["cells"].append(collision)
    return found


# --------------------------------------------------------------------- the module


def test_the_options_of_a_method_are_its_single_slot_cells_of_the_grid():
    grid = {(cell.method, cell.id) for cell in cells(SINGLE)}
    for method in (*METHODS, *FAMILIES):
        found = option_lists.options(method)
        listed = {(method, option.cell) for option in found if option.cell}
        assert listed == {item for item in grid if item[0] == method}, method
        # The presets without a cell are listed with the reason; nothing else lacks a cell.
        for option in found:
            assert bool(option.cell) != bool(option.reason), option
            assert option.sets, option
        names = [(option.slot, option.name) for option in found]
        assert len(names) == len(set(names)), f"{method}: an option listed twice"
    assert option_lists.method_slots("HGGD") == [
        "image_encoder",
        "post",
        "optimizer",
        "schedule",
        "hooks",
        "augment",
        "recipe",
    ]
    assert option_lists.method_slots("GSNet")[:7] == [
        "backbone",
        "proposal",
        "view",
        "assigner",
        "grouper",
        "head",
        "loss",
    ]


def test_a_listing_says_what_fits_what_does_not_and_why():
    view = option_lists.listing("GSNet", "view")[0]
    assert view.entries[0].shipped and view.entries[0].option.name == "template-view"
    assert view.shipped == "TemplateViewStage"
    # Compose lifts the score owner, so every view stage fits GSNet; under
    # EconomicGrasp the dense-label view stage stays a structural refusal.
    assert not view.group("does not fit")
    compact = option_lists.listing("EconomicGrasp", "view")[0]
    refused = {entry.option.name: entry for entry in compact.group("does not fit")}
    assert "objectness-view" in refused
    assert "'dense' matched labels" in refused["objectness-view"].reason
    for entry in view.group("fits"):
        assert entry.verdict in ("runs", "runs-empty", "runs-unstable", "fails")
        assert set(entry.classes) == set(LEVELS) and entry.levels is not None
        assert entry.command.startswith(
            "grasppanda compose gsnet/gsnet_sunet14_g1b-realsense_10e --set view="
        )
    # HGGD's image encoders: a refusal by policy is no failure, and it says its kind.
    images = option_lists.listing("HGGD", "image_encoder")[0]
    radio = next(e for e in images.entries if e.option.name == "hf-radio-v3-base")
    assert radio.status == "does not fit" and radio.kind == "policy"
    assert radio.classes["composes"].name == "needs consent"
    # A slot the method does not have.
    with pytest.raises(KeyError, match="HGGD has no slot 'backbone'"):
        option_lists.listing("HGGD", "backbone")
    # The encoder presets of a recipe do not fit HGGD, for a reason that is said.
    hooks = option_lists.listing("HGGD", "hooks")[0]
    freeze = next(e for e in hooks.entries if e.option.name == "freeze-encoder")
    assert freeze.status == "does not fit" and freeze.kind == "structural"
    assert "model.backbone" in freeze.reason and not freeze.record


def test_the_seed_based_recipes_are_refused_under_hggd(capsys):
    """HGGD's page counts the recipe presets that name the scene encoder as refused: compose
    refuses each one under HGGD as incompatible by design, and the one that needs a scene
    encoder in the same request (``RECIPE_REQUIRES``) needs a slot HGGD does not have."""
    from grasppanda.combine.grid import RECIPE_ENCODER_PRESETS, RECIPE_REQUIRES

    config = FAMILIES["HGGD"]
    for key in RECIPE_ENCODER_PRESETS:
        slot, name = key.split("/")
        listed = option_lists.listing("HGGD", slot)[0]
        entry = next(e for e in listed.entries if e.option.name == name)
        assert entry.status == "does not fit" and entry.kind == "structural", key
        needed = RECIPE_REQUIRES.get(key, ())
        if needed:
            slots = {item.partition("=")[0] for item in needed}
            assert not slots & set(option_lists.method_slots("HGGD")), key
            request = [arg for item in (key.replace("/", "="), *needed) for arg in ("--set", item)]
            assert main(["compose", config, *request]) == 2, key  # no such slot under HGGD
            continue
        assert main(["compose", config, "--set", f"{slot}={name}", "--json"]) == 1, key
        report = json.loads(capsys.readouterr().out)
        assert not report["accepted"] and set(report["refusal_kinds"]) == {"structural"}, key
        assert all("`backbone`" in message for message in report["refusal"]), key
    capsys.readouterr()


def test_the_method_of_a_config():
    assert option_lists.method_of("gsnet/gsnet_sunet14_g1b-realsense_10e") == ("GSNet", "")
    method, note = option_lists.method_of(
        REPO / "configs" / "experimental" / "gsnet_ptv3_g1b-realsense_10e.yaml"
    )
    assert method == "GSNet" and "--set backbone=ptv3" in note
    with pytest.raises(KeyError, match="measured per method config"):
        option_lists.method_of("gsnet/gsnet_sunet14_gc6d-d435_10e")
    with pytest.raises(KeyError, match="neither a file nor a shipped config"):
        option_lists.method_of("no/such-config")


def test_the_measured_file_is_found_in_a_checkout_and_in_a_wheel():
    assert option_lists.records_file() == MEASURED
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    packaged = '"docs/advanced_guides/measured_combinations.json" = "grasppanda/_measured/measured_combinations.json"'
    assert packaged in pyproject


# ------------------------------------------------------------------ the command line


def test_compose_lists_the_options_of_a_method(capsys):
    assert main(["compose", "gsnet/gsnet_sunet14_g1b-realsense_10e", "--list", "view"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("GSNet · view  (model.view)")
    assert CAVEAT in out and "template-view (shipped)" in out and "do not fit" not in out
    assert (
        main(["compose", "economicgrasp/economicgrasp_sunet14_g1b-realsense_10e", "--list", "view"])
        == 0
    )
    assert "do not fit: 2" in capsys.readouterr().out
    assert (
        main(["compose", "hggd/hggd_r34w8_g1b-realsense_15e", "--list", "image_encoder", "--json"])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["method"] == "HGGD" and report["caveat"] == CAVEAT
    assert set(report["levels"]) == set(LEVELS)
    (slot,) = report["slots"]
    assert slot["slot"] == "image_encoder" and slot["counts"]["fits"] >= 30
    radio = next(item for item in slot["options"] if item["option"] == "hf-radio-v3-base")
    assert radio["kind"] == "policy" and radio["status"] == "does not fit"
    assert radio["refusal"][0]["message"].startswith("model.image_encoder")
    # A plural registry name is a slot too; a wrong slot, method or config exits 2.
    assert main(["compose", "gsnet/gsnet_sunet14_g1b-realsense_10e", "--list", "groupers"]) == 0
    assert "GSNet · grouper" in capsys.readouterr().out
    assert main(["compose", "hggd/hggd_r34w8_g1b-realsense_15e", "--list", "backbone"]) == 2
    assert "Its slots: image_encoder" in capsys.readouterr().err
    assert main(["compose", "gsnet/gsnet_sunet14_gc6d-d435_10e", "--list"]) == 2
    # Without a config, --list is the list of presets it always was.
    assert main(["compose", "--list", "view"]) == 0
    assert "preset" in capsys.readouterr().out


# ------------------------------------------------------------------ the explorer


def test_the_explorer_lanes_list_exactly_the_options_compose_lists():
    data = json.loads(EXPLORER.read_text(encoding="utf-8"))
    lanes = {}
    for method in data["methods"]:
        assert method["slots"] == option_lists.method_slots(method["name"]), method["name"]
        for slot in method["slots"]:
            listed = [
                item if isinstance(item, str) else item["name"] for item in method["options"][slot]
            ]
            wanted = [option.name for option in option_lists.options(method["name"], slot)]
            # by name, a base before its variants, as the slot pages sort them
            assert listed == sorted(wanted, key=str.lower), (method["name"], slot)
            lanes[(method["name"], slot)] = sorted(wanted)
    assert {name for name, _ in lanes} == {*METHODS, *FAMILIES}
    # The page logic offers exactly these in a lane (where node can run it).
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; the lists of the data are compared above")
    script = (
        "const L = require(process.argv[1]); const data = require(process.argv[2]);"
        "const out = {}; for (const m of data.methods) for (const s of m.slots)"
        " out[m.name + '|' + s] = L.choices(data, m.name, s).map((c) => c.name).sort();"
        "console.log(JSON.stringify(out));"
    )
    done = subprocess.run(
        [node, "-e", script, str(REPO / "docs/explorer/explorer_logic.js"), str(EXPLORER)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    offered = json.loads(done.stdout)
    assert offered == {f"{name}|{slot}": names for (name, slot), names in lanes.items()}


# -------------------------------------------------------------------------- the pages

ALL = {**METHODS, **FAMILIES}
#: The sections of a method page, in order.
SECTIONS = (
    "## Quick start {#run-in-five-minutes}",
    "## Results",
    "## Configs",
    "## Component options {#the-slots}",
    "## Notes",
    "## Related pages",
)


def method_page(method: str) -> str:
    return (REPO / "docs" / "methods" / f"{ALL[method].split('/')[0]}.md").read_text("utf-8")


def cells_of(line: str) -> list[str]:
    """The cells of a table row."""
    return [cell.strip() for cell in line.strip().strip("|").split(" | ")]


def table_rows(text: str) -> list[list[str]]:
    """The data rows of the first table of ``text``."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    return [cells_of(line) for line in lines[2:]]


def option_row(page: str, name: str) -> list[str]:
    """The cells of the row of option ``name`` in an option table of a method page."""
    return cells_of(next(line for line in page.splitlines() if f">{name}</code> |" in line))


def fold(page: str, title: str) -> str:
    """The body of the fold ``title`` of a page."""
    body = page.split(f'??? note "{title}"\n')[1]
    return re.split(r"\n(?:\?\?\? note|## )", body)[0]


def slot_table(page: str, slot: str) -> str:
    """The option table of ``slot`` on a method page: from its anchor to the end of the table."""
    body = page.split(f"{{: #{slot.replace('_', '-')} }}\n")[1]
    return body.split("</div>")[0]


def test_the_method_pages_are_current_and_have_their_structure():
    generator = tool("make_method_pages")
    assert not generator.stale(), "stale: run `python -m tools.make_method_pages`."
    assert generator.main(["--check"]) == 0
    nav = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    data = generator.five_minutes()
    for method, config in ALL.items():
        stem = config.split("/")[0]
        page = method_page(method)
        assert page.startswith(f"---\nhide: [toc]\n---\n\n{generator.GENERATED}\n\n# {method}\n")
        # the title equals the navigation label
        assert f"- {method}: methods/{stem}.md" in nav
        assert tuple(line for line in page.splitlines() if line.startswith("## ")) == SECTIONS
        # one paragraph and the links stand between the title and the first section
        head = page.split(f"# {method}\n")[1].split("## ")[0].strip().split("\n\n")
        assert len(head) == 2 and head[0].startswith(f"{method} (")
        assert "[Paper](" in head[1] and "[Config folder](" in head[1]
        # every slot keeps its anchor (the component pages link it), inside its fold
        for slot in option_lists.method_slots(method):
            assert f"{{: #{generator.anchor(slot)} }}" in page, (method, slot)
            assert f"](#{generator.anchor(slot)})" in page, (method, slot)
        # the explorer opens on this method (raw HTML: MkDocs resolves no application link)
        assert f'href="../../explorer/#m={method}"' in page
        assert (REPO / generator.PARITY[method]).is_file() and generator.PARITY[method] in page
        # no run date; hardware is the GPU model of the first measured run only
        assert not re.search(r"\b20\d\d-\d\d-\d\d\b", page), method
        first = data["methods"][method]["runs"][0]["demo"][0]["hardware"]
        for key, hardware in data["hardware"].items():
            assert (hardware["gpu"] in page) == (key == first), (method, key)
            assert hardware["details"] not in page, (method, key)
    for stem in generator.SLOT_PAGE_SLOTS:
        text = (REPO / "docs" / "slots" / f"{stem}.md").read_text(encoding="utf-8")
        for mark in (generator.HEAD_BEGIN, generator.BEGIN, generator.OPTIONS_BEGIN):
            assert mark in text, (stem, mark)
        assert text.count(generator.CAVEAT_SNIPPET) == 1, stem


def test_a_link_to_a_page_uses_its_navigation_label():
    """The link texts of the generated pages are the labels of ``mkdocs.yml``; the index of a
    section and a page labeled ``Overview`` take the label of the section."""
    generator = tool("make_method_pages")
    labels = generator.nav_labels()
    assert labels["evidence/index.md"] == "Component combinations"
    assert labels["advanced_guides/measured_combinations.md"] == "Measured combinations"
    assert labels["advanced_guides/learns_like_reference.md"] == "Training comparison"
    assert labels["slots/scene_encoders.md"] == "Scene encoders"
    assert labels["slots/recipe.md"] == "Training recipe"
    assert labels["methods/index.md"] == "Library methods"
    assert labels["benchmarks/graspnet1b.md"] == "GraspNet-1Billion"
    pages = [method_page(method) for method in ALL]
    pages.append((REPO / "docs" / "methods" / "index.md").read_text(encoding="utf-8"))
    pages += [
        (REPO / "docs" / "slots" / f"{stem}.md")
        .read_text(encoding="utf-8")
        .split(begin)[1]
        .split(end)[0]
        for stem in generator.SLOT_PAGE_SLOTS
        for begin, end in (
            (generator.BEGIN, generator.END),
            (generator.OPTIONS_BEGIN, generator.OPTIONS_END),
        )
    ]
    checked = 0
    for text in pages:
        for label, target in re.findall(
            r"\[([^\]`]+)\]\((?:\.\./)+([\w/]+\.md)(?:#[\w-]+)?\)", text
        ):
            if target in labels and not target.startswith("methods/"):
                assert label == labels[target], (label, target)
                checked += 1
    assert checked > 100


def test_the_results_table_of_a_method_page_equals_the_metafile():
    generator = tool("make_method_pages")
    for method in ALL:
        page = method_page(method)
        section = page.split("## Results\n")[1].split("\n## ")[0]
        header = next(line for line in section.splitlines() if line.startswith("| "))
        assert cells_of(header) == [
            "Collision filter",
            "Result",
            "Weights",
            "Test seen",
            "Test similar",
            "Test novel",
            "Source",
        ]
        _, model = generator.zoo_entry(method)
        assert f"`{model.name}`" in section and "metafile.yaml" in section
        wanted = []
        for result in model.results:
            if "seen" not in result.ap:
                continue
            kind = {
                "reported": ["Reported", "—"],
                "author-ckpt": ["Measured", "released"],
                "reproduced": ["Measured", "retrained"],
            }[result.provenance]
            wanted.append(
                [
                    {False: "off", True: "on", None: "not stated"}[result.collision_filter],
                    *kind,
                    *(f"{result.ap[split]:.2f}" for split in ("seen", "similar", "novel")),
                ]
            )
        rows = table_rows(section)
        assert sorted(row[:6] for row in rows) == sorted(wanted), method
        for row in rows:  # a measured row links its record, a reported row names its source
            if row[1] == "Measured":
                assert re.fullmatch(r"\[record\]\(https://github\.com/\S+\.json\)", row[6]), row
                record = row[6].split("/blob/main/")[1].rstrip(")")
                assert (REPO / record).is_file(), record
            else:
                assert row[6] and "](" not in row[6], row


def test_the_configs_table_of_a_method_page_lists_the_config_files():
    generator = tool("make_method_pages")
    for method, config in ALL.items():
        folder = config.split("/")[0]
        section = method_page(method).split("## Configs\n")[1].split("\n## ")[0]
        rows = table_rows(section)
        names = [re.match(r"\[`([^`]+)`\]", row[0]).group(1) for row in rows]
        files = sorted(
            path.stem
            for path in (REPO / "configs" / folder).glob("*.yaml")
            if path.stem != "metafile"
        )
        assert sorted(names) == files and names[0] == config.split("/")[1], method
        for row, facts in zip(
            sorted(rows), sorted(generator.config_facts(folder), key=lambda f: f["name"])
        ):
            resolved = Config.load(facts["name"]).resolved()["data"]
            for cell, part in ((row[1], "train"), (row[2], "test")):
                dataset = resolved[part]["dataset"]
                assert cell.split(", ")[0] == generator.DATASETS[dataset["type"]], (method, row)
                assert cell.split(", ")[1] == generator.CAMERAS[dataset["camera"]], (method, row)


def test_the_option_tables_of_a_method_page_equal_the_records():
    """One row per option that ``docs_chips`` counts. The probe cell follows the record of
    the option under the method, the training-check cell is the outcome of
    ``grasppanda.combine.reach.level2`` for the method."""
    generator, chips = tool("make_method_pages"), tool("docs_chips")
    records = option_lists.measured()
    for method in ALL:
        page = method_page(method)
        for slot in option_lists.method_slots(method):
            listed = option_lists.listing(method, slot, records)[0]
            table = slot_table(page, slot)
            header = cells_of(next(line for line in table.splitlines() if "| Option |" in line))
            checked = slot not in reaching.LEVEL2_NONE
            assert header == ["Option", "Probe", *([chips.LEVEL2_HEADER] if checked else [])]
            rows = {
                re.search(r">([^<]+)</code>", row[0]).group(1): row for row in table_rows(table)
            }
            if slot == "loss":
                presets = {p for entry in listed.entries for p in entry.option.presets}
                assert set(rows) == presets, (method, slot)
                for name, row in rows.items():
                    found = chips.level2(slot, name)
                    outcome = found.outcomes.get(method)
                    assert row[2] == (
                        reaching.LEVEL2_WORDS.get(outcome, outcome)
                        if outcome
                        else "not compared"
                        if method in found.excluded
                        else "—"
                    )
                continue
            names = set(chips.options_of(slot))
            entries = [entry for entry in listed.entries if entry.option.name in names]
            assert list(rows) == [entry.option.name for entry in entries], (method, slot)
            for entry in entries:
                row = rows[entry.option.name]
                states = entry.levels.states if entry.levels is not None else {}
                if entry.status == "does not fit":
                    messages = [part["message"] for part in entry.refusal if part.get("message")]
                    words = reaching.REFUSAL_WORDS.get(entry.kind, "")
                    assert words in row[1], (method, row)
                    if messages:
                        first = re.split(r"[.;](?:\s|$)", " ".join(messages[0].split()))[0]
                        assert first in row[1], (method, row)
                elif entry.shipped:
                    assert row[1].startswith(generator.DEFAULT), (method, row)
                elif states and all(states.get(level) == "yes" for level in LEVELS):
                    assert row[1] == "✓", (method, row)
                else:
                    assert row[1] != "✓", (method, row)
                if checked:
                    found = chips.level2(slot, entry.option.name)
                    outcome = found.outcomes.get(method)
                    if outcome:
                        assert row[2] == reaching.LEVEL2_WORDS.get(outcome, outcome), (method, row)
                    else:
                        wanted = "not compared" if method in found.excluded else "—"
                        assert row[2] == wanted, (method, row)
    # a refusal of kind `policy` prints the setting that accepts the option
    radio = option_row(method_page("HGGD"), "hf-radio-v3-base")
    assert radio[1].startswith(reaching.REFUSAL_WORDS["policy"] + ": model.image_encoder")
    assert "`--opts model.image_encoder.accept_remote_code=true`" in radio[1]
    # a recipe preset that requires a slot the method does not have
    onecycle = option_row(method_page("HGGD"), "ptv3-adamw-onecycle")
    assert "`--set backbone=ptv3`" in onecycle[1] and "HGGD has no slot `backbone`" in onecycle[1]
    # a loss preset is one row with the terms it replaced under the method
    focal = option_row(method_page("GSNet"), "focal")
    assert "`proposal.objectness_loss`" in focal[1] and "`head.width_loss`: refused (" in focal[1]


def does_it_run() -> dict[tuple[str, str], str]:
    """(slot title, method) → the fraction of the measured-combinations page at ``runs``,
    from its generator (``make_combination_docs.answer_matrix``)."""
    docs = tool("make_combination_docs")
    found = docs.where_options_work(docs.Records(docs.measured()["cells"]))
    lines = docs.answer_matrix(found, "runs")
    names = [cell.strip() for cell in lines[0].strip("|").split(" | ")][1:]
    shown = {}
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        title = re.match(r"\[([^\]]+)\]", cells[0]).group(1).replace("\u00a0", " ")
        for method, cell in zip(names, cells[1:], strict=True):
            shown[(title, method)] = re.sub(r"<[^>]+>", "", cell)
    return shown


def test_the_summary_of_the_slots_counts_the_records():
    """``Accepted`` and ``Refused`` count the records of the method. An option that requires
    consent is in neither count, an option without a record is marked, and the options
    counted are those of ``docs_chips.options_of``. ``Probe`` equals the fraction of the
    measured-combinations page for the method and the slot."""
    chips = tool("docs_chips")
    records = option_lists.measured()
    answer = does_it_run()
    for method in ALL:
        page = method_page(method)
        section = page.split("## Component options {#the-slots}")[1].split("\n## ")[0]
        summary = section.split("??? note")[0]
        assert '<div class="gp-matrix gp-slots" markdown>' in summary
        assert "| Slot | Default | Accepted | Refused | Probe | Explorer |" in summary
        shown = {}
        for line in summary.splitlines():
            found = re.match(r"\| \[[^\]]+\]\(#([a-z-]+)\)", line)
            if found:
                shown[found.group(1)] = cells_of(line)
        assert list(shown) == [s.replace("_", "-") for s in option_lists.method_slots(method)]
        refused_rows = 0
        for slot in option_lists.method_slots(method):
            listed = option_lists.listing(method, slot, records)[0]
            names = set(chips.options_of(slot))
            entries = [e for e in listed.entries if slot == "loss" or e.option.name in names]
            composes = [e for e in entries if e.status == "fits"]
            refused = [e for e in entries if e.status == "does not fit" and e.kind != "policy"]
            consent = [e for e in entries if e.status == "does not fit" and e.kind == "policy"]
            none = [e for e in entries if e.status == "not probed"]
            cells = shown[slot.replace("_", "-")]
            assert cells[2].split(" · ")[0] == str(len(composes)), (method, slot)
            assert ("requires consent" in cells[2]) == bool(consent), (method, slot)
            assert ("no record" in cells[2]) == bool(none), (method, slot)
            assert cells[3] == str(len(refused)), (method, slot)
            fraction = answer[(chips.SLOT_TITLES[slot], method)]
            assert cells[4] == (fraction if re.fullmatch(r"\d+/\d+", fraction) else "—")
            if slot == "loss":
                continue
            refused_rows += len(refused)
            title = (
                "Training recipe"
                if chips.SLOT_PAGES[slot] == chips.SLOT_PAGES["recipe"]
                else chips.SLOT_TITLES[slot]
            )
            assert f'??? note "{title}"\n' in section, (method, slot)
        outside = section  # every table but that of the loss presets (one row, several terms)
        if '??? note "Loss"' in section:
            outside = section.replace(fold(section, "Loss"), "")
        assert outside.count("| refused (") == refused_rows, method
        assert '??? note "Column definitions"\n' in section
    hggd = method_page("HGGD")
    assert "| 37 · 1 requires consent | 0 |" in hggd
    # replacement options only, a refusal in the denominator
    baseline = method_page("GraspNet-baseline")
    assert "| [Seed proposal](#proposal) | `SubsampledSeeds` | 22 | 2 | 21/23 |" in baseline
    assert "| [Head bundle](#head) | `operation` | 8 | 2 | 7/9 |" in baseline


def test_a_level_that_the_unmodified_config_does_not_reach_is_marked():
    """A level that the probe of the unmodified method config does not reach
    (``levels.BELOW_REFERENCE``) reads ``<level> n/a`` in the probe cell of an option, and
    the column definitions give the reason of the reference record."""
    generator = tool("make_method_pages")
    records = option_lists.measured()
    undecided = set()
    for method in ALL:
        for slot in option_lists.method_slots(method):
            for entry in option_lists.listing(method, slot, records)[0].entries:
                if entry.levels is None or entry.levels.states.get("runs") != "yes":
                    continue
                said = generator._here(method, entry, records)
                states = entry.levels.states
                for level in ("learns", "predicts"):
                    if states.get(level) != BELOW_REFERENCE or entry.shipped:
                        continue
                    if level == "predicts" and states.get("learns") == "no":
                        assert "learns ✗" in said
                        continue
                    assert generator.UNREACHED.format(level=level) in said, (method, entry)
                    undecided.add((method, level))
                if any(states.get(level) != "yes" for level in LEVELS):
                    assert said != "✓", (method, entry.option.name)
        page = method_page(method)
        reference = records.levels(records.reference(method))
        for level in ("learns", "predicts"):
            note = f" `{generator.UNREACHED.format(level=level)}`: the probe of the unmodified"
            assert page.count(note) == ((method, level) in undecided), (method, level)
            if note in page:
                assert f"({'; '.join(reference.why[level][:2])})." in page
    assert undecided == {("Scale-Balanced-Grasp", "predicts"), ("FineGrasp", "predicts")}
    assert option_row(method_page("FineGrasp"), "dgcnn-static")[1] == "predicts n/a"
    assert option_row(method_page("Scale-Balanced-Grasp"), "pointnet2")[1] == "predicts n/a"
    # a loss preset without a term of its kind under the method is named below the table
    baseline = fold(method_page("GraspNet-baseline"), "Loss")
    assert "Not listed: `varifocal`, `bce` (accept `unit` terms)" in baseline


def test_a_third_party_implementation_is_named_as_such():
    """The metafile marks an implementation that is not by the authors of the paper
    (``third-party`` in ``upstream.license``). Its page links it as unofficial."""
    generator = tool("make_method_pages")
    third = []
    for method in ALL:
        upstream = generator.metafile_of(method).upstream
        page = method_page(method)
        link = f"https://github.com/{upstream['repository']}/tree/{upstream['commit']}"
        notes = page.split("## Notes\n")[1].split("\n## ")[0]
        if "third-party" in upstream["license"]:
            third.append(method)
            assert f"[Unofficial implementation]({link}) at `{upstream['commit'][:7]}`" in page
            assert "official implementation" not in page.replace("Unofficial implementation", "")
            assert f"`{upstream['repository']}` is a third-party implementation." in notes
        else:
            assert f"[Official implementation]({link}) at `{upstream['commit'][:7]}`" in page
            assert "third-party" not in notes
        _, model = generator.zoo_entry(method)
        unreleased = model.weights.source == "grasppanda" and not model.weights.url
        assert ("- The retrained weights are not released." in notes) == unreleased, method
    assert third == ["GSNet"]


def test_the_methods_overview_and_the_requirements_table_are_computed():
    generator, chips = tool("make_method_pages"), tool("docs_chips")
    converter = tool("convert_checkpoint")
    index = (REPO / "docs" / "methods" / "index.md").read_text(encoding="utf-8")
    assert index.startswith("---\ntitle: Library methods\n") and generator.GENERATED in index
    assert "\n# Library methods\n" in index
    assert '--8<-- "docs/includes/choose_method.md"' in index
    assert "{: #what-each-method-ships }" in index  # the config READMEs link it
    # the methods in page order, each with its venue
    order = [
        index.index(f"- [{info.name}]({info.folder}.md) ({info.venue}): ")
        for info in chips.methods()
    ]
    assert order == sorted(order)
    # the table of weights and configs agrees with the names of the config files
    for info in chips.methods():
        row = next(line for line in index.splitlines() if line.startswith(f"| [{info.name}]("))
        names = [path.stem for path in (REPO / "configs" / info.folder).glob("*.yaml")]
        gc6d = row.split(" | ")[4]
        assert ("evaluation" in gc6d) == any("-to-gc6d" in name for name in names), info.name
        assert ("training" in gc6d) == any("_gc6d-" in name for name in names), info.name
        assert ("Kinect" in row.split(" | ")[3]) == any("g1b-kinect_" in name for name in names)
    chooser = (REPO / "docs" / "includes" / "choose_method.md").read_text(encoding="utf-8")
    # the links resolve from docs/methods/ and from docs/get_started/
    targets = re.findall(r"\]\(([^)]+)\)", chooser)
    assert targets and all(re.fullmatch(r"\.\./methods/[a-z_]+\.md", t) for t in targets)
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    data = generator.five_minutes()
    header = next(line for line in chooser.splitlines() if line.startswith("| Method |"))
    assert header == "| Method | Input | Extra | Weights | License | Demo |"
    gpus = set()
    for info in chips.methods():
        row = next(line for line in chooser.splitlines() if f"[{info.name}](" in line)
        cells = cells_of(row)
        assert cells[1] == info.inputs
        needs = generator.config_extras(info.config)
        assert cells[2] == (", ".join(f"`{extra}`" for extra in needs) or "none")
        for extra in needs:  # an extra of pyproject.toml, or a library with one per build
            builds = EXTRA_BUILDS.get(extra, (extra,))
            assert all(re.search(rf"^{build} = ", pyproject, re.M) for build in builds), extra
        assert ("spconv" in needs) == (info.name in ("GSNet", "EconomicGrasp", "FineGrasp"))
        # the source format of the conversion command is a format of the converter
        _, model = generator.zoo_entry(info.name)
        source = re.search(r"--source-format (\S+)", generator.downloadable(model).convert)
        assert source and source.group(1) in converter.SOURCE_FORMATS, info.name
        page = (REPO / "docs" / "methods" / f"{info.folder}.md").read_text(encoding="utf-8")
        step = page.split("### Weights {#run-weights}")[1].split("### Demo")[0]
        assert f"--source-format {source.group(1)}" in step, info.name
        demo = data["methods"][info.name]["runs"][0]["demo"][0]
        assert cells[5] == f"{demo['wall_s']:.1f}\u00a0s"
        gpus.add(data["hardware"][demo["hardware"]]["gpu"])
    # the run time names the GPU model of the measured runs
    assert len(gpus) == 1 and f"on {gpus.pop()}." in chooser


def test_every_method_config_names_the_command_that_lists_each_slot():
    """A comment block above each slot (comments leave the config hash alone)."""
    for method, config in {**METHODS, **FAMILIES}.items():
        path = REPO / "configs" / f"{config}.yaml"
        text = path.read_text(encoding="utf-8")
        for slot in option_lists.method_slots(method):
            assert f"grasppanda compose {config} --list {slot}" in text, (config, slot)
        assert Config.load(config).digest()  # still a config


# --------------------------------------------- the generators on records of judge 2


def test_the_generators_read_records_of_judge_two(measured, tmp_path, monkeypatch):
    payload = judged(measured)
    target = tmp_path / "measured_combinations.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    records = option_lists.Measured.load(target)
    # The command line's listing.
    view = option_lists.listing("GraspNet-baseline", "view", records)[0]
    two = next(e for e in view.entries if e.option.name == "two-vector")
    assert [two.levels.states[level] for level in LEVELS] == ["yes", "yes", "no", "yes"]
    assert two.fall["view_frame"] == -0.19 and two.judge == 2
    text = option_lists.render([view])
    assert "two-vector" in text and "learns: view_frame rose 19 %, score rose 74 %" in text
    post = option_lists.listing("FineGrasp", "post", records)[0]
    collision = next(e for e in post.entries if e.option.name == "collision")
    assert (
        collision.status == "fits" and collision.levels.states["runs"] == "unstable, not repeated"
    )
    # The method page: the probe cell follows the record of the option under the method.
    pages = tool("make_method_pages")
    page = pages.page("GraspNet-baseline", records)
    assert option_row(page, "two-vector")[1] == "learns ✗: view_frame rose 19 %; score rose 74 %"
    gsnet = pages.page("GSNet", records)
    assert option_row(gsnet, "pointnext")[1] == "predicts ✗: no grasp on any frame"
    fine = pages.page("FineGrasp", records)
    assert option_row(fine, "collision")[1] == reaching.UNDECIDED_WORDS["unstable, not repeated"]
    # The measured page and the explorer.
    docs, explorer = tool("make_combination_docs"), tool("make_explorer")
    monkeypatch.setattr(docs, "DATA", target)
    measured_page = docs.page()
    assert "view_frame rose 19 %; score rose 74 %" in measured_page
    assert "no grasp on any frame" in measured_page
    monkeypatch.setattr(explorer, "MEASURED", target)
    data = explorer.data()
    cells_ = {cell["id"]: cell for cell in data["cells"]}
    assert cells_[TWO_VECTOR["id"]]["levels"] == "YYNY"
    assert cells_[POINTNEXT["id"]]["levels"] == "YYYN"
    assert cells_[FINEGRASP_COLLISION["id"]]["levels"] == "YRRR"


def test_the_classes_of_a_grid_judged_by_judge_two_everywhere(measured, tmp_path, monkeypatch):
    """Every probe with numbers as judge 2 would record it (every term fell, scores
    spread): the classes at `learns` and `predicts` are decided, and the tables say so."""
    payload = copy.deepcopy(measured)
    for record in payload["cells"]:
        losses = record.get("losses")
        if not losses:
            continue
        record["judge"] = 2
        record["trend"] = {
            name: [
                pair[0],
                pair[1],
                round((pair[0] - pair[1]) / abs(pair[0]), 3) if pair[0] else None,
            ]
            for name, pair in losses.items()
        }
        record.update(no_gradient=[], unchanged=[])
        record["score_quantiles"] = [
            [0.1, 0.2, 0.3] if count else None for count in record.get("grasps_per_frame", [])
        ]
    target = tmp_path / "measured_combinations.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    docs = tool("make_combination_docs")
    monkeypatch.setattr(docs, "DATA", target)
    page = docs.page()
    assert '=== "learns"' in page and '=== "predicts"' in page
    assert reaching.UNDECIDED_WORDS["not checked"] not in page
    records = docs.Records(payload["cells"])
    # The slot index holds no measured value: records of judge 2 do not change it.
    assert docs.slots_index(records) == docs.slots_index(docs.Records(measured["cells"]))
    found = {v: c for _, v, c in docs.slot_classes("proposal", records, "stage")}
    assert found["dense-fps"]["learns"].decided == 5
    pages = tool("make_method_pages")
    page = pages.page("GSNet", option_lists.Measured(payload))
    rows = table_rows(slot_table(page, "proposal"))
    assert len(rows) == len(option_lists.options("GSNet", "proposal"))
    # every term fell and every frame has scores: the probe reaches every level under GSNet
    assert all(row[1] in ("✓", pages.DEFAULT) for row in rows), rows
