"""Tests of the README files, ``README.md`` and ``README_zh-CN.md``.

Covered: the generated blocks of ``tools/make_readme.py`` and the rows of its tables, the
section structure and the numbers of the two languages, links and picture paths, the command
lines of the code blocks, the counts of methods, and the versions, numbers and names that the
text states.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the backport, installed with pytest
    import tomli as tomllib

from grasppanda.cli.main import build_parser
from grasppanda.config import Config, configs_root
from grasppanda.hub import ModelEntry, Result, load_metafiles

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


README = tool("make_readme")
PAGES = tool("make_reproduction_pages")
CHIPS = tool("docs_chips")

ENGLISH = "README.md"
READMES = sorted(path.name for path in REPO.glob("README*.md"))
#: Level-2 sections of the English README, in order. The Chinese README has the same sections
#: at the same positions.
SECTIONS = (
    "Introduction",
    "Features",
    "Supported methods",
    "Benchmark",
    "Installation",
    "Quick start",
    "Documentation",
    "Status",
    "Contributing",
    "Citation",
    "License",
    "Acknowledgments",
)
#: Pictures of a README, in order: ``resources/<name>-light.png`` and ``-dark.png``.
PICTURES = ("banner", "overview", "benchmark")
MAX_LINES = 279
#: Chinese words of the patterns below, as code points: the numerals 2 to 10 and 100, measure
#: words, the nouns method, reproduction, paper, model and detector, and "seven task".
ZH_NUMERALS = "\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e"
ZH_UNITS = "\u4e2a|\u79cd|\u9879|\u7bc7|\u7c7b|\u5957"
ZH_NOUNS = "\u65b9\u6cd5|\u590d\u73b0|\u8bba\u6587|\u6a21\u578b|\u68c0\u6d4b\u5668"
ZH_FAMILIES = "[\u4e037]\\s*[\u4e2a\u7c7b\u5927\u79cd]?\\s*\u4efb\u52a1"
TAGLINE = "An open-source toolbox and benchmark for robotic grasping"
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?\s*\)|\b(?:href|src|srcset)=\"([^\"]+)\"")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.S | re.M)


def text(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def prose(name: str) -> str:
    """A README without its code blocks."""
    return FENCE.sub("", text(name))


def headings(name: str) -> list[tuple[int, str]]:
    """Level and title of each heading of a README outside code blocks."""
    return [
        (len(match.group(1)), match.group(2).strip())
        for match in re.finditer(r"^(#{1,6}) (.+)$", prose(name), re.M)
    ]


def section(name: str, title: str) -> str:
    """Body of the level-2 section at the position of ``title`` in :data:`SECTIONS`."""
    parts = re.split(r"^## .+$", text(name), flags=re.M)[1:]
    assert len(parts) == len(SECTIONS), f"{name}: {len(parts)} sections, expected {len(SECTIONS)}"
    return parts[SECTIONS.index(title)]


def links(page: str) -> list[str]:
    """Targets of the links and pictures of a page."""
    return [match.group(1) or match.group(2) for match in LINK.finditer(page)]


def block(name: str, which: str) -> str:
    """Content of a generated block of a README."""
    found = README.block_of(text(name), which)
    assert found is not None, f"{name}: no block {which}"
    return found


def rows(table: str) -> list[list[str]]:
    """Cells of the data rows of the first Markdown table of a text."""
    lines = [line for line in table.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


# ------------------------------------------------------------------------- commands


def commands(code: str) -> list[list[str]]:
    """Command lines of a shell block as words: continuation lines joined, comments removed
    and the variables assigned in the block substituted."""
    variables: dict[str, str] = {}
    found = []
    for line in re.sub(r"\\\n\s*", " ", code).splitlines():
        words = shlex.split(line, comments=True)
        if not words:
            continue
        if len(words) == 1 and (match := re.fullmatch(r"([A-Z_][A-Z0-9_]*)=(\S+)", words[0])):
            variables[match.group(1)] = match.group(2)
            continue
        for variable, value in variables.items():
            words = [word.replace(f"${variable}", value) for word in words]
        found.append(words)
    return found


def shell_blocks(name: str) -> list[list[list[str]]]:
    """Commands of each ``bash`` block of a README."""
    return [commands(code) for language, code in FENCE.findall(text(name)) if language == "bash"]


def all_commands(name: str) -> list[list[str]]:
    return list(itertools.chain.from_iterable(shell_blocks(name)))


def subcommands() -> dict[str, argparse.ArgumentParser]:
    """Subcommands of ``grasppanda`` with their parsers."""
    (action,) = [
        action
        for action in build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    return dict(action.choices)


def parsed(words: list[str]) -> argparse.Namespace:
    """Arguments of a ``grasppanda`` command as its parser reads them."""
    assert words[0] == "grasppanda" and words[1] in subcommands(), shlex.join(words)
    try:
        return build_parser().parse_args(words[1:])
    except SystemExit:
        pytest.fail(f"the parser rejects: {shlex.join(words)}")


def config_of(arguments: argparse.Namespace) -> str | None:
    """Config argument of a parsed ``grasppanda`` command."""
    return getattr(arguments, "config", None) or getattr(arguments, "base", None)


def script_stages(script: Path) -> set[str]:
    """Stage names of a reproduction script: the stages of ``reproductions/common.sh`` and
    those in the usage line of the script."""
    usage = re.search(r"^# Usage: .*?run\.sh \[([^\]]+)", script.read_text(encoding="utf-8"), re.M)
    assert usage, f"{script.relative_to(REPO)}: no usage line"
    return {"help", "check", "all"} | {stage.split()[0] for stage in usage.group(1).split("|")}


def weights_urls() -> set[str]:
    return {
        weights.url
        for meta in load_metafiles()
        for model in meta.models
        for weights in (model.weights, model.author_weights)
        if weights is not None and weights.url
    }


def command_problem(words: list[str], state: dict, monkeypatch) -> str | None:
    """The problem of one command line of a README, if any. ``state`` holds the folder of the
    block, the files written by earlier commands and the CUDA build of the PyTorch install."""
    line = shlex.join(words)
    extras = PROJECT["optional-dependencies"]
    repository = PROJECT["urls"]["Repository"]
    if words[0] == "grasppanda":
        arguments = parsed(words)
        config = config_of(arguments)
        if config and config not in state["written"]:
            files = [REPO / config, configs_root() / config, configs_root() / f"{config}.yaml"]
            if not any(path.is_file() for path in files):
                return f"{line}: no config {config}"
        if getattr(arguments, "output", None):
            state["written"].add(arguments.output)
        if words[1] == "prepare" and arguments.dataset not in ("graspnet1b", "graspclutter6d"):
            return f"{line}: unknown dataset"
        return None
    if words[:2] == ["python", "-m"]:
        module = REPO / (words[2].replace(".", "/") + ".py")
        if not module.is_file():
            return f"{line}: no module {words[2]}"
        try:
            tool(module.stem).build_parser().parse_args(words[3:])
        except SystemExit:
            return f"{line}: the parser of {words[2]} rejects the arguments"
        return None
    if words[0] == "bash" and Path(words[1]).name == "run.sh":
        script = state["folder"] / words[1]
        if not script.is_file():
            return f"{line}: no such script in {state['folder'].relative_to(REPO).as_posix()}"
        return None if words[2] in script_stages(script) else f"{line}: unknown stage"
    if words[0] == "cd":
        if words[1] == repository.rsplit("/", 1)[1]:  # the clone
            state["folder"] = REPO
        else:
            state["folder"] = state["folder"] / words[1]
        return None if state["folder"].is_dir() else f"{line}: no such folder"
    if words[:2] == ["git", "clone"]:
        return None if words[2] == f"{repository}.git" else f"{line}: not the repository URL"
    if words[:2] == ["curl", "-LO"]:
        return None if words[2] in weights_urls() else f"{line}: not a weights URL of a metafile"
    if words[:3] == ["pip", "install", "torch"]:
        index = words[words.index("--index-url") + 1]
        state["build"] = index.rsplit("/", 1)[1]
        prefix = "https://download.pytorch.org/whl/"
        return None if index.startswith(prefix) else f"{line}: not a PyTorch index"
    if words[:3] == ["pip", "install", "-e"]:
        named = set(re.fullmatch(r"\.\[([\w,-]+)\]", words[3]).group(1).split(","))
        if not named <= set(extras):
            return f"{line}: no extra {sorted(named - set(extras))}"
        build = "spconv-" + state.get("build", "")
        sparse = {extra for extra in named if extra.startswith("spconv-")}
        return None if sparse <= {build} else f"{line}: {sparse} with a PyTorch build {build}"
    if words[0] == "conda":
        versions = [word.split("=")[1] for word in words if word.startswith("python=")]
        classifiers = PROJECT["classifiers"]
        missing = [
            v for v in versions if f"Programming Language :: Python :: {v}" not in classifiers
        ]
        known = words[1] in ("create", "activate")
        return None if known and not missing else f"{line}: Python {missing} or subcommand"
    if words[0] == "export":
        from grasppanda.utils.paths import cache_root, dataset_root

        variable, _, value = words[1].partition("=")
        monkeypatch.setenv(variable, value)
        read = {cache_root(), dataset_root("graspnet1b"), dataset_root("graspclutter6d")}
        read |= {root.parent for root in read}
        monkeypatch.delenv(variable)
        return None if Path(value) in read else f"{line}: the package does not read {variable}"
    return f"{line}: a command that this test does not know"


# ------------------------------------------------------------------------- generated blocks


def test_the_generated_blocks_are_current():
    stale = [path.name for path in README.stale()]
    assert not stale, f"stale: {stale}. Run `python -m tools.make_readme`."
    assert README.main(["--check"]) == 0


def test_every_readme_has_its_texts_in_the_generator():
    assert sorted(texts["file"] for texts in README.TEXTS.values()) == READMES
    keys = [set(texts) for texts in README.TEXTS.values()]
    assert all(found == keys[0] for found in keys), "the languages of TEXTS differ in their keys"


@pytest.mark.parametrize("name", READMES)
def test_a_readme_has_each_block_once(name):
    for which in README.BLOCKS:
        assert README.block_of(text(name), which) is not None, f"{name}: block {which}"


def test_the_supported_methods_are_the_method_folders():
    """Each method folder of a family is listed under its name, each name once. A name in bold
    is a method of the library."""
    library = {info.name for info in CHIPS.methods()}
    table = rows(block(ENGLISH, "supported-methods"))
    assert [cells[0] for cells in table] == [title for title, _ in PAGES.FAMILIES.values()]
    bold = set()
    for family, cells in zip(PAGES.FAMILIES, table, strict=True):
        listed = re.findall(r"(\*\*)?\[([^\]]+)\]\(([^)]+)\)(?:\*\*)? \(([^)]+)\)", cells[1])
        folders = {method.where + "/": method for method in PAGES.methods(family)}
        names = [name for _, name, _, _ in listed]
        assert len(names) == len(set(names)), f"{family}: a name is listed twice"
        assert {PAGES._base(method.name) for method in folders.values()} == {
            name.replace("\\", "") for name in names
        }
        for mark, _, target, venue in listed:
            assert venue == folders[target].data["paper"]["venue"], target
            assert bool(mark) == (folders[target].name in library), target
            bold |= {folders[target].name} if mark else set()
    assert bold == library, "each method of the library has a reproduction folder"


def result(provenance: str, collision_filter: bool | None, seen: float) -> Result:
    return Result(provenance, collision_filter, {"seen": seen, "similar": 0.0, "novel": 0.0})


def test_the_benchmark_row_of_a_method_pairs_results_of_one_collision_filter_setting():
    def pair(*results: Result):
        return README.benchmark_pair(
            ModelEntry("m", "c", README.PROTOCOL, "realsense", None, results)
        )

    both = pair(
        result("reported", True, 2.0),
        result("reported", False, 1.0),
        result("reproduced", False, 3.0),
        result("reproduced", True, 4.0),
    )
    assert (both.reported.ap["seen"], both.retrained.ap["seen"]) == (1.0, 3.0)
    assert both.stated and not both.collision_filter
    filtered = pair(
        result("reported", True, 2.0),
        result("reported", None, 9.0),
        result("reproduced", False, 3.0),
        result("reproduced", True, 4.0),
    )
    assert (filtered.reported.ap["seen"], filtered.retrained.ap["seen"]) == (2.0, 4.0)
    assert filtered.stated and filtered.collision_filter
    unstated = pair(
        result("reported", None, 8.0),
        result("reported", None, 9.0),
        result("author-ckpt", True, 5.0),
        result("reproduced", False, 3.0),
        result("reproduced", True, 4.0),
    )
    assert (unstated.reported.ap["seen"], unstated.retrained.ap["seen"]) == (9.0, 4.0)
    assert not unstated.stated and unstated.collision_filter
    assert pair(result("reported", False, 1.0), result("author-ckpt", False, 5.0)) is None


SPLITS = ("seen", "similar", "novel")


def realsense_entries(method) -> list[dict]:
    """Measured entries of a method folder on the GraspNet-1Billion test split, RealSense."""
    found = []
    for entry in method.entries:
        camera = re.search(r"\b(RealSense|Kinect)\b", entry["benchmark"])
        if (
            entry["status"] == "measured"
            and entry["benchmark"].startswith("GraspNet-1Billion test split")
            and camera
            and camera.group(1) == "RealSense"
        ):
            found.append(entry)
    return found


def measured_ap(entry: dict, pattern: str) -> list[dict[str, str]]:
    """Measured AP of an entry on the three splits, one mapping per setting whose rows match
    ``test <split>`` followed by ``pattern``."""
    groups: dict[str, dict[str, str]] = {}
    for row in entry["results"]:
        found = re.fullmatch(rf"test (seen|similar|novel)({pattern})", row["setting"])
        if found and row["metric"] == "AP" and row["measured"] is not None:
            groups.setdefault(found.group(2), {})[found.group(1)] = PAGES.result_cells(entry, row)[
                1
            ]
    return [group for group in groups.values() if set(group) == set(SPLITS)]


def comparable_ap(entries: list[dict]) -> list[dict]:
    """Settings with a measured and a reported AP on each split, in entry order, released
    weights with only a collision-filter setting first: ``{"weights", "measured"}`` each."""
    found, standard = [], []
    for entry in entries:
        groups: dict[str, dict[str, tuple]] = {}
        for row in entry["results"]:
            hit = re.fullmatch(r"test (seen|similar|novel)(.*)", row["setting"])
            if hit and row["metric"] == "AP" and None not in (row["measured"], row["reported"]):
                cell = PAGES.result_cells(entry, row)[1]
                groups.setdefault(hit.group(2), {})[hit.group(1)] = cell
        for suffix, group in groups.items():
            if set(group) == set(SPLITS):
                item = {"weights": entry["weights"], "measured": [group[s] for s in SPLITS]}
                found.append(item)
                if entry["weights"] == "released" and re.fullmatch(
                    r"(?:, collision filter (?:on|off))?", suffix
                ):
                    standard.append(item)
    return standard + [item for item in found if item not in standard]


def split_values(entry: dict, split: str) -> list[str]:
    """Measured AP of an entry on one split, with any setting."""
    return [
        PAGES.result_cells(entry, row)[1]
        for row in entry["results"]
        if row["metric"] == "AP"
        and row["measured"] is not None
        and re.match(rf"test {split}\b", row["setting"])
    ]


def test_the_graspnet1b_table_has_a_row_per_method_and_implementation():
    """A library method has the row of ``benchmark_pair``: its reported result and its
    retrained result as the measured value. A method with an official implementation has the
    first measured RealSense entry with released weights and AP on the three splits without
    a setting other than the collision filter, else the first measured RealSense entry with
    AP on each split. Rows are sorted by method name, the library row first."""
    table = rows(block(ENGLISH, "graspnet1b"))
    library = [cells for cells in table if cells[2] == "GraspPanda"]
    official = [cells for cells in table if cells[2] == "official"]
    assert len(library) + len(official) == len(table)
    pairs = README.benchmark_pairs()
    assert len(library) == len(pairs) == len(CHIPS.methods())
    for info, pair in pairs:
        page = info.page.removesuffix(".md")
        (cells,) = [cells for cells in library if cells[0] == f"[{info.name}]({PAGES.SITE}{page}/)"]
        assert cells[1] == info.venue
        assert cells[3] == "retrained"
        assert cells[4] == ("on" if pair.collision_filter else "off")
        assert cells[5] == README.ap(pair.reported) + ("" if pair.stated else f" {README.UNSTATED}")
        assert cells[6] == README.ap(pair.retrained)
    shown = {}
    for cells in official:
        target = re.search(r"\]\(([^)]+)\)", cells[0]).group(1)
        assert target not in shown, f"{target}: two official rows"
        shown[target] = cells
    expected = set()
    for method in PAGES.methods("parallel_jaw"):
        entries = realsense_entries(method)
        standard = [
            (entry, measured_ap(entry, r"(?:, collision filter (?:on|off))?"))
            for entry in entries
            if entry["weights"] == "released"
        ]
        standard = [(entry, groups[0]) for entry, groups in standard if groups]
        loose = [entry for entry in entries if all(split_values(entry, s) for s in SPLITS)]
        comparable = comparable_ap(entries)
        target = f"{PAGES.SITE}reproductions/{method.family}/#{method.id}"
        if not standard and not loose:
            assert target not in shown, method.id
            continue
        expected.add(target)
        cells = shown[target]
        assert cells[1] == method.data["paper"]["venue"], method.id
        measured = cells[6].split(" / ")
        if comparable:
            assert cells[3] == comparable[0]["weights"], method.id
            assert measured == comparable[0]["measured"], method.id
        elif standard:
            assert measured == [standard[0][1][split] for split in SPLITS], method.id
        else:  # the first entry with a measured AP on each split, with any setting
            for split, value in zip(SPLITS, measured, strict=True):
                assert value in split_values(loose[0], split), (method.id, split)
    assert set(shown) == expected
    names = [re.match(r"\[([^\]]+)\]", cells[0]).group(1) for cells in table]
    order = [(name.casefold(), cells[2] != "GraspPanda") for name, cells in zip(names, table)]
    assert order == sorted(order)
    notes = block(ENGLISH, "graspnet1b")
    assert README.TEXTS["en"]["library_note"] in notes
    marked = any(cells[5].endswith(README.UNSTATED) for cells in table)
    assert (f"{README.UNSTATED} {README.TEXTS['en']['unstated']}" in notes) == marked
    assert any(cells[0].endswith(f" {README.SETTING}") for cells in table)
    assert (
        f"{README.SETTING} "
        + README.TEXTS["en"]["setting"].format(page=f"{PAGES.SITE}benchmarks/graspnet1b/")
        in notes
    )


def test_the_official_row_of_a_method_follows_the_rule():
    """Released weights with AP on the three splits and no setting of the splits first, then
    the first row with AP on the three splits; other metrics and incomplete rows are not
    chosen."""
    bench = README.benchmark_pages()

    def line(weights: str, measured: tuple, split_setting: str = "", metric: str = "AP"):
        return bench.Line(
            "realsense",
            "m",
            False,
            "m",
            "x.md#m",
            "v",
            "official",
            weights,
            "off",
            split_setting,
            split_setting,
            metric,
            ("1",) * 3,
            measured,
            "measured",
            ("", ""),
        )

    triple, partial = ("1.00", "2.00", "3.00"), ("—", "—", "3.00")
    hpm = line("released", triple, metric="HPM mAP")
    retrained = line("retrained", triple)
    restricted = line("released", triple, "test novel, 29 scenes")
    released = line("released", triple)
    assert README.official_headline([hpm, retrained, restricted, released]) is released
    assert README.official_headline([hpm, retrained, restricted]) is retrained
    assert README.official_headline([restricted, retrained]) is restricted
    assert README.official_headline([hpm, line("released", partial)]) is None
    # A row with a reported value on each split comes before one without.
    unreported = bench.Line(
        *[*released.__dict__.values()][:12], ("—",) * 3, triple, "measured", ("", "")
    )
    assert README.official_headline([unreported, retrained]) is retrained
    assert README.official_headline([unreported]) is unreported


def test_the_family_table_links_the_tables_of_each_family():
    table = rows(block(ENGLISH, "reproduction-families"))
    assert len(table) == len(PAGES.FAMILIES)
    for cells, (family, (title, _)) in zip(table, PAGES.FAMILIES.items(), strict=True):
        assert cells[0] == title
        assert cells[1].replace("\\", "") == ", ".join(PAGES.BENCHMARKS[family])
        assert links(cells[2]) == [
            f"reproductions/{family}/",
            f"{PAGES.SITE}reproductions/{family}/",
        ]


def test_a_translated_readme_names_every_task_family():
    """A language other than English has its own title for each family folder, in the order
    of the families. Both family tables of its README show these titles."""
    english = [title for title, _ in PAGES.FAMILIES.values()]
    translated = [texts for texts in README.TEXTS.values() if texts["file"] != ENGLISH]
    assert translated
    for texts in translated:
        assert list(texts["families"]) == list(PAGES.FAMILIES), texts["file"]
        titles = list(texts["families"].values())
        assert len(set(titles)) == len(titles) and not set(titles) & set(english), texts["file"]
        for which in ("supported-methods", "reproduction-families"):
            assert [cells[0] for cells in rows(block(texts["file"], which))] == titles, which


@pytest.mark.parametrize("name", READMES)
def test_the_result_links_of_a_family_stay_on_one_line(name):
    """The cell with the two links of a family has no place where a browser breaks the line:
    no space and no two adjacent CJK characters."""
    for cells in rows(block(name, "reproduction-families")):
        shown = re.sub(r"\]\([^)]*\)", "]", cells[2])
        assert not re.search(r"\s|[\u4e00-\u9fff]{2}", shown), f"{name}: {cells[2]}"


def test_the_collision_filter_settings_are_the_same_in_every_language():
    """A row of the GraspNet-1Billion table has the implementation, the weights and the
    collision-filter setting of the English row, in the words of its language. A filter named
    by the setting of a row is not translated."""
    english = README.TEXTS["en"]
    keys = ("GraspPanda", "official", "released", "retrained", "on", "off", "not stated")
    table = rows(block(ENGLISH, "graspnet1b"))
    for texts in README.TEXTS.values():
        assert len({texts[key] for key in keys}) == len(keys), texts["file"]
        word = {english[key]: texts[key] for key in keys}
        found = rows(block(texts["file"], "graspnet1b"))
        assert [cells[2:5] for cells in found] == [
            [word[cells[2]], word[cells[3]], word.get(cells[4], cells[4])] for cells in table
        ], texts["file"]


def test_the_status_line_counts_the_methods_and_the_rows_of_the_family_tables():
    counts = README.counts()
    assert counts.library == len(CHIPS.methods())
    names = {PAGES._base(method.name) for method in PAGES.methods()}
    assert counts.methods == len(names)
    table = [row for family in PAGES.FAMILIES for row in PAGES.family_rows(family, lambda _: "")]
    assert sum(counts.entries.values()) == len(table)
    for status in ("pending", "unavailable"):
        assert counts.entries[status] == sum(row[-1] == status for row in table)
    line = block(ENGLISH, "status")
    shown = [int(number) for number in re.findall(r"\d+", line)]
    assert shown == [counts.library, counts.methods, len(table), *counts.entries.values()]
    stage = README.development_stage()
    assert any(
        re.fullmatch(rf"Development Status :: \d - {stage}", item)
        for item in PROJECT["classifiers"]
    )
    assert README.TEXTS["en"]["stages"][stage] in line


# ------------------------------------------------------------------------- structure


def test_the_english_readme_has_the_sections_of_the_layout():
    found = headings(ENGLISH)
    assert [title for level, title in found if level == 2] == list(SECTIONS)
    assert found[0] == (3, TAGLINE)


def test_the_readmes_have_the_same_structure():
    """Same heading levels, tables, pictures, commands and links. Of the links inside a
    README, the number is compared. The link to the other language is not compared."""

    def shape(name: str) -> dict:
        page = text(name)
        tables = re.findall(r"(?:^\|.*\n)+", page, re.M)
        return {
            "headings": [level for level, _ in headings(name)],
            "tables": [table.count("\n") for table in tables],
            "pictures": re.findall(r'(?:src|srcset)="([^"]+)"', page),
            "commands": shell_blocks(name),
            "section links": sum(target.startswith("#") for target in links(prose(name))),
            "links": sorted(
                target
                for target in links(prose(name))
                if not target.startswith("#") and target not in READMES
            ),
        }

    english = shape(ENGLISH)
    for name in READMES:
        found = shape(name)
        for key, value in english.items():
            assert found[key] == value, f"{name} and {ENGLISH} differ in their {key}"


@pytest.mark.parametrize("which", README.BLOCKS)
def test_a_generated_block_has_the_same_numbers_and_links_in_every_language(which):
    def content(name: str) -> tuple[list[str], list[str]]:
        found = block(name, which)
        return re.findall(r"\d+(?:\.\d+)?", found), links(found)

    for name in READMES:
        assert content(name) == content(ENGLISH), f"{name}: block {which}"


@pytest.mark.parametrize("name", READMES)
def test_the_header_of_a_readme_links_the_other_languages(name):
    header = text(name).split("\n## ", 1)[0]
    others = [other for other in READMES if other != name]
    assert others, "one README per language"
    for other in others:
        assert f"]({other})" in header, f"{name}: no link to {other}"


@pytest.mark.parametrize("name", READMES)
def test_a_readme_holds_the_line_limit(name):
    assert len(text(name).splitlines()) <= MAX_LINES


@pytest.mark.parametrize("name", READMES)
def test_every_relative_link_and_picture_of_a_readme_resolves(name):
    missing = []
    for target in links(prose(name)):
        path = target.partition("#")[0]
        if path and not re.match(r"[a-z]+:", path) and not (REPO / path).exists():
            missing.append(target)
    assert not missing, f"{name} links files that do not exist: {missing}"


@pytest.mark.parametrize("name", READMES)
def test_every_link_to_the_documentation_names_a_page(name):
    """A link to the documentation site names a page of ``docs/``."""
    site = PAGES.SITE.rstrip("/")
    assert PROJECT["urls"]["Documentation"] == site
    missing = []
    for target in links(prose(name)):
        if not target.startswith(site):
            continue
        page = target[len(site) :].partition("#")[0].strip("/")
        sources = [REPO / "docs" / f"{page}.md", REPO / "docs" / page / "index.md"]
        if not any(source.is_file() for source in sources):
            missing.append(target)
    assert not missing, f"{name} links pages that docs/ does not have: {missing}"


@pytest.mark.parametrize("name", READMES)
def test_the_pictures_of_a_readme_have_a_light_and_a_dark_variant(name):
    page = text(name)
    pictures = re.findall(r"<picture>\s*(.*?)\s*</picture>", page, re.S)
    assert len(pictures) == len(PICTURES), name
    for picture, stem in zip(pictures, PICTURES, strict=True):
        dark = re.search(
            r'<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)">', picture
        )
        light = re.search(r'<img src="([^"]+)" alt="([^"]+)" width="\d+">', picture)
        assert dark and light, f"{name}: picture {stem}"
        assert dark.group(1) == f"resources/{stem}-dark.png"
        assert light.group(1) == f"resources/{stem}-light.png"
    assert not re.search(r"<a [^>]*>\s*<picture>", page), "GitHub drops the dark source in a link"


def test_the_overview_picture_has_the_description_of_its_tool():
    """The alt text of the overview picture is the description that its tool prints. The tool
    runs in its own process, because it reads the dataset registry and tests register
    datasets."""
    listed = subprocess.run(
        [sys.executable, "-m", "tools.make_overview_figure", "--list"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    (alt,) = [
        line.removeprefix("alt: ")
        for line in listed.stdout.splitlines()
        if line.startswith("alt: ")
    ]
    assert f'<img src="resources/overview-light.png" alt="{alt}"' in text(ENGLISH)


# ------------------------------------------------------------------------- commands


@pytest.mark.parametrize("name", READMES)
def test_every_command_of_a_readme_is_valid(name, monkeypatch):
    """Each command line names an existing subcommand, module, script stage, config, extra or
    URL, and its options are options of its parser."""
    blocks = shell_blocks(name)
    assert blocks, name
    problems = []
    for found in blocks:
        state = {"folder": REPO, "written": set()}
        for words in found:
            problem = command_problem(words, state, monkeypatch)
            problems += [problem] if problem else []
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("name", READMES)
def test_every_option_and_subcommand_named_in_the_text_exists(name):
    """An option in a code span is an option of a subcommand. A lower-case word in a code span
    of the features is a subcommand."""
    known = subcommands()
    options = {option for parser in known.values() for option in parser._option_string_actions}
    spans = re.findall(r"`([^`\n]+)`", prose(name))
    named = {word for span in spans for word in span.split() if word.startswith("--")}
    assert named <= options, f"{name}: no such option: {sorted(named - options)}"
    words = set(re.findall(r"`([a-z][a-z-]*)`", section(name, "Features")))
    assert words - {"grasppanda"} <= set(known), f"{name}: {sorted(words - set(known))}"
    for span in spans:
        if span.startswith("grasppanda "):
            assert span.split()[1] in known, f"{name}: `{span}`"


@pytest.mark.parametrize("name", READMES)
def test_the_demo_runs_released_weights_of_a_metafile(name):
    """The download, the conversion and the demo of the quick start name one model: the URL
    and the conversion command of its released weights, and its config."""
    found = all_commands(name)
    (url,) = [words[2] for words in found if words[0] == "curl"]
    (convert,) = [words for words in found if words[:2] == ["python", "-m"]]
    (demo,) = [parsed(words) for words in found if words[:2] == ["grasppanda", "demo"]]
    released = [
        weights
        for meta in load_metafiles()
        for model in meta.models
        for weights in (model.weights, model.author_weights)
        if weights is not None and weights.url == url and model.config == f"{demo.config}.yaml"
    ]
    assert released, f"{name}: no model with the config {demo.config} and weights at {url}"
    weights = released[0]
    assert shlex.split(weights.convert) == convert
    assert weights.downloaded_name == url.rsplit("/", 1)[1]
    assert demo.weights == weights.converted_name and demo.example
    outputs = re.findall(r"`(grasps\.\w+)`", section(name, "Quick start"))
    assert outputs, name
    for output in outputs:
        assert output in (REPO / "grasppanda/cli/demo.py").read_text(encoding="utf-8"), output


@pytest.mark.parametrize("name", READMES)
def test_the_training_commands_prepare_the_assets_and_test_the_last_checkpoint(name):
    """The ``prepare`` commands build the label assets that the training config reads. The
    weights of the ``test`` command are the last checkpoint of the run of the ``train``
    command."""
    assets = {
        "tolerance": "tolerance",
        "graspness": "graspness",
        "compact_labels": "compact_labels",
        "view_grasps": "view_grasps",
        "scale_statistic": "scale_statistic",
    }
    found = [parsed(words) for words in all_commands(name) if words[0] == "grasppanda"]
    (train,) = [arguments for arguments in found if arguments.command == "train"]
    (test,) = [arguments for arguments in found if arguments.command == "test"]
    prepared = [arguments for arguments in found if arguments.command == "prepare"]
    config = Config.load(train.config)
    dataset = config["data"]["train"]["dataset"]
    read = {"labels"} | {key for key in assets if dataset.get(key)}
    built = {
        key for arguments in prepared for key in ("labels", *assets) if getattr(arguments, key)
    }
    assert built == read, f"{name}: prepares {sorted(built)}, the config reads {sorted(read)}"
    for arguments in prepared:
        assert arguments.config in (None, train.config)
        assert arguments.camera in (None, dataset["camera"])
    (run,) = [value.split("=")[1] for value in train.opts if value.startswith("runtime.run_id=")]
    last = f"epoch_{config['train']['epochs']:04d}.pth"
    assert test.config == train.config
    assert test.weights == f"{config['runtime']['work_dir']}/{run}/checkpoints/{last}"
    assert {"raw", "cd"} <= set(config["evaluation"]["variants"])


@pytest.mark.parametrize("name", READMES)
def test_the_reproduction_of_the_quick_start_runs_released_weights_without_a_dataset(name):
    (folder,) = [words[1] for words in all_commands(name) if words[0] == "cd" and "/" in words[1]]
    (method,) = [method for method in PAGES.methods() if method.where == folder]
    assert all(entry["weights"] == "released" for entry in method.entries)
    assert all(entry["status"] == "measured" for entry in method.entries)
    assert "data" not in script_stages(method.path / "run.sh")
    assert method.name in section(name, "Quick start")


@pytest.mark.parametrize("name", READMES)
def test_the_composed_example_is_accepted_and_its_extras_are_installed(name):
    """The quick start composes a config that compose accepts. The installation command
    names an extra for each optional library that the composed model declares."""
    from grasppanda.combine.compose import compose

    from .test_repository import model_extras

    found = [
        parsed(words) for words in all_commands(name) if words[:2] == ["grasppanda", "compose"]
    ]
    assert found, name
    (install,) = [words[3] for words in all_commands(name) if words[:3] == ["pip", "install", "-e"]]
    installed = {re.sub(r"-(cu\d+|cpu)$", "", extra) for extra in install.strip(".[]").split(",")}
    for arguments in found:
        composed = compose(arguments.base, arguments.sets)
        assert composed.accepted, arguments
        assert model_extras(composed.merged["model"]) <= installed, arguments


# ------------------------------------------------------------------------- text


def numerals(page: str, nouns: str, units: str = "") -> list[str]:
    """Phrases of a page that give a number of ``nouns``: digits or a number word, at most two
    words (or one of ``units``) and the noun."""
    words = "two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozens?|hundreds?"
    english = rf"\b(?:\d+|{words})\s+(?:[\w-]+\s+){{0,2}}(?:{nouns})\b"
    chinese = rf"(?:\d+|[{ZH_NUMERALS}]+)\s*(?:{units})\s*\S{{0,4}}?(?:{nouns})"
    return re.findall(f"{english}|{chinese}", page, re.I)


@pytest.mark.parametrize("name", READMES)
def test_no_number_of_methods_outside_the_status_line(name):
    page = prose(name).replace(block(name, "status"), "")
    page = re.sub(r"<[^>]+>|\]\([^)]*\)", " ", page)
    nouns = f"methods?|reproductions?|papers?|detectors?|models?|scripts?|{ZH_NOUNS}"
    found = numerals(page, nouns, ZH_UNITS)
    assert not found, f"{name} counts methods outside the status line: {found}"


def evaluator_parity_frames() -> int:
    """Frames that ``tests/integration/test_eval_parity.py`` compares with ``graspnetAPI``. A
    dump suite holds a whole scene, a label suite the frames it lists and the edge suite one
    frame per case of ``tools/make_eval_fixtures.edge_cases`` (10). Two dump frames with tied
    scores are not compared."""
    from grasppanda.evaluation.graspnet1b import GRASPNET1B_SV_V1

    from ..integration.test_eval_parity import RECORDINGS

    edge_cases, tied_frames = 10, 2
    frames = 0
    for (suite, _, _), arguments in RECORDINGS.items():
        if suite == "dump":
            frames += GRASPNET1B_SV_V1.frames_per_scene
        elif suite == "label":
            listed = arguments[arguments.index("--frames") + 1 :]
            frames += len(list(itertools.takewhile(lambda item: not item.startswith("--"), listed)))
        else:
            assert suite == "edge", suite
            frames += edge_cases
    return frames - tied_frames


@pytest.mark.parametrize("name", READMES)
def test_the_numbers_of_the_text_are_those_of_the_repository(name):
    """Python and PyTorch versions, the frames of the evaluator test and the number of task
    families."""
    page = text(name)
    python = PROJECT["requires-python"].removeprefix(">=")
    (torch,) = [item for item in PROJECT["dependencies"] if item.startswith("torch>=")]
    torch = torch.removeprefix("torch>=")
    assert f"badge/python-%E2%89%A5{python}-" in page and f"badge/pytorch-%E2%89%A5{torch}-" in page
    requirements = section(name, "Installation").split("```")[0]
    assert re.findall(r"\d+\.\d+", requirements) == [python, torch], name
    frames = f"{evaluator_parity_frames():,}"
    feature = section(name, "Features")
    assert frames in feature and "(tests/integration/test_eval_parity.py)" in feature
    assert len(PAGES.FAMILIES) == 7
    introduction = " ".join(section(name, "Introduction").split())
    families = "seven task families" in introduction or re.search(ZH_FAMILIES, introduction)
    assert families, f"{name}: the introduction does not give the number of task families"


@pytest.mark.parametrize("name", READMES)
def test_the_methods_that_need_sparse_convolution_are_those_of_the_configs(name):
    """The installation section names the library methods whose config declares the extra
    ``spconv``."""
    from .test_repository import extras_of

    sparse = {info.name for info in CHIPS.methods() if "spconv" in extras_of(info.config)}
    paragraph = section(name, "Installation").split("```")[-1]
    named = {info.name for info in CHIPS.methods() if info.name in paragraph}
    assert named == sparse, name
    builds = {extra for extra in PROJECT["optional-dependencies"] if extra.startswith("spconv-")}
    assert set(re.findall(r"`(spconv-[a-z0-9]+)`", paragraph)) <= builds


def test_the_tagline_and_the_citation_are_those_of_the_project_files():
    assert PROJECT["description"] == TAGLINE
    citation = text("CITATION.cff")
    (title,) = re.findall(r'^title: "(.+)"$', citation, re.M)
    (released,) = re.findall(r'^date-released: "(\d{4})-', citation, re.M)
    assert title == f"GraspPanda: {TAGLINE}"
    for name in READMES:
        (bibtex,) = [code for language, code in FENCE.findall(text(name)) if language == "bibtex"]
        assert f"title  = {{{title}}}" in bibtex and f"year   = {{{released}}}" in bibtex
        assert f"url    = {{{PROJECT['urls']['Repository']}}}" in bibtex
    for path in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "CONTRIBUTING.md", "SECURITY.md"):
        assert f"({path})" in text(ENGLISH), path
    assert PROJECT["license"] == "Apache-2.0" and "badge/license-Apache--2.0-" in text(ENGLISH)
