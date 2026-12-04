"""Tests of the first pages of the documentation.

Covered: the home page (``docs/index.md``, ``overrides/home.html`` and the generated files of
``tools/make_home_page.py``), the pages of ``docs/get_started/``, ``docs/faq.md`` and the
navigation of ``mkdocs.yml``. Statements of these pages that name methods, extras, options,
files or numbers are compared with the configs, the registries, the command-line parsers and
``pyproject.toml``.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys

import pytest
import yaml

from grasppanda.config import Config

from . import test_readme as readme_tests
from .conftest import REPO
from .test_repository import extras_of

DOCS = REPO / "docs"
HOME = "docs/index.md"
FAQ = "docs/faq.md"
QUICK_START = "docs/get_started/index.md"
INSTALLATION = "docs/get_started/installation.md"
INFERENCE = "docs/get_started/run_a_method.md"
TRAINING = "docs/get_started/train_test.md"
COMPONENT = "docs/get_started/swap.md"
TOUR = "docs/get_started/quickstart.md"
STARTED = (QUICK_START, INSTALLATION, INFERENCE, TRAINING, COMPONENT, TOUR)
FRONT = (HOME, *STARTED, FAQ)
#: Files with ``grasppanda compose`` commands that a reader runs first.
COMPOSE_EXAMPLES = ("README.md", "README_zh-CN.md", QUICK_START, COMPONENT)
#: Top-level labels of the navigation, in order.
TABS = (
    "Home",
    "Getting started",
    "Library methods",
    "Reproductions",
    "Benchmarks",
    "Components",
    "Guides",
    "Explorer",
    "Reference",
)
#: Tiles of the home page: title and target, in order.
TILES = (
    ("Installation", "get_started/installation.md"),
    ("Quick start", "get_started/index.md"),
    ("Model zoo", "model_zoo.md"),
    ("Reproductions", "reproductions/index.md"),
    ("Components", "slots/index.md"),
    ("Reference", "components.md"),
)
#: Option of ``grasppanda prepare`` → section of a training dataset that reads the asset.
ASSETS = {
    "--tolerance": "tolerance",
    "--graspness": "graspness",
    "--compact-labels": "compact_labels",
    "--view-grasps": "view_grasps",
    "--scale-statistic": "scale_statistic",
}
#: Word that stands for a placeholder such as ``<method config>`` in a parsed command.
PLACEHOLDER = "PLACEHOLDER"
NUMBER_WORDS = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
CHIPS = readme_tests.CHIPS
PAGES = readme_tests.PAGES
PROJECT = readme_tests.PROJECT


def text(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def flat(words: str) -> str:
    """Text with each run of white space as one space."""
    return " ".join(words.split())


def join(names: list[str]) -> str:
    """``a, b and c``."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def blocks(page: str) -> list[tuple[str, str]]:
    """Language and body of each fenced block of a page, without the indent of the block."""
    found = re.findall(r"^( *)```([a-z]*)\n(.*?)^\1```", page, flags=re.S | re.M)
    return [
        (language, "\n".join(line[len(indent) :] for line in body.splitlines()))
        for indent, language, body in found
    ]


def prose(page: str) -> str:
    """A page without its fenced blocks."""
    return re.sub(r"^( *)```[a-z]*\n.*?^\1```", "", page, flags=re.S | re.M)


def table(page: str, header: str) -> list[list[str]]:
    """Cells of the data rows of the table with the header row ``header``."""
    lines = page.splitlines()
    assert header in lines, f"no table with the header {header}"
    rows = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def shell_commands(page: str) -> list[list[str]]:
    """Command lines of the ``bash`` blocks of a page as words. Continuation lines are joined,
    comments removed, a placeholder in angle brackets becomes :data:`PLACEHOLDER`, and a
    variable assigned on an earlier line of the page is substituted."""
    variables: dict[str, str] = {}
    found = []
    for language, code in blocks(page):
        if language != "bash":
            continue
        code = re.sub(r"<[^<>\n]+>", PLACEHOLDER, code)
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


def parsed_commands(page: str, command: str) -> list:
    """Parsed arguments of each ``grasppanda <command>`` line of the ``bash`` blocks of a page."""
    return [
        readme_tests.parsed(words)
        for words in shell_commands(page)
        if words[:2] == ["grasppanda", command]
    ]


def method_tabs(part: str) -> dict[str, str]:
    """Label → body of the content tabs of a part of a page."""
    tabs = re.split(r'^=== "([^"]+)"$', part, flags=re.M)[1:]
    return dict(zip(tabs[::2], tabs[1::2], strict=True))


def navigation() -> list:
    """The ``nav`` section of ``mkdocs.yml``."""
    return yaml.safe_load("nav:\n" + text("mkdocs.yml").split("\nnav:\n", 1)[1])["nav"]


def entries(items: list, depth: int = 0) -> list[tuple[int, str | None, str | None]]:
    """``(depth, label, path)`` of each entry of the navigation. A section has no path and a
    page without a label has none."""
    found = []
    for item in items:
        if isinstance(item, str):
            found.append((depth, None, item))
            continue
        ((label, value),) = item.items()
        if isinstance(value, str):
            found.append((depth, label, value))
        else:
            found.append((depth, label, None))
            found += entries(value, depth + 1)
    return found


def resolved(config: str) -> dict:
    """A config with the default values of the package, as a run stores it."""
    return yaml.safe_load(Config.load(config).dump(defaults=True))


def sparse_and_plain() -> tuple[list[str], list[str]]:
    """Library methods whose config declares the extra ``spconv``, and those without an
    extra, in page order."""
    methods = CHIPS.methods()
    sparse = [info.name for info in methods if extras_of(info.config) == {"spconv"}]
    plain = [info.name for info in methods if not extras_of(info.config)]
    assert len(sparse) + len(plain) == len(methods)
    return sparse, plain


# ------------------------------------------------------------------------- home page


def test_the_generated_files_of_the_home_page_are_current():
    """The check runs in its own process, because the description of the overview figure reads
    the dataset registry and tests register datasets."""
    checked = subprocess.run(
        [sys.executable, "-m", "tools.make_home_page", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_the_home_page_includes_each_generated_file_once():
    page = text(HOME)
    included = re.findall(r'^--8<-- "(docs/includes/home_\w+\.md)"$', page, re.M)
    generated = sorted(path.relative_to(REPO).as_posix() for path in DOCS.glob("includes/home_*"))
    assert sorted(included) == generated and len(generated) == 4
    for name in generated:
        assert text(name).startswith("<!-- Generated by tools/make_home_page.py."), name


def test_the_methods_table_of_the_home_page_has_the_methods_of_the_readme():
    """Each row holds the page and the benchmarks of a task family and the methods of the
    README row of the family, in bold where the README has them in bold. A method links an
    anchor of the family page."""
    home = table(text("docs/includes/home_methods.md"), "| Task family | Benchmarks | Methods |")
    readme = readme_tests.rows(readme_tests.block("README.md", "supported-methods"))
    assert len(home) == len(readme) == len(PAGES.FAMILIES)
    method = r"(\*\*)?\[([^\]]+)\]\(([^)]+)\)(?:\*\*)? \(([^)]+)\)"
    for (family, (title, _)), row, (readme_title, readme_methods) in zip(
        PAGES.FAMILIES.items(), home, readme, strict=True
    ):
        assert row[0] == f"[{title}](reproductions/{family}.md)" and readme_title == title
        assert row[1] == PAGES.text(", ".join(PAGES.BENCHMARKS[family]), table=True)
        shown = re.findall(method, row[2])
        listed = re.findall(method, readme_methods)
        assert [(bold, name, venue) for bold, name, _, venue in shown] == [
            (bold, name, venue) for bold, name, _, venue in listed
        ]
        anchors = set(re.findall(r"\{#([\w-]+)\}", text(f"docs/reproductions/{family}.md")))
        for _, name, link, _ in shown:
            page, _, anchor = link.partition("#")
            assert page == f"reproductions/{family}.md" and anchor in anchors, (name, link)


def test_the_graspnet1b_table_of_the_home_page_has_the_rows_of_the_readme():
    """Same cells and notes as the README table. A link names the page of the documentation
    that the README links on the site."""
    header = (
        "| Method | Venue | Implementation | Weights | Collision filter | Reported | Measured |"
    )
    include = text("docs/includes/home_graspnet1b.md")
    home = table(include, header)
    readme = readme_tests.rows(readme_tests.block("README.md", "graspnet1b"))
    assert [row[1:] for row in home] == [row[1:] for row in readme]
    link = re.compile(r"^\[([^\]]+)\]\(([^)]+)\)(.*)$")
    for shown, listed in zip(home, readme, strict=True):
        name, target, mark = link.match(shown[0]).groups()
        assert link.match(listed[0]).groups()[::2] == (name, mark)
        path, _, anchor = target.partition("#")
        assert (DOCS / path).is_file(), target
        site = f"{PAGES.SITE}{path.removesuffix('.md')}/" + (f"#{anchor}" if anchor else "")
        assert link.match(listed[0]).group(2) == site
    notes = readme_tests.block("README.md", "graspnet1b").split("\n\n")[1:]
    for note in notes:
        assert (
            note.replace(f"{PAGES.SITE}benchmarks/graspnet1b/", "benchmarks/graspnet1b.md")
            in include
        )


def test_the_pictures_of_the_home_page_are_those_of_the_readme():
    home = tool_of_the_home_page()
    assert f'alt="{home.BENCHMARK_ALT}"' in text("README.md")
    for stem in home.PICTURES:
        for variant in home.VARIANTS:
            name = f"{stem}-{variant}.png"
            assert f"resources/{name}" in text("README.md"), name
            assert (DOCS / "assets" / name).read_bytes() == (REPO / "resources" / name).read_bytes()


def tool_of_the_home_page():
    return readme_tests.tool("make_home_page")


def test_the_heading_of_the_home_page_is_the_tagline_of_the_project():
    """The site description is the description of the package. The home template prints it as
    the heading and in the title of the page."""
    config = yaml.safe_load(text("mkdocs.yml").split("\ntheme:\n", 1)[0])
    assert config["site_description"] == PROJECT["description"] == readme_tests.TAGLINE
    template = text("overrides/home.html")
    assert "<h1>{{ config.site_description }}</h1>" in template
    assert "<title>{{ config.site_name }} · {{ config.site_description }}</title>" in template


def test_the_facts_of_the_home_page_are_those_of_the_package():
    """License, operating system and the lowest versions of Python and PyTorch."""
    (line,) = re.findall(r'<p class="gp-hero__facts">(.+)</p>', text("overrides/home.html"))
    facts = re.findall(r"<span>([^<]+)</span>", line)
    python = PROJECT["requires-python"].removeprefix(">=")
    (torch,) = [item for item in PROJECT["dependencies"] if item.startswith("torch>=")]
    assert facts == [
        PROJECT["license"],
        "Linux",
        f"Python {python} or later",
        f"PyTorch {torch.removeprefix('torch>=')} or later",
    ]
    assert "Operating System :: POSIX :: Linux" in PROJECT["classifiers"]


def test_the_tiles_of_the_home_page_link_the_entry_pages():
    page = text(HOME)
    tiles = re.findall(r"^-   :[a-z-]+: \*\*\[([^\]]+)\]\(([^)]+)\)\*\*$", page, re.M)
    assert tuple(tiles) == TILES
    for _, target in tiles:
        assert (DOCS / target).is_file(), target
    families = f"{NUMBER_WORDS[len(PAGES.FAMILIES)]} task families"
    assert families in page
    links = re.findall(r'href="\{\{ \'([^\']+)\' \| url \}\}"', text("overrides/home.html"))
    assert links == ["get_started/installation/", "get_started/"]
    for link in links:
        assert (DOCS / link / "index.md").is_file() or (DOCS / f"{link[:-1]}.md").is_file(), link


# ------------------------------------------------------------------------- navigation


def test_the_navigation_lists_every_page_under_a_plain_label():
    """The tabs are those of :data:`TABS`. No label is a question, each path is a page, and
    each page of ``docs/`` is listed once."""
    found = entries(navigation())
    assert tuple(label for depth, label, _ in found if depth == 0) == TABS
    labels = [label for _, label, _ in found if label]
    assert not [label for label in labels if "?" in label or label != label.strip()]
    paths = [path for _, _, path in found if path]
    assert len(paths) == len(set(paths))
    pages = {
        path.relative_to(DOCS).as_posix()
        for path in DOCS.rglob("*.md")
        if "includes" not in path.relative_to(DOCS).parts
    }
    assert set(paths) == pages


def test_the_pages_of_getting_started_follow_the_quick_start():
    found = entries(navigation())
    start = next(i for i, (_, label, _) in enumerate(found) if label == "Getting started")
    section = [(label, path) for depth, label, path in found[start + 1 :] if depth == 1]
    section = section[: len(STARTED)]
    assert [f"docs/{path}" for _, path in section] == list(STARTED)
    for label, path in section[1:]:
        assert text(f"docs/{path}").startswith(f"# {label}\n"), path
    assert text(QUICK_START).startswith("# Quick start\n")


# ------------------------------------------------------------------------- commands


def command_problem(words: list[str], state: dict, monkeypatch) -> str | None:
    """The problem of one command line of a page, if any (``command_problem`` of the README
    tests). Commands of other programs without arguments of the repository are accepted."""
    if words[:2] == ["python", "-c"] or words[0] == "sha256sum":
        return None
    if words == ["pip", "install", "-e", "."]:
        return None
    return readme_tests.command_problem(words, state, monkeypatch)


@pytest.mark.parametrize("name", [*STARTED, FAQ])
def test_every_command_of_a_page_is_valid(name, monkeypatch):
    """Each command line names an existing subcommand, module, script stage, config, extra or
    URL, and its options are options of its parser. A config may be a file that an earlier
    command of the page writes."""
    state = {"folder": REPO, "written": {PLACEHOLDER}}
    problems = [command_problem(words, state, monkeypatch) for words in shell_commands(text(name))]
    assert not [problem for problem in problems if problem], problems


@pytest.mark.parametrize("name", FRONT)
def test_every_option_and_subcommand_named_in_the_text_exists(name):
    """An option in a code span is an option of a subcommand of ``grasppanda``, and a code span
    that starts with ``grasppanda`` names a subcommand."""
    known = readme_tests.subcommands()
    options = {option for parser in known.values() for option in parser._option_string_actions}
    others = ("torchrun", "pip", "python", "bash", "curl", "conda", "git")
    for span in re.findall(r"`([^`\n]+)`", prose(text(name))):
        words = span.split()
        if words[0] in others:
            continue
        named = {word.split("=")[0] for word in words if word.startswith("--")}
        assert named <= options, f"{name}: no such option: {sorted(named - options)}"
        if words[0] == "grasppanda" and len(words) > 1:
            assert words[1] in known, f"{name}: `{span}`"


def test_the_commands_of_the_quick_start_are_those_of_the_readme():
    """Each code block of the quick start is a code block of the README."""
    readme = [code for language, code in blocks(text("README.md")) if language == "bash"]
    shown = [code for language, code in blocks(text(QUICK_START)) if language == "bash"]
    assert len(shown) == 5
    for code in shown:
        assert code in readme, code


@pytest.mark.parametrize("name", COMPOSE_EXAMPLES)
def test_every_composed_example_is_recorded_as_runs(name):
    """Each option that an example places in a slot has the probe verdict ``runs`` under the
    method of the example."""
    from grasppanda.combine.options import _class_index, measured

    records = measured()
    configs = {info.config: info.name for info in CHIPS.methods()}
    page = re.sub(r"\\\n\s*", " ", text(name))
    requests = re.findall(r"grasppanda compose (\S+)((?:\s+--set\s+\S+)+)", page)
    assert requests, name
    for config, sets in requests:
        for item in re.findall(r"--set\s+(\S+)", sets):
            slot, option = item.split("=", 1)
            cells = _class_index()[(slot, option)][configs[config]]
            verdicts = {records.get(cell)["verdict"] for cell in cells}
            assert verdicts == {"runs"}, (name, config, slot, option, verdicts)


# ------------------------------------------------------------------------- installation


def test_the_requirements_are_those_of_the_package():
    python = PROJECT["requires-python"].removeprefix(">=")
    (torch,) = [item for item in PROJECT["dependencies"] if item.startswith("torch>=")]
    torch = torch.removeprefix("torch>=")
    rows = dict(table(text(INSTALLATION), "| Component | Requirement |")[:3])
    assert rows == {
        "Operating system": "Linux",
        "Python": f"{python} or later",
        "PyTorch": f"{torch} or later",
    }
    sentence = f"Linux with Python {python} or later and PyTorch {torch} or later"
    assert sentence in flat(text(FAQ))
    sentence = f"requires Linux, Python {python} or later and PyTorch {torch} or later"
    assert sentence in flat(text(QUICK_START))
    workflow = text(".github/workflows/test.yml")
    assert f'python: "{python}"' in workflow and f'torch: "{torch}.*"' in workflow
    assert 'python: "3.12"' in workflow and 'torch: "2.*"' in workflow
    assert (
        "on Python 3.10 with PyTorch 2.1 and on Python 3.12 with the latest PyTorch 2 release."
        in flat(text(FAQ))
    )


def test_every_extra_of_the_package_is_on_the_installation_page():
    page = text(INSTALLATION)
    extras = PROJECT["optional-dependencies"]
    rows = table(page, "| Extra | Installs | Required for |")
    listed = [name for row in rows for name in re.findall(r"`([^`]+)`", row[0])]
    assert sorted(listed) == sorted(extras)


def test_the_sparse_convolution_extras_are_those_of_the_package():
    """One row per ``spconv-*`` extra with the CUDA version of its name, and the same versions
    in the FAQ."""
    builds = [extra for extra in PROJECT["optional-dependencies"] if extra.startswith("spconv-")]
    rows = table(text(INSTALLATION), "| CUDA version of the PyTorch build | Extra |")
    versions = []
    for extra, (version, cell) in zip(builds, rows, strict=True):
        assert cell == f"`{extra}`"
        digits = extra.removeprefix("spconv-cu")
        if extra == "spconv-cpu":
            assert version == "`None`, a CPU build"
        else:
            assert version == f"{digits[:-1]}.{digits[-1]}"
            versions.append(version)
    assert f"PyTorch builds for CUDA {join(versions)} and CPU builds" in flat(text(FAQ))
    source = text("grasppanda/ops/sparse/_spconv.py")
    assert "torch.set_num_threads(1)" in source
    for name in (INSTALLATION, FAQ):
        assert "With `spconv-cpu`, sparse convolutions of CPU tensors run on one thread." in flat(
            text(name)
        )


def test_the_methods_named_for_sparse_convolution_are_those_of_the_configs():
    sparse, plain = sparse_and_plain()
    installation = flat(text(INSTALLATION))
    assert f"{join(sparse)} require sparse convolution" in installation
    assert f"{join(plain)} require no extra." in installation
    faq = flat(text(FAQ))
    assert f"{join(sparse)} require one of them, and {join(plain)} require no extra" in faq
    assert f"sparse convolution, which {join(sparse)} require." in flat(text(QUICK_START))
    assert f"`spconv-*` for {join(sparse)} " in flat(text(TRAINING))


def test_the_verification_trains_the_toy_config_on_the_cpu():
    config = Config.load(REPO / "projects/example_project/configs/toy_train.yaml")
    assert config["runtime"]["device"] == "cpu" and config["train"]["epochs"] == 5
    assert config["runtime"]["work_dir"] == "work_dirs/toy_train"
    page = flat(text(INSTALLATION))
    assert "trains a toy detector on synthetic scenes for 5 epochs on the CPU" in page
    assert "`work_dirs/toy_train/<start time>/`" in page


# ------------------------------------------------------------------------- inference


def test_the_methods_table_of_the_inference_page_is_that_of_the_configs():
    """One row per library method in page order: the section of its page with the released
    weights, its input, its extra and its config."""
    rows = table(text(INFERENCE), "| Method | Input | Extra | Config |")
    expected = []
    for info in CHIPS.methods():
        extras = extras_of(info.config)
        assert extras <= {"spconv"}
        expected.append(
            [
                f"[{info.name}](../methods/{info.folder}.md#run-in-five-minutes)",
                info.inputs,
                "`spconv`" if extras else "none",
                f"`{info.config}`",
            ]
        )
    assert rows == expected


def test_the_example_of_the_inference_page_is_that_of_the_method_page():
    """The commands are those of the quick start, and the Python block is a block of the page
    of the method."""
    page = text(INFERENCE)
    quick = [code for language, code in blocks(text(QUICK_START)) if language == "bash"]
    shown = [code for language, code in blocks(page) if language == "bash"]
    assert shown[0] == quick[1]
    (demo,) = [arguments for arguments in parsed_commands(page, "demo") if arguments.example]
    (info,) = [info for info in CHIPS.methods() if info.config == demo.config]
    method_page = [code for language, code in blocks(text(f"docs/{info.page}")) if language]
    (python,) = [code for language, code in blocks(page) if language == "python"]
    assert python in method_page


def test_the_files_of_the_demo_are_those_the_command_writes():
    source = text("grasppanda/cli/demo.py")
    rows = table(text(INFERENCE), "| File | Content |")
    names = [re.fullmatch(r"`([\w./]+)`", row[0]).group(1) for row in rows]
    assert names == ["grasps.npy", "grasps.png", "grasps.gif", "example/"]
    for name in names:
        assert f'"{name.rstrip("/")}"' in source, name
    for name in re.findall(r"`(\w+\.(?:png|txt))`", rows[3][1]):
        assert name in source, name
    parser = readme_tests.subcommands()["demo"]
    assert parser.get_default("top_k") == 30 and "30 grasps of highest score" in rows[1][1]


def test_the_example_scene_is_described_as_the_package_builds_it():
    from grasppanda.apis.example import example_scene

    scene = example_scene()
    height, width = scene.depth.shape
    page = flat(text(INFERENCE))
    assert f"{NUMBER_WORDS[len(scene.objects)]} geometric primitives on a table" in page
    assert f"rendered as a {width} × {height} depth image in millimeters" in page
    assert scene.depth_scale == 1000.0 and "../assets/example-scene.png" in page
    assert (DOCS / "assets" / "example-scene.png").is_file()


def test_the_methods_named_for_the_workspace_crop_are_those_of_the_test_pipelines():
    """The test pipeline of a method named for the crop holds a workspace step that reads the
    segmentation. The pipeline of HGGD holds none."""
    cropped, whole = [], []
    for info in CHIPS.methods():
        steps = Config.load(info.config).select("data.test.dataset").get("preprocess") or []
        types = [step.get("type") for step in steps]
        (cropped if "SegmentationBoxWorkspace" in types else whole).append(info.name)
    page = flat(text(INFERENCE))
    assert f"The test pipelines of {join(cropped)} crop the point cloud to the objects." in page
    assert whole == ["HGGD"] and "HGGD reads the whole image" in page


# ------------------------------------------------------------------------- training


def test_the_label_assets_of_each_method_are_those_its_config_reads():
    rows = table(text(TRAINING), "| Method | Options of `prepare` after `--labels` |")
    assert [row[0] for row in rows] == [info.name for info in CHIPS.methods()]
    for info, (_, options) in zip(CHIPS.methods(), rows, strict=True):
        dataset = Config.load(info.config)["data"]["train"]["dataset"]
        read = {option for option, section in ASSETS.items() if dataset.get(section)}
        assert set(re.findall(r"`(--[a-z-]+)`", options)) == read, info.name


def test_the_training_commands_prepare_the_assets_and_test_the_last_checkpoint():
    """The ``prepare`` commands of the training page build the assets of the config of the
    ``train`` command, and ``test`` reads the last checkpoint of that run."""
    page = text(TRAINING)
    (train,) = parsed_commands(page, "train")
    (test,) = parsed_commands(page, "test")
    prepared = [arguments for arguments in parsed_commands(page, "prepare") if not arguments.check]
    config = Config.load(train.config)
    dataset = config["data"]["train"]["dataset"]
    read = {"labels"} | {section for section in ASSETS.values() if dataset.get(section)}
    built = {
        key
        for arguments in prepared
        for key in ("labels", *ASSETS.values())
        if getattr(arguments, key)
    }
    assert built == read
    (run,) = [value.split("=")[1] for value in train.opts if value.startswith("runtime.run_id=")]
    last = f"epoch_{config['train']['epochs']:04d}.pth"
    assert test.config == train.config
    assert test.weights == f"{config['runtime']['work_dir']}/{run}/checkpoints/{last}"


def test_the_statements_on_a_run_hold_for_each_method_config():
    """Each method config evaluates after each epoch on the validation split, keeps three
    checkpoints, selects its device automatically and defines the variants ``raw`` and
    ``cd``."""
    for info in CHIPS.methods():
        config = resolved(info.config)
        assert config["evaluation"]["interval"] == 1, info.name
        assert config["data"]["val"]["dataset"]["split"] == "val_dev", info.name
        assert config["runtime"]["checkpoint"]["keep_last"] == 3, info.name
        assert config["runtime"]["device"] == "auto", info.name
        assert {"raw", "cd"} <= set(config["evaluation"]["variants"]), info.name
        assert config["data"]["test"]["dataset"]["split"] == "test", info.name
    page = flat(text(TRAINING))
    assert (
        "After each epoch, `train` evaluates on ten scenes of the training split (`val_dev`" in page
    )
    assert "The three latest checkpoints are kept." in page
    assert "define the variants `raw` and `cd`, without and with the collision filter" in page


def test_the_dataset_variables_are_those_the_package_reads(monkeypatch):
    from grasppanda.utils.paths import cache_root, dataset_root

    for variable in (
        "GRASPPANDA_DATA",
        "GRASPPANDA_GRASPNET1B_ROOT",
        "GRASPPANDA_GRASPCLUTTER6D_ROOT",
        "GRASPPANDA_CACHE",
    ):
        monkeypatch.delenv(variable, raising=False)
    assert dataset_root("graspnet1b").as_posix() == "data/graspnet1b"
    assert cache_root() == cache_root().home() / ".cache" / "grasppanda"
    monkeypatch.setenv("GRASPPANDA_DATA", "/shared")
    assert dataset_root("graspnet1b").as_posix() == "/shared/graspnet1b"
    assert dataset_root("graspclutter6d").as_posix() == "/shared/graspclutter6d"
    monkeypatch.setenv("GRASPPANDA_GRASPNET1B_ROOT", "/one")
    monkeypatch.setenv("GRASPPANDA_GRASPCLUTTER6D_ROOT", "/two")
    assert dataset_root("graspnet1b").as_posix() == "/one"
    assert dataset_root("graspclutter6d").as_posix() == "/two"
    rows = table(text(TRAINING), "| Variable | Content | Default |")
    assert [row[0] for row in rows] == ["`GRASPPANDA_GRASPNET1B_ROOT`", "`GRASPPANDA_CACHE`"]
    assert rows[0][2] == "`$GRASPPANDA_DATA/graspnet1b`, then `./data/graspnet1b`"
    assert rows[1][2] == "`~/.cache/grasppanda`"
    faq = flat(text(FAQ))
    assert (
        "read from `GRASPPANDA_GRASPNET1B_ROOT`, then from `$GRASPPANDA_DATA/graspnet1b`, then "
        "from `./data/graspnet1b`"
    ) in faq
    assert "`GRASPPANDA_GRASPCLUTTER6D_ROOT`, then from `$GRASPPANDA_DATA/graspclutter6d`" in faq
    assert "The default is `~/.cache/grasppanda`." in faq


# ------------------------------------------------------------------------- components


def test_the_component_page_has_a_tab_per_method_in_page_order():
    page = text(COMPONENT)
    names = [info.name for info in CHIPS.methods()]
    sets = re.split(r"\n(?!=== |    |\n)", page)
    labels = [re.findall(r'^=== "([^"]+)"', part, re.M) for part in sets]
    assert [found for found in labels if found] == [names, names]


def test_the_slots_table_names_the_methods_and_the_page_of_each_slot():
    scopes = {"seed-based": "Seed-based", "hggd": "HGGD", "all": "All"}
    rows = table(text(COMPONENT), "| Slot | Key of `--set` | Methods | Options |")
    assert len(rows) == 8
    for title, key, methods, options in rows:
        slot = key.strip("`")
        assert slot in CHIPS.SLOT_TITLES, slot
        assert title in (CHIPS.SLOT_TITLES[slot], f"Training {CHIPS.SLOT_TITLES[slot].lower()}")
        assert methods == scopes[CHIPS.scope(slot)], slot
        (target,) = re.findall(r"\]\(\.\./([^)]+)\)", options)
        assert target == CHIPS.SLOT_PAGES[slot], slot
    seed = [info.name for info in CHIPS.methods() if info.family == "seed-based"]
    assert f"The seed-based methods are {join(seed)}." in flat(text(COMPONENT))


def test_the_probe_is_described_with_its_defaults_and_its_results():
    from grasppanda.combine.probe import EXIT_STATUS

    parser = readme_tests.subcommands()["probe"]
    defaults = {name: parser.get_default(name) for name in ("iters", "frames", "predict_frames")}
    manifest = yaml.safe_load(text("grasppanda/datasets/splits/graspnet1b.yaml"))
    sample = manifest["splits"]["sample"]
    assert defaults == {"iters": 20, "frames": 8, "predict_frames": 2}
    assert sample == {"scenes": [0], "frames": "0-255:32"}
    assert "(default: sample)" in parser.format_help()
    page = flat(text(COMPONENT))
    assert (
        "trains the composed model for 20 iterations on 8 frames of the `sample` split and "
        "predicts on 2 frames. The `sample` split holds 8 frames of scene 0."
    ) in page
    rows = table(text(COMPONENT), "| Result | Exit status | Meaning |")
    shown = {row[0].strip("`"): row[1] for row in rows}
    assert set(shown) == set(EXIT_STATUS)
    for verdict, status in EXIT_STATUS.items():
        expected = "3, or 0 with `--synthetic`" if verdict == "wired" else str(status)
        assert shown[verdict] == expected, verdict


def test_the_probe_assets_of_each_method_are_those_its_config_reads():
    """Each tab of the probe section builds the label assets that the config of the method
    reads, for the ``sample`` split."""
    page = text(COMPONENT)
    probe = page[page.index("\n## Probe\n") : page.index("\n## Training and evaluation\n")]
    tabs = method_tabs(probe)
    for info in CHIPS.methods():
        dataset = Config.load(info.config)["data"]["train"]["dataset"]
        read = {"--labels"} | {
            option
            for option, section in ASSETS.items()
            if dataset.get(section) and option != "--scale-statistic"
        }
        commands = [
            arguments
            for arguments in parsed_commands(tabs[info.name], "prepare")
            if arguments.split == "sample"
        ]
        built = {
            option
            for arguments in commands
            for option in ("--labels", *ASSETS)
            if getattr(arguments, option[2:].replace("-", "_"))
        }
        assert built == read, (info.name, built, read)
        if dataset.get("scale_statistic"):
            assert "--scale-statistic --import-legacy" in flat(tabs[info.name]), info.name
            assert "histogram" in tabs[info.name], info.name


# ------------------------------------------------------------------------- configuration tour


def cli(*args: str) -> str:
    env = {key: value for key, value in os.environ.items() if key != "FORCE_COLOR"}
    result = subprocess.run(
        [sys.executable, "-m", "grasppanda.cli.main", *args],
        cwd=REPO,
        env={**env, "NO_COLOR": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout + result.stderr


def test_the_configuration_tour_shows_the_current_output_of_the_commands():
    toy = "projects/example_project/configs/toy_detector.yaml"
    shown = [code.strip() for _, code in blocks(text(TOUR))]
    for args in (
        [toy, "--check"],
        [toy, "--defaults"],
        [toy, "--opts", "model.head.num_angles=6"],
        [toy, "--opts", "model.grouper.type=ToyDepthGrouper"],
    ):
        assert cli("print-config", *args).strip() in shown, f"stale output of {args}"


def test_the_schedule_of_the_toy_config_is_the_one_the_tour_names():
    toy = Config.load(REPO / "projects/example_project/configs/toy_detector.yaml")
    assert toy["optimizer"]["type"] == "Adam" and float(toy["optimizer"]["lr"]) == 1e-3
    assert toy["train"]["epochs"] == 10
    page = flat(text(TOUR))
    assert "inherits `_base_/default_runtime.yaml` and `_base_/schedules/adam_10e.yaml`." in page
    assert "The schedule file sets Adam with a learning rate of 1e-3 and 10 epochs." in page
    for base in ("_base_/default_runtime.yaml", "_base_/schedules/adam_10e.yaml"):
        assert f"- {base}" in text("projects/example_project/configs/toy_detector.yaml")


# ------------------------------------------------------------------------- FAQ


def answers() -> dict[str, str]:
    """Question → answer of the FAQ."""
    sections = re.split(r"^## .+$", text(FAQ), flags=re.M)
    assert "\n### " not in sections[0], "a question precedes the first section heading"
    found = {}
    for section in sections[1:]:
        parts = re.split(r"^### (.+)$", section, flags=re.M)
        assert not parts[0].strip(), "text between a section heading and its first question"
        found.update(zip(parts[1::2], (flat(part) for part in parts[2::2]), strict=True))
    return found


def test_each_answer_of_the_faq_has_at_most_two_sentences():
    found = answers()
    assert len(found) >= 12
    for question, answer in found.items():
        assert question.endswith("?"), question
        plain = re.sub(r"`[^`]*`", "code", re.sub(r"\]\([^)]*\)", "]", answer))
        sentences = re.findall(r"[.?!](?=[\s)]|$)", plain)
        assert 1 <= len(sentences) <= 2, (question, len(sentences))


def test_the_numbers_of_the_faq_are_those_of_the_repository():
    faq = flat(text(FAQ))
    assert f"on {readme_tests.evaluator_parity_frames():,} recorded frames" in faq
    assert (REPO / "tests/integration/test_eval_parity.py").is_file()
    assert "exceed 107 bytes" in text("grasppanda/engine/builders.py")
    assert "a socket path is limited to 107 bytes on Linux" in faq
    notice = flat(text("NOTICE"))
    assert "GraspNet-1Billion (CC BY-NC-SA 4.0) and GraspClutter6D (CC BY-SA 4.0)" in notice
    assert (
        "GraspNet-1Billion is licensed under CC BY-NC-SA 4.0 and GraspClutter6D under CC BY-SA 4.0"
    ) in faq
    assert PROJECT["license"] == "Apache-2.0" and "the Apache License 2.0" in faq
    for info in CHIPS.methods():
        assert resolved(info.config)["runtime"]["tf32"] is False, info.name
    assert "`runtime.tf32` is `false` by default" in faq


@pytest.mark.parametrize("name", FRONT)
def test_no_number_of_methods_on_a_front_page(name):
    """The number of methods is stated in the status line of the README only."""
    page = re.sub(r"<[^>]+>|\]\([^)]*\)", " ", prose(text(name)))
    nouns = "methods?|reproductions?|papers?|detectors?|models?|scripts?"
    assert not readme_tests.numerals(page, nouns), name
