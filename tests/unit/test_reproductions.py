"""Tests of the reproductions: ``reproductions/<family>/<method>/``.

Covered: the files of each folder, the schema of each ``results.json``, the stages ``help`` and
``check`` of each script, the functions of ``reproductions/common.sh``, the absence of home
paths, the naming of conda environments, and the pages of
``tools/make_reproduction_pages.py`` (up to date, in the navigation and in the page budgets).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from .conftest import REPO

REPRO = REPO / "reproductions"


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


PAGES = tool("make_reproduction_pages")
#: Method folders (with a results.json), all folders, and all scripts.
METHODS = sorted(path.parent for path in REPRO.glob("*/*/results.json"))
FOLDERS = sorted(path for path in REPRO.glob("*/*") if path.is_dir())
SCRIPTS = sorted(REPRO.glob("*/*/run.sh"))
SOURCE_LINE = 'source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"'
BASH = shutil.which("bash")


def name(path: Path) -> str:
    return path.relative_to(REPRO).as_posix()


def results(folder: Path) -> dict:
    return json.loads((folder / "results.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------- folders


def test_the_family_folders_match_the_families():
    found = {path.name for path in REPRO.iterdir() if path.is_dir()}
    assert found == set(PAGES.FAMILIES), "a family folder is missing or not in FAMILIES"
    assert set(PAGES.BENCHMARKS) == set(PAGES.FAMILIES)
    assert (REPRO / "common.sh").is_file()
    assert METHODS, "no method folder"


@pytest.mark.parametrize("folder", FOLDERS, ids=name)
def test_a_folder_has_a_readme(folder):
    """Method folders and shared data folders have a README."""
    assert (folder / "README.md").is_file(), f"{name(folder)} has no README.md"


@pytest.mark.parametrize("folder", METHODS, ids=name)
def test_a_method_folder_has_its_files(folder):
    """README.md with one results block, results.json, and run.sh unless every entry is
    unavailable."""
    readme = (folder / "README.md").read_text(encoding="utf-8")
    assert readme.count(PAGES.START) == 1 and readme.count(PAGES.END) == 1, name(folder)
    assert readme.index(PAGES.START) < readme.index(PAGES.END), name(folder)
    entries = results(folder)["entries"]
    cannot_run = bool(entries) and all(entry["status"] == "unavailable" for entry in entries)
    if not cannot_run:
        assert (folder / "run.sh").is_file(), f"{name(folder)} has entries to run but no run.sh"


# ------------------------------------------------------------------------- results.json


@pytest.mark.parametrize("folder", METHODS, ids=name)
def test_results_follow_the_schema(folder):
    """Keys in order, types and vocabularies of ``results.json``, and the README markers."""
    problems = PAGES.validate(folder)
    assert not problems, "\n".join(problems)


def test_the_vocabularies_of_status_and_weights():
    assert PAGES.STATUSES == ("measured", "pending", "unavailable")
    assert PAGES.WEIGHTS == ("released", "retrained", "none")
    for folder in METHODS:
        for entry in results(folder)["entries"]:
            assert entry["status"] in PAGES.STATUSES, name(folder)
            assert entry["weights"] in PAGES.WEIGHTS, name(folder)


def sample() -> dict:
    """A valid ``results.json`` with a measured and an unavailable entry."""

    def row(reported, measured):
        return {
            "setting": "test seen",
            "metric": "AP",
            "unit": "%",
            "higher_is_better": True,
            "reported": reported,
            "measured": measured,
        }

    def entry(**fields):
        base = {
            "name": "Method, RealSense",
            "weights": "released",
            "weights_source": "https://example.org/weights.tar",
            "benchmark": "GraspNet-1Billion, RealSense",
            "evaluator": "official",
            "status": "measured",
            "status_note": None,
            "measured_on": "2001-02-03",
            "reported_source": "Table 1 of the paper",
            "headline": {
                "label": "test seen AP (%)",
                "higher_is_better": True,
                "reported": 65.7,
                "measured": 65.12,
            },
            "results": [row(65.7, 65.12), row(None, 53.75)],
        }
        return {**base, **fields}

    return {
        "schema": 1,
        "id": "method",
        "family": "parallel_jaw",
        "method": "Method",
        "paper": {"title": "Title", "venue": "ICRA 2021", "url": "https://example.org/paper"},
        "code": {
            "repository": "https://github.com/owner/repository",
            "commit": "0123456789abcdef0123456789abcdef01234567",
            "license": "MIT",
            "patch": None,
        },
        "entries": [
            entry(),
            entry(
                name="Method, Kinect",
                weights="none",
                weights_source=None,
                status="unavailable",
                status_note="Requires the Kinect weights, which are not released.",
                measured_on=None,
                headline=None,
                results=[row(61.19, None)],
            ),
        ],
        "compute": {"gpu": "RTX 3090", "peak_gpu_memory_gb": 1.6, "time": "3 h"},
        "deviations": ["Batch size 4 (paper: 8)."],
        "notes": [],
    }


def folder_of(data: dict, root: Path, readme: str | None = None) -> Path:
    """Write ``data`` as the ``results.json`` of a method folder under ``root``."""
    target = root / data["family"] / "method"
    target.mkdir(parents=True)
    page = f"# Method\n\n{PAGES.START}\n{PAGES.END}\n" if readme is None else readme
    (target / "README.md").write_text(page, encoding="utf-8")
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    (target / "results.json").write_text(text, encoding="utf-8")
    return target


def test_the_validation_reports_schema_problems(tmp_path):
    """A valid folder has no problem. Each change below is reported with the name of its
    field."""
    assert not PAGES.validate(folder_of(sample(), tmp_path / "valid"))

    def entry(index: int, **fields):
        def change(data):
            data["entries"][index].update(fields)

        return change

    headline = sample()["entries"][0]["headline"]
    cases = {
        "status: expected": entry(0, status="done"),
        "weights: expected": entry(0, weights="custom"),
        "weights_source: required": entry(0, weights_source=None),
        "headline: a measured entry requires": entry(0, headline=None),
        "headline: not a row": entry(0, headline={**headline, "measured": 1.0}),
        "measured_on: required": entry(0, measured_on=None),
        "measured_on: expected": entry(0, measured_on="3 February 2001"),
        "status_note: must be null": entry(0, status_note="Note."),
        "evaluator: expected": entry(0, evaluator="own"),
        "status_note: required": entry(1, status_note=None),
        "headline: must be null": entry(
            1, headline={**headline, "reported": 61.19, "measured": None}
        ),
        "results: measured must be null": entry(1, results=sample()["entries"][0]["results"]),
        "results: expected a list": entry(1, results=[]),
        "code.commit": lambda data: data["code"].update(commit="0123456"),
        "paper.url": lambda data: data["paper"].update(url="example.org"),
        "top-level keys": lambda data: data.pop("notes"),
        "id: expected": lambda data: data.update(id="other"),
        "deviations: expected": lambda data: data.update(deviations=[" padded "]),
    }
    for index, (message, change) in enumerate(cases.items()):
        data = sample()
        change(data)
        problems = PAGES.validate(folder_of(data, tmp_path / str(index)))
        assert any(message in problem for problem in problems), (message, problems)
    pending = sample()
    pending["entries"][1].update(status="pending", status_note=None)
    assert not PAGES.validate(folder_of(pending, tmp_path / "pending"))
    unmarked = folder_of(sample(), tmp_path / "unmarked", readme="# Method\n")
    assert any("README.md: expected one" in problem for problem in PAGES.validate(unmarked))


def test_the_validate_option_writes_nothing(capsys):
    pages = list(PAGES.expected())
    before = {path: path.stat().st_mtime_ns for path in pages}
    assert PAGES.main(["--validate"]) == 0
    assert f"{len(METHODS)} method folder(s) validated, 0 problem(s)" in capsys.readouterr().out
    family = METHODS[0].parent
    inside = [folder for folder in METHODS if folder.parent == family]
    assert PAGES.main(["--validate", name(family), str(METHODS[-1])]) == 0
    assert f"{len(inside) + 1} method folder(s) validated" in capsys.readouterr().out
    assert PAGES.main(["--validate", "no-such-folder"]) == 1
    assert before == {path: path.stat().st_mtime_ns for path in pages}


def test_the_benchmarks_of_a_family_occur_in_its_entries():
    """Each benchmark named for a family is part of the benchmark text of one of its entries."""
    for family, benchmarks in PAGES.BENCHMARKS.items():
        texts = " ".join(
            entry["benchmark"]
            for folder in METHODS
            if folder.parent.name == family
            for entry in results(folder)["entries"]
        )
        missing = [benchmark for benchmark in benchmarks if benchmark not in texts]
        assert not missing, f"{family}: no entry names {missing}"


# ------------------------------------------------------------------------- scripts


@pytest.mark.parametrize("script", SCRIPTS, ids=name)
def test_a_script_is_a_bash_script_on_common_sh(script):
    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!") and "bash" in text.splitlines()[0], "no bash shebang"
    assert os.stat(script).st_mode & 0o111, f"{name(script)} is not executable (chmod +x)"
    assert SOURCE_LINE in text, f"{name(script)} does not source ../../common.sh"
    assert text.endswith("\n") and not re.search(r"[ \t]+$", text, re.M), "whitespace"


def run(script: Path, stage: str, work: Path, data: Path, **variables: str):
    """Run a stage of a script with the given work and data folders."""
    env = {**os.environ, "GRASPPANDA_REPRO": str(work), "GRASPPANDA_DATA": str(data), **variables}
    return subprocess.run(
        [BASH, str(script), stage], capture_output=True, text=True, env=env, timeout=120
    )


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("script", SCRIPTS, ids=name)
def test_help_and_check_write_nothing(script, tmp_path):
    """``bash -n`` parses the script. ``help`` prints the header with exit status 0. ``check``
    prints the paths with exit status 1 if a line reports ``missing`` and 0 otherwise. Neither
    stage writes to the work or the data folder."""
    syntax = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    done = run(script, "help", work, data)
    assert done.returncode == 0, f"{name(script)} help: {done.stderr}"
    assert "Usage:" in done.stdout, f"{name(script)} help printed no usage line"
    assert not any(work.iterdir()) and not any(data.iterdir()), "help wrote a file"
    done = run(script, "check", work, data)
    assert f"method     {script.parent.name}" in done.stdout, f"{name(script)} check: {done.stderr}"
    missing = re.search(r"^missing    ", done.stdout, re.M) is not None
    assert done.returncode == (1 if missing else 0), f"{name(script)} check: {done.stderr}"
    assert done.stdout.rstrip().splitlines()[-1].startswith("not ready" if missing else "ready")
    assert not any(work.iterdir()) and not any(data.iterdir()), "check wrote a file"


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("script", SCRIPTS, ids=name)
def test_an_unknown_stage_exits_with_status_2(script, tmp_path):
    """A script that declares its stages rejects any other stage with exit status 2 and a
    message, and writes no file."""
    text = script.read_text(encoding="utf-8")
    if "STAGES=(" not in text and "unknown stage" not in text:
        pytest.skip("the script declares no STAGES")
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    done = run(script, "no-such-stage", work, data)
    assert done.returncode == 2, f"{name(script)}: {done.stdout[-200:]}{done.stderr[-200:]}"
    assert "unknown stage" in done.stderr
    written = [path for path in (*work.rglob("*"), *data.rglob("*")) if path.is_file()]
    assert not written, f"an unknown stage wrote {written}"


# ------------------------------------------------------------------------- common.sh

DEMO = """#!/usr/bin/env bash
# Demo script.
#
# Usage: bash run.sh [help|check|first|second|all]
set -euo pipefail
source "{common}"
repro_init demo "$@"
STAGES=(first second)
NEEDS=("$DATA_ROOT/present|hint one" "$DATA_ROOT/absent|hint two")
repro_common_stages
echo "stage=$STAGE data=$DATA_ROOT work=$WORK prefix=$(repro_env_prefix stack)"
echo "exported=${{GRASPPANDA_DATA:-}} ${{GRASPPANDA_REPRO:-}}"
"""


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_stages_and_paths_of_common_sh(tmp_path):
    """``common.sh``: relative paths become absolute, ``check`` exits with 1 if a path is
    missing, a stage outside ``STAGES`` exits with 2, and ``REPRO_CONDA_ENVS`` sets the folder
    of ``repro_env_prefix``."""
    script = tmp_path / "demo" / "run.sh"
    script.parent.mkdir()
    script.write_text(DEMO.format(common=REPRO / "common.sh"), encoding="utf-8")
    (tmp_path / "data" / "present").mkdir(parents=True)
    env = {
        **os.environ,
        "GRASPPANDA_DATA": "data",
        "GRASPPANDA_REPRO": "./work",
        "REPRO_CONDA_ENVS": "envs",
        "REPRO_ENV_PREFIX": "t-",
    }

    def stage(*arguments: str):
        return subprocess.run(
            [BASH, str(script), *arguments],
            capture_output=True,
            text=True,
            env=env,
            cwd=tmp_path,
            timeout=120,
        )

    done = stage("help")
    assert done.returncode == 0 and done.stdout.startswith("Demo script.\n")
    assert "Usage: bash run.sh" in done.stdout

    done = stage("check")
    assert done.returncode == 1, done.stderr
    assert f"data       {tmp_path}/data   (GRASPPANDA_DATA)" in done.stdout
    assert f"work       {tmp_path}/work/demo   (GRASPPANDA_REPRO)" in done.stdout
    assert f"envs       {tmp_path}/envs/t-*" in done.stdout
    assert f"found      {tmp_path}/data/present" in done.stdout
    assert f"missing    {tmp_path}/data/absent   (hint two)" in done.stdout
    assert done.stdout.rstrip().splitlines()[-1].startswith("not ready")
    assert not (tmp_path / "work").exists(), "check wrote a file"

    done = stage("third")
    assert done.returncode == 2 and done.stdout == ""
    assert done.stderr.count("\n") == 1 and "unknown stage 'third'" in done.stderr
    assert not (tmp_path / "work").exists(), "an unknown stage wrote a file"

    for known in ("first", "all"):
        done = stage(known)
        assert done.returncode == 0, done.stderr
        assert (
            f"stage={known} data={tmp_path}/data work={tmp_path}/work/demo "
            f"prefix={tmp_path}/envs/t-stack\n"
        ) in done.stdout
        assert f"exported={tmp_path}/data {tmp_path}/work\n" in done.stdout
    assert (tmp_path / "work" / "demo").is_dir()


def test_the_pages_list_the_variables_of_common_sh():
    variables, note = PAGES.environment()
    listed = [variable for variable, _, _ in variables]
    assert listed[:2] == ["GRASPPANDA_DATA", "GRASPPANDA_REPRO"]
    assert {"REPRO_ENV_PREFIX", "REPRO_CONDA_ENVS", "CUDA_VISIBLE_DEVICES", "CUDA_HOME"} <= set(
        listed
    )
    assert "resolved against the working directory." in note
    for page in (REPRO / "README.md", REPO / "docs" / "reproductions" / "run.md"):
        text = page.read_text(encoding="utf-8")
        for variable in listed:
            assert f"| `{variable}` |" in text, f"{page.name} does not list {variable}"


# ------------------------------------------------------------------------- privacy

#: Absolute paths of a home folder.
HOMES = re.compile(r"/(?:home|Users|root)/")


def text_files() -> list[Path]:
    found = []
    for path in sorted(REPRO.rglob("*")):
        if path.is_file():
            try:
                path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            found.append(path)
    return found


def own_lines(path: Path) -> list[str]:
    """Lines written in this repository: for a patch, only the lines it adds (the context is
    third-party code)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix == ".patch":
        return [line for line in lines if line.startswith("+") and not line.startswith("+++")]
    return lines


def test_no_file_contains_a_home_path():
    found = [
        f"{name(path)}: {line.strip()[:80]}"
        for path in text_files()
        for line in own_lines(path)
        if HOMES.search(line)
    ]
    assert not found, "absolute home paths:\n" + "\n".join(found)


#: A conda command and the environment it names (-n/--name/-p/--prefix, or activate's).
CONDA = re.compile(
    r"\bconda\s+(?:create|install|remove|run|activate|env\s+(?:create|remove|update))\b[^\n;|&]*"
)
NAMED = re.compile(r"(?:^|\s)(?:-n|--name|-p|--prefix)\s+(\S+)|\bactivate\s+(\S+)")


def test_every_conda_environment_follows_the_prefix():
    """A script names an environment through ``repro_env`` or ``repro_env_prefix`` (or a
    variable set from them), so that ``REPRO_ENV_PREFIX`` applies to all of them. A path into
    ``envs/`` in any file uses the default prefix."""
    found = []
    for path in text_files():
        lines = own_lines(path)
        if path.suffix == ".sh":
            for line in lines:
                code = line.split("#", 1)[0]
                for command in CONDA.finditer(code):
                    for match in NAMED.finditer(command.group(0)):
                        target = match.group(1) or match.group(2)
                        if not target.lstrip("\"'").startswith("$") and target != "base":
                            found.append(f"{name(path)}: {command.group(0).strip()}")
        if path.suffix != ".patch":
            for line in lines:
                for env in re.findall(r"envs/([A-Za-z][\w.+-]*)", line):
                    if not env.startswith("repro-"):
                        found.append(f"{name(path)}: envs/{env}")
    assert not found, "environments named outside repro_env:\n" + "\n".join(found)


# ------------------------------------------------------------------------- pages


def test_the_generated_pages_are_current():
    stale = [path.relative_to(REPO).as_posix() for path in PAGES.stale()]
    assert not stale, f"stale: {stale}; run `python -m tools.make_reproduction_pages`"
    assert PAGES.main(["--check"]) == 0


def cells(line: str) -> list[str]:
    """Cells of a Markdown table row."""
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def shows(cell: str, value) -> bool:
    """Whether a table cell shows ``value``: a dash for ``None``, otherwise the number rounded
    to the printed decimals."""
    if value is None:
        return cell == PAGES.DASH
    half = Decimal(1).scaleb(-len(cell.partition(".")[2])) / 2
    return abs(Decimal(cell) - value) <= half


@pytest.mark.parametrize("family", list(PAGES.FAMILIES))
def test_a_family_table_shows_the_entries_of_its_results(family):
    """The table of a family README has no Status column and one row per entry, in order. The
    Measured cell holds the headline number, ``pending`` or ``unavailable``."""
    page = (REPRO / family / "README.md").read_text(encoding="utf-8")
    lines = [line for line in page.splitlines() if line.startswith("|")]
    assert cells(lines[0]) == PAGES.TABLE and "Status" not in PAGES.TABLE
    rows = [cells(line) for line in lines[2:]]
    entries = [
        (method, entry) for method in PAGES.methods(family) for entry in method.entries or [None]
    ]
    assert len(rows) == len(entries), f"{family}: {len(rows)} rows for {len(entries)} entries"
    for row, (method, entry) in zip(rows, entries):
        assert f"]({method.id}/)" in row[0], (family, row[0])
        if entry is None:
            assert row[2:] == [PAGES.DASH, PAGES.DASH, PAGES.DASH, "pending"], row
        elif entry["status"] != "measured":
            assert row[2:] == [entry["weights"], PAGES.DASH, PAGES.DASH, entry["status"]], row
        else:
            head = entry["headline"]
            assert row[2] == entry["weights"], row
            assert shows(row[4], head["reported"]) and shows(row[5], head["measured"]), row


@pytest.mark.parametrize("folder", METHODS, ids=name)
def test_a_results_block_shows_every_result(folder):
    """The block of a method README has one row per result, in order. The Measured cells of an
    entry that is not measured hold its status."""
    method = next(m for m in PAGES.methods(folder.parent.name) if m.path == folder)
    page = (folder / "README.md").read_text(encoding="utf-8")
    block = page.split(PAGES.START, 1)[1].split(PAGES.END, 1)[0]
    rows = [cells(line) for line in block.splitlines() if line.startswith("|")]
    rows = [row for row in rows if row != PAGES.RESULTS and not set(row[0]) <= set("-:")]
    expected = [(entry, row) for entry in method.entries for row in entry["results"]]
    assert len(rows) == len(expected), name(folder)
    for shown, (entry, row) in zip(rows, expected):
        assert shows(shown[2], row["reported"]), (name(folder), shown)
        if entry["status"] != "measured":
            assert shown[3] == entry["status"], (name(folder), shown)
        else:
            assert shows(shown[3], row["measured"]), (name(folder), shown)


def test_no_page_prints_the_date_of_a_measurement():
    """``measured_on`` stays in ``results.json``: the lines of an entry on the site and the
    block of a method README do not contain it."""
    data = json.loads(json.dumps(sample()), parse_float=Decimal)
    method = PAGES.Method(REPRO / data["family"] / data["id"], data, data["method"])
    for lines in (PAGES.results_block(method), PAGES.method_section(method, {})):
        text = "\n".join(lines)
        assert "| test seen | AP (%) | 65.7 | 65.12 |" in text and "2001" not in text
        assert "| test seen | AP (%) | 61.19 | unavailable |" in text
        assert "Requires the Kinect weights, which are not released." in text


def test_the_figure_matches_the_results():
    """The READMEs and the overview page show the figure of
    ``tools/render_reproduction_figure.py``. Its families are those of the pages, and each
    picture carries the digest of the rows it was drawn from (checked with Pillow only)."""
    figure = tool("render_reproduction_figure")
    pages = [(family, title) for family, (title, _) in PAGES.FAMILIES.items()]
    assert list(figure.FAMILIES) == pages, "the families of the figure differ from the pages"
    stale = [path.relative_to(REPO).as_posix() for path in figure.stale(figure.load()[0])]
    assert not stale, f"stale: {stale}; run `python -m tools.render_reproduction_figure`"


def test_every_page_of_the_section_is_in_the_nav_and_the_budgets():
    budgets = tool("check_page_budgets")
    nav = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    pages = {path.name for path in (REPO / "docs" / "reproductions").glob("*.md")}
    assert pages == {"index.md", "run.md", *(f"{family}.md" for family in PAGES.FAMILIES)}
    for page in sorted(pages):
        assert f"reproductions/{page}" in nav, f"docs/reproductions/{page} is not in the nav"
        assert budgets.KINDS.get(f"reproductions/{page}"), f"{page} has no kind in the budgets"
    for family, (title, _) in PAGES.FAMILIES.items():
        assert f"- {title}: reproductions/{family}.md" in nav, f"nav: {family} as {title!r}"


#: A link or a picture of a Markdown or HTML page.
LINK = re.compile(
    r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|\b(?:href|src|srcset)=\"([^\"]+)\""
)


def without_code(text: str) -> str:
    text = re.sub(r"^ *(```|~~~).*?^ *\1", "", text, flags=re.S | re.M)
    return re.sub(r"`[^`\n]*`", "", text)


@pytest.mark.parametrize("readme", sorted(REPRO.rglob("README.md")), ids=name)
def test_every_link_of_a_readme_leads_to_a_file(readme):
    """GitHub renders these READMEs: a relative link or picture names a file of the
    repository."""
    missing = []
    for match in LINK.finditer(without_code(readme.read_text(encoding="utf-8"))):
        target = (match.group(1) or match.group(2)).partition("#")[0]
        if not target or re.match(r"[a-z]+:", target):
            continue
        if not (readme.parent / target).exists():
            missing.append(target)
    assert not missing, f"{name(readme)} links files that do not exist: {missing}"


def test_the_anchors_of_the_index_readme_exist():
    """The family table of ``reproductions/README.md`` links the heading of each family."""
    page = (REPRO / "README.md").read_text(encoding="utf-8")
    headings = {PAGES.anchor(line.lstrip("# ")) for line in page.splitlines() if line[:1] == "#"}
    anchors = set(re.findall(r"\]\(#([^)]+)\)", page))
    assert len(anchors) == len(PAGES.FAMILIES) and anchors <= headings, anchors - headings


# ------------------------------------------------------------------------- generator


def test_a_number_is_printed_with_the_decimals_of_its_column():
    """JSON drops trailing zeros, and the column restores them. An entry with an unrounded
    float, or with three or more decimals beyond the reported values, is printed with the
    decimals of the reported values."""
    shown = PAGES.shown
    assert shown(Decimal("93.1"), 2, 2) == "93.10"
    assert shown(Decimal("75.19"), 2, 1) == "75.19"
    assert shown(None, 2, 2) == PAGES.DASH
    assert shown(Decimal("0.01499971654266119"), None, 3) == "0.015"
    assert shown(Decimal("83.770717"), 6, 2, at_paper=True) == "83.77"
    assert shown(Decimal("0.0245"), 4, 3, at_paper=True) == "0.025"  # half up
    assert shown(Decimal("0.08305128831986566"), None, None) == "0.08305"
    entry = {
        "results": [
            {
                "metric": "RMSE",
                "unit": "m",
                "reported": Decimal("0.018"),
                "measured": Decimal("0.018094"),
            },
            {
                "metric": "MAE",
                "unit": "m",
                "reported": Decimal("0.013"),
                "measured": Decimal("0.01257"),
            },
        ]
    }
    assert PAGES.at_paper_precision(entry)
    entry["results"][0]["measured"] = Decimal("0.0181")
    assert not PAGES.at_paper_precision(entry)


def test_text_of_a_results_file_renders_literally():
    text = PAGES.text
    assert text("--seeds <seed>") == "--seeds &lt;seed&gt;"
    assert text("named *-ckpt-180.pt") == "named \\*-ckpt-180.pt"
    assert text("utils/__init__.py and test_seen") == "utils/\\_\\_init\\_\\_.py and test_seen"
    assert text("makes `from vgn import vis` optional") == "makes `from vgn import vis` optional"
    assert text("(https://example.org/a_b).") == "(<https://example.org/a_b>)."
    assert text("in [0, 0.9)") == "in \\[0, 0.9)"
    assert text("a | b", table=True) == "a \\| b"
