"""The section "Quick start" of the method pages: commands, structure and measured runs.

``tools/make_method_pages.py`` writes the section from the metafile, the config and
``docs/methods/five_minutes.json``. The commands are read from the pages:

* every shell command parses with the parser of its program (``grasppanda`` or
  ``tools/convert_checkpoint.py``) and names the method config, a source format whose model
  is the model of that config, and the overrides of the test command;
* the demo command and its image-file variant run on the CPU with a toy detector of the
  method's family in place of the model, with the pipeline and the post-processing of the
  method config, and the image-file variant reads the files that the demo wrote;
* the Python block runs against the same toy detector and returns the array of the demo;
* the section has its four subsections with their ids, and the weights data and the run
  times equal the metafile and ``five_minutes.json``;
* the browser interface selects the converted file of a method by its name;
* the measured runs agree with the metafile (weights, provenance, inputs, complete-split
  rows) and with the config (collision-filter chain), and every conversion command of a
  metafile is in the README of its config folder.
"""

from __future__ import annotations

import re
import shlex
import textwrap
from pathlib import Path

import numpy as np
import pytest

import grasppanda
from grasppanda.apis import GraspInferencer
from grasppanda.cli.main import build_parser, main
from grasppanda.combine import options as option_lists
from grasppanda.combine.explore_run import WeightsSource, suggest
from grasppanda.config import Config
from grasppanda.hub import load_metafiles

from .conftest import REPO
from .inference_fixtures import PROJECT, save_weights
from .test_engine_tiny import single_thread  # noqa: F401  (autouse fixture)
from .test_method_options import tool

PAGES = tool("make_method_pages")
CONVERTER = tool("convert_checkpoint")
METHODS = list(option_lists.methods())
#: Small pictures: the tests do not check the rendering.
SMALL = ["--size", "160", "120", "--gif-frames", "2"]
#: The methods whose toy runs are not marked slow.
QUICK = ("GraspNet-baseline", "HGGD")
#: Toy detectors that replace the model of a method, one per family.
TOY_POINTS = {
    "type": "ToyDetector",
    "num_seeds": 32,
    "backbone": {"type": "ToyBackbone", "out_channels": 16},
    "grouper": {"type": "ToyGrouper", "radius": 0.05, "nsample": 8},
    "head": {"type": "ToyHead", "num_angle": 12, "num_depth": 4},
}
TOY_IMAGE = {"type": "ImageToyDetector", "num_grasps": 64}


def section(method: str) -> str:
    """The section "Quick start" of a method page, up to the next section."""
    page = (REPO / "docs" / "methods" / f"{PAGES.page_of(method)}.md").read_text(encoding="utf-8")
    start = page.index(f"## Quick start {{#{PAGES.RUN_ANCHOR}}}")
    return page[start : page.index("\n## ", start)]


def blocks(text: str, language: str) -> list[str]:
    """The code blocks of ``language``, dedented."""
    return [textwrap.dedent(code) for code in re.findall(rf"```{language}\n(.*?)```", text, re.S)]


def shell_commands(text: str) -> list[list[str]]:
    """Every command of the shell blocks, as words (continuations joined, comments dropped)."""
    found = []
    for block in blocks(text, "bash"):
        for line in block.replace("\\\n", " ").splitlines():
            if words := shlex.split(line, comments=True):
                found.append(words)
    return found


def facts(method: str):
    """The config of a method, its released weights and its model entry of the metafile."""
    _, model = PAGES.zoo_entry(method)
    return option_lists.methods()[method], PAGES.downloadable(model), model


def flat(text: str) -> str:
    """Text with shell continuations joined and runs of white space made one space."""
    return re.sub(r"\s+", " ", text.replace("\\\n", " "))


# ------------------------------------------------------------------- the commands


@pytest.mark.parametrize("method", METHODS)
def test_every_shell_command_parses_and_names_what_exists(method):
    config, weights, _ = facts(method)
    converted = weights.converted_name
    seen = []
    for words in shell_commands(section(method)):
        if words[:3] == ["python", "-m", "tools.convert_checkpoint"]:
            args = CONVERTER.build_parser().parse_args(words[3:])
            assert " ".join(words) == weights.convert  # the command of the metafile
            assert str(args.destination) == converted
            # the converter checks the file against this model: the model of the config
            default = CONVERTER.SOURCE_FORMATS[args.source_format][1]
            assert (
                Config.load(default).resolved()["model"] == Config.load(config).resolved()["model"]
            )
            seen.append("convert")
            continue
        assert words[0] == "grasppanda", words
        args = build_parser().parse_args(words[1:])
        seen.append(args.command)
        if args.command in ("demo", "test"):
            assert args.config == config and args.weights == converted, words
            resolved = Config.load(args.config, args.opts).resolved()
        if args.command == "demo":
            assert args.collision_filter
        elif args.command == "test":
            node = resolved["data"]["test"]["dataset"]
            assert (node["split"], node["frame_step"]) == ("test_seen", 64)
            # the test command requires no label asset
            assets = ("graspness", "compact_labels", "view_grasps", "tolerance", "scale_statistic")
            assert not node["load_labels"] and all(node[name] is None for name in assets)
    assert sorted(seen) == ["convert", "demo", "demo", "test"]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The config of a method with a toy detector of its family as the model, and weights
    for it.

    The data and evaluation sections are those of the method config, so the demo and the
    Python block run its pipeline and its post-processing. The file has the name of the
    method config, so the demo writes to the folder that the page names.
    """
    work = tmp_path_factory.mktemp("five_minutes")

    def make(method: str) -> tuple[Path, Path]:
        config = option_lists.methods()[method]
        data = Config.load(config).resolved()
        data["model"] = dict(TOY_IMAGE if PAGES.pipeline_facts(config)["rgb"] else TOY_POINTS)
        data["custom_imports"] = [str(PROJECT / "toy_components.py")]
        data["runtime"]["device"] = "cpu"
        path = work / PAGES.page_of(method) / f"{Path(config).name}.yaml"
        path.parent.mkdir()
        path.write_text(Config.from_dict(data).dump(), encoding="utf-8")
        return path, save_weights(path, path.with_suffix(".pth"))

    return make


@pytest.mark.parametrize(
    "method", [pytest.param(m, marks=() if m in QUICK else pytest.mark.slow) for m in METHODS]
)
def test_the_demo_the_camera_files_and_python_give_the_same_grasps(
    method, toy, tmp_path, monkeypatch, capsys
):
    config, weights, _ = facts(method)
    toy_config, toy_weights = toy(method)
    swap = {config: str(toy_config), weights.converted_name: str(toy_weights)}
    text = section(method)
    demo, camera = (words for words in shell_commands(text) if words[:2] == ["grasppanda", "demo"])
    monkeypatch.chdir(tmp_path)

    assert main([swap.get(word, word) for word in demo[1:]] + SMALL) == 0
    out = tmp_path / PAGES.pipeline_facts(config)["out"]
    assert f"`{PAGES.pipeline_facts(config)['out']}/`" in text
    written = np.load(out / "grasps.npy")
    for name in ("grasps.png", "grasps.gif", "example/depth.png", "example/intrinsics.txt"):
        assert (out / name).is_file(), name
    # the image-file variant reads the scene files that the demo wrote
    assert main([swap.get(word, word) for word in camera[1:]] + SMALL) == 0
    assert (tmp_path / "work_dirs/camera/grasps.npy").is_file()
    capsys.readouterr()

    def inferencer(name, file, **options):  # the names of the page; builds the toy detector
        assert (name, file) == (config, weights.converted_name)
        return GraspInferencer(toy_config, toy_weights, **options)

    monkeypatch.setattr(grasppanda, "GraspInferencer", inferencer, raising=False)
    (code,) = blocks(text, "python")
    namespace: dict = {}
    exec(compile(code, f"docs/methods/{PAGES.page_of(method)}.md", "exec"), namespace)
    np.testing.assert_array_equal(namespace["grasps"].sort_by_score().to_graspnet_array(), written)
    assert capsys.readouterr().out.split()[0] == str(len(written))


@pytest.mark.parametrize("method", METHODS)
def test_the_section_has_its_subsections_and_the_data_of_the_metafile(method):
    """The four subsections stand in order with the ids that other pages link. The weights
    subsection holds the link, the checksum and the license of the metafile; the demo and
    the evaluation hold the first measured run of ``five_minutes.json``."""
    text = section(method)
    headings = [
        f"## Quick start {{#{PAGES.RUN_ANCHOR}}}",
        "### Weights {#run-weights}",
        "### Demo {#run-demo}",
        "### Python API {#run-anywhere}",
        "### Evaluation {#run-test}",
    ]
    assert [line for line in text.splitlines() if line.startswith("#")] == headings
    config, weights, _ = facts(method)
    step = text.split(headings[1])[1].split(headings[2])[0]
    assert f"[`{weights.downloaded_name}`]({weights.url})" in step
    assert f"`{weights.sha256}`" in step and f"License: {weights.license}" in step
    assert f"`{weights.converted_name}`" in step
    data = PAGES.five_minutes()
    run = data["methods"][method]["runs"][0]
    demo, test = run["demo"][0], run["test"][0]
    step = text.split(headings[2])[1].split(headings[3])[0]
    gpu = data["hardware"][demo["hardware"]]["gpu"]
    assert f"Run time: {demo['wall_s']:.1f} s on {gpu}\n" in step
    assert f"{demo['predicted']} grasps predicted" in step
    assert all(f"{count} after `{name}`" in step for name, count in demo["after"])
    step = text.split(headings[4])[1]
    variant = PAGES.pipeline_facts(config)["variant"]
    gpu = data["hardware"][test["hardware"]]["gpu"]
    assert f"Run time: {test['wall_s']:g} s on {gpu}." in step
    # the AP of the subset stands on the page only for released weights with a result in the
    # model zoo
    _, model = PAGES.zoo_entry(method)
    in_zoo = any(result.provenance == "author-ckpt" for result in model.results)
    line = f"AP {test['AP']['raw']:.2f} (`raw`), {test['AP'][variant]:.2f} (`{variant}`)"
    assert (line in step) == in_zoo and ("Result with the released weights" in step) == in_zoo
    assert f"{test['frames']} frames" in step
    # a run time names the GPU model only
    assert re.fullmatch(r"one RTX [A-Z]?\d{4}", gpu)


@pytest.mark.parametrize("method", METHODS)
def test_the_browser_interface_selects_the_converted_file_of_its_method(method, tmp_path):
    config, weights, _ = facts(method)
    folder = tmp_path / "grasppanda_weights"
    folder.mkdir()
    for other in METHODS:  # the converted files of all methods in one folder
        (folder / facts(other)[1].converted_name).write_bytes(b"weights")
    source = WeightsSource.from_arguments(str(folder), [])
    entries, _ = source.entries()
    chosen = suggest(method, config, entries)
    assert chosen and source.resolve(chosen).name == weights.converted_name


# --------------------------------------------------------------- the measured runs


@pytest.mark.parametrize("method", METHODS)
def test_the_measured_runs_agree_with_the_metafile_and_the_config(method):
    data = PAGES.five_minutes()
    entry = data["methods"][method]
    config, weights, model = facts(method)
    pipeline = PAGES.pipeline_facts(config)
    assert entry["config"] == config
    # the first run, which the commands of the page repeat, used the released weights
    assert PAGES.weights_of(model, entry["runs"][0]["weights"]) is weights
    for run in entry["runs"]:
        used = PAGES.weights_of(model, run["weights"])
        provenance = PAGES.provenance_of(used)
        assert run["demo"] and run["test"], "a run measures the demo and the test"
        for kind in ("demo", "python", "test"):
            for measured in run[kind]:
                assert measured["hardware"] in data["hardware"]
                assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", measured["measured_on"])
                assert re.fullmatch(r"[0-9a-f]{7,40}", measured.get("commit", "0" * 7))
                assert re.fullmatch(r"[0-9a-f]{64}", measured["weights_sha256"])
                # a measurement holds no path
                assert not any(isinstance(v, str) and "/" in v for v in measured.values())
                if used.source == "grasppanda":  # retrained weights: the file of the metafile
                    assert measured["weights_sha256"] == used.sha256
        for demo in run["demo"]:
            assert [name for name, _ in demo["after"]] == pipeline["chain"]
            counts = [demo["predicted"], *(count for _, count in demo["after"])]
            assert counts == sorted(counts, reverse=True), "a filter removes grasps"
            assert (demo["workspace_points"] is not None) == pipeline["mask"]
        for python in run["python"]:
            same = [
                demo
                for demo in run["demo"]
                if (demo["hardware"], demo["measured_on"])
                == (python["hardware"], python["measured_on"])
            ]
            assert same and {PAGES._kept(demo) for demo in same} == {python["grasps"]}
        for test in run["test"]:
            assert set(test["AP"]) == {"raw", pipeline["variant"]}
            assert ("workspace" in test["gt_assisted"]) == pipeline["mask"]
            for variant, collision in (("raw", False), (pipeline["variant"], True)):
                whole = PAGES._whole_split(model, provenance, collision)
                if whole is None:
                    continue
                inputs = "gt_assisted: workspace" in whole.inputs
                assert inputs == ("workspace" in test["gt_assisted"])
                # the subset and the complete split differ by less than 1.5 AP
                assert abs(test["AP"][variant] - whole.ap["seen"]) < 1.5, (variant, whole)


def test_every_conversion_command_of_a_metafile_is_in_the_method_readme():
    for metafile in load_metafiles():
        readme = flat((metafile.path.parent / "README.md").read_text(encoding="utf-8"))
        for model in metafile.models:
            for weights in (model.weights, model.author_weights):
                if weights is not None and weights.convert:
                    assert weights.convert in readme, (metafile.method, weights.convert)


#: The documentation site. Files that GitHub renders link the pages of the site.
SITE = "https://daeda1used.github.io/GraspPanda"


def test_the_method_pages_are_linked_from_the_guides_and_the_config_readmes():
    linked = {  # either form: the page in the repository, or the page on the site
        "README.md": ("docs/methods/{stem}.md", SITE + "/methods/{stem}/"),
        "README_zh-CN.md": ("docs/methods/{stem}.md", SITE + "/methods/{stem}/"),
        "docs/get_started/run_a_method.md": ("../methods/{stem}.md",),
        "docs/user_guides/inference.md": ("../methods/{stem}.md",),
    }
    for method in METHODS:
        stem = PAGES.page_of(method)
        for name, links in linked.items():
            text = (REPO / name).read_text(encoding="utf-8")
            assert any(link.format(stem=stem) in text for link in links), name
        readme = (REPO / "configs" / stem / "README.md").read_text(encoding="utf-8")
        assert f"({SITE}/methods/{stem}/" in readme and "](../../docs/" not in readme
