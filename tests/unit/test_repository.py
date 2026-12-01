"""Tests of the shipped configs, the brand pictures and the measured records.

Covered: each shipped config loads, the brand pictures are current, each option has a record
under the methods it applies to (:mod:`grasppanda.combine.reach`), and the helpers that other
test modules import: the training records of the model zoo and the extras that a config
declares. ``tests/unit/test_readme.py`` tests the README files and
``tests/unit/test_docs_front.py`` the first pages of the documentation.
"""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the backport, which pip and pytest bring along
    import tomli as tomllib

from .conftest import REPO

READMES = ("README.md", "README_zh-CN.md")


def text(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def chips():
    from tools import docs_chips

    return docs_chips


# --------------------------------------------------------------------------- structure


@pytest.mark.parametrize("name", READMES)
def test_brand_assets_referenced_by_the_readme_exist(name):
    for asset in re.findall(r'(?:src|srcset)="(resources/[^"]+)"', text(name)):
        assert (REPO / asset).is_file(), asset


def test_shipped_configs_are_valid():
    from grasppanda.config import Config, configs_root

    for path in sorted(configs_root().rglob("*.yaml")):
        if path.name != "metafile.yaml":  # model-zoo metadata, validated by grasppanda.hub
            Config.load(path)


def test_the_resolved_config_of_a_run_loads_again(tmp_path):
    """A run stores its config with every default written out, and that file is what a
    resume or a second look at the run loads: it is the same experiment, for every config
    that ships."""
    from grasppanda.config import Config, configs_root

    for path in sorted(configs_root().rglob("*.yaml")):
        if path.name == "metafile.yaml" or "_base_" in path.parts:
            continue
        config = Config.load(path)
        resolved = tmp_path / "config.resolved.yaml"
        resolved.write_text(config.dump(defaults=True), encoding="utf-8")
        again = Config.load(resolved)
        assert again.digest() == config.digest(), path.name
        assert again.dump(defaults=True) == config.dump(defaults=True), path.name


def test_the_brand_pictures_are_what_their_tool_writes():
    from tools import make_brand_assets

    assert not make_brand_assets.stale(), "stale: run `python -m tools.make_brand_assets`."


@pytest.mark.parametrize("name", ["make_overview_figure", "make_social_card"])
def test_a_picture_with_a_digest_is_current(name):
    """The overview figure and the social card store the SHA-256 of their content. The check
    of each tool compares it with the repository. It runs in its own process, because the
    overview reads the registries of the package."""
    checked = subprocess.run(
        [sys.executable, "-m", f"tools.{name}", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_the_brand_texts_are_the_tagline_of_the_project():
    """The banner, the social card and the ``og:image:alt`` of the site carry the description
    of ``pyproject.toml``. The description of the card has at most 110 characters."""
    from tools import make_brand_assets, make_social_card

    tagline = tomllib.loads(text("pyproject.toml"))["project"]["description"]
    assert make_brand_assets.TAGLINE == make_social_card.HEADLINE == tagline
    assert len(make_social_card.DESCRIPTION) <= 110
    for name in ("banner-light.svg", "banner-dark.svg"):
        assert f'aria-label="GraspPanda: {tagline}"' in text(f"resources/{name}"), name
    alt = f'<meta property="og:image:alt" content="GraspPanda: {tagline}">'
    assert alt in text("overrides/main.html")


def test_the_overview_figure_draws_the_families_and_benchmarks_of_the_pages():
    """The tiles of the reproductions are the families of the page generator with their
    benchmarks, and the left column holds the datasets and methods of the library."""
    from tools import make_overview_figure, make_reproduction_pages

    found = make_overview_figure.content()
    assert [title for title, _ in found.families] == [
        title for title, _ in make_reproduction_pages.FAMILIES.values()
    ]
    assert [list(names) for _, names in found.families] == [
        list(make_reproduction_pages.BENCHMARKS[family])
        for family in make_reproduction_pages.FAMILIES
    ]
    assert {"GraspNet-1Billion", "GraspClutter6D"} <= set(found.datasets)
    assert [command for _, command in found.commands] == [
        "grasppanda train",
        "grasppanda test",
        "grasppanda demo",
    ]


def test_a_mark_of_the_benchmark_figure_stays_within_its_radius_of_its_value():
    """Entries of a family that are closer than one mark share a hexagonal grid. No two marks
    overlap, and each mark moves along the axis by less than its radius."""
    from math import dist

    from tools import render_reproduction_figure as figure

    entries, _ = figure.load()
    assert entries, "no entry with a reported and a measured headline value"
    for dot in figure.DOTS:
        apart = 2 * dot + figure.GAP
        for family, _ in figure.FAMILIES:
            values = [entry.difference for entry in entries if entry.family == family]
            xs = [3.0 * value for value in values if abs(value) <= figure.LIMIT]
            places = figure.swarm(xs, apart)
            assert all(abs(place[0] - x) < dot for place, x in zip(places, xs)), family
            assert all(
                dist(a, b) >= apart - 1e-6 for i, a in enumerate(places) for b in places[:i]
            ), family


def test_the_pipeline_figure_draws_both_families_from_the_slots_of_the_methods(chips):
    """Lane one holds the slots of the seed-based skeleton, lane two the slots of HGGD, the
    shared band the slots of all methods. No slot is drawn that no shipped method has."""
    from tools import make_brand_assets

    found = make_brand_assets.lanes()
    seed = [info.name for info in chips.methods() if info.family == "seed-based"]
    assert list(found.seed_methods) == seed
    assert [box.key for box in found.seed_boxes] + ["loss"] == [
        slot for slot in chips.SLOT_ORDER if slot != "recipe" and chips.scope(slot) == "seed-based"
    ]
    assert [box.key for box in found.own_boxes if box.key] == ["image_encoder"]
    assert set(found.shared) == {"post", "optimizer", "schedule", "hooks", "augment"}
    figure = (REPO / "resources" / "pipeline.svg").read_text(encoding="utf-8")
    for name in [*seed, *found.own_methods, "GraspNet-1Billion", "GraspClutter6D"]:
        assert name in figure
    assert "dense-contact" not in figure and "Contact-GraspNet" not in figure


# ------------------------------------------------------------- trainings of the model zoo


def gate() -> float:
    """The tolerance of the reproduction criterion of the model zoo page, in AP."""
    match = re.search(r"`\|Measured − Reported\| ≤ ([\d.]+) AP`", text("docs/model_zoo.md"))
    assert match, "docs/model_zoo.md does not state the reproduction criterion"
    return float(match.group(1))


def trainings(
    method_dir: str, model: str, provenance: str = "reproduced"
) -> list[dict[str, dict[str, float]]]:
    """Every training of ``model`` scored on the whole test split, as ``{variant: {split:
    AP}}``: the ``reproduced`` rows of the zoo first, then the records of ``repeats/``.
    With ``author-ckpt``, the one entry of the authors' checkpoint."""
    import json

    from tools import record_result

    folder = REPO / "configs" / method_dir
    runs: dict[str, dict[str, dict[str, float]]] = {}
    again = folder.glob(f"repeats/{model}_run*_test_*.json") if provenance == "reproduced" else []
    for path in sorted(folder.glob(f"records/{model}_{provenance}_test_*.json")) + sorted(again):
        record = json.loads(path.read_text(encoding="utf-8"))
        run = runs.setdefault(record["weights"]["sha256"], {})
        run[record["variant"]] = record_result.headline(record)["AP"]
    assert all(set(run) == {"raw", "cd"} for run in runs.values()), "a training lacks a variant"
    return list(runs.values())


def spread(runs: list[dict[str, dict[str, float]]]) -> float:
    """The largest difference between two trainings on one split of one variant, in AP."""
    return max(
        max(run[variant][split] for run in runs) - min(run[variant][split] for run in runs)
        for variant in runs[0]
        for split in runs[0][variant]
    )


def test_a_loss_term_is_set_by_its_key_and_loss_is_no_slot(chips):
    """``compose`` accepts the loss term ``head.score_loss`` under each method with a loss
    slot and rejects ``loss`` as a slot."""
    from grasppanda.combine.compose import ComposeError, compose

    for info in chips.methods():
        if info.name in chips.slot_methods("loss"):
            assert compose(info.config, ["head.score_loss=uncertainty-weighting"]).accepted
            with pytest.raises(ComposeError, match="no slot 'loss'"):
                compose(info.config, ["loss=focal"])


def test_every_option_is_probed_under_each_method_it_applies_to_or_says_why():
    """The pitch: "Each option was composed under every method it fits, those accepted were
    probed on real frames, and the few without a record say why"."""
    from grasppanda.combine.levels import NOT_PROBED
    from grasppanda.combine.options import _class_index
    from grasppanda.combine.reach import UNDECIDED_WORDS, reach

    for slot, name in _class_index():
        found = reach(slot, name)
        assert found.note or UNDECIDED_WORDS[NOT_PROBED] not in found.undecided.values(), (
            slot,
            name,
            found.tail,
        )
        assert found.note or found.applies, (slot, name)


# ------------------------------------------------------- extras declared by a config


def extras_of(config: str) -> set[str]:
    """The extras the registered classes of a config declare."""
    from grasppanda.config import Config

    return model_extras(Config.load(config)["model"])


def model_extras(model: dict) -> set[str]:
    """The extras the registered classes of a model node declare."""
    import grasppanda.registry as registry

    found, types = set(), []

    def walk(node):
        if isinstance(node, dict):
            if "type" in node:
                types.append(node["type"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(model)
    registries = [
        getattr(registry, name)
        for name in dir(registry)
        if name.isupper() and hasattr(getattr(registry, name), "get")
    ]
    for name in types:
        for found_in in registries:
            try:
                cls = found_in.get(name)
            except Exception:
                continue
            if cls is not None:
                found |= set(getattr(cls, "extras", ()) or ())
    return found
