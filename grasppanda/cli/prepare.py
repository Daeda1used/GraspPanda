"""``grasppanda prepare``: verify a dataset tree and build its derived assets.

Derived assets depend on how a dataset is configured (the preprocessing chain, the
graspness parameters, the per-view grasp parameters), so every action reads a dataset
config: ``_base_/datasets/<dataset>_<camera>.yaml`` unless ``--config`` names another.
For GraspNet-1Billion that is ``graspnet1b_realsense.yaml`` (``--camera kinect``:
``graspnet1b_kinect.yaml``), the data recipe GSNet, EconomicGrasp and FineGrasp train
with; the other methods read assets of their own, so name a config of theirs. ``--opts``
overrides values of that config as ``train`` and ``test`` do, for a run that changes what
an asset depends on. What gets built is exactly what that config will later ask for;
nothing is written into the dataset tree.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any

from grasppanda.config import Config
from grasppanda.registry import DATASETS
from grasppanda.utils.console import style

__all__ = ["register"]

#: Options that build an asset, in the order they are built.
_ASSET_FLAGS = (
    "--labels",
    "--graspness",
    "--compact-labels",
    "--view-grasps",
    "--tolerance",
    "--scale-statistic",
)


def register(commands: Any) -> None:
    parser = commands.add_parser(
        "prepare",
        help="verify a dataset tree and build derived assets (grasp labels, graspness and the "
        "label assets of individual methods)",
        description=(
            "Verify a dataset tree and build the derived assets a dataset config reads. "
            "Generation is resumable: finished shards are skipped."
        ),
    )
    parser.add_argument("dataset", help="dataset name: graspnet1b or graspclutter6d")
    parser.add_argument(
        "--root",
        help="dataset directory (default: `root` of the dataset config, else "
        "$GRASPPANDA_<DATASET>_ROOT, $GRASPPANDA_DATA/<dataset> or ./data/<dataset>)",
    )
    parser.add_argument(
        "--check", action="store_true", help="report what the tree and the assets lack"
    )
    parser.add_argument(
        "--labels", action="store_true", help="convert grasp labels into the memory-mapped store"
    )
    parser.add_argument(
        "--graspness",
        action="store_true",
        help="generate point-wise graspness maps (read by a graspness proposal: the configs of "
        "GSNet, EconomicGrasp and FineGrasp, and a composed config with one)",
    )
    parser.add_argument(
        "--import-legacy",
        action="store_true",
        help="with --graspness, import graspness files in the format of the official "
        "implementation in place of generating them; with --view-grasps, import the released "
        "label files in --view-grasps-dir",
    )
    parser.add_argument(
        "--compact-labels",
        action="store_true",
        help="collapse the grasp labels to one grasp per point and view (needs a --config "
        "whose dataset declares `compact_labels`: EconomicGrasp, FineGrasp)",
    )
    parser.add_argument(
        "--view-grasps",
        action="store_true",
        help="generate per-view grasp labels (needs a --config whose dataset has a "
        "`view_grasps` section: HGGD); with --import-legacy, import released label files "
        "for a section with `source: legacy_import`",
    )
    parser.add_argument(
        "--view-grasps-dir",
        metavar="PATH",
        help="released per-view label files to import as view grasps: the directory that "
        "holds 6d_dataset/",
    )
    parser.add_argument(
        "--tolerance",
        action="store_true",
        help="generate grasp tolerance labels (needs a --config whose dataset has a "
        "`tolerance` section: GraspNet-baseline, Scale-Balanced-Grasp)",
    )
    parser.add_argument(
        "--scale-statistic",
        action="store_true",
        help="build the grasp-width histogram of Scale-Balanced-Grasp (needs a --config whose "
        "dataset has a `scale_statistic` section); with --import-legacy, import the file of "
        "--scale-statistic-file, in the format of the official implementation",
    )
    parser.add_argument(
        "--scale-statistic-file",
        metavar="PATH",
        help="statistic file of the official implementation to import; its SHA-256 must equal "
        "`reference_sha256` of the config",
    )
    parser.add_argument(
        "--camera", help="camera of the default dataset config (graspnet1b: realsense or kinect)"
    )
    parser.add_argument("--split", help="split whose scenes are prepared (default: the config's)")
    parser.add_argument(
        "--scenes", help="scene ids to prepare in place of a split, e.g. 0-99 or 3,7,100-129"
    )
    parser.add_argument(
        "--config",
        help="config to prepare for (default: _base_/datasets/<dataset>_<camera>.yaml, for "
        "graspnet1b the data recipe of GSNet, EconomicGrasp and FineGrasp; for another "
        "method, pass its config)",
    )
    parser.add_argument(
        "--opts",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="override config values as train and test take them: the asset is built for the "
        "run that passes the same ones, e.g. data.train.dataset.view_grasps.nms_distance=0.01",
    )
    parser.add_argument(
        "--loader",
        default="train",
        choices=["train", "val", "test"],
        help="which `data.<loader>.dataset` of the config to read (default: train)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="processes for --graspness, --view-grasps and --tolerance (default 4)",
    )
    parser.set_defaults(handler=run)


def _dataset_class(name: str) -> Any:
    known = {}
    for component in DATASETS.names():
        cls = DATASETS.get(component)
        known[getattr(cls, "name", component)] = cls
    if name not in known:
        raise SystemExit(f"unknown dataset '{name}'. Datasets: {', '.join(sorted(known))}")
    return known[name]


def _custom_imports(args: argparse.Namespace) -> list[tuple[str, str | None]]:
    """Out-of-tree modules of ``--config`` (imported by loading it), for worker processes."""
    if not args.config:
        return []
    config = Config.load(args.config, overrides=args.opts)
    entries = config.get("custom_imports") or []
    return [(entry, config.source_of(f"custom_imports.{i}")) for i, entry in enumerate(entries)]


def _node(args: argparse.Namespace, cls: Any, camera: str | None) -> dict[str, Any]:
    """The dataset config node the requested action works for."""
    source = args.config or cls.default_config(camera)
    node = Config.load(source, overrides=args.opts).select(f"data.{args.loader}.dataset")
    if not isinstance(node, dict):
        raise SystemExit(f"{source} has no data.{args.loader}.dataset to prepare for")
    node = dict(node)
    node["check_assets"] = False
    node["load_labels"] = True
    if args.root:
        node["root"] = args.root
    if camera:
        node["camera"] = camera
    if args.split:
        node["split"] = args.split
    return node


def _scenes(args: argparse.Namespace, dataset: Any) -> list[int]:
    if args.scenes:
        from grasppanda.datasets.manifest import expand_ranges

        return list(expand_ranges([part for part in args.scenes.split(",") if part]))
    return list(dataset.scenes())


def _scope(args: argparse.Namespace) -> str:
    """What this call said about where and which scenes, to repeat in a command it prints."""
    scope = f" --root {args.root}" if args.root else ""
    if args.loader != "train":
        scope += f" --loader {args.loader}"
    if args.scenes:
        scope += f" --scenes {args.scenes}"
    elif args.split:
        scope += f" --split {args.split}"
    return scope + (f" --opts {shlex.join(args.opts)}" if args.opts else "")


class _Lines:
    """Progress as plain lines, for output that is not a terminal (a log file, a pipe).

    A bar redraws one line and is switched off there, which leaves an hour of generation
    without a sign of life. This prints at most one line a minute, and the last one.
    """

    def __init__(self, total: int, unit: str, every: float = 60.0) -> None:
        self.total, self.unit, self.every = total, unit, every
        self.n, self.started, self.printed = 0, time.monotonic(), time.monotonic()

    def __enter__(self) -> _Lines:
        return self

    def __exit__(self, *error: object) -> None:
        return None

    def set_postfix_str(self, text: str) -> None:
        return None

    def update(self, count: int = 1) -> None:
        self.n += count
        now = time.monotonic()
        if self.n >= self.total or now - self.printed >= self.every:
            self.printed = now
            minutes = (now - self.started) / 60.0
            print(f"  {self.n}/{self.total} {self.unit}s after {minutes:.1f} min", flush=True)


def _progress(total: int, unit: str) -> Any:
    """A bar on a terminal, a line a minute elsewhere."""
    if not sys.stdout.isatty():
        return _Lines(total, unit)
    from tqdm import tqdm

    return tqdm(total=total, unit=unit, dynamic_ncols=True)


def _ok(text: str) -> None:
    print(style("✓ ", "bold", "green") + text)


def _bad(text: str) -> None:
    print(style("✗ ", "bold", "red") + text)


# ------------------------------------------------------------------------------ check


def _check(args: argparse.Namespace, cls: Any) -> int:
    from grasppanda.config import ConfigError
    from grasppanda.utils.paths import cache_root, dataset_root

    cameras = [args.camera] if args.camera else list(cls.cameras)
    if args.config and not args.camera:
        # a config reads one camera: report that one, not every camera of the dataset
        named = _node(args, cls, None).get("camera")
        if named in cls.cameras:
            cameras = [named]
    nodes: dict[str, dict[str, Any]] = {}
    for camera in cameras:
        try:
            nodes[camera] = _node(args, cls, camera)
        except ConfigError:
            if args.config:
                raise
    configured = next((node.get("root") for node in nodes.values() if node.get("root")), None)
    root = dataset_root(cls.name, args.root or configured)
    print(style(f"{cls.name} at {root}", "bold"))
    problems = cls.check_tree(root, cameras)
    if problems:
        _bad(f"the tree lacks {len(problems)} item(s):")
        for problem in problems[:40]:
            print(f"    {problem}")
        if len(problems) > 40:
            print(f"    … and {len(problems) - 40} more")
        return 1
    _ok(f"tree is complete for {', '.join(cameras)}")
    print(style(f"derived assets under {cache_root()}", "bold"))
    builds: list[str] = []  # the command for every asset that is not complete, in build order

    def lacks(flags: str) -> None:
        command = f"grasppanda prepare {cls.name} {flags}" + _scope(args)
        if command not in builds:
            builds.append(command)

    config = f" --config {args.config}" if args.config else ""
    for camera in cameras:
        if camera not in nodes:
            print(f"  {camera}: no shipped dataset config; pass --config to report its assets")
            continue
        dataset = DATASETS.build(nodes[camera])
        scenes = _scenes(args, dataset)
        objects = dataset.object_ids(scenes)
        missing = dataset.label_store.missing(objects, scenes)
        total = len(objects) + len(scenes)
        where = f"{camera} · {dataset.split} · {len(scenes)} scenes"
        # Imported view grasps are the one label asset that is not derived from the dense
        # labels; a config that reads nothing else has no use for the store.
        views = dataset.view_grasps
        unread = (
            views is not None
            and views.asset.spec.provenance == "legacy-import"
            and not dataset.object_labels
            and all(
                asset is None
                for asset in (
                    dataset.graspness,
                    dataset.compact_labels,
                    dataset.tolerance,
                    dataset.scale_statistic,
                )
            )
        )
        report = _ok if not missing or unread else _bad
        report(
            f"{where}: grasp labels {total - len(missing)}/{total} shards "
            f"({dataset.label_store.asset.spec.hash})"
            + (", which this config does not read" if unread else "")
        )
        if missing and not unread:
            lacks(f"--labels{config}")
        maps = dataset.graspness
        if maps is not None and hasattr(maps, "asset"):
            from grasppanda.datasets.graspness import scene_shard

            shards = [scene_shard(scene) for scene in scenes]
            lacking = shards if not maps.asset.exists() else maps.asset.missing(shards)
            report = _ok if not lacking else _bad
            report(
                f"{where}: graspness {len(shards) - len(lacking)}/{len(shards)} scenes "
                f"({maps.asset.spec.hash}, {maps.asset.spec.provenance}, preprocessing "
                f"{dataset.fingerprint})"
            )
            if lacking:
                # the flag decides the source of what is built, so it has to match the config's
                legacy = dataset.graspness_config.source == "legacy_import"
                source = " --import-legacy" if legacy else ""
                lacks(f"--graspness{source} --camera {camera}{config}")
        compact = dataset.compact_labels
        if compact is not None:
            from grasppanda.datasets.compact_labels import scene_shard as compact_shard

            shards = [compact_shard(scene) for scene in scenes]
            lacking = shards if not compact.asset.exists() else compact.asset.missing(shards)
            report = _ok if not lacking else _bad
            report(
                f"{where}: compact grasp labels {len(shards) - len(lacking)}/{len(shards)} "
                f"scenes ({compact.asset.spec.hash})"
            )
            if lacking:
                lacks(f"--compact-labels --camera {camera}{config}")
        views = dataset.view_grasps
        if views is not None:
            from grasppanda.datasets.view_grasps import scene_shard as view_shard

            shards = [view_shard(scene) for scene in scenes]
            lacking = shards if not views.asset.exists() else views.asset.missing(shards)
            report = _ok if not lacking else _bad
            report(
                f"{where}: view grasps {len(shards) - len(lacking)}/{len(shards)} scenes "
                f"({views.asset.spec.hash})"
            )
            if lacking:
                imported = views.asset.spec.provenance == "legacy-import"
                source = (
                    " --import-legacy --view-grasps-dir <released label files>" if imported else ""
                )
                lacks(f"--view-grasps{source} --camera {camera}{config}")
        if dataset.tolerance is not None:
            absent = dataset.tolerance.missing(objects)
            report = _ok if not absent else _bad
            report(
                f"{where}: tolerance {len(objects) - len(absent)}/{len(objects)} objects "
                f"({dataset.tolerance.asset.spec.hash})"
            )
            if absent:
                lacks(f"--tolerance --camera {camera}{config}")
        statistic = dataset.scale_statistic
        if statistic is not None:
            built = statistic.exists()
            report = _ok if built else _bad
            report(
                f"{where}: scale statistic {'built' if built else 'not built'} "
                f"({statistic.asset.spec.hash}, {statistic.asset.spec.provenance})"
            )
            if not built:
                legacy = statistic.config.source == "legacy_import"
                source = (
                    " --import-legacy --scale-statistic-file <statistic file>" if legacy else ""
                )
                lacks(f"--scale-statistic{source} --camera {camera}{config}")
    if builds:
        print(style("build what is missing, in this order:", "bold"))
        for command in builds:
            print(f"    {command}")
    return 1 if builds else 0


# ----------------------------------------------------------------------------- labels


def _labels(args: argparse.Namespace, cls: Any) -> int:
    dataset = DATASETS.build(_node(args, cls, args.camera))
    scenes = _scenes(args, dataset)
    objects = dataset.object_ids(scenes)
    store = dataset.label_store
    print(f"grasp-label store: {store.asset.path}")
    with _progress(len(objects) + len(scenes), "shard") as bar:

        def advance(shard: str) -> None:
            bar.set_postfix_str(shard)
            bar.update(1)

        counts = store.build(objects, scenes, progress=advance)
    _ok(
        f"{counts['built']} shards built and verified against their sources, "
        f"{counts['skipped']} already present"
    )
    return 0


# -------------------------------------------------------------------------- graspness


def _graspness_scene(
    node: dict[str, Any],
    scene: int,
    workers: int,
    imports: Sequence[tuple[str, str | None]] = (),
) -> tuple[int, dict[str, int]]:
    """Generate or import one scene. Runs in a worker process; writes the shard file only."""
    from grasppanda.config.validate import import_custom
    from grasppanda.datasets.graspness import generate_graspness, import_legacy_graspness

    for entry, declared_in in imports:  # a fresh process has not seen out-of-tree components
        import_custom(entry, declared_in)
    dataset = DATASETS.build(node)
    config, maps = dataset.graspness_config, dataset.graspness
    if config.source == "legacy_import":
        record = import_legacy_graspness(
            dataset, maps, scene, dataset.legacy_graspness(), config.dtype
        )
    else:
        record = generate_graspness(dataset, maps, scene, config, workers=workers)
    return scene, record


def _graspness(args: argparse.Namespace, cls: Any) -> int:
    from grasppanda.datasets.graspness import scene_shard

    node = _node(args, cls, args.camera)
    graspness = dict(node.get("graspness") or {})
    if not graspness:
        raise SystemExit(
            "the dataset config has no `graspness` section, so there is nothing to generate for it"
        )
    graspness["source"] = "legacy_import" if args.import_legacy else "native"
    node["graspness"] = graspness
    dataset = DATASETS.build(node)
    scenes = _scenes(args, dataset)
    maps = dataset.graspness
    if not args.import_legacy:
        objects = dataset.object_ids(scenes)
        dataset.label_store.require(
            objects, scenes, build=f"grasppanda prepare {cls.name} --labels"
        )
    maps.asset.create()
    pending = [scene for scene in scenes if not maps.asset.is_complete(scene_shard(scene))]
    print(f"graspness asset: {maps.asset.path}")
    print(
        f"  {dataset.camera} · preprocessing {dataset.fingerprint} · "
        f"{maps.asset.spec.provenance} · {len(scenes) - len(pending)} of {len(scenes)} scenes "
        "already present"
    )
    if not pending:
        _ok("nothing to do")
        return 0
    workers = max(1, min(args.workers, len(pending)))
    with _progress(len(pending), "scene") as bar:
        if workers == 1:
            for scene in pending:
                _, record = _graspness_scene(node, scene, -1)
                maps.mark_complete(scene, record)
                bar.update(1)
        else:
            # Workers only write shard files; this process alone updates the manifest.
            imports = _custom_imports(args)
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = [pool.submit(_graspness_scene, node, scene, 1, imports) for scene in pending]
                for job in as_completed(jobs):
                    scene, record = job.result()
                    maps.mark_complete(scene, record)
                    bar.update(1)
    _ok(f"{len(pending)} scenes written")
    return 0


# --------------------------------------------------------------------- compact labels


def _compact_labels(args: argparse.Namespace, cls: Any) -> int:
    from grasppanda.datasets.compact_labels import generate_compact_labels, scene_shard

    node = _node(args, cls, args.camera)
    if not node.get("compact_labels"):
        raise SystemExit(
            "the dataset config has no `compact_labels` section, so there is nothing to generate "
            "for it. Pass --config with a config that declares one (an EconomicGrasp config)."
        )
    dataset = DATASETS.build(node)
    scenes = _scenes(args, dataset)
    store = dataset.compact_labels
    # The dense grids are the input: the dataset itself no longer asks for them.
    dataset.label_store.require(
        dataset.object_ids(scenes), scenes, build=f"grasppanda prepare {cls.name} --labels"
    )
    store.asset.create()
    pending = [scene for scene in scenes if not store.asset.is_complete(scene_shard(scene))]
    print(f"compact grasp labels: {store.asset.path}")
    print(f"  {len(scenes) - len(pending)} of {len(scenes)} scenes already present")
    if not pending:
        _ok("nothing to do")
        return 0
    kept = annotated = 0
    with _progress(len(pending), "scene") as bar:
        for scene in pending:
            record = generate_compact_labels(dataset, store, scene)
            store.mark_complete(scene, record)
            kept += sum(record["kept"])
            annotated += sum(record["annotated"])
            bar.update(1)
    _ok(f"{len(pending)} scenes written and read back: {kept} of {annotated} annotated points kept")
    return 0


# ------------------------------------------------------------------------ view grasps


def _view_grasps_scene(
    node: dict[str, Any],
    scene: int,
    threads: int,
    imports: Sequence[tuple[str, str | None]] = (),
) -> tuple[int, dict[str, int]]:
    """Generate one scene. Runs in a worker process; writes the shard file only."""
    from grasppanda.config.validate import import_custom
    from grasppanda.datasets.view_grasps import generate_view_grasps

    for entry, declared_in in imports:  # a fresh process has not seen out-of-tree components
        import_custom(entry, declared_in)
    if threads > 0:  # one of several processes: do not start a thread pool in each
        import torch

        torch.set_num_threads(threads)
    dataset = DATASETS.build(node)
    record = generate_view_grasps(dataset, dataset.view_grasps, scene, dataset.view_grasp_config)
    return scene, record


def _released_scene(root: str, scene: int, frames: Sequence[int]) -> tuple[int, bytes]:
    """Digests of one scene's released label files. Runs in a worker process."""
    from grasppanda.datasets.view_grasps import released_scene_digests

    return scene, released_scene_digests(root, scene, frames)


def _import_scene(
    node: dict[str, Any],
    root: str,
    scene: int,
    imports: Sequence[tuple[str, str | None]] = (),
) -> tuple[int, dict[str, Any]]:
    """Import one scene. Runs in a worker process; writes the shard file only."""
    from grasppanda.config.validate import import_custom
    from grasppanda.datasets.view_grasps import import_released_view_grasps

    for entry, declared_in in imports:  # a fresh process has not seen out-of-tree components
        import_custom(entry, declared_in)
    dataset = DATASETS.build(node)
    frames = dataset.manifest.frames
    return scene, import_released_view_grasps(root, dataset.view_grasps, scene, frames)


def _import_view_grasps(args: argparse.Namespace, node: dict[str, Any], dataset: Any) -> int:
    """Copy released label files into the asset the config names by their digest."""
    from grasppanda.datasets.assets import AssetError
    from grasppanda.datasets.view_grasps import released_tree_digest, scene_shard

    if not args.view_grasps_dir:
        raise SystemExit("--view-grasps --import-legacy needs --view-grasps-dir")
    root = args.view_grasps_dir
    scenes = _scenes(args, dataset)
    store = dataset.view_grasps
    wanted = dataset.view_grasp_config.reference_sha256
    present = set(store.asset.shards()) if store.asset.exists() else set()
    pending = [scene for scene in scenes if scene_shard(scene) not in present]
    print(f"view-grasp asset: {store.asset.path} ({store.asset.spec.provenance})")
    print(
        f"  {dataset.camera} · {len(scenes) - len(pending)} of {len(scenes)} scenes already present"
    )
    if not pending:
        _ok("nothing to do")
        return 0
    # The digest names the release, so it covers every scene of the dataset, whatever part
    # of it is imported now.
    every = dataset.manifest.all_scenes()
    frames = dataset.manifest.frames
    workers = max(1, min(args.workers, len(every)))
    digests: dict[int, bytes] = {}
    print(f"  the digest of the label files of all {len(every)} scenes:")
    with _progress(len(every), "scene") as bar:
        if workers == 1:
            for scene in every:
                digests[scene] = _released_scene(root, scene, frames)[1]
                bar.update(1)
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = [pool.submit(_released_scene, root, scene, frames) for scene in every]
                for job in as_completed(jobs):
                    scene, digest = job.result()
                    digests[scene] = digest
                    bar.update(1)
    found = released_tree_digest(digests)
    if found != wanted:
        raise AssetError(
            f"the label files under {root} have the digest {found}, but the configuration "
            f"names the release {wanted} ({len(every)} scenes of {len(frames)} frames, "
            f"{dataset.camera}). These are other files: another camera, another release, or "
            "a changed copy."
        )
    store.asset.create()  # only once the files are known to be the release
    grasps = dropped = 0
    workers = max(1, min(args.workers, len(pending)))
    with _progress(len(pending), "scene") as bar:
        if workers == 1:
            for scene in pending:
                _, record = _import_scene(node, root, scene)
                store.mark_complete(scene, record)
                grasps, dropped = grasps + record["grasps"], dropped + record["degenerate"]
                bar.update(1)
        else:
            # Workers only write shard files; this process alone updates the manifest.
            imports = _custom_imports(args)
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = [pool.submit(_import_scene, node, root, scene, imports) for scene in pending]
                for job in as_completed(jobs):
                    scene, record = job.result()
                    store.mark_complete(scene, record)
                    grasps, dropped = grasps + record["grasps"], dropped + record["degenerate"]
                    bar.update(1)
    _ok(
        f"{len(pending)} scenes imported, {grasps} grasp labels ({dropped} rows without a "
        "finite value dropped); the files have the digest the configuration names"
    )
    return 0


def _view_grasps(args: argparse.Namespace, cls: Any) -> int:
    from grasppanda.datasets.view_grasps import ViewGraspImport, scene_shard

    node = _node(args, cls, args.camera)
    if node.get("view_grasps") is None:
        raise SystemExit(
            "the dataset config has no `view_grasps` section, so there is nothing to generate "
            "for it; name a config that has one with --config"
        )
    dataset = DATASETS.build(node)
    imported = isinstance(dataset.view_grasp_config, ViewGraspImport)
    if imported and not args.import_legacy:
        raise SystemExit(
            "the `view_grasps` section of the config names released label files (`source: "
            "legacy_import`): pass --import-legacy --view-grasps-dir <those files>"
        )
    # --import-legacy may be meant for another asset of the same call
    if args.import_legacy and not imported and not (args.graspness or args.scale_statistic):
        raise SystemExit(
            "--view-grasps --import-legacy needs a config whose `view_grasps` section is "
            "`{source: legacy_import, reference_sha256: <digest of the released files>}`; "
            "this one holds the parameters of the generator"
        )
    if imported:
        return _import_view_grasps(args, node, dataset)
    scenes = _scenes(args, dataset)
    store = dataset.view_grasps
    dataset.label_store.require(
        dataset.object_ids(scenes), scenes, build=f"grasppanda prepare {cls.name} --labels"
    )
    store.asset.create()
    pending = [scene for scene in scenes if not store.asset.is_complete(scene_shard(scene))]
    print(f"view-grasp asset: {store.asset.path}")
    print(
        f"  {dataset.camera} · {len(scenes) - len(pending)} of {len(scenes)} scenes already present"
    )
    if not pending:
        _ok("nothing to do")
        return 0
    workers = max(1, min(args.workers, len(pending)))
    grasps = 0
    with _progress(len(pending), "scene") as bar:
        if workers == 1:
            for scene in pending:
                _, record = _view_grasps_scene(node, scene, 0)
                store.mark_complete(scene, record)
                grasps += record["grasps"]
                bar.update(1)
        else:
            # Workers only write shard files; this process alone updates the manifest.
            imports = _custom_imports(args)
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = [
                    pool.submit(_view_grasps_scene, node, scene, 1, imports) for scene in pending
                ]
                for job in as_completed(jobs):
                    scene, record = job.result()
                    store.mark_complete(scene, record)
                    grasps += record["grasps"]
                    bar.update(1)
    _ok(f"{len(pending)} scenes written, {grasps} grasp labels")
    return 0


# -------------------------------------------------------------------------- tolerance


def _tolerance_object(
    node: dict[str, Any], object_id: int, imports: Sequence[tuple[str, str | None]] = ()
) -> tuple[int, dict[str, Any]]:
    """Generate one object. Runs in a worker process; writes the shard file only."""
    from grasppanda.config.validate import import_custom

    for entry, declared_in in imports:  # a fresh process has not seen out-of-tree components
        import_custom(entry, declared_in)
    dataset = DATASETS.build(node)
    points, scores, _ = dataset.label_store.object_arrays(object_id)
    return object_id, dataset.tolerance.write(object_id, points, scores)


def _tolerance(args: argparse.Namespace, cls: Any) -> int:
    node = _node(args, cls, args.camera)
    if not node.get("tolerance"):
        raise SystemExit(
            "the dataset config has no `tolerance` section, so there is nothing to generate for "
            "it; pass --config with the config of a method that supervises grasp tolerance"
        )
    dataset = DATASETS.build(node)
    objects = sorted(dataset.object_ids(_scenes(args, dataset)))
    store = dataset.tolerance
    dataset.label_store.require(objects, [], build=f"grasppanda prepare {cls.name} --labels")
    store.asset.create()
    pending = store.missing(objects)
    print(f"tolerance asset: {store.asset.path}")
    print(f"  {len(objects) - len(pending)} of {len(objects)} objects already present")
    if not pending:
        _ok("nothing to do")
        return 0
    workers = max(1, min(args.workers, len(pending)))
    with _progress(len(pending), "object") as bar:
        if workers == 1:
            for object_id in pending:
                store.mark_complete(*_tolerance_object(node, object_id))
                bar.update(1)
        else:
            # Workers only write shard files; this process alone updates the manifest.
            imports = _custom_imports(args)
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = [pool.submit(_tolerance_object, node, i, imports) for i in pending]
                for job in as_completed(jobs):
                    store.mark_complete(*job.result())
                    bar.update(1)
    _ok(f"{len(pending)} objects written and verified")
    return 0


# -------------------------------------------------------------------- scale statistic


def _scale_statistic(args: argparse.Namespace, cls: Any) -> int:
    import numpy as np
    import torch

    node = _node(args, cls, args.camera)
    section = dict(node.get("scale_statistic") or {})
    if not section:
        raise SystemExit(
            "the dataset config has no `scale_statistic` section, so there is nothing to build "
            "for it; pass --config with the config of a method that uses scale-balanced weights"
        )
    section["source"] = "legacy_import" if args.import_legacy else "native"
    if not args.import_legacy:
        section.pop("reference_sha256", None)
        node["seed"] = section.get("seed", 0)  # a fixed function of the configuration
    node["scale_statistic"] = section
    dataset = DATASETS.build(node)
    store = dataset.scale_statistic
    print(f"scale statistic: {store.asset.path} ({store.asset.spec.provenance})")
    if store.exists():
        _ok("nothing to do")
        return 0
    if args.import_legacy:
        if not args.scale_statistic_file:
            raise SystemExit("--scale-statistic --import-legacy needs --scale-statistic-file")
        store.import_reference(args.scale_statistic_file)
        edges, counts = store.load()
        _ok(
            f"imported {len(counts)} bins, {int(counts.sum())} entries, verified against its SHA-256"
        )
        return 0
    from grasppanda.models.assigners.scale_balance import collect_seed_scales

    scenes = dataset.scenes()
    dataset.label_store.require(
        dataset.object_ids(scenes), scenes, build=f"grasppanda prepare {cls.name} --labels"
    )
    if dataset.tolerance is not None:
        dataset.tolerance.require(
            dataset.object_ids(scenes), build=f"grasppanda prepare {cls.name} --tolerance"
        )
    config = store.config
    frames = len(range(0, len(dataset), config.frame_step))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  {frames} frames of {dataset.split} (every {config.frame_step}th), seeds on {device}")
    with _progress(frames, "frame") as bar:
        widths = collect_seed_scales(
            dataset,
            frame_step=config.frame_step,
            num_seeds=config.num_seeds,
            min_graspable_views=config.min_graspable_views,
            graspable_score=config.graspable_score,
            max_width=config.max_width,
            device=device,
            progress=lambda done: bar.update(done - bar.n),
        ).numpy()
    if len(widths) == 0:
        raise SystemExit("no graspable seed was found; the statistic cannot be built")
    counts, edges = np.histogram(widths, bins=config.bins)
    store.save(edges, counts, frames=frames, seeds_counted=len(widths))
    _ok(f"{len(widths)} graspable seeds of {frames} frames in {config.bins} bins")
    return 0


def run(args: argparse.Namespace) -> int:
    from grasppanda.datasets.assets import AssetError
    from grasppanda.structures import ContractError

    _custom_imports(args)  # registers out-of-tree datasets named by --config
    cls = _dataset_class(args.dataset)
    actions: Sequence[tuple[bool, Callable[[argparse.Namespace, Any], int]]] = (
        (args.check, _check),
        (args.labels, _labels),
        (args.graspness, _graspness),
        (args.compact_labels, _compact_labels),
        (args.view_grasps, _view_grasps),
        (args.tolerance, _tolerance),
        (args.scale_statistic, _scale_statistic),
    )
    if args.import_legacy and not (args.graspness or args.scale_statistic or args.view_grasps):
        print(
            "--import-legacy goes with --graspness, --view-grasps or --scale-statistic",
            file=sys.stderr,
        )
        return 2
    if not any(selected for selected, _ in actions):
        print(
            f"nothing to do: pass --check or one of {', '.join(_ASSET_FLAGS)} (those after "
            "--graspness need a --config that declares the asset)",
            file=sys.stderr,
        )
        return 2
    status = 0
    try:
        for selected, action in actions:
            if selected:
                status = max(status, action(args, cls))
    except (AssetError, ContractError, FileNotFoundError) as error:
        print(style("✗ ", "bold", "red") + str(error), file=sys.stderr)
        return 1
    return status
