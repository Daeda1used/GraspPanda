"""Evaluate SuctionNet-1Billion RealSense predictions with suctionnetAPI.

    python evaluate.py <dataset root> <prediction folder> <processes> <result name> [splits]

The prediction folder holds test_<split>/scene_XXXX/realsense/suction/XXXX.npz, the layout of
suctionnetAPI. Splits are seen, similar and novel, or test_seen, test_similar and test_novel
(default: all three). Each split is evaluated with
SuctionNetEval(root, camera="realsense").eval_<split>(dump_folder, proc), the calls of
examples/evaluation.py in suctionnetAPI. The raw result (30 scenes x 256 views x 50 top-k x 4
thresholds 0.2/0.4/0.6/0.8 on the product of the seal and wrench scores) is saved as
<prediction folder>/<result name>/res_<split>.npy. The res_<split>.json beside it identifies the
inputs of the result: the size and mtime of every prediction file, and the name and size of every
dense point cloud. A saved result is reused while both are unchanged. Otherwise it is renamed to
res_<split>.stale-<time>.npy and the split is evaluated again. FORCE_EVAL=1 evaluates a split
again when a current result exists. The number of processes does not change the scores. The
summary lines are printed when all three splits are current.
"""

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SCENES = {"seen": range(100, 130), "similar": range(130, 160), "novel": range(160, 190)}
ALL = ["seen", "similar", "novel"]
_pred = {}


def stamp(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def dense_ident(root):
    """The evaluator's dense point clouds: the name and size of every file."""
    h = hashlib.sha256()
    n = size = 0
    for e in sorted(os.scandir(os.path.join(root, "dense_point_clouds")), key=lambda e: e.name):
        if e.name.endswith(".npz"):
            s = e.stat()
            h.update(f"{e.name} {s.st_size}\n".encode())
            n += 1
            size += s.st_size
    return {"files": n, "bytes": size, "id": h.hexdigest()[:16]}


def scene_stats(dump, split, scene):
    """os.stat of a scene's 256 prediction files, or None if one is missing."""
    folder = f"{dump}/test_{split}/scene_{scene:04d}/realsense/suction"
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    except (FileNotFoundError, NotADirectoryError):
        return None
    # names relative to the open folder: one lookup per file
    try:
        return [os.stat(f"{a:04d}.npz", dir_fd=fd) for a in range(256)]
    except FileNotFoundError:
        return None
    finally:
        os.close(fd)


def pred_ident(dump, split, fresh=False):
    """A split's 30 x 256 prediction files: size and mtime of each (None: incomplete)."""
    if split in _pred and not fresh:
        return _pred[split]
    with ThreadPoolExecutor(8) as pool:
        per_scene = list(pool.map(lambda scene: scene_stats(dump, split, scene), SCENES[split]))
    out = None
    if all(per_scene):
        h = hashlib.sha256()
        n = size = newest = 0
        for scene, stats in zip(SCENES[split], per_scene):
            for a, s in enumerate(stats):
                h.update(f"{scene} {a} {s.st_size} {s.st_mtime_ns}\n".encode())
                n += 1
                size += s.st_size
                newest = max(newest, s.st_mtime)
        out = {"files": n, "bytes": size, "newest": stamp(newest), "id": h.hexdigest()[:16]}
    _pred[split] = out
    return out


def paths(dump, name, split):
    f = f"{dump}/{name}/res_{split}.npy"
    return f, f[:-4] + ".json"


def state(dump, name, split, dense):
    """'current', 'missing', or why a saved result cannot be reused."""
    f, j = paths(dump, name, split)
    if not os.path.exists(f):
        return "missing"
    if not os.path.exists(j):
        return f"no res_{split}.json beside it, so what it was computed from is unknown"
    with open(j) as fh:
        meta = json.load(fh)
    pred = pred_ident(dump, split)
    if pred is None:
        return "the predictions on disk are incomplete"
    scored = meta["predictions"]
    if scored["id"] != pred["id"]:
        return (
            f"the predictions changed (scored: {scored['files']} files, newest {scored['newest']}; "
            f"on disk: {pred['files']} files, newest {pred['newest']})"
        )
    if meta["dense_point_clouds"]["id"] != dense["id"]:
        return f"the dense point clouds changed (scored with {meta['dense_point_clouds']}, now {dense})"
    return "current"


def main():
    root, dump, proc, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    # seen or test_seen, and so on (str.removeprefix needs Python 3.9; the environment has 3.8)
    splits = [s[5:] if s.startswith("test_") else s for s in " ".join(sys.argv[5:]).split()] or ALL
    if [s for s in splits if s not in SCENES]:
        sys.exit(f"eval: unknown split in {splits} (seen, similar, novel)")
    force = os.environ.get("FORCE_EVAL", "0") == "1"
    os.makedirs(os.path.join(dump, name), exist_ok=True)

    dense = dense_ident(root)
    print(
        f"EVAL root {root} | dense_point_clouds: {dense['files']} files, {dense['bytes']} bytes, "
        f"id {dense['id']} | proc {proc} | results in {dump}/{name}",
        flush=True,
    )
    ev = None
    for split in splits:
        f, j = paths(dump, name, split)
        st = state(dump, name, split, dense)
        if st == "current" and not force:
            with open(j) as fh:
                meta = json.load(fh)
            print(
                f"REUSE {f}: computed {meta['finished']} from the same "
                f"{meta['predictions']['files']} prediction files (newest "
                f"{meta['predictions']['newest']}) and the same dense point clouds",
                flush=True,
            )
            continue
        pred = pred_ident(dump, split)
        if pred is None:
            sys.exit(
                f"eval {split}: predictions incomplete under {dump}/test_{split} "
                "(30 scenes x 256 views expected)"
            )
        if os.path.exists(f):  # not current, or FORCE_EVAL=1: keep it under another name
            when = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(f)))
            keep = f"{f[:-4]}.stale-{when}"
            os.replace(f, keep + ".npy")
            if os.path.exists(j):
                os.replace(j, keep + ".json")
            why = "FORCE_EVAL=1" if st == "current" else st
            print(f"STALE {f}: {why}; kept as {keep}.npy, evaluating again", flush=True)
        if ev is None:
            from suctionnetAPI import SuctionNetEval

            ev = SuctionNetEval(root=root, camera="realsense")
        t0 = time.time()
        res, _, _ = getattr(ev, "eval_" + split)(dump_folder=dump, proc=proc)
        if pred_ident(dump, split, fresh=True) != pred:
            sys.exit(
                f"eval {split}: the predictions changed during the evaluation; result not saved"
            )
        meta = {
            "split": split,
            "dump": dump,
            "dataset_root": root,
            "dense_point_clouds": dense,
            "predictions": pred,
            "proc": proc,
            "started": stamp(t0),
            "finished": stamp(time.time()),
            "wall_time_s": round(time.time() - t0),
        }
        np.save(f + ".tmp.npy", res)
        with open(j + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(j + ".tmp", j)
        os.replace(f + ".tmp.npy", f)
        hours = (time.time() - t0) / 3600
        print(f"EVAL {split} done in {hours:.2f} h with proc {proc}: {f}", flush=True)

    aps = {}
    for split in ALL:
        f, _ = paths(dump, name, split)
        st = state(dump, name, split, dense)
        if st == "missing":
            continue
        if st != "current":
            print(f"RESULT {split}: not shown, {f} is not current: {st}", flush=True)
            continue
        res = np.load(f)  # (30 scenes, 256 views, 50 top-k, 4 thresholds 0.2/0.4/0.6/0.8)
        aps[split] = (100 * np.mean(res[:, :, :50]), 100 * np.mean(res[:, :, :1]))
        top50_08, top50_04 = 100 * np.mean(res[..., :50, 3]), 100 * np.mean(res[..., :50, 1])
        top1_08, top1_04 = 100 * np.mean(res[..., :1, 3]), 100 * np.mean(res[..., :1, 1])
        print(
            f"RESULT {split} ({f}): top50 AP={aps[split][0]:.2f} AP0.8={top50_08:.2f} "
            f"AP0.4={top50_04:.2f} | top1 AP={aps[split][1]:.2f} AP0.8={top1_08:.2f} "
            f"AP0.4={top1_04:.2f}",
            flush=True,
        )
    if len(aps) == 3:
        top50 = " / ".join(f"{aps[k][0]:.2f}" for k in ALL)
        top1 = " / ".join(f"{aps[k][1]:.2f}" for k in ALL)
        print(f"RESULT seen/similar/novel top-50 AP: {top50}")
        print(f"RESULT seen/similar/novel top-1 AP: {top1}")


if __name__ == "__main__":
    main()
