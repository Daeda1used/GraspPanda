"""One validation scene of the DGS-Net dataset: fetch it, then run the README's inference on its views.

    python validation_scene.py fetch <dataset folder> <scene_XXXX>
    python validation_scene.py infer <scene folder> <output folder> <views> <checkpoint>

fetch extracts only the files of one scene from the dataset's scenes.zip on Hugging Face, by HTTP
range requests (pip package remotezip); zipfile checks the CRC of each file.

infer runs infer_rgbd.predict(), the function of the README's inference script, unchanged, on every
view with the scene's camera intrinsics. It writes <view>.npz per view and summary.json into the output
folder, and skips views whose file exists. Run it from the root of the DGS-Net clone, which holds
infer_rgbd.py.
"""

import argparse
import json
import os
import sys
import time

SCENES_ZIP = "https://huggingface.co/datasets/4taotao8/DGS-Net/resolve/main/scenes.zip"


def fetch(dataset_dir, scene):
    import remotezip

    with remotezip.RemoteZip(SCENES_ZIP) as z:
        names = [n for n in z.namelist() if f"/{scene}/" in f"/{n}" and not n.endswith("/")]
        for name in names:
            z.extract(name, dataset_dir)
    print(len(names), "files of", scene)


def read_intrinsics(scene_dir):
    """cam_info.txt holds eight names followed by their eight values."""
    with open(os.path.join(scene_dir, "cam_info.txt")) as f:
        tokens = f.read().split()
    values = dict(zip(tokens[:8], map(float, tokens[8:16])))
    return {k: values[k] for k in ("fx", "fy", "cx", "cy")}


def infer(scene_dir, out_dir, views, checkpoint):
    import numpy as np
    import torch

    sys.path.insert(0, os.getcwd())
    import infer_rgbd

    os.makedirs(out_dir, exist_ok=True)
    intrinsics = read_intrinsics(scene_dir)
    times = []
    for v in range(views):
        out = os.path.join(out_dir, f"{v:04d}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        grasps = infer_rgbd.predict(
            os.path.join(scene_dir, "rgb", f"{v:04d}.png"),
            os.path.join(scene_dir, "depth", f"{v:04d}.png"),
            checkpoint,
            intrinsics,
        )
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        np.savez(out, **(grasps or {}))

    # The summary covers every per-view file in the output folder, also views of earlier runs; the
    # timing covers the views run now.
    if not times:
        print("no view processed now; summary.json left as it is")
        return
    counts = []
    for v in range(views):
        out = os.path.join(out_dir, f"{v:04d}.npz")
        if os.path.exists(out):
            d = np.load(out)
            counts.append(len(d["score"]) if "score" in d.files else 0)
    summary_path = os.path.join(out_dir, "summary.json")
    previous = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            previous = json.load(f)
    summary = {
        "views": len(counts),
        "grasps_per_view_mean": float(np.mean(counts)) if counts else None,
        "seconds_per_view_incl_model_load": float(np.mean(times)),
        "views_timed": len(times),
        "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        "previous": previous or None,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    with open(summary_path) as f:
        print(f.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="extract one scene from the dataset's scenes.zip")
    p.add_argument("dataset_dir")
    p.add_argument("scene", help="scene folder name, e.g. scene_0200")
    p = sub.add_parser("infer", help="infer_rgbd.predict() on every view of a scene")
    p.add_argument("scene_dir")
    p.add_argument("out_dir")
    p.add_argument("views", type=int)
    p.add_argument("checkpoint")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.dataset_dir, args.scene)
    else:
        infer(args.scene_dir, args.out_dir, args.views, args.checkpoint)


if __name__ == "__main__":
    main()
