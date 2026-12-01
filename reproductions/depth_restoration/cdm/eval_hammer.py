"""Evaluate a CDM checkpoint and the raw sensor depth on HAMMER.

The model call follows cdm/infer.py of the official implementation. L1, RMSE, AbsRel and delta0.5
follow the definitions of PromptDA (arXiv 2412.14015, Table 6). README.md lists the protocol.

    python eval_hammer.py --code <repository> --ckpt <cdm_d435.ckpt> --data <hammer> --out <file.json>
                          [--scenes <regex on the sequence name>]

Writes <file.json> (means per sensor and kind) and <file>_per_image.tsv (one row per image).
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--code")
ap.add_argument("--ckpt")
ap.add_argument("--data")
ap.add_argument("--out")
ap.add_argument("--scenes", default=r"scene\d+_")  # regex on the sequence name
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.code, "cdm"))
from infer import load_model  # noqa: E402  (loader of the official implementation)

model = load_model("vitl", a.ckpt)
seqs = sorted(
    d
    for d in glob.glob(os.path.join(a.data, "scene*_traj*_*"))
    if "naked" not in d and re.match(a.scenes, os.path.basename(d))
)
TH = (1.25**0.5, 1.25)


def metrics(pred, gt, m):
    p, g = pred[m], gt[m]
    r = np.maximum(p / g, g / p)
    return [
        np.abs(p - g).mean(),
        np.sqrt(((p - g) ** 2).mean()),
        (np.abs(p - g) / g).mean(),
        (r < TH[0]).mean(),
        (r < TH[1]).mean(),
    ]


rows = []  # (seq, frame, split, kind, 5 metrics, valid share)
SPLITS = ("d435", "l515", "tof")


def load(s, name):
    bgr = cv2.imread(os.path.join(s, "polarization", "rgb", name))
    rgb = np.asarray(bgr[:, :, ::-1])  # as infer.py
    gt = cv2.imread(os.path.join(s, "polarization", "_gt", name), cv2.IMREAD_UNCHANGED)
    gt = gt.astype(np.float32) / 1000
    raws = []
    for split in SPLITS:
        raw = cv2.imread(
            os.path.join(s, "polarization", f"depth_{split}", name), cv2.IMREAD_UNCHANGED
        )
        raw = raw.astype(np.float32) / 1000
        raw[raw > 25.0] = 0.0  # as infer.py (load_images(..., 25.0))
        raws.append(raw)
    return rgb, gt, raws


frames = [
    (s, os.path.basename(f))
    for s in seqs
    for f in sorted(glob.glob(os.path.join(s, "polarization", "rgb", "*.png")))
]
t0 = time.time()
pool = ThreadPoolExecutor(2)
nxt = pool.submit(load, *frames[0])
for k, (s, name) in enumerate(frames):
    rgb, gt, raws = nxt.result()
    if k + 1 < len(frames):
        nxt = pool.submit(load, *frames[k + 1])
    # model.infer_image, batched over the three sensors of one frame (same per-sample preprocessing)
    ins = []
    for raw in raws:
        simi = np.zeros_like(raw)
        simi[raw > 0] = 1 / raw[raw > 0]
        x, (h, w) = model.image2tensor(rgb, simi, 518)
        ins.append(x)
    with torch.no_grad():
        out = model.forward(torch.cat(ins, 0))
        out = torch.nn.functional.interpolate(out[:, None], (h, w), mode="nearest")
        out = out[:, 0].cpu().numpy()
    mg = gt > 0
    for split, raw, o in zip(SPLITS, raws, out):
        pred = np.zeros_like(o)
        pred[o > 0] = 1 / o[o > 0]
        mp = mg & (pred > 0)
        rows.append(
            (os.path.basename(s), name, split, "cdm", *metrics(pred, gt, mp), mp.sum() / mg.sum())
        )
        mr = mg & (raw > 0)
        rows.append(
            (os.path.basename(s), name, split, "raw", *metrics(raw, gt, mr), mr.sum() / mg.sum())
        )
    if k + 1 == len(frames) or frames[k + 1][0] != s:
        print(f"{os.path.basename(s)} done, {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)

keys = ["L1", "RMSE", "AbsRel", "delta0.5", "delta1", "valid_share"]


def summary(sel):
    out = {}
    for split in ("d435", "l515", "tof"):
        for kind in ("cdm", "raw"):
            r = np.array(
                [x[4:] for x in rows if x[2] == split and x[3] == kind and sel(x[0])], dtype=float
            )
            if len(r) == 0:  # no image in this selection, e.g. --scenes without scenes 12 to 14
                out[f"{split}/{kind}"] = {"images": 0}
                continue
            out[f"{split}/{kind}"] = dict(zip(keys, np.round(r.mean(0), 4).tolist()), images=len(r))
    return out


res = {
    "selected_sequences": summary(lambda s: True),  # every sequence passed by --scenes
    "test_scenes_12_14": summary(lambda s: re.match(r"scene1[234]_", s) is not None),
    "sequences": [os.path.basename(s) for s in seqs],
    "wall_s": round(time.time() - t0),
}
with open(a.out, "w") as fh:
    json.dump(res, fh, indent=1)
with open(a.out.replace(".json", "_per_image.tsv"), "w") as fh:
    fh.write("seq\tframe\tsplit\tkind\t" + "\t".join(keys) + "\n")
    for x in rows:
        fh.write("\t".join(map(str, x[:4])) + "\t" + "\t".join(f"{v:.6f}" for v in x[4:]) + "\n")
print(json.dumps({k: res[k] for k in ("selected_sequences", "test_scenes_12_14")}, indent=1))
