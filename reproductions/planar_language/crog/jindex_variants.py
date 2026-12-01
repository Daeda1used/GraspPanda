"""J@1 and J@5 of a CROG test dump under the released metric and seven variants of it.

The row "released_metric" is the metric of the official implementation. The other rows are
variants of it.

The dump is the pickle that test_crog.py writes when CROG_DUMP=<file> is set (code.patch): for every
test expression, the top-5 predicted grasps, the ground-truth grasps and the mask IoU.

released_metric  utils/grasp_eval.calculate_jacquard_index as released: ground-truth jaw height set
                 to 20 px, ground-truth width clipped to [0, 100]. A pair is rejected only if
                 |a_p - a_gt| > 30 and |a_p + a_gt| > 30. IoU > 0.25 with any ground-truth rectangle
angle_periodic   the same, with the 180-degree-periodic angle test min(|d|, 180 - |d|) <= 30
gt_size          the released angle test, with the annotated ground-truth width and height
both             angle_periodic and gt_size together
*_axes           the same four with rows = y and columns = x in the rasterization. The released
                 calculate_iou calls skimage.draw.polygon(x, y, shape=(480, 640)), with x as the
                 row index. both_axes is the definition of the paper: angle within 30 degrees
                 (180-periodic) and IoU > 0.25 with the annotated ground-truth rectangle.

The geometry is the released calculate_iou (cv2.boxPoints and skimage polygon on a 480 x 640 grid),
called with its own angle test off. iou_axes uses the same box construction. The periodic test
accepts a subset of what the released test accepts, so IoUs are computed only for pairs that the
released test accepts. The row "released_fn" is the value of the released
calculate_jacquard_index.

calculate_iou and calculate_jacquard_index are imported from the CROG repository, and iou_axes
adapts the box construction of calculate_iou (https://github.com/HilbertXu/CROG at 1eeee85, MIT
License, Copyright (c) 2022 HilbertXu).

Usage: python jindex_variants.py <dump.pkl> <CROG code dir> [processes]
"""

import pickle
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.draw import polygon

sys.path.insert(0, sys.argv[2])
from utils import grasp_eval as ge  # module of the official implementation, from the CROG clone

NAMES = (
    "released_metric",
    "angle_periodic",
    "gt_size",
    "both",
    "released_metric_axes",
    "angle_periodic_axes",
    "gt_size_axes",
    "both_axes",
)


def iou_axes(p, g, shape=(480, 640)):
    """IoU of two rotated rectangles, box construction of the released calculate_iou, rows = y."""
    area = np.zeros(shape)
    for cx, cy, w, h, th in (g[:5], p[:5]):
        box = np.int0(cv2.boxPoints(((cx, cy), (w, h), -th)))
        rr, cc = polygon(box[:, 1], box[:, 0], shape)
        area[rr, cc] += 1
    union = np.sum(area > 0)
    return 0.0 if union <= 0 else np.sum(area == 2) / union


def per_sample(s):
    preds = np.asarray(s["pred5"], dtype=float)
    if len(preds) == 0:
        return dict.fromkeys((*NAMES, "released_fn"), (0, 0))
    g_ann = np.array(s["gt"], dtype=float, copy=True)
    g_20 = g_ann.copy()
    g_20[:, 3] = 20
    g_20[:, 2] = np.clip(g_20[:, 2], 0, 100)
    best = {k: [0.0, 0.0] for k in NAMES}
    for pi, p in enumerate(preds[:5]):
        for k in range(len(g_ann)):
            d = abs(p[4] - g_ann[k, 4])
            # rejected by the released test, hence by all variants
            if d > 30 and abs(p[4] + g_ann[k, 4]) > 30:
                continue
            periodic = min(d, 180 - d) <= 30
            i20 = ge.calculate_iou(p, g_20[k], angle_threshold=360)
            ian = ge.calculate_iou(p, g_ann[k], angle_threshold=360)
            a20 = iou_axes(p, g_20[k])
            aan = iou_axes(p, g_ann[k])
            for name, iou, ok in (
                ("released_metric", i20, True),
                ("angle_periodic", i20, periodic),
                ("gt_size", ian, True),
                ("both", ian, periodic),
                ("released_metric_axes", a20, True),
                ("angle_periodic_axes", a20, periodic),
                ("gt_size_axes", aan, True),
                ("both_axes", aan, periodic),
            ):
                if ok:
                    for slot, n in ((0, 1), (1, 5)):
                        if pi < n and iou > best[name][slot]:
                            best[name][slot] = iou
    out = {k: (int(v[0] > 0.25), int(v[1] > 0.25)) for k, v in best.items()}
    out["released_fn"] = (
        ge.calculate_jacquard_index(list(preds[:1]), np.array(s["gt"], dtype=float, copy=True)),
        ge.calculate_jacquard_index(list(preds[:5]), np.array(s["gt"], dtype=float, copy=True)),
    )
    return out


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as f:
        dump = pickle.load(f)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
        res = pool.map(per_sample, dump, chunksize=64)
    print(f"samples {len(dump)}, mean mask IoU {100 * np.mean([s['iou'] for s in dump]):.2f}")
    for name in ("released_fn", *NAMES):
        j1 = 100 * np.mean([r[name][0] for r in res])
        j5 = 100 * np.mean([r[name][1] for r in res])
        print(f"{name:20s} J@1 {j1:.2f}  J@5 {j5:.2f}")
