"""Copy PointNetGPD predictions without the grasps whose rotation matrix is not orthonormal.

estimate_darboux_frame (grasptoolbox/grasp_sampling/gen_grasp_cloud.py) takes the real part of
np.linalg.eig on the 3x3 normal-covariance matrix. For degenerate neighborhoods the eigenvectors
are complex, and the second and third rotation columns are shorter than 1. The approach column
has unit length.

graspnetAPI 1.2.11 (utils/dexnet/grasping/grasp.py, ParallelJawPtGrasp3D.configuration_from_params)
raises "Illegal grasp axis. Must be norm one" when |norm(closing axis) - 1| > 1e-5. The GraspPanda
evaluator applies the same tolerance. This script removes those grasps and changes nothing else.
The source folder is not modified.

Usage: python unit_axes.py SRC_DUMP DST_DUMP [--tol 1e-5]  -> DST_DUMP/unit_axes.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--tol", type=float, default=1e-5)
a = p.parse_args()
src, dst = Path(a.src), Path(a.dst)

frames = sorted(src.glob("scene_*/*/[0-9][0-9][0-9][0-9].npy"))
total = dropped = dropped_1e4 = 0
per_frame = {}
worst = 0.0
for f in frames:
    g = np.load(f)
    keep = np.ones(len(g), bool)
    if len(g):
        dev = np.abs(np.linalg.norm(g[:, 4:13].reshape(-1, 3, 3), axis=1) - 1).max(axis=1)
        keep = dev <= a.tol
        dropped_1e4 += int((dev > 1e-4).sum())
        if (~keep).any():
            worst = max(worst, float(dev.max()))
    out = dst / f.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, g[keep])
    total += len(g)
    if (~keep).any():
        dropped += int((~keep).sum())
        per_frame[str(f.relative_to(src))] = int((~keep).sum())

summary = {
    "source": str(src.name),
    "frames": len(frames),
    "grasps": total,
    "tolerance": a.tol,
    "dropped": dropped,
    "dropped_fraction": dropped / max(total, 1),
    "dropped_above_1e-4": dropped_1e4,
    "frames_with_drops": len(per_frame),
    "worst_deviation": worst,
    "per_frame": per_frame,
}
(dst / "unit_axes.json").write_text(json.dumps(summary, indent=1))
print({k: v for k, v in summary.items() if k != "per_frame"})
