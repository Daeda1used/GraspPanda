"""AP over the given scenes of a GraspNet-1Billion prediction folder, with the GraspPanda evaluator.

    python score_scenes.py DUMP CAMERA SCENE [SCENE ...]

``DUMP`` has the layout of graspnetAPI (``DUMP/scene_0100/realsense/0000.npy``: one ``(G, 17)``
array per frame) and contains every frame of the given scenes. Prints AP, AP0.8 and AP0.4 in
percent over all frames, as ``tools/compare_with_official.py`` does for a split, and the AP of
each scene. ``bash run.sh score-scenes`` runs the script with this repository on
``PYTHONPATH``. The script requires the dependencies of GraspPanda.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from grasppanda.registry import EVALUATORS
from grasppanda.structures import SampleKey

FRAMES = 256


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dump", help="prediction dump in the official layout")
    parser.add_argument("camera", choices=["realsense", "kinect"])
    parser.add_argument("scenes", nargs="+", type=int, help="scene ids, e.g. 100 101 102")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    keys = [
        SampleKey("graspnet1b", scene, args.camera, frame)
        for scene in args.scenes
        for frame in range(FRAMES)
    ]
    result = EVALUATORS.build({"type": "GraspNet1BEvaluator"}).evaluate(
        args.dump, keys, num_workers=args.workers
    )
    if not result.complete:
        raise SystemExit(
            f"{len(result.missing)} frames have no prediction, e.g. {result.missing[0]}"
        )
    table = np.stack([result.precision[key] for key in keys]).reshape(
        len(args.scenes), FRAMES, 50, 6
    )
    summary = {
        "dump": args.dump,
        "camera": args.camera,
        "scenes": args.scenes,
        "frames": len(keys),
        "AP": float(table.mean() * 100),
        "AP0.8": float(table[..., 3].mean() * 100),
        "AP0.4": float(table[..., 1].mean() * 100),
        "per_scene_AP": [float(ap) for ap in table.mean(axis=(1, 2, 3)) * 100],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
