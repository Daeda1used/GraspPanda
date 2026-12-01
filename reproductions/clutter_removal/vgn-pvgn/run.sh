#!/usr/bin/env bash
# VGN (CoRL 2020): released weights on the VGN clutter-removal protocol.
#
# Runs scripts/sim_grasp.py of the official implementation at commit d7af062 with vgn_conv.pth:
# packed and pile scenes with 5 objects in PyBullet, a TSDF fused from 6 views on a circle, no
# depth noise, a random grasp among those above the quality threshold, 200 rounds. Finished steps
# are skipped when the script runs again.
#
# Stages (work folder: $GRASPPANDA_REPRO/vgn-pvgn):
#   env   Runs ../giga/run.sh env, which creates the conda environment repro-clutter-removal:
#         Python 3.8, PyTorch 1.13.1 with CUDA 11.7, pybullet 2.7.9, Open3D 0.12.0.
#   code  Clones ethz-asl/vgn at d7af062 into code/ and applies ./code.patch. The patch makes the
#         import of vgn.vis optional. vgn.vis requires ROS and is used only with --rviz.
#   data  Downloads the data folder of the VGN README (6.5 MB, object models and
#         data/models/vgn_conv.pth) from Google Drive with gdown, verifies its SHA-256 and
#         extracts it to $GRASPPANDA_REPRO/_assets/giga-vgn/vgn_data. Copies the weights to
#         weights/ and verifies their SHA-256.
#   eval  Runs scripts/sim_grasp.py --model vgn_conv.pth --scene {packed,pile} --object-set
#         {packed,pile}/test --num-rounds 200, one process per scene type. Defaults of the
#         script: 5 objects, seed 42, 6 views, quality threshold 0.90 (vgn.detection.select).
#         Writes out/summary.json with the success rate and the percent cleared, computed from
#         rounds.csv and grasps.csv by vgn.experiments.clutter_removal.Data.
#
# Data: none. The data stage downloads all files.
# Time: 34 min for the eval stage (packed then pile, JOBS=1) on one RTX 3090.
# GPU memory: 0.8 GB per evaluation process.
#
# Options:
#   JOBS=1   scene types in parallel
#
# Usage: bash run.sh [help|check|env|code|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init vgn-pvgn "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages

COMMIT=d7af0622433f52ae88ebe81533f12b46b33e951a
DATA_ID=1MysYHve3ooWiLq12b58Nm8FWiFBMH-bJ
DATA_SHA=00645654bebeddd82d6309c52e4808a09577c0e56bf64cc72a76a9fc24578029
W_SHA=ba3391d0805e9c9b178cd18106866313cee808ff2b654f689663e92a814cec4b
ASSETS=$(dirname "$WORK")/_assets/giga-vgn
PY=$(repro_env_prefix clutter-removal)/bin/python

if repro_stage env; then bash "$HERE/../giga/run.sh" env; fi

if repro_stage code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/ethz-asl/vgn.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if git -C "$WORK/code" diff --quiet -- src/vgn/detection.py src/vgn/experiments/clutter_removal.py; then
    git -C "$WORK/code" apply "$HERE/code.patch"
  fi
fi

if repro_stage data; then
  mkdir -p "$ASSETS" "$WORK/weights"
  if [ ! -f "$ASSETS/vgn_drive_data.zip" ]; then
    "$(dirname "$PY")/gdown" "$DATA_ID" -O "$ASSETS/vgn_drive_data.zip"
  fi
  repro_sha256 "$ASSETS/vgn_drive_data.zip" "$DATA_SHA"
  if [ ! -d "$ASSETS/vgn_data/data/urdfs" ]; then
    mkdir -p "$ASSETS/vgn_data" && (cd "$ASSETS/vgn_data" && unzip -q ../vgn_drive_data.zip)
  fi
  [ -f "$WORK/weights/vgn_conv.pth" ] || cp "$ASSETS/vgn_data/data/models/vgn_conv.pth" "$WORK/weights/"
  repro_sha256 "$WORK/weights/vgn_conv.pth" "$W_SHA"
fi

if repro_stage eval; then
  mkdir -p "$WORK/out" "$WORK/code/data"
  ln -sfn "$ASSETS/vgn_data/data/urdfs" "$WORK/code/data/urdfs"
  export PYTHONPATH=$WORK/code/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  one() {  # scene
    set -euo pipefail   # bash -c does not inherit -e: a failed run must not be marked done
    local scene=$1 d=$WORK/out/$1
    [ -f "$d.done" ] && return 0
    rm -rf "$d"
    mkdir -p "$d"
    cd "$WORK/code"
    "$PY" scripts/sim_grasp.py --model "$WORK/weights/vgn_conv.pth" --scene "$scene" \
      --object-set "$scene/test" --num-rounds 200 --logdir "$d" >"$d.log" 2>&1
    rm -rf "$d"/*/scenes   # per-grasp TSDF files; rounds.csv and grasps.csv are kept
    touch "$d.done"
  }
  export -f one
  export WORK PY
  start=$(date +%s)
  printf "packed\npile\n" | xargs -P "${JOBS:-1}" -L 1 bash -c 'one $0'

  "$PY" - "$WORK/out" "$(($(date +%s) - start))" <<'PY'
import json, sys, pathlib
out, secs = pathlib.Path(sys.argv[1]), int(sys.argv[2])
from vgn.experiments.clutter_removal import Data
res = {"protocol": "VGN protocol: 6 views fused, no noise, threshold 0.90 and random pick, 5 objects, 200 rounds, seed 42",
       "wall_seconds_this_call": secs}
for scene in ["packed", "pile"]:
    (logdir,) = [p for p in (out / scene).iterdir() if p.is_dir()]
    d = Data(logdir)
    res[scene] = {"rounds": d.num_rounds(), "grasps": d.num_grasps(), "success_rate": d.success_rate(),
                  "percent_cleared": d.percent_cleared(), "planning_time_s": d.avg_planning_time(),
                  "logdir": str(logdir)}
p, q = res["packed"], res["pile"]
res["line"] = f"{p['success_rate']:.1f}/{p['percent_cleared']:.1f} · {q['success_rate']:.1f}/{q['percent_cleared']:.1f}"
json.dump(res, open(out / "summary.json", "w"), indent=1)
print(res["line"])
PY
fi
