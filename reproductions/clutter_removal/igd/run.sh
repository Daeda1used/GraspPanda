#!/usr/bin/env bash
# IGD (CoRL 2024): released weights on the GIGA clutter-removal protocol.
#
# Runs the official implementation of Implicit Grasp Diffusion at commit 4495e02: packed and pile
# scenes in PyBullet, one fixed side view with dex depth noise, 100 rounds for each of seeds 0-4,
# one sampling round per grasp. Finished steps are skipped when the script runs again.
#
# Stages (work folder: $GRASPPANDA_REPRO/igd):
#   env   Runs ../giga/run.sh env, which creates the conda environment repro-clutter-removal:
#         Python 3.8, PyTorch 1.13.1 with CUDA 11.7, diffusers 0.29.2, einops 0.8.1.
#   code  Clones Implicit-Grasp-Diffusion at 4495e02 into code/, applies ./code.patch and builds
#         the ConvONets extensions. The patch makes the ROS imports optional: rospy in
#         scripts/sim_grasp_multiple.py and igd.vis in src/igd/detection.py. --type igd uses
#         neither.
#   data  Downloads GIGA's data.zip (object models, the file of ../giga/run.sh) and the weights
#         IGD_packed.pt and IGD_pile.pt from the Google Drive links of the IGD README with gdown
#         and verifies their SHA-256.
#   eval  Runs the command of the IGD README on packed/test and pile/test, one process per scene
#         type and seed: scripts/sim_grasp_multiple.py --num-view 1 --sideview --add-noise dex
#         --force --best --num-rounds 100 --type igd. Writes the result, log and CSV files of each
#         seed to out/<scene>/ and the mean and population standard deviation over the seeds to
#         out/summary.json.
#
# Data: none. The data stage downloads all files.
# Time: 1.8 h for the eval stage with JOBS=1 on one RTX 3090.
# GPU memory: 2.9 GB per evaluation job.
#
# Options:
#   JOBS=1   evaluation jobs in parallel
#
# Usage: bash run.sh [help|check|env|code|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init igd "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages

JOBS=${JOBS:-1}   # 2.9 GB of GPU memory per job
COMMIT=4495e02e82cab4d4fb26badc98d85423e27f64bb
declare -A WID=([packed]=1kdukKdpIa4_r06l-DUJxuUn_w14eneTs [pile]=1utAwzIDBO_awws9h0I-DYw330Y4D-kHu)
declare -A WSHA=([packed]=005dcfaa86807db3bb23a0f2aeedbed87f8cb2771c0e3282c4f6c3d2448b0169
  [pile]=2ec2f36e41136d20a30c013ad04c6f5ab992a54f73413875527c6e19c6d624c2)
ASSETS=$(dirname "$WORK")/_assets/giga-vgn
PY=$(repro_env_prefix clutter-removal)/bin/python

# 1. env
if repro_stage env; then bash "$HERE/../giga/run.sh" env; fi

# 2. code
if repro_stage code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/mousecpn/Implicit-Grasp-Diffusion.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if git -C "$WORK/code" diff --quiet -- scripts/sim_grasp_multiple.py src/igd/detection.py; then
    git -C "$WORK/code" apply "$HERE/code.patch"
  fi
  if [ ! -e "$WORK/code/src/igd/ConvONets/utils/libmcubes/mcubes.cpython-38-x86_64-linux-gnu.so" ]; then
    (cd "$WORK/code" && "$PY" scripts/convonet_setup.py build_ext --inplace)
  fi
fi

# 3. data and weights
if repro_stage data; then
  if [ ! -d "$ASSETS/giga_data/data/urdfs" ]; then   # same data.zip and sha256 as ../giga/run.sh
    mkdir -p "$ASSETS/giga_data"
    if [ ! -f "$ASSETS/giga_drive_data.zip" ]; then
      "$(dirname "$PY")/gdown" 13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD -O "$ASSETS/giga_drive_data.zip"
    fi
    repro_sha256 "$ASSETS/giga_drive_data.zip" b4bb801df0616818b82b778d54959eab728d21003007be9ff5192b951571d247
    (cd "$ASSETS/giga_data" && unzip -q ../giga_drive_data.zip)
  fi
  mkdir -p "$WORK/weights"
  for scene in packed pile; do
    f=$WORK/weights/IGD_$scene.pt
    [ -f "$f" ] || "$(dirname "$PY")/gdown" "${WID[$scene]}" -O "$f"
    repro_sha256 "$f" "${WSHA[$scene]}"
  done
fi

# 4. eval
if repro_stage eval; then
  mkdir -p "$WORK/out" "$WORK/code/data"
  ln -sfn "$ASSETS/giga_data/data/urdfs" "$WORK/code/data/urdfs"
  export PYTHONPATH=$WORK/code/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  one() {  # scene seed
    set -euo pipefail   # bash -c does not inherit -e: a failed run must not be marked done
    local scene=$1 seed=$2 d=$WORK/out/$1
    [ -f "$d/seed$seed.json" ] && return 0
    mkdir -p "$d"
    cd "$WORK/code"
    "$PY" scripts/sim_grasp_multiple.py --num-view 1 --object-set "$scene/test" \
      --scene "$scene" --num-rounds 100 --sideview --add-noise dex --force --best \
      --model "$WORK/weights/IGD_$scene.pt" --type igd --seeds "$seed" \
      --result-path "$d/seed$seed.json.tmp" --logdir "$d/seed$seed" --silence >"$d/seed$seed.log" 2>&1
    rm -rf "$d/seed$seed"/*/scenes "$d/seed$seed"/*/meshes
    mv "$d/seed$seed.json.tmp" "$d/seed$seed.json"
  }
  export -f one
  export WORK PY
  start=$(date +%s)
  for scene in packed pile; do for seed in 0 1 2 3 4; do echo "$scene $seed"; done; done |
    xargs -r -P "$JOBS" -L 1 bash -c 'one $0 $1'

  # 5. summary
  "$PY" - "$WORK/out" "$(($(date +%s) - start))" <<'PY'
import json, sys, numpy as np, pathlib
out, secs = pathlib.Path(sys.argv[1]), int(sys.argv[2])
res = {"type": "igd", "protocol": "GIGA protocol: 1 side view, dex noise, 100 rounds for each of seeds 0-4, --best --force",
       "wall_seconds_this_call": secs}
for scene in ["packed", "pile"]:
    runs = [json.load(open(out / scene / f"seed{s}.json")) for s in range(5)]
    g = [r["gsr"]["val"][0] for r in runs]; d = [r["dr"]["val"][0] for r in runs]
    res[scene] = {"gsr_mean": np.mean(g), "gsr_std": np.std(g), "dr_mean": np.mean(d), "dr_std": np.std(d),
                  "gsr_per_seed": g, "dr_per_seed": d}
p, q = res["packed"], res["pile"]
res["line"] = f"{p['gsr_mean']:.1f}/{p['dr_mean']:.1f} · {q['gsr_mean']:.1f}/{q['dr_mean']:.1f}"
res["line_std"] = (f"{p['gsr_mean']:.1f}±{p['gsr_std']:.1f}/{p['dr_mean']:.1f}±{p['dr_std']:.1f} · "
                   f"{q['gsr_mean']:.1f}±{q['gsr_std']:.1f}/{q['dr_mean']:.1f}±{q['dr_std']:.1f}")
json.dump(res, open(out / "summary.json", "w"), indent=1)
print(res["line"]); print(res["line_std"])
PY
fi
