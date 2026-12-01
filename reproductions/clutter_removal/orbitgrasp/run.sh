#!/usr/bin/env bash
# OrbitGrasp (CoRL 2024): released single-view weights on the single-view test of OrbitGrasp.
#
# Runs scripts/test_grasp_single.py of the official implementation at commit 42ddb02: packed and
# pile scenes in PyBullet, one random view per grasp attempt, point noise 0.0005, 5 objects, 100
# rounds for each of 5 runs (seeds 12345-12349). The camera has r in [1.5, 2] x workspace size,
# theta in [pi/4, pi/2.4] and a focal length of 450 px. Finished steps are skipped when the
# script runs again.
#
# Stages (work folder: $GRASPPANDA_REPRO/orbitgrasp):
#   env   Creates the conda environment repro-orbit with the packages of conda_environment.yaml:
#         Python 3.10, numpy 2.1.3, Open3D 0.18.0 (conda-forge), PyTorch 2.5.0 (CUDA 12.4),
#         torch-scatter 2.1.2, torch-cluster 1.6.3, PyG 2.6.1, e3nn 0.5.5 (yaml: 0.5.4), pybullet
#         2.7.9 built with --no-build-isolation for NumPy support, segment-anything 1.0,
#         transforms3d 0.4.2, pandas, matplotlib, seaborn, opencv.
#   code  Clones OrbitGrasp at 42ddb02 into code/ and applies ./code.patch:
#           - scripts/se3_grasp_bce.py: ORBIT_CHUNK=k runs the network on k local point clouds
#             per forward pass. If unset, all point clouds of an attempt are passed at once.
#           - scripts/test_grasp_single.py: ORBIT_SCENE, ORBIT_RUNS and ORBIT_ROUNDS override
#             single_config.yaml, ORBIT_RUN_IDS selects runs (seed 12345 + run), ORBIT_RESULT
#             writes the grasp success rate and the declutter rate of each run as JSON.
#           - scripts/test_grasp_single.py: a pile observation counts as a skip if none of its
#             grasp candidates passes the finger-height check, as for packed scenes.
#         Downloads models/equiformer_v2/Jd.pt, the Wigner-J table of EquiformerV2, from
#         atomicarchitects/equiformer_v2 at 8fe8cba and verifies its SHA-256. Verifies the
#         SHA-256 of the released weights scripts/output/store/single/orbitgrasp-ckpt-15-0.2923.pt.
#         The repository contains the weights and the object models (simulator/data_robot/urdfs).
#   eval  Runs the test script with ORBIT_CHUNK=1, one process per scene type and run. Writes
#         out/<scene>/run<k>.json and .log, and the mean and population standard deviation over
#         the 5 runs to out/summary.json.
#
# Data: none. The repository contains the weights and the object models.
# Time: 4.8 h for the 5 packed runs with JOBS=2 on one RTX 3090, 1.3 h per pile run.
# GPU memory: 5.1 GB per evaluation process.
#
# Options:
#   JOBS=2                 runs in parallel
#   SCENES="packed pile"   scene types
#
# Usage: bash run.sh [help|check|env|code|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init orbitgrasp "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages

JOBS=${JOBS:-2}
SCENES=${SCENES:-packed pile}
COMMIT=42ddb02c11345e9567ca5c947d79019b3ecaefc2
JD_COMMIT=8fe8cbaf8f3c27865b6e28c21db7867e75a107f7   # atomicarchitects/equiformer_v2
JD_URL=https://raw.githubusercontent.com/atomicarchitects/equiformer_v2/$JD_COMMIT/nets/equiformer_v2/Jd.pt
JD_SHA=b4059c45be246dcb6c49c545670b65c56550eb0c2e7a9c92b4b50a92d370dbe2
W_SHA=4a274d12ea4fdbe96dc93e9cfa21aedf260ca1b409eff34d769132554df93675
E=$(repro_env_prefix orbit)
PY=$E/bin/python

# 1. env
if repro_stage env; then
  if [ ! -x "$PY" ]; then
    conda create -y -p "$E" -c conda-forge --override-channels python=3.10 \
      open3d=0.18.0 numpy=2.1.3
    "$PY" -m pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
    "$PY" -m pip install torch-scatter==2.1.2 torch-cluster==1.6.3 \
      -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
    "$PY" -m pip install torch-geometric==2.6.1 e3nn==0.5.5 opt-einsum==3.4.0 opt-einsum-fx==0.1.4 \
      psutil==6.1.0 opencv-python-headless==4.10.0.84 fsspec==2024.10.0 pyyaml tqdm scipy trimesh \
      segment-anything==1.0 transforms3d==0.4.2 pandas==2.2.3 matplotlib==3.9.2 seaborn \
      pillow==10.4.0
    "$PY" -m pip install --no-build-isolation --no-deps pybullet==2.7.9
  fi
  if ! "$PY" -c "import pybullet; assert pybullet.isNumpyEnabled()" 2>/dev/null; then
    "$PY" -m pip install --no-build-isolation --no-cache-dir --force-reinstall --no-deps pybullet==2.7.9
  fi
fi

# 2. code
if repro_stage code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/BoceHu/orbitgrasp.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if git -C "$WORK/code" diff --quiet -- scripts/se3_grasp_bce.py scripts/test_grasp_single.py; then
    git -C "$WORK/code" apply "$HERE/code.patch"
  fi
  repro_fetch "$JD_URL" "$WORK/code/models/equiformer_v2/Jd.pt" "$JD_SHA"
  repro_sha256 "$WORK/code/scripts/output/store/single/orbitgrasp-ckpt-15-0.2923.pt" "$W_SHA"
fi

# 3. eval
if repro_stage eval; then
  mkdir -p "$WORK/out"
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 ORBIT_CHUNK=1
  one() {  # scene run
    set -euo pipefail   # bash -c does not inherit -e: a failed run must not be marked done
    local scene=$1 run=$2 d=$WORK/out/$1
    [ -f "$d/run$run.json" ] && return 0
    mkdir -p "$d"
    cd "$WORK/code"
    ORBIT_SCENE=$scene ORBIT_RUN_IDS=$run ORBIT_RESULT="$d/run$run.json.tmp" \
      "$PY" scripts/test_grasp_single.py >"$d/run$run.log" 2>&1
    mv "$d/run$run.json.tmp" "$d/run$run.json"
  }
  export -f one
  export WORK PY
  start=$(date +%s)
  for scene in $SCENES; do for run in 0 1 2 3 4; do echo "$scene $run"; done; done |
    xargs -r -P "$JOBS" -L 1 bash -c 'one $0 $1'

  # 4. summary
  "$PY" - "$WORK/out" "$(($(date +%s) - start))" <<'PY'
import json, sys, numpy as np, pathlib
out, secs = pathlib.Path(sys.argv[1]), int(sys.argv[2])
res = {"protocol": "OrbitGrasp single-view test script: random view, point noise 0.0005, 100 rounds for each of 5 runs (seeds 12345-12349), ORBIT_CHUNK=1",
       "wall_seconds_this_call": secs}
for scene in ["packed", "pile"]:
    f = [out / scene / f"run{k}.json" for k in range(5)]
    if not all(p.exists() for p in f): continue
    runs = [json.load(open(p))["runs"][0] for p in f]
    g = [r[0] for r in runs]; d = [r[1] for r in runs]
    res[scene] = {"gsr_mean": float(np.mean(g)), "gsr_std": float(np.std(g)), "dr_mean": float(np.mean(d)), "dr_std": float(np.std(d)),
                  "gsr_per_run": g, "dr_per_run": d}
if "packed" in res and "pile" in res:
    p, q = res["packed"], res["pile"]
    res["line"] = f"{p['gsr_mean']:.1f}/{p['dr_mean']:.1f} · {q['gsr_mean']:.1f}/{q['dr_mean']:.1f}"
    res["line_std"] = (f"{p['gsr_mean']:.1f}±{p['gsr_std']:.1f}/{p['dr_mean']:.1f}±{p['dr_std']:.1f} · "
                       f"{q['gsr_mean']:.1f}±{q['gsr_std']:.1f}/{q['dr_mean']:.1f}±{q['dr_std']:.1f}")
json.dump(res, open(out / "summary.json", "w"), indent=1)
print(res.get("line", res))
PY
fi
