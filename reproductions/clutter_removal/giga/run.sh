#!/usr/bin/env bash
# GIGA (RSS 2021): released weights on the GIGA clutter-removal protocol.
#
# Runs the official implementation at commit c7a98b4: packed and pile scenes in PyBullet, one fixed
# side view with dex depth noise, 100 rounds for each of seeds 0-4. ../vgn/run.sh and
# ../giga-aff/run.sh call this script with GIGA_TYPE=vgn and GIGA_TYPE=giga_aff, and
# ../giga-self/run.sh calls it with GIGA_SELF=1 for retrained weights. Finished steps are skipped
# when the script runs again.
#
# Stages (work folder: $GRASPPANDA_REPRO/giga):
#   env      Creates the conda environment repro-clutter-removal: Python 3.8, PyTorch 1.13.1
#            (CUDA 11.7), torch-scatter 2.1.0, PyG 2.2.0, pybullet 2.7.9, Open3D 0.12.0. The
#            scripts of edgegrasp, vn-edgegrasp, igd, vgn-pvgn, giga-self, giga-data and equigiga
#            call this stage.
#   code     Clones GIGA at c7a98b4 into code/ and builds the ConvONets extensions.
#   data     Downloads GIGA's data.zip (16 MB, object models and weights) from the Google Drive
#            link of GIGA issue #2 with gdown, verifies its SHA-256 and extracts it to
#            $GRASPPANDA_REPRO/_assets/giga-vgn.
#   weights  Copies data/models/<type>_{packed,pile}.pt to weights/ and verifies their SHA-256.
#   eval     Runs the command of the GIGA README on packed/test and pile/test, one process per scene
#            type and seed with --seeds <seed>: scripts/sim_grasp_multiple.py --num-view 1
#            --sideview --add-noise dex --force --best --num-rounds 100. Writes the result, log and
#            CSV files of each seed to out/<scene>/ and the mean and population standard deviation
#            over the seeds to out/summary.json.
#
# Data: none. The data stage downloads all files.
# Time: 24 min for the eval stage with JOBS=3 on one RTX 3090. Each job uses one CPU thread.
# GPU memory: 0.9 GB per evaluation job.
#
# Options:
#   JOBS=3                 evaluation jobs in parallel
#   SCENES="packed pile"   scene types
#   GIGA_TYPE=giga         model type: giga, vgn or giga_aff. The work folder is
#                          $GRASPPANDA_REPRO/giga, vgn or giga-aff.
#   GIGA_ID=<name>         name of the work folder under $GRASPPANDA_REPRO
#
# Usage: bash run.sh [help|check|env|code|data|weights|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init "${GIGA_ID:-$(echo "${GIGA_TYPE:-giga}" | tr _ -)}" "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | weights | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages

TYPE=${GIGA_TYPE:-giga}
JOBS=${JOBS:-3}
SCENES=${SCENES:-packed pile}
ASSETS=$(dirname "$WORK")/_assets/giga-vgn
COMMIT=c7a98b481d6f1b12f4b262e206659bc53348984f
DATA_ID=13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD   # GIGA issue #2: data.zip with data/urdfs and data/models
DATA_SHA=b4bb801df0616818b82b778d54959eab728d21003007be9ff5192b951571d247
declare -A WSHA=(
  [giga_packed]=e0f86e3b01dbbde682aa56b3ae605991e58d6d0e0e78380aded6b6c13b3fbc67
  [giga_pile]=dbca164667336de89f85f08335008fd6d7099af18dc14714d0989ec4bc054fdb
  [giga_aff_packed]=5f1a2d56f76ae867b48c342f840eeddb7e601205df1c93b82bbd1853d09ea3fd
  [giga_aff_pile]=856aac639447c8e7b871f85e82293405639081694ec3853d7b5d3b9bf783c0e0
  [vgn_packed]=c9d8f6d4b1afdab912b3299ddae14a4bc1c7daecb0b6e81a21f70bdcb36d218d
  [vgn_pile]=c623ea8418d1f853de83ccf26e9faed58b3ab2870ea5e72d6de49466bc17c3a1
)
E=$(repro_env_prefix clutter-removal)
PY=$E/bin/python

# 1. env -----------------------------------------------------------------------------------------
if repro_stage env && [ ! -x "$PY" ]; then
  conda create -y -p "$E" -c conda-forge --override-channels python=3.8 pip setuptools=59 wheel
  "$PY" -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --index-url https://download.pytorch.org/whl/cu117
  "$PY" -m pip install torch-scatter==2.1.0 torch-sparse==0.6.17 torch-cluster==1.6.1 \
    -f https://data.pyg.org/whl/torch-1.13.0+cu117.html
  # open3d 0.12.0 requires the PyPI stub "sklearn", which refuses to install without this variable
  SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True "$PY" -m pip install numpy==1.23.5 \
    scipy==1.10.1 pandas==2.0.3 matplotlib==3.7.5 open3d==0.12.0 catkin-pkg==1.1.1 pybullet==2.7.9 \
    pytorch-ignite==0.5.2 tensorboard==2.14.0 tqdm==4.70.1 trimesh==4.12.2 urdfpy==0.0.22 \
    networkx==2.2 Cython==3.2.9 scikit-image==0.19.3 scikit-learn==1.3.2 pykdtree==1.3.7.post0 \
    torch_geometric==2.2.0 diffusers==0.29.2 huggingface_hub==0.25.2 einops==0.8.1 \
    opencv-python-headless==4.10.0.84 ninja==1.13.2 termcolor==2.4.0 gdown==5.2.2
fi

# 2. code ----------------------------------------------------------------------------------------
if repro_stage code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/UT-Austin-RPL/GIGA.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if [ ! -e "$WORK/code/src/vgn/ConvONets/utils/libmcubes/mcubes.cpython-38-x86_64-linux-gnu.so" ]; then
    (cd "$WORK/code" && "$PY" scripts/convonet_setup.py build_ext --inplace)
  fi
fi

# 3. data ----------------------------------------------------------------------------------------
if repro_stage data; then
  mkdir -p "$ASSETS"
  if [ ! -f "$ASSETS/giga_drive_data.zip" ]; then
    "$(dirname "$PY")/gdown" "$DATA_ID" -O "$ASSETS/giga_drive_data.zip"
  fi
  repro_sha256 "$ASSETS/giga_drive_data.zip" "$DATA_SHA"
  if [ ! -d "$ASSETS/giga_data/data/urdfs" ]; then
    mkdir -p "$ASSETS/giga_data" && (cd "$ASSETS/giga_data" && unzip -q ../giga_drive_data.zip)
  fi
fi

# 4. weights -------------------------------------------------------------------------------------
if repro_stage weights; then
  mkdir -p "$WORK/weights"
  for scene in $SCENES; do
    w=${TYPE}_$scene
    if [ "${GIGA_SELF:-0}" = 1 ]; then   # ../giga-self/run.sh links the retrained weights
      [ -f "$WORK/weights/$w.pt" ] || { echo "missing retrained weights $WORK/weights/$w.pt" >&2; exit 1; }
      continue
    fi
    [ -f "$WORK/weights/$w.pt" ] || cp "$ASSETS/giga_data/data/models/$w.pt" "$WORK/weights/"
    repro_sha256 "$WORK/weights/$w.pt" "${WSHA[$w]}"
  done
fi

# 5. eval ----------------------------------------------------------------------------------------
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
      --model "$WORK/weights/${TYPE}_$scene.pt" --type "$TYPE" --seeds "$seed" \
      --result-path "$d/seed$seed.json.tmp" --logdir "$d/seed$seed" --silence >"$d/seed$seed.log" 2>&1
    rm -rf "$d/seed$seed"/*/scenes "$d/seed$seed"/*/meshes   # per-grasp TSDF and mesh files, about 70 MB per job
    mv "$d/seed$seed.json.tmp" "$d/seed$seed.json"
  }
  export -f one
  export WORK PY TYPE
  start=$(date +%s)
  for scene in $SCENES; do for seed in 0 1 2 3 4; do echo "$scene $seed"; done; done |
    xargs -r -P "$JOBS" -L 1 bash -c 'one $0 $1'

  "$PY" - "$WORK/out" "$TYPE" "$(($(date +%s) - start))" <<'PY'
import json, sys, numpy as np, pathlib
out, typ, secs = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
res = {"type": typ, "protocol": "GIGA protocol: 1 side view, dex noise, 100 rounds for each of seeds 0-4, --best --force",
       "wall_seconds_this_call": secs}
for scene in ["packed", "pile"]:
    if not all((out / scene / f"seed{s}.json").exists() for s in range(5)): continue
    runs = [json.load(open(out / scene / f"seed{s}.json")) for s in range(5)]
    g = [r["gsr"]["val"][0] for r in runs]; d = [r["dr"]["val"][0] for r in runs]
    res[scene] = {"gsr_mean": np.mean(g), "gsr_std": np.std(g), "dr_mean": np.mean(d), "dr_std": np.std(d),
                  "gsr_per_seed": g, "dr_per_seed": d}
f = lambda r: (f"{r['gsr_mean']:.1f}/{r['dr_mean']:.1f}", f"{r['gsr_mean']:.1f}±{r['gsr_std']:.1f}/{r['dr_mean']:.1f}±{r['dr_std']:.1f}")
p, q = (f(res[k]) if k in res else ("—", "—") for k in ("packed", "pile"))
res["line"] = f"{p[0]} · {q[0]}"
res["line_std"] = f"{p[1]} · {q[1]}"
json.dump(res, open(out / "summary.json", "w"), indent=1)
print(res["line"]); print(res["line_std"])
PY
fi
