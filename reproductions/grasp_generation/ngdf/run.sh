#!/usr/bin/env bash
# NGDF (ICRA 2023): grasp level set benchmark on ACRONYM Bottle, Bowl and Mug.
#
# Runs the evaluation of the official implementation (facebookresearch/NGDF at 1687f92) with the
# released per-object weights on the grasp level set benchmark of the paper (Table I). For each
# object, 50 query poses within 0.5 m of the object are optimized for 3000 Adam steps on the
# learned grasp distance. Train set error is the control-point distance to the closest training
# grasp. Grasp success is the outcome of a PyBullet test with a free-floating Panda gripper and
# linear and rotational shaking (run_grasp of OMG-Planner). The command of the repository README:
#   bash scripts/eval/grasp_level_set/perobj.sh -p    (python ngdf/evaluate.py --eval_pybullet
#       --max_samples=50 --max_iter=3000 --save_images --ckpt_path=... per object)
# Learning rate 1e-3, the default of evaluate.py and the value of perobj.sh (paper, Sec. V-A: 1e-4).
#
# Stages (a stage first runs the stages above it; completed steps are skipped):
#   code     Clones facebookresearch/NGDF at 1687f92 with its submodules.
#   env      Creates the conda environment repro-ngdf: Python 3.7.12, torch 1.8.1+cu111, the pip
#            pins of ngdf_env.yml with numpy 1.21.6 (the pybullet 3.1.3 wheel requires numpy 1.20
#            or newer) and sentry-sdk<2 (for wandb 0.13.1), conda-forge assimp and pyassimp 4.1.4.
#            Installs the repository and its submodules in develop mode: acronym, ndf_robot,
#            theseus without CUDA extensions, differentiable-robot-model with its tags fetched,
#            OMG-Planner.
#   weights  Downloads the per-object models from Google Drive and multi_category_weights.pth of
#            NDF from Dropbox (URL of ndf_robot/scripts/download_demo_weights.sh), and verifies
#            their SHA-256.
#   data     Downloads acronym_perobj, acronym_multobj, object_rotations.csv and the OMG-Planner
#            data (floor, table and robot URDFs) from Google Drive to $GRASPPANDA_DATA/ngdf and
#            verifies their SHA-256.
#   eval     Runs ngdf/evaluate.py with the arguments of perobj.sh -p. Three compiled modules
#            that omg.core of OMG-Planner imports (the EGL renderer CppYCBRenderer, PyKDL, the
#            CUDA SDF loss) are replaced by import stubs that raise if used. The PyBullet grasp
#            test does not call them. Writes out/levelset_summary.json.
#   all      Runs every stage in order (default).
#
# Data (under $GRASPPANDA_DATA):
#   ngdf/    downloaded by the data stage: 4.2 GB of evaluation data and 0.6 GB of OMG-Planner
#            data. The data stage also links data/models in this folder to the weights under
#            GRASPPANDA_REPRO.
#
# Time (one RTX 3090):
#   eval     82 min for the three objects
#
# Options:
#   OBJS="Bottle Bowl Mug"   Objects to evaluate.
#   MAX_SAMPLES=50           Query poses per object.
#   MAX_ITER=3000            Optimization steps per query pose.
#
# Usage: bash run.sh [help|check|code|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init ngdf "$@"
NEEDS=("$DATA_ROOT/ngdf/data|evaluation data: the data stage downloads it")
case "$STAGE" in
  help | -h | --help | check | code | env | weights | data | eval | all) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

ENV=$(repro_env ngdf)
E=$(repro_env_prefix ngdf)
PY=$E/bin/python
PIP=$E/bin/pip
COMMIT=1687f925d34133c76d90195a51e2c8f87d1952d5
DS=$DATA_ROOT/ngdf
OBJS=${OBJS:-Bottle Bowl Mug}
MAX_SAMPLES=${MAX_SAMPLES:-50}
MAX_ITER=${MAX_ITER:-3000}
GDOWN=$E/bin/gdown
C=$WORK/code

# code
[ -d "$C/.git" ] || git clone https://github.com/facebookresearch/NGDF.git "$C"
git -C "$C" checkout -q "$COMMIT" && git -C "$C" submodule update --init --recursive
if [ "$STAGE" = code ]; then exit 0; fi

# env
if ! "$PY" -c "import torch, pytorch_lightning, theseus, acronym_tools, ndf_robot, differentiable_robot_model, pyassimp, pybullet" 2>/dev/null; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.7.12 pip scikit-sparse suitesparse eigen assimp=5.2
  "$PIP" install "setuptools<60" wheel gdown
  "$PIP" install torch==1.8.1+cu111 torchvision==0.9.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
  "$PIP" install gym==0.25.1 h5py==3.1.0 hydra-core==1.2.0 matplotlib==3.3.2 opencv-python==4.6.0.66 pandas==1.3.5 \
    Pillow==9.2.0 pybullet==3.1.3 pytorch-lightning==1.4.1 pytransform3d==1.14.0 pyyaml==6.0 tabulate==0.9.0 \
    torchmetrics==0.7.0 trimesh==3.13.5 wandb==0.13.1 "sentry-sdk<2" plotly lxml transforms3d easydict IPython scipy \
    omegaconf python-fcl shapely pyrender rtree networkx healpy configargparse kaleido tqdm "protobuf<4" \
    numdifftools mock pybind11 urdf_parser_py pyassimp==4.1.4 PyOpenGL==3.1.0 "numpy==1.21.6"
  (cd "$C" && "$PIP" install --no-deps -e . && "$PIP" install --no-deps -e ./acronym && "$PIP" install --no-deps -e ./ndf_robot)
  (cd "$C/theseus" && CUDA_VISIBLE_DEVICES="" "$PIP" install --no-deps -e .)
  (cd "$C/differentiable-robot-model" && {
    git remote get-url parent >/dev/null 2>&1 ||
      git remote add parent https://github.com/facebookresearch/differentiable-robot-model.git
  } && git fetch -q parent --tags &&
    "$PIP" install --no-deps -e .)
  (cd "$C/OMG-Planner" && "$PIP" install --no-deps -e .)
fi
if [ "$STAGE" = env ]; then exit 0; fi

# weights
W=$WORK/weights
[ -d "$W/models/objMug-archdeepsdf_partial100" ] || (mkdir -p "$W" && cd "$W" && "$GDOWN" -q --folder 1d4DjHp-YYIZMtESbLb9zYZavxQ14ny-2 -O models)
mkdir -p "$W/ndf"
[ -s "$W/ndf/multi_category_weights.pth" ] || curl -sSfL -o "$W/ndf/multi_category_weights.pth" "https://www.dropbox.com/s/hm4hty56ldu1wb5/multi_category_weights.pth?dl=1"
sha256sum -c --quiet <<EOF
8479a832051852231a07a80fd66ac782d4e155e113d67589367b1d0f44d3f9b0  $W/ndf/multi_category_weights.pth
fc350cb1e04ba399abbe7f0f2ba7f4eed3304d3bbfa06ef90b20f8135b9fdcd7  $W/models/objBottle-archdeepsdf_partial100/default_default_train-graspfields/5_5_3tbhr0ee/checkpoints/epoch=11-step=510732.ckpt
8232478681b839b859fc518df6364b5ace8a6e6fc866f9979c546b53e8cb8102  $W/models/objBowl-archdeepsdf_partial100/default_default_train-graspfields/7_7_3n5713s0/checkpoints/epoch=12-step=550822.ckpt
b4676792a9569c87e1fabdf53b455e12e5ceea6ae122809c7d7e3d60cd0e4dea  $W/models/objMug-archdeepsdf_partial100/default_default_train-graspfields/2_2_1rvf96ap/checkpoints/epoch=5-step=253729.ckpt
EOF
ln -sfn "$W/ndf" "$C/ndf_robot/src/ndf_robot/model_weights" # ${project_root}/ndf_robot/src/ndf_robot/model_weights
if [ "$STAGE" = weights ]; then exit 0; fi

# data
mkdir -p "$DS"
[ -s "$DS/data/acronym_perobj/grasp-dataset/dataset.hdf5" ] || (cd "$DS" && "$GDOWN" -q --folder 1h88_hjP5v6cGyEOpK-g2J24FMeXKn99P -O data)
[ -s "$DS/data/object_rotations.csv" ] || "$GDOWN" -q 1wC_dCpVYy3mVQmpFzcyPARWdDoUmsuHU -O "$DS/data/object_rotations.csv"
# SHA-256 of the evaluation data, verified once and recorded by a marker file
if [ ! -f "$DS/data/.sha256.ok" ]; then
  (cd "$DS" && sha256sum -c --quiet) <<EOF
8ee6009dd56da7395e0f2692a55b5e01e3f427d2e6224eb7ef13c8ce01c9ba02  data/acronym_perobj/grasp-dataset/dataset.hdf5
3fb3f5f1ab9035c4beb9693dee160e18ce3d2eb33e18b01bbe9c07607bac5318  data/acronym_perobj/shape-dataset/dataset.hdf5
9b71896fd25231f6ba86c1b2ea48483ba15953c6d738ea1849f8adff629f93f7  data/acronym_multobj/grasp-dataset/dataset.hdf5
0ff4da78366f2e08969c4b923210fc2e152e08b2b27cf56bfd54ec8f7a87a491  data/object_rotations.csv
EOF
  touch "$DS/data/.sha256.ok"
fi
if [ ! -d "$DS/omg/data/robots" ]; then
  mkdir -p "$DS/omg" && "$GDOWN" -q 1tHPAQ2aPdkp8cwtFP4gs4wdcP02jfGpH -O "$DS/omg/omg_data.zip"
  echo "e2808daa7ce809a85e6828652e978a3d7f2e80339b08409f472602f69c59775b  $DS/omg/omg_data.zip" | sha256sum -c --quiet
  (cd "$DS/omg" && "$PY" -c "import zipfile; zipfile.ZipFile('omg_data.zip').extractall('.')") && rm "$DS/omg/omg_data.zip"
fi
ln -sfn "$W/models" "$DS/data/models"
ln -sfn "$DS/data" "$C/data"
ln -sfn "$DS/omg/data" "$C/OMG-Planner/data"
if [ "$STAGE" = data ]; then exit 0; fi

# eval (perobj.sh -p)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cat >"$T/ngdf_stubs.py" <<'PY'
# Stand-ins for OMG-Planner's compiled parts that the grasp-only PyBullet test never calls: any use raises.
import sys, types
for name in ["CppYCBRenderer", "PyKDL", "layers", "layers.sdf_matching_loss"]:
    m = types.ModuleType(name)
    m.__getattr__ = lambda attr, _n=name: type(attr, (), {"__init__": lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError(f"{_n}.{attr} is a stub"))})
    sys.modules[name] = m
sys.modules["layers"].sdf_matching_loss = sys.modules["layers.sdf_matching_loss"]
PY
cat >"$T/evaluate_stubbed.py" <<'PY'
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ngdf_stubs  # noqa: F401
sys.argv = ["ngdf/evaluate.py"] + sys.argv[1:]; sys.path.insert(0, os.path.abspath("ngdf"))   # as `python ngdf/evaluate.py`
runpy.run_path("ngdf/evaluate.py", run_name="__main__")
PY
declare -A CKPT=(
  [Bottle]=objBottle-archdeepsdf_partial100/default_default_train-graspfields/5_5_3tbhr0ee/checkpoints/epoch=11-step=510732.ckpt
  [Bowl]=objBowl-archdeepsdf_partial100/default_default_train-graspfields/7_7_3n5713s0/checkpoints/epoch=12-step=550822.ckpt
  [Mug]=objMug-archdeepsdf_partial100/default_default_train-graspfields/2_2_1rvf96ap/checkpoints/epoch=5-step=253729.ckpt
)
mkdir -p "$WORK/out"
export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$C"
for o in $OBJS; do
  [ -f "$WORK/out/levelset_${o}_s${MAX_SAMPLES}_i${MAX_ITER}.done" ] && continue
  echo "Evaluating $o..."
  "$PY" "$T/evaluate_stubbed.py" --eval_pybullet --max_samples="$MAX_SAMPLES" --max_iter="$MAX_ITER" --save_images \
    --ckpt_path="data/models/${CKPT[$o]}" --data_path=data/acronym_perobj/grasp-dataset \
    --pc_data_path=data/acronym_perobj/shape-dataset --eval_objs="$o" 2>&1 | grep -v "^[0-9]*: " >"$WORK/out/levelset_${o}_s${MAX_SAMPLES}_i${MAX_ITER}.log"
  touch "$WORK/out/levelset_${o}_s${MAX_SAMPLES}_i${MAX_ITER}.done"
done
# shellcheck disable=SC2086  # $OBJS is a list of object names
"$PY" - "$W/models" "$WORK/out" "$MAX_SAMPLES" "$MAX_ITER" $OBJS <<'PY'
# collect the eval.hdf5 that evaluate.py writes under <model>/eval/<stamp>_<samples>_<iters>_.../ (newest per object)
import glob, json, os, sys, h5py, numpy as np
models, out, ns, ni, objs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
res = {}
for o in objs:
    fs = sorted(glob.glob(f"{models}/obj{o}-archdeepsdf_partial100/eval/*_{ns}_{ni}_thresh*/eval.hdf5"), key=os.path.getmtime)
    if not fs: continue
    h = h5py.File(fs[-1], "r"); g = h[list(h.keys())[0]]
    res[o] = {"file": fs[-1], "n": int(len(g["cp_dists"])), "train_set_error_m": float(np.mean(g["cp_dists"])),
              "train_set_error_std": float(np.std(g["cp_dists"])), "grasp_success": float(np.mean(g["successes"]))}
json.dump(res, open(f"{out}/levelset_summary.json", "w"), indent=1); print(json.dumps(res, indent=1))
PY
