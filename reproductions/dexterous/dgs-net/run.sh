#!/usr/bin/env bash
# DGS-Net (T-ASE 2026): inference with the released weights
#
# Runs the inference script of the official implementation (4taotao8/DGS-Net at 14b497c, no patch) with
# the released weights (checkpoints/dgs_net_best.pth, Git LFS) on the README example and on the views of
# one validation scene of the DGS-Net dataset. The closed-loop evaluation of paper Table IV is not part
# of the script. Its evaluation script and its 240 test scenes are not released.
#
# Stages:
#   env    Uses the conda environment of ../../grasp_generation/graspgen (python 3.10, torch 2.1.0+cu121,
#          spconv-cu120, torch-scatter, flash-attn 2.7.2.post1, open3d 0.18, pybullet 3.2.7). Runs the
#          env stage of that script if a required package is missing.
#   infer  Clones the code and downloads the weights (SHA-256 verified). Runs
#          `python infer_rgbd.py --visualize-count 0` on the RGB-D example of the repository (README
#          section 2). Fetches validation scene SCENE from scenes.zip of the dataset by HTTP range
#          requests and runs infer_rgbd.predict() on its first VIEWS views (validation_scene.py).
#          The validation scenes are 200-239 (README, test_range in config.yaml).
#
# Data: none to download manually. infer fetches one scene of
#   https://huggingface.co/datasets/4taotao8/DGS-Net into $GRASPPANDA_DATA/dgs-net/scenes (196 MB for
#   scene 200; the archive is 20.5 GB).
# Environment: the env stage of ../../grasp_generation/graspgen builds its extensions with the CUDA 12
#   toolkit in CUDA_HOME (default /usr/local/cuda-12.1) and g++ 12 or older (/usr/bin/g++, or CXX).
# Time (one RTX 3090): 6 min for the example and the 256 views of scene 200 (1.16 s per view, model
#   loading included).
# GPU memory: 1.7 GB (1,668 MiB allocated by PyTorch).
#
# Options:
#   SCENE=200   validation scene of infer
#   VIEWS=256   number of views of the scene, starting at view 0
#
# Usage: bash run.sh [help|check|env|infer|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init dgs-net "$@"
COMMIT=14b497ca7b28fd39d2100e986f3c3531d88099d2
GG=$HERE/../../grasp_generation/graspgen/run.sh # creates the shared environment
SCENE=${SCENE:-200}
VIEWS=${VIEWS:-256}
DS=$DATA_ROOT/dgs-net
NEEDS=(
  "$GG|run.sh of GraspGen in this repository, which creates the environment"
  "${CUDA_HOME:-/usr/local/cuda-12.1}/bin/nvcc|CUDA 12 toolkit for the env stage of GraspGen (CUDA_HOME, default /usr/local/cuda-12.1)"
)
case "$STAGE" in
  help | -h | --help | check | all | env | infer) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
repro_common_stages

E=$(repro_env_prefix graspgen)
PY=$E/bin/python
"$PY" -c "import spconv.pytorch, torch_scatter, flash_attn, open3d, timm, addict" 2>/dev/null || bash "$GG" env
if [ "$STAGE" = env ]; then exit 0; fi

[ -d "$WORK/code/.git" ] || git clone https://github.com/4taotao8/DGS-Net.git "$WORK/code"
git -C "$WORK/code" checkout -q "$COMMIT"
W=$WORK/weights/dgs_net_best.pth
repro_fetch "https://media.githubusercontent.com/media/4taotao8/DGS-Net/$COMMIT/checkpoints/dgs_net_best.pth" "$W" \
  7fc8bd8e982fdd0724bf1de69f583e33625bf7f25f1f7440aaa39743021ebafe

OUT=$WORK/out
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$WORK/code"
[ -s "$OUT/example_grasps.npz" ] || "$PY" infer_rgbd.py --checkpoint "$W" --output "$OUT/example_grasps.npz" \
  --visualize-count 0 2>&1 | tee "$OUT/example.log"

# one validation scene from scenes.zip of the dataset (HTTP range requests, pip package remotezip)
S=$(printf "scene_%04d" "$SCENE")
if [ ! -f "$DS/scenes/$S/.complete" ]; then
  "$PY" -c "import remotezip" 2>/dev/null || "$E/bin/pip" install -q remotezip
  "$PY" "$HERE/validation_scene.py" fetch "$DS" "$S"
  touch "$DS/scenes/$S/.complete"
fi
# infer_rgbd.predict(), the function of the README script, on every view with the camera intrinsics of
# the scene; runs from the root of the clone, which holds infer_rgbd.py
"$PY" "$HERE/validation_scene.py" infer "$DS/scenes/$S" "$OUT/$S" "$VIEWS" "$W" 2>&1 | grep -v -i warn |
  tee -a "$OUT/${S}.log"
