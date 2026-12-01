#!/usr/bin/env bash
# Normal-STD (RA-L 2021)
#
# Runs normal_std/inference.py of the official SuctionNet-1Billion implementation on the RealSense
# test split of SuctionNet-1Billion and evaluates the predictions with suctionnetAPI. Normal-STD
# is an analytic method without weights. The score of a pixel is one minus the local standard
# deviation of the normal map (25 x 25 window, mean over x, y and z, divided by its maximum).
# The normals are Open3D normals from the 224 nearest neighbors of the depth points inside the
# bounding box of the ground-truth object mask.
#
# Stages:
#   env             Creates the conda environment repro-suction (../suctionnet-baseline/run.sh env).
#   code            Clones the official implementation at the pinned commit.
#   data            Downloads the dense point clouds of the evaluator
#                   (../suctionnet-baseline/run.sh data).
#   infer [split]   Writes the predictions of one split on the CPU (default: all three splits).
#   eval [splits]   Evaluates the splits (default: all three) with
#                   ../suctionnet-baseline/run.sh eval.
#   all             env, code, data, infer, eval.
# Splits: seen, similar and novel, or test_seen, test_similar and test_novel.
#
# Data: $GRASPPANDA_DATA/suctionnet1b/ with scenes/ (test scenes 100-189 with their label images)
#   and models/ of GraspNet-1Billion (https://graspnet.net/datasets.html). The data stage adds
#   dense_point_clouds/.
# Outputs: $GRASPPANDA_REPRO/normal-std/out/normal_std/ with the predictions and
#   $EVAL_NAME/res_<split>.npy. A result is reused while its predictions and the dense point
#   clouds are unchanged (see ../suctionnet-baseline/run.sh help).
#
# Time: inference on one CPU thread takes 13.9-15.4 s per view and 29.7-32.9 h per split of 7680
#   views. Normal estimation on about 0.5 M points per view dominates the run time. The three
#   splits can run as three parallel processes (bash run.sh infer <split>). Evaluation:
#   0.25-0.29 h per split with 15 processes.
# GPU memory: none. The script uses no GPU.
#
# Options:
#   EVAL_PROC         CPU processes of the evaluation (default: 6).
#   EVAL_NAME         Name of the result folder in out/normal_std/ (default: eval).
#   FORCE_EVAL        1 evaluates a split again when a current result exists (default: 0).
#   OMP_NUM_THREADS   CPU threads of an inference process (default: 1).
#
# Usage: bash run.sh [help|check|env|code|data|infer [split]|eval [splits]|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init normal-std "$@"
DATA_ROOT=$(realpath -m "$DATA_ROOT"); WORK=$(realpath -m "$WORK")   # absolute: the stages change directory
export GRASPPANDA_DATA=$DATA_ROOT GRASPPANDA_REPRO=${WORK%/*}       # the same folders for ../suctionnet-baseline/run.sh
DATA=$DATA_ROOT/suctionnet1b
GN1B="GraspNet-1Billion, https://graspnet.net/datasets.html"
TEST="GraspNet-1Billion test scenes 100-189, https://graspnet.net/datasets.html"
NEEDS=(
  "$DATA/scenes/scene_0100|$TEST"
  "$DATA/scenes/scene_0189|$TEST"
  "$DATA/models|$GN1B"
  "$DATA/dense_point_clouds|bash run.sh data"
)
STAGES=(env code data infer eval)
repro_common_stages

BASE=$HERE/../suctionnet-baseline           # provides the env, data and eval stages
PY=$(repro_env_prefix suction)/bin/python
COMMIT=93d604dd752d2ef865c80c8ecba96218560b516f
export EVAL_NAME=${EVAL_NAME:-eval}   # results in out/normal_std/$EVAL_NAME, as in ../suctionnet-baseline/run.sh

stage_code() {
  [ -d "$WORK/code/.git" ] || git clone -q https://github.com/graspnet/suctionnet-baseline.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"    # no patch
}

stage_infer() {  # <test_seen|test_similar|test_novel>
  local split=$1 osplit=$1 out="$WORK/out/normal_std"
  case "$split" in
    test_seen | test_similar | test_novel) ;;
    *) echo "infer: unknown split $split (seen, similar, novel)" >&2; exit 2 ;;
  esac
  [ -d "$WORK/code/normal_std" ] || { echo "infer: the official implementation is missing. Run: bash run.sh code" >&2; exit 2; }
  [ "$split" = test_similar ] && osplit=test_similiar   # split name in inference.py
  mkdir -p "$out"   # the link may exist, also when another split runs in parallel
  [ -L "$out/test_similar" ] || ln -s test_similiar "$out/test_similar" 2>/dev/null || [ -L "$out/test_similar" ]
  cd "$WORK/code/normal_std"
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" "$PY" inference.py \
    --split "$osplit" --camera realsense --save_root "$out" --dataset_root "$DATA"
}

stage_eval() {  # [seen similar novel]
  mkdir -p "$WORK/out/normal_std/$EVAL_NAME"
  bash "$BASE/run.sh" eval "$WORK/out/normal_std" "$@" 2>&1 | tee -a "$WORK/out/normal_std/$EVAL_NAME/eval.log"
}

case "$STAGE" in
  env) bash "$BASE/run.sh" env ;;
  code) stage_code ;;
  data) bash "$BASE/run.sh" data ;;
  infer) if [ $# -ge 2 ]; then stage_infer "test_${2#test_}"; else for s in test_seen test_similar test_novel; do stage_infer "$s"; done; fi ;;
  eval) shift; stage_eval "$@" ;;
  all)
    bash "$BASE/run.sh" env
    PY=$(repro_env_prefix suction)/bin/python   # path of the new environment
    stage_code; bash "$BASE/run.sh" data
    for s in test_seen test_similar test_novel; do stage_infer "$s"; done
    stage_eval ;;
  *) echo "unknown stage '$STAGE' (see: bash run.sh help)" >&2; exit 2 ;;
esac
