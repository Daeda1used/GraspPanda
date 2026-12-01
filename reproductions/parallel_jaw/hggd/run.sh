#!/usr/bin/env bash
# HGGD (RA-L 2023)
#
# Runs test_graspnet.py of the official implementation with the released RealSense weights
# (HGGD_realsense_checkpoint) on the RealSense test split of GraspNet-1Billion (scenes 100-189,
# 256 frames each) and scores the predictions with the GraspPanda evaluator.
# Arguments of test_graspnet.sh, except the scene range (100-189, in test_graspnet.sh 100-129),
# the paths, --description and the added --logdir. Collision filter on: test_graspnet.py applies
# collision_detect of dataset/evaluation.py (voxel size 0.01) to all predictions.
# code.patch: HGGD_SKIP_EVAL, which skips the customgraspnetAPI evaluation at the end of
# test_graspnet.py.
#
# Stages:
#   code     clone THU-VCLab/HGGD at 69580ff and apply code.patch
#   env      run the env stage of ../rngnet/run.sh unless the conda environment repro-rngnet
#            (Python 3.8, PyTorch 1.11.0+cu113, pytorch3d 0.7.2) exists
#   weights  download HGGD_realsense_checkpoint from the Tsinghua Cloud folder of the README and
#            verify its SHA-256
#   infer    run test_graspnet.py on scenes 100-189 (GPU)
#   score    run python -m tools.compare_with_official on test seen, test similar and test
#            novel (CPU). Requires GraspPanda in the active environment (pip install -e .).
#   all      code, env, weights, infer, score
#
# Data: GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b.
#   infer reads scenes/ (RealSense images of scenes 100-189). score reads models/ and
#   dex_models/.
#   Preprocessed labels: dataset_realsense.7z from the Tsinghua Cloud folder of the README,
#   extracted in $GRASPPANDA_DATA/hggd-preprocessed. infer reads
#   6dto2drefine_realsense/6d_dataset in that folder.
#
# Time (one RTX 3090): infer 4.2 h, score 3 min per split with 4 workers.
# GPU memory: 2.4 GB (infer).
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion folder        default: $GRASPPANDA_DATA/graspnet1b
#   HGGD_DATA                   folder of the extracted labels  default: $GRASPPANDA_DATA/hggd-preprocessed
#   SCORE_WORKERS               processes of the score stage    default: 4
#   The variables of reproductions/common.sh apply.
#
# Usage: bash run.sh [help|check|code|env|weights|infer|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init hggd "$@"
C=$WORK/code
COMMIT=69580ff
G1B=$(realpath -m "${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}") # absolute: stages cd into code/
# HGGD_DATA: folder of the extracted dataset_realsense.7z
HGGD_DATA=$(realpath -m "${HGGD_DATA:-$DATA_ROOT/hggd-preprocessed}")
HGGD_DATA_URL=https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/
HGGD_DATA_SHA=c311dde51510d448041af06e92a82ae6f5cade873287a95fbd23bd7d1d5c90ae # dataset_realsense.7z
CKPT=$WORK/weights/HGGD_realsense_checkpoint
CKPT_URL="https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/files/?p=%2FHGGD_realsense_checkpoint&dl=1"
CKPT_SHA=b95da06d8723298ad28e4c720c3a6a8af73dfe6f2e8126f43de8845bf62ad6df
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
  "$HGGD_DATA/6dto2drefine_realsense/6d_dataset|dataset_realsense.7z of $HGGD_DATA_URL, extracted in $HGGD_DATA"
)
case "$STAGE" in
  help | -h | --help | check | all | code | env | weights | infer | score) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
NEED_GRASPPANDA=1   # check reports whether the active Python environment imports grasppanda
repro_common_stages
if [ "$STAGE" = all ]; then
  (cd "$REPO_ROOT" && python -c "import grasppanda") 2>/dev/null || {
    echo "all: the score stage requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
fi

activate() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$(repro_env "$1")"
}

# base_env <stack> <reproduction> <stages...>: run the given stages of ../<reproduction>/run.sh
# unless the conda environment of <stack> exists.
base_env() {
  local stack=$1 script=$HERE/../$2/run.sh stage
  conda env list | grep -q "^$(repro_env "$stack") " && return 0
  [ -f "$script" ] || {
    echo "conda environment $(repro_env "$stack") not found and $script does not exist" >&2
    exit 1
  }
  for stage in "${@:3}"; do
    bash "$script" "$stage"
  done
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/THU-VCLab/HGGD.git "$C"
  git -C "$C" reset -q --hard "$COMMIT"
  git -C "$C" apply "$HERE/code.patch"
}

do_env() {
  base_env rngnet rngnet env
}

do_weights() {
  repro_fetch "$CKPT_URL" "$CKPT" "$CKPT_SHA"
}

do_infer() {
  [ -d "$HGGD_DATA/6dto2drefine_realsense/6d_dataset" ] || {
    echo "missing $HGGD_DATA/6dto2drefine_realsense/6d_dataset: extract dataset_realsense.7z of" \
      "$HGGD_DATA_URL (SHA-256 $HGGD_DATA_SHA) in $HGGD_DATA" >&2
    exit 1
  }
  activate rngnet
  mkdir -p "$WORK/out"
  cd "$C"
  # arguments of test_graspnet.sh, except the scene range, the paths, --description and the
  # added --logdir
  HGGD_SKIP_EVAL=1 OMP_NUM_THREADS=4 python test_graspnet.py \
    --center-num 48 --anchor-num 7 --anchor-k 6 --anchor-w 50 --anchor-z 20 --grid-size 8 \
    --scene-l 100 --scene-r 190 --all-points-num 25600 --group-num 512 --local-k 10 --ratio 8 \
    --input-h 360 --input-w 640 --local-thres 0.01 --heatmap-thres 0.01 --num-workers 4 \
    --dataset-path "$HGGD_DATA/6dto2drefine_realsense" --checkpoint "$CKPT" --scene-path "$G1B" \
    --dump-dir "$WORK/out/dump_rs" --logdir "$WORK/out/logs" --description realsense_test
}

do_score() {
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  local split
  for split in test_seen test_similar test_novel; do
    GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
      python -m tools.compare_with_official --predictions "$WORK/out/dump_rs" --camera realsense \
      --split "$split" --workers "${SCORE_WORKERS:-4}" --out "$WORK/out/score_rs_$split.npy"
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage weights; then (do_weights); fi
if repro_stage infer; then (do_infer); fi
if repro_stage score; then (do_score); fi
