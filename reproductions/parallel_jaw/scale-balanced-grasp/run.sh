#!/usr/bin/env bash
# Scale-Balanced-Grasp (CoRL 2022)
#
# Runs test.py of the official implementation with the released RealSense weights
# (log_full_model/checkpoint.tar) on the RealSense test split of GraspNet-1Billion (scenes
# 100-189, 256 frames each) and scores the predictions with the GraspPanda evaluator.
# Arguments of command_test.sh: --collision_thresh 0 (collision filter off) and --camera
# realsense, with the defaults num_point 20000 and batch size 1. Object-balanced sampling
# (command_test_obs.sh) is not applied. test.py of the repository runs inference only.
# code.patch: knn operator without the THC API (removed in PyTorch 1.11) and collections.abc for
# torch._six.container_abcs (removed in PyTorch 1.13) in dataset/graspnet_dataset.py and
# dataset/instanceseg_dataset.py.
#
# Stages:
#   code     clone mahaoxiang822/Scale-Balanced-Grasp at 995d6f8 and apply code.patch
#   env      create the conda environment repro-sbg as a clone of repro-pcr (Python 3.8, PyTorch
#            1.13.1+cu117) and build the pointnet2 and knn operators of code/ with the CUDA 11.x
#            toolkit in CUDA_HOME. Without repro-pcr, the code and env stages of ../pcr/run.sh
#            run first.
#   weights  download the Google Drive folder of the released weights (gdown) and verify the
#            SHA-256 of the RealSense checkpoint
#   infer    run test.py on the 90 test scenes (GPU)
#   score    run python -m tools.compare_with_official on test seen, test similar and test
#            novel (CPU). Requires GraspPanda in the active environment (pip install -e .).
#   all      code, env, weights, infer, score
#
# Data: GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b.
#   infer reads scenes/ (RealSense images of scenes 100-189). score reads models/ and
#   dex_models/.
#
# Time (one RTX 3090): env 2 min with repro-pcr present, infer 2.4 h, score 3 to 5 min per split
#   with 4 workers.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion folder                default: $GRASPPANDA_DATA/graspnet1b
#   SBG_CKPT                    RealSense checkpoint, SHA-256 verified  default: file of the weights stage
#   CUDA_HOME                   CUDA 11.x toolkit of the env stage      default: /usr/local/cuda-11.8
#   TORCH_CUDA_ARCH_LIST        compute capability of the build         default: 8.6 (RTX 3090)
#   MAX_JOBS                    parallel compile jobs                   default: 16
#   SCORE_WORKERS               processes of the score stage            default: 4
#   The variables of reproductions/common.sh apply.
#
# Usage: bash run.sh [help|check|code|env|weights|infer|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init scale-balanced-grasp "$@"
C=$WORK/code
COMMIT=995d6f8
G1B=$(realpath -m "${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}") # absolute: stages cd into code/
DRIVE=1Y2o0uAbhS6-yZhPkKMAAnL0tCpbiJfk0
# SBG_CKPT: path of the RealSense checkpoint (SHA-256 verified)
CKPT=$(realpath -m "${SBG_CKPT:-$WORK/weights/log_full_model/checkpoint.tar}")
CKPT_SHA=ebf63c146a7dfd8ced4543b9b9e5b9506cff320bb4b8157cab0c78b3e6ce5aef
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
  "$CU/bin/nvcc|CUDA 11.8 toolkit for the env stage, or set CUDA_HOME"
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
  [ -d "$C/.git" ] || git clone https://github.com/mahaoxiang822/Scale-Balanced-Grasp.git "$C"
  git -C "$C" reset -q --hard "$COMMIT"
  git -C "$C" apply "$HERE/code.patch"
}

do_env() {
  [ -d "$C/.git" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  "$CU/bin/nvcc" --version 2>/dev/null | grep -q 'release 11\.' || {
    echo "$CU/bin/nvcc is not a CUDA 11.x compiler: set CUDA_HOME to a CUDA 11.x toolkit" \
      "(default /usr/local/cuda-11.8)" >&2
    exit 1
  }
  base_env pcr pcr code env
  conda env list | grep -q "^$(repro_env sbg) " ||
    conda create -y -n "$(repro_env sbg)" --clone "$(repro_env pcr)"
  activate sbg
  pip uninstall -y pointnet2 knn-pytorch knn_pytorch || true
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
  export MAX_JOBS="${MAX_JOBS:-16}"
  local B=$WORK/build op
  rm -rf "$B"
  mkdir -p "$B"
  for op in pointnet2 knn; do # setup.py compiles CUDA only if torch.cuda.is_available()
    cp -r "$C/$op" "$B/$op"
    (cd "$B/$op" && CUDA_VISIBLE_DEVICES="" python -c \
      "import torch, runpy, sys; torch.cuda.is_available = lambda: True; sys.argv = ['setup.py', 'install']; runpy.run_path('setup.py', run_name='__main__')")
  done
}

do_weights() {
  if [ ! -f "$CKPT" ]; then
    activate sbg
    pip install -q gdown
    mkdir -p "$WORK/weights"
    (cd "$WORK/weights" && gdown --folder "https://drive.google.com/drive/folders/$DRIVE" -O .)
  fi
  echo "$CKPT_SHA  $CKPT" | sha256sum -c --quiet - || {
    if [ -n "${SBG_CKPT:-}" ]; then
      echo "SHA-256 mismatch: $CKPT from SBG_CKPT (expected $CKPT_SHA)" >&2
    else
      echo "SHA-256 mismatch: $CKPT (expected $CKPT_SHA). Delete the file and run the weights" \
        "stage again." >&2
    fi
    exit 1
  }
}

do_infer() {
  activate sbg
  mkdir -p "$WORK/out"
  cd "$C"
  OMP_NUM_THREADS=4 python test.py \
    --dump_dir "$WORK/out/dump_rs" --checkpoint_path "$CKPT" --collision_thresh 0 --camera realsense \
    --dataset_root "$G1B"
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
