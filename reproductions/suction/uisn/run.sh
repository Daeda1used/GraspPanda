#!/usr/bin/env bash
# UISN (RA-L 2024)
#
# Runs the official implementation with the released RealSense weights on the RealSense test split
# of SuctionNet-1Billion and evaluates the predictions with eval.py of the implementation, which
# calls suctionnetAPI. UISN predicts suction scores per object instance. The instance masks of the
# test scenes are released for two segmentation networks: UOIS-Net (SEG=uois, the default, as in
# scripts/eval_*.sh of the repository) and UOAIS (SEG=uoais).
#
# Stages:
#   env             Creates the conda environment repro-suction (../suctionnet-baseline/run.sh env)
#                   and builds MinkowskiEngine. The build requires a CUDA 11 toolkit in CUDA_HOME
#                   and GCC 11 or older.
#   code            Clones the official implementation at the pinned commit and applies code.patch.
#   data            Downloads the dense point clouds of the evaluator
#                   (../suctionnet-baseline/run.sh data) and the instance masks of the test scenes
#                   from OneDrive. Verifies the SHA-256 of the mask archive and each extracted
#                   file.
#   weights         Verifies the released RealSense checkpoint and links it as checkpoint_40.tar.
#                   The checkpoint is downloaded by hand (see Weights).
#   infer [split]   Writes the predictions of one split (default: all three splits). Scenes with
#                   256 prediction files are skipped.
#   eval [split]    Runs eval.py on one split (default: all three splits).
#   all             env, code, data, weights, infer, eval.
# Splits: seen, similar and novel, or test_seen, test_similar and test_novel.
#
# Data: $GRASPPANDA_DATA/suctionnet1b/ with scenes/ (test scenes 100-189) and models/ of
#   GraspNet-1Billion (https://graspnet.net/datasets.html). The data stage adds
#   dense_point_clouds/ and uois_mask/ (327 MB archive) or, with SEG=uoais, uoais_mask/ (341 MB
#   archive), and keeps the archives in archives/.
# Weights: realsense.tar (176 MB) from the OneDrive folder that the repository README links as
#   "Pre-trained Models". The script does not download this file. Download it in a browser and
#   save it at the path that `bash run.sh check` prints for realsense.tar (default:
#   work_dirs/reproductions/uisn/weights/log/v1.0/realsense/realsense.tar in the repository).
#   `bash run.sh weights` creates the folder.
# Outputs: $GRASPPANDA_REPRO/uisn/out/experiment/v1.0_<SEG>/ with the predictions and
#   ap_test_<split>_realsense.npy, written by eval.py.
#
# Time (one RTX 3090): inference 7.2-11.6 s per view (20 Monte Carlo dropout passes per instance)
#   and 15.6-22.8 h per split of 7680 views. Evaluation on the CPU: 0.23-0.26 h per split with 15
#   processes.
# GPU memory: about 1.2 GB.
#
# Options:
#   SEG                    Instance masks, uois or uoais (default: uois).
#   EPOCH                  Epoch in the name of the checkpoint checkpoint_<EPOCH>.tar that
#                          inference.py loads (default: 40).
#   EVAL_PROC              CPU processes of the evaluation (default: 6).
#   OMP_NUM_THREADS        CPU threads of an inference process (default: 2).
#   CUDA_HOME              CUDA 11 toolkit for the build (default: /usr/local/cuda-11.8).
#   CC, CXX                C and C++ compiler for the build.
#   MAX_JOBS               Parallel compile jobs (default: 8).
#   TORCH_CUDA_ARCH_LIST   Target architecture of the build (default: compute capability of the
#                          visible GPU).
#
# Usage: bash run.sh [help|check|env|code|data|weights|infer [split]|eval [split]|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init uisn "$@"
DATA_ROOT=$(realpath -m "$DATA_ROOT"); WORK=$(realpath -m "$WORK")   # absolute: the stages change directory
export GRASPPANDA_DATA=$DATA_ROOT GRASPPANDA_REPRO=${WORK%/*}       # the same folders for ../suctionnet-baseline/run.sh
DATA=$DATA_ROOT/suctionnet1b
SEG=${SEG:-uois}
VER=v1.0
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
# The released realsense.tar stores 'epoch': 41. train.py saves {'epoch': EPOCH_CNT + 1} in
# checkpoint_<EPOCH_CNT>.tar, which makes the released file checkpoint_40.tar. inference.py loads
# <root>/log/<ver>/<camera>/checkpoint_<epoch>.tar.
EPOCH=${EPOCH:-40}
RELEASED=$WORK/weights/log/$VER/realsense/realsense.tar
CKPT=$WORK/weights/log/$VER/realsense/checkpoint_$EPOCH.tar
WEIGHTS_URL='https://mycuhk-my.sharepoint.com/:f:/g/personal/1155187973_link_cuhk_edu_hk/Eitk9iMOUABMqEonSZ4hvlUBhJCnLrYup9ScMobDjo2ggA?e=l79XYJ'
GN1B="GraspNet-1Billion, https://graspnet.net/datasets.html"
TEST="GraspNet-1Billion test scenes 100-189, https://graspnet.net/datasets.html"
NEEDS=(
  "$DATA/scenes/scene_0100|$TEST"
  "$DATA/scenes/scene_0189|$TEST"
  "$DATA/models|$GN1B"
  "$DATA/dense_point_clouds|bash run.sh data"
  "$DATA/${SEG}_mask|bash run.sh data"
  "$RELEASED|realsense.tar from $WEIGHTS_URL"
  "$CU/bin/nvcc|CUDA 11 toolkit for the build of MinkowskiEngine, set CUDA_HOME"
)
STAGES=(env code data weights infer eval)
repro_common_stages

BASE=$HERE/../suctionnet-baseline           # provides the env and data stages and unzip_checked.py
E=$(repro_env_prefix suction)
PY=$E/bin/python
COMMIT=4ad50bfb4c29fc47f1e80eb8e4d95e666e8e48f2
ME_COMMIT=02fc608bea4c0549b0a7b00ca1bf15dee4a0b228   # NVIDIA/MinkowskiEngine
RELEASED_SHA=670ed24cff76a3995bfd6a36967ecfd0f957f57f1ea9ef03e09ee0dc6f36e3d1

split_known() {  # <split>: stop unless it is test_seen, test_similar or test_novel
  case "$1" in
    test_seen | test_similar | test_novel) ;;
    *) echo "unknown split $1 (seen, similar, novel)" >&2; exit 2 ;;
  esac
}

stage_env() {
  bash "$BASE/run.sh" env
  E=$(repro_env_prefix suction)   # path of the new environment
  PY=$E/bin/python
  if ! "$PY" -c "import MinkowskiEngine" 2>/dev/null; then
    # The build targets TORCH_CUDA_ARCH_LIST (default: compute capability of the visible GPU, 8.6 on
    # an RTX 3090).
    case "$("$CU/bin/nvcc" --version 2>/dev/null)" in  # extensions for PyTorch 1.13.1+cu117 require CUDA 11
      *"release 11."*) ;;
      *) echo "env: $CU/bin/nvcc is not a CUDA 11 compiler. Set CUDA_HOME to a CUDA 11 toolkit, for example 11.8." >&2; exit 1 ;;
    esac
    local arch=${TORCH_CUDA_ARCH_LIST:-}
    [ -n "$arch" ] || arch=$("$PY" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())') \
      || { echo "env: no GPU is visible. Set TORCH_CUDA_ARCH_LIST (8.6 for an RTX 3090)." >&2; exit 1; }
    mkdir -p "$WORK/src"
    [ -d "$WORK/src/MinkowskiEngine" ] || git clone -q https://github.com/NVIDIA/MinkowskiEngine.git "$WORK/src/MinkowskiEngine"
    cd "$WORK/src/MinkowskiEngine" && git checkout -q "$ME_COMMIT"
    CUDA_HOME="$CU" PATH="$CU/bin:$PATH" MAX_JOBS=${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST="$arch" \
      "$PY" setup.py install --blas_include_dirs="$E/include" --blas=openblas
  fi
}

stage_code() {
  [ -d "$WORK/code/.git" ] || git clone -q https://github.com/rcao-hk/UISN.git "$WORK/code"
  cd "$WORK/code"
  if git diff --quiet; then git checkout -q "$COMMIT" && git apply "$HERE/code.patch"; fi  # normals on demand
}

stage_data() {  # dense point clouds (../suctionnet-baseline), then the released instance masks of the test scenes
  bash "$BASE/run.sh" data
  local n=${SEG}_mask.zip url sha cj
  case "$SEG" in  # public OneDrive share links from the UISN README
    uois)
      url='https://mycuhk-my.sharepoint.com/:u:/g/personal/1155187973_link_cuhk_edu_hk/EcLzwCXsPUdNiix_mxqwVmcBODekt_Qfj6DSWPgHzqXUGA?e=iC1ouY'
      sha=1f0e68c990b8502a41abeee675895eba85659b550dabb9fbf258b10e371e3dad ;;
    uoais)
      url='https://mycuhk-my.sharepoint.com/:u:/g/personal/1155187973_link_cuhk_edu_hk/EcYqOfP2P5NIn9AGgNbWj1IBSqnDRz-cIfajjJrYMXrDXw?e=SUXnSE'
      sha=dadc69752cc4f512efca088127e193e67a8a875d8236ef35e4726e287aba1f30 ;;
    *) echo "data: SEG is $SEG. Allowed values: uois, uoais." >&2; exit 2 ;;
  esac
  mkdir -p "$DATA/archives"
  if [ ! -f "$DATA/archives/$n" ]; then
    # downloaded to a temporary name: an HTTP error or an interrupted transfer leaves no archive
    cj=$(mktemp "$WORK/cookies.XXXXXX")
    if curl -fsS -L -c "$cj" -b "$cj" -o "$DATA/archives/$n.part" "$url&download=1"; then
      rm -f "$cj"
      mv "$DATA/archives/$n.part" "$DATA/archives/$n"
    else
      rm -f "$cj" "$DATA/archives/$n.part"
      echo "data: the download of $n failed. Run the data stage again." >&2
      exit 1
    fi
  fi
  repro_sha256 "$DATA/archives/$n" "$sha"
  # each file (RealSense and Kinect, 46080 PNG files) is extracted and verified against the archive
  "$PY" -I "$BASE/unzip_checked.py" "$DATA/archives/$n" "$DATA"
}

stage_weights() {
  # realsense.tar is downloaded in a browser from $WEIGHTS_URL into $(dirname "$RELEASED").
  # inference.py loads checkpoint_$EPOCH.tar, and the file is linked under that name.
  mkdir -p "$(dirname "$RELEASED")"
  [ -e "$CKPT" ] || { [ -f "$RELEASED" ] && ln -s "$(basename "$RELEASED")" "$CKPT"; } || true
  [ -f "$CKPT" ] || { echo "weights: $CKPT is missing. Download realsense.tar from $WEIGHTS_URL into $(dirname "$CKPT")" >&2; exit 3; }
  [ "$EPOCH" != 40 ] || repro_sha256 "$CKPT" "$RELEASED_SHA"
  "$PY" -c "import torch,sys; e=torch.load(sys.argv[1],map_location='cpu')['epoch']; assert e==int(sys.argv[2])+1, e" "$CKPT" "$EPOCH"
}

stage_infer() {  # <test_seen|test_similar|test_novel>
  split_known "$1"
  [ -f "$WORK/code/inference.py" ] || { echo "infer: the official implementation is missing. Run: bash run.sh code" >&2; exit 2; }
  mkdir -p "$WORK/out"; cd "$WORK/out"           # the scripts write to ./experiment/<dump_dir>
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTHONUNBUFFERED=1 "$PY" "$WORK/code/inference.py" --split "$1" \
    --network_ver "$VER" --epoch_num "$EPOCH" --dump_dir "${VER}_$SEG" --gpu_id 0 --camera realsense --voxel_size 0.002 \
    --dataset_root "$DATA" --seg_model "$SEG" --checkpoint_root "$WORK/weights"
}

stage_eval() {  # <test_seen|test_similar|test_novel>
  split_known "$1"
  [ -d "$DATA/dense_point_clouds" ] || { echo "eval: $DATA/dense_point_clouds is missing. Run: bash $HERE/run.sh data" >&2; exit 2; }
  [ -d "$WORK/out/experiment/${VER}_$SEG/$1" ] || { echo "eval: no predictions for $1. Run: bash $HERE/run.sh infer $1" >&2; exit 2; }
  cd "$WORK/out"
  OMP_NUM_THREADS=1 "$PY" "$WORK/code/eval.py" --split "$1" --camera realsense --dump_dir "${VER}_$SEG" \
    --dataset_root "$DATA" --num_workers "${EVAL_PROC:-6}"
}

case "$STAGE" in
  env) stage_env ;;
  code) stage_code ;;
  data) stage_data ;;
  weights) stage_weights ;;
  infer) if [ $# -ge 2 ]; then stage_infer "test_${2#test_}"; else for s in test_seen test_similar test_novel; do stage_infer "$s"; done; fi ;;
  eval) if [ $# -ge 2 ]; then stage_eval "test_${2#test_}"; else for s in test_seen test_similar test_novel; do stage_eval "$s"; done; fi ;;
  all)
    stage_env; stage_code; stage_data; stage_weights
    for s in test_seen test_similar test_novel; do stage_infer "$s"; done
    mkdir -p "$WORK/out"   # tee opens its log before stage_eval runs
    for s in test_seen test_similar test_novel; do stage_eval "$s"; done 2>&1 | tee -a "$WORK/out/eval_${VER}_$SEG.log" ;;
  *) echo "unknown stage '$STAGE' (see: bash run.sh help)" >&2; exit 2 ;;
esac
