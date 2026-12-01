#!/usr/bin/env bash
# RNGNet (CoRL 2024)
#
# Runs the official implementation (THU-VCLab/RegionNormalizedGrasp) with the released RealSense
# and Kinect weights on the GraspNet-1Billion test split (scenes 100-189, 256 views each), with
# the arguments of test_graspnet.sh. Collision filter off. The predictions are evaluated with
# the GraspPanda evaluator.
#
# Stages:
#   env         create the conda environment repro-rngnet (Python 3.8, PyTorch 1.11.0+cu113,
#               pytorch3d 0.7.2), shared with ../hggd
#   code        clone THU-VCLab/RegionNormalizedGrasp at 25a60d0, apply code.patch and verify
#               the SHA-256 of the two weights in checkpoints/. code.patch: dataset/config.py
#               reads the camera from RNGNET_CAMERA (default kinect), and RNGNET_SKIP_EVAL skips
#               the customgraspnetAPI evaluation of test_graspnet.py
#   infer CAM   run test_graspnet.py on scenes 100-189, CAM = realsense | kinect (GPU)
#   score CAM   run python -m tools.compare_with_official on test seen, test similar and test
#               novel (CPU, requires GraspPanda in the active environment)
#   all         env, code, then infer and score for realsense and kinect
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ for infer, models/ and dex_models/ for score.
#   Preprocessed labels of HGGD: dataset_realsense.7z and dataset_kinect.7z of
#   https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/, extracted with 7z x to
#   $GRASPPANDA_DATA/hggd-preprocessed (6dto2drefine_<camera>/6d_dataset).
#
# Time (one RTX 3090): env about 10 min. Inference 1 h 26 min per camera. score 36 to 40 min
#   per camera with 4 processes.
# GPU memory: 2342 MiB (RealSense) and 2312 MiB (Kinect) during inference (nvidia-smi).
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   HGGD_DATA                   folder of the extracted labels
#                               default: $GRASPPANDA_DATA/hggd-preprocessed
#   SCORE_WORKERS               processes of score              default: 4
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: bash run.sh [help|check|env|code|infer CAM|score CAM|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init rngnet "$@"
C=$WORK/code
REPO=https://github.com/THU-VCLab/RegionNormalizedGrasp.git
COMMIT=25a60d0a4232e9e6061193200837dc4f8a18a508
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
HGGD_DATA=${HGGD_DATA:-$DATA_ROOT/hggd-preprocessed} # extracted dataset_<camera>.7z
HGGD_DATA_URL=https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/
declare -A HGGD_DATA_SHA=( # dataset_<camera>.7z
  [realsense]=c311dde51510d448041af06e92a82ae6f5cade873287a95fbd23bd7d1d5c90ae
  [kinect]=8f82b44367c14f9e6a7a4d011745ba5842dd537008861a3fd8ca3876c0614772
)
declare -A SHA=(
  [realsense]=0974f68d9e28b8adbeb18ef2cfab9e055f36f8c9d13b41a84e6d18f415bfedf8
  [kinect]=b1f3eb9dec6fdd61ede05ca00fb7dfe00a22d83af88c537e439e04cd1ccb18ef
)
NEEDS=(
  "$G1B/scenes/scene_0189|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
  "$HGGD_DATA/6dto2drefine_realsense/6d_dataset|dataset_realsense.7z of $HGGD_DATA_URL, extracted in $HGGD_DATA"
  "$HGGD_DATA/6dto2drefine_kinect/6d_dataset|dataset_kinect.7z of $HGGD_DATA_URL, extracted in $HGGD_DATA"
)
case "$STAGE" in
  help | -h | --help | check | all | env | code | infer | score) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
if [ "$STAGE" = all ]; then # the score stage requires GraspPanda in the active environment
  (cd "$REPO_ROOT" && python -c "import grasppanda") 2>/dev/null || {
    echo "all: the score stage requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
fi
NEED_GRASPPANDA=1   # check reports whether the active Python environment imports grasppanda
repro_common_stages

activate() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$(repro_env rngnet)"
}

do_env() { # the environment is shared with ../hggd
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env rngnet) " && return 0
  conda create -y -n "$(repro_env rngnet)" -c conda-forge --override-channels python=3.8
  activate
  pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113
  pip install fvcore iopath
  pip install --no-index --no-cache-dir pytorch3d \
    -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu113_pyt1110/download.html
  pip install cupoch e2cnn einops matplotlib numba numpy==1.23 open3d==0.17.0 opencv-python \
    scikit-image tensorboardX thop timm torchsummary tqdm trimesh==3.6.20 transforms3d autolab_core \
    cvxopt pandas scipy scikit-learn grasp_nms
}

do_code() {
  local cam
  [ -d "$C/.git" ] || git clone "$REPO" "$C"
  git -C "$C" checkout -q "$COMMIT"
  git -C "$C" diff --quiet || git -C "$C" checkout -q -- .
  git -C "$C" apply "$HERE/code.patch"
  for cam in realsense kinect; do # the weights are files of the repository
    repro_sha256 "$C/checkpoints/$cam" "${SHA[$cam]}"
  done
}

do_infer() {
  local cam=$1
  [ -d "$HGGD_DATA/6dto2drefine_$cam/6d_dataset" ] || {
    echo "missing $HGGD_DATA/6dto2drefine_$cam/6d_dataset: extract dataset_$cam.7z of" \
      "$HGGD_DATA_URL (SHA-256 ${HGGD_DATA_SHA[$cam]}) in $HGGD_DATA" >&2
    exit 1
  }
  activate
  mkdir -p "$WORK/out/$cam"
  cd "$WORK"
  # arguments of test_graspnet.sh, with the camera, the scene range and the paths set
  RNGNET_CAMERA=$cam RNGNET_SKIP_EVAL=1 OMP_NUM_THREADS=4 \
    python "$C/test_graspnet.py" \
    --center-num 48 --anchor-w 60 --anchor-num 7 --patch-size 64 --embed-dim 256 \
    --scene-l 100 --scene-r 190 --num-workers 8 \
    --dataset-path "$HGGD_DATA/6dto2drefine_$cam" --scene-path "$G1B" \
    --checkpoint "$C/checkpoints/$cam" \
    --dump-dir "$WORK/out/$cam/dump" --logdir "$WORK/out/$cam/logs" --description "test_$cam"
}

do_score() {
  local cam=$1 split
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  for split in test_seen test_similar test_novel; do
    GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
      python -m tools.compare_with_official --predictions "$WORK/out/$cam/dump" --camera "$cam" \
      --split "$split" --workers "${SCORE_WORKERS:-4}" --out "$WORK/out/$cam/score_$split.npy"
  done
}

# Each stage runs in a subshell with its own conda environment.
case "$STAGE" in
  env) (do_env) ;;
  code) (do_code) ;;
  infer) (do_infer "${2:?camera: realsense or kinect}") ;;
  score) (do_score "${2:?camera: realsense or kinect}") ;;
  all)
    (do_env)
    (do_code)
    for cam in realsense kinect; do
      (do_infer "$cam")
      (do_score "$cam")
    done
    ;;
esac
