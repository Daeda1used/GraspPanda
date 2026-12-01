#!/usr/bin/env bash
# GraNet (IROS 2023)
#
# Runs the code of GraNet-unsort.zip, the archive that the repository README links for the
# released weights, with its RealSense and Kinect weights on the GraspNet-1Billion test split
# (scenes 100-189, 256 views each). test_granet.py runs with the arguments of command_test.sh
# (--num_point 12000, checkpoint logs/granet_<camera>/checkpoint.tar). The predictions are
# evaluated with the GraspPanda evaluator. Collision filter on with the default threshold 0.01
# of test_granet.py.
#
# Stages:
#   code        verify the SHA-256 of GraNet-unsort.zip, extract it to raw/, convert
#               dataset/graspnet_dataset_objectness.py from CRLF to LF line endings and apply
#               code.patch: DGLGraph for DGLHeteroGraph, collections.abc for
#               torch._six.container_abcs, knn operator without the THC API, and
#               GRANET_SKIP_EVAL, which skips the graspnetAPI call of test_granet.py. Clone
#               wang-h-w/GraNet at d9992e1
#   env         create the conda environment repro-granet (Python 3.9, DGL 1.1.3 with CUDA 11.8
#               and PyTorch 2.1.2 from conda-forge) and build the pointnet2 and knn operators of
#               the archive with CUDA 11.8
#   weights     verify the SHA-256 of the weights in the archive
#   infer CAM   run test_granet.py on the seen, similar and novel splits, CAM = realsense |
#               kinect (GPU)
#   score CAM   run python -m tools.compare_with_official on test seen, test similar and test
#               novel (CPU, requires GraspPanda in the active environment)
#   all         code, env, weights, then infer and score for realsense and kinect
#
# Data:
#   GraNet-unsort.zip from the OneDrive or Baidu Pan link at the end of
#   https://github.com/wang-h-w/GraNet#usage (browser download), at $GRANET_ZIP.
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ for infer, models/ and dex_models/ for score.
#
# Time (one RTX 3090): inference about 8 h per camera (1.3 s per frame). score about 10 min per
#   split on the CPU.
# GPU memory: 1.45 GB during RealSense inference (nvidia-smi).
#
# Options:
#   GRANET_ZIP                  path of GraNet-unsort.zip
#                               default: $GRASPPANDA_REPRO/granet/weights/GraNet-unsort.zip
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   CUDA_HOME                   CUDA 11 toolkit of env          default: /usr/local/cuda-11.8
#   TORCH_CUDA_ARCH_LIST        CUDA architecture of env        default: 8.6
#   MAX_JOBS                    parallel compile jobs of env    default: 16
#   SCORE_WORKERS               processes of score              default: 12
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: bash run.sh [help|check|code|env|weights|infer CAM|score CAM|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init granet "$@"
ZIP=${GRANET_ZIP:-$WORK/weights/GraNet-unsort.zip}
ZIP_SHA=b4cefbea75da25470d48d12a2511cf4ae3cf8690f3620f5284c92e1f16a20cd8
RAW=$WORK/raw/GraNet-unsort
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
declare -A SHA=(
  [realsense]=fd9b3b64ec191db2aadd54a6beae9043521f5aae3495bb0f169d97bc27e89cf4
  [kinect]=eec01d4c492288168cbc49e5fbe752a9434b5d8927519a9bf95057e947fcef43
)
NEEDS=(
  "$ZIP|GraNet-unsort.zip from the OneDrive or Baidu Pan link of https://github.com/wang-h-w/GraNet#usage (or set GRANET_ZIP)"
  "$G1B/scenes/scene_0189|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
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
  conda activate "$(repro_env granet)"
}

do_code() {
  [ -f "$ZIP" ] || {
    echo "missing $ZIP: download GraNet-unsort.zip from the OneDrive or Baidu Pan link of" \
      "https://github.com/wang-h-w/GraNet#usage and put it there (or set GRANET_ZIP)" >&2
    exit 1
  }
  repro_sha256 "$ZIP" "$ZIP_SHA"
  if [ ! -f "$RAW/test_granet.py" ]; then
    mkdir -p "$WORK/raw"
    python3 -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
      "$ZIP" "$WORK/raw"
    # the file has CRLF line endings, and code.patch expects LF
    sed -i 's/\r$//' "$RAW/dataset/graspnet_dataset_objectness.py"
    (cd "$RAW" && patch -p2 <"$HERE/code.patch")
  fi
  [ -d "$WORK/code/.git" ] || git clone https://github.com/wang-h-w/GraNet "$WORK/code"
  git -C "$WORK/code" checkout -q d9992e16defd648bd33f4b971926ec1fc8ae3e69
}

do_env() {
  [ -f "$RAW/test_granet.py" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if ! conda env list | grep -q "^$(repro_env granet) "; then
    conda create -y -n "$(repro_env granet)" -c conda-forge --override-channels python=3.9 \
      "dgl=1.1.3=cuda118*"
  fi
  activate
  pip install "setuptools<70" wheel ninja
  pip install "numpy<1.24" scipy open3d==0.17.0 Pillow tqdm tensorboard transforms3d autolab_core \
    cvxopt trimesh grasp_nms scikit-learn matplotlib
  pip install graspnetAPI --no-deps
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
  export MAX_JOBS="${MAX_JOBS:-16}"
  local B op
  B=$(mktemp -d "$WORK/build.XXXXXX")
  for op in pointnet2 knn; do # setup.py builds the CUDA code only if torch reports a GPU
    cp -r "$RAW/$op" "$B/$op"
    (cd "$B/$op" && CUDA_VISIBLE_DEVICES="" python -c \
      "import torch, runpy, sys; torch.cuda.is_available = lambda: True; sys.argv = ['setup.py', 'install']; runpy.run_path('setup.py', run_name='__main__')")
  done
  rm -rf "$B"
}

do_weights() {
  local cam
  for cam in realsense kinect; do
    repro_sha256 "$RAW/logs/granet_$cam/checkpoint.tar" "${SHA[$cam]}"
    repro_sha256 "$RAW/logs/granet_$cam/checkpoints/checkpoint9.tar" "${SHA[$cam]}" # same file
  done
}

do_infer() {
  local cam=$1 split
  activate
  mkdir -p "$WORK/out/$cam"
  cd "$RAW"
  for split in seen similar novel; do
    GRANET_SKIP_EVAL=1 OMP_NUM_THREADS=4 python test_granet.py --split "$split" \
      --dump_dir "$WORK/out/$cam/dump" --batch_size 1 --num_point 12000 \
      --checkpoint_path "logs/granet_$cam/checkpoint.tar" --camera "$cam" --dataset_root "$G1B"
  done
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
      --split "$split" --workers "${SCORE_WORKERS:-12}" --out "$WORK/out/$cam/score_$split.npy"
  done
}

# Each stage runs in a subshell with its own conda environment.
case "$STAGE" in
  code) (do_code) ;;
  env) (do_env) ;;
  weights) (do_weights) ;;
  infer) (do_infer "${2:?camera: realsense or kinect}") ;;
  score) (do_score "${2:?camera: realsense or kinect}") ;;
  all)
    (do_code)
    (do_env)
    (do_weights)
    for cam in realsense kinect; do
      (do_infer "$cam")
      (do_score "$cam")
    done
    ;;
esac
