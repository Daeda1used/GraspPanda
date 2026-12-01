#!/usr/bin/env bash
# FGC-GraspNet (ICRA 2022)
#
# Runs the official implementation with the released RealSense weights on the GraspNet-1Billion
# test split, RealSense (scenes 100-189, 256 views each). test.py evaluates the grasps with the
# hybrid physical metric (HPM). The GraspPanda evaluator evaluates the same grasps with the
# GraspNet-1Billion AP. Collision filter on: NMS (3 cm, 30 deg) and the model-free collision
# filter of test.py (voxel size 0.01, threshold 0.01).
#
# Stages:
#   code     clone luyh20/FGC-GraspNet at dedc17c and apply code.patch: port to PyTorch 1.13
#            (collections.abc, knn operator without the THC API), test.py --dump_dir (saves the
#            grasps of each frame as (G, 17) float32 arrays) and test.py --hpm_match_view (calls
#            match_grasp_view_and_label before pred_decode)
#   env      create the conda environment repro-pn2 (Python 3.8, PyTorch 1.13.1+cu117) and build
#            the pointnet2 and knn operators of code/ with CUDA 11.8. The environment is shared
#            with ../rgb-matters and ../pointnetgpd
#   weights  download realsense_checkpoint.tar from Google Drive with gdown and verify its
#            SHA-256
#   test     run test.py twice, without and with --hpm_match_view. Each run writes its HPM
#            values to a log and its grasps to a folder (GPU)
#   score    run python -m tools.compare_with_official on the grasps of both runs for test seen,
#            test similar and test novel (CPU, requires GraspPanda in the active environment)
#   all      code, env, weights, test, score
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/, grasp_label/ and collision_label/ for test, models/ and dex_models/ for score.
#   HPM labels FGC_label/ in the same folder: FGC_label.rar from the Google Drive link of the
#   repository README, extracted with unrar or 7z.
#
# Time (one RTX 3090): each test.py run loads the labels in 8 to 11 min and takes 0.75 s per
#   frame, about 5 h for the 23,040 frames. score about 9 min per run.
# GPU memory: 2.08 GiB allocated by PyTorch during test.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   CUDA_HOME                   CUDA 11 toolkit of env          default: /usr/local/cuda-11.8
#   TORCH_CUDA_ARCH_LIST        CUDA architecture of env        default: 8.6
#   MAX_JOBS                    parallel compile jobs of env    default: 8
#   SCORE_WORKERS               processes of score              default: 6
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: bash run.sh [help|check|code|env|weights|test|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init fgc-graspnet "$@"
C=$WORK/code
COMMIT=dedc17ced937b00d81d9dde7c34a1a4de982c0c9
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
CKPT=$WORK/weights/realsense_checkpoint.tar
CKPT_GDRIVE=1Y-CWHr_eZDoZm3XJocrUJq1SA5tfrONX
CKPT_SHA=018598d60d38f916e1587829ad0799c4306c4f80583e73dc86ca11264ad12fde
FGC_LABEL_GDRIVE=1wAcGKOAO3EKWV0iih5sSVW5fHsu0X11R
FGC_LABEL_SHA=0d654a0c583e8a77cb2c6f078a4febcb1a3c44771131f18a5d8f1528ae8741fe # FGC_label.rar
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/grasp_label|GraspNet-1Billion grasp labels (test stage)"
  "$G1B/collision_label|GraspNet-1Billion collision labels (test stage)"
  "$G1B/FGC_label|FGC_label.rar, Google Drive id $FGC_LABEL_GDRIVE (repository README), extracted in $G1B"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
  "$CU/bin/nvcc|CUDA 11.8 toolkit for the env stage, or set CUDA_HOME"
)
case "$STAGE" in
  help | -h | --help | check | all | code | env | weights | test | score) ;;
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
  conda activate "$(repro_env pn2)"
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/luyh20/FGC-GraspNet "$C"
  git -C "$C" checkout -q "$COMMIT"
  if git -C "$C" apply --check "$HERE/code.patch" 2>/dev/null; then
    git -C "$C" apply "$HERE/code.patch"
  fi
  if git -C "$C" diff --quiet -- test.py; then
    echo "code.patch is not applied" >&2
    exit 1
  fi
}

do_env() { # the environment is shared with ../rgb-matters and ../pointnetgpd
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if ! conda env list | grep -q "^$(repro_env pn2) "; then
    conda create -y -n "$(repro_env pn2)" -c conda-forge --override-channels python=3.8 pip
    activate
    pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
      --extra-index-url https://download.pytorch.org/whl/cu117
    SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True \
      pip install graspnetAPI==1.2.11 ipdb==0.13.13 gdown==5.2.0
    pip install numpy==1.23.5 numba==0.56.4 llvmlite==0.39.1 scipy==1.10.1 open3d==0.17.0 \
      opencv-python==4.8.1.78 tensorboard==2.14.0 pyyaml tqdm transforms3d==0.3.1 trimesh==4.12.2 \
      Pillow==10.4.0
  fi
  activate
  if ! (cd "$WORK" && python -c "import torch, pointnet2._ext, knn_pytorch.knn_pytorch") 2>/dev/null; then
    [ -d "$C/.git" ] || {
      echo "run the code stage first" >&2
      exit 1
    }
    local B
    B=$(mktemp -d "$WORK/build.XXXXXX")
    cp -r "$C/pointnet2" "$C/knn" "$B"/
    export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
    export MAX_JOBS="${MAX_JOBS:-8}"
    (cd "$B/pointnet2" && pip install --no-build-isolation .)
    (cd "$B/knn" && pip install --no-build-isolation .)
    rm -rf "$B"
  fi
}

do_weights() {
  activate
  mkdir -p "$WORK/weights"
  [ -f "$CKPT" ] || gdown "$CKPT_GDRIVE" -O "$CKPT"
  repro_sha256 "$CKPT" "$CKPT_SHA"
}

# One test.py run: <tag> [extra test.py arguments]. The run "" passes no extra argument, and
# pred_decode keeps four HPM labels per grasp. The run "_hpm-matched" passes --hpm_match_view,
# which calls match_grasp_view_and_label before pred_decode and gives each grasp one label. The
# option changes the labels of the HPM evaluation and leaves the predictions unchanged.
do_test() {
  local tag=$1 log dump
  shift
  log=$WORK/out/test_realsense$tag.log
  dump=$WORK/out/dump_realsense$tag
  if [ -f "$log" ] && grep -q "mAP Novel" "$log"; then
    echo "test.py run '$tag' is complete: $log"
    return 0
  fi
  [ -d "$G1B/FGC_label" ] || {
    echo "missing $G1B/FGC_label: download FGC_label.rar (Google Drive id $FGC_LABEL_GDRIVE," \
      "SHA-256 $FGC_LABEL_SHA) and extract it in $G1B" >&2
    exit 1
  }
  activate
  rm -rf "$dump"
  mkdir -p "$dump"
  cd "$C"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128 \
    python test.py --checkpoint_path "$CKPT" --camera realsense --dataset_root "$G1B" \
    --batch_size 1 --dump_dir "$dump" "$@" 2>&1 | tee "$log"
}

do_score() {
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  local tag split
  for tag in "" _hpm-matched; do
    for split in test_seen test_similar test_novel; do
      [ -f "$WORK/out/eval/realsense${tag}_$split.json" ] && continue
      GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
        python -m tools.compare_with_official --predictions "$WORK/out/dump_realsense$tag" \
        --camera realsense --split "$split" --workers "${SCORE_WORKERS:-6}" \
        --out "$WORK/out/eval/realsense${tag}_$split.npy"
    done
    echo "== run '$tag'"
    grep -E "mAP=|AP0.7=|AP0.3=" "$WORK/out/test_realsense$tag.log" || true
    for split in test_seen test_similar test_novel; do
      python -c "import json, sys; print(sys.argv[2], json.load(open(sys.argv[1]))['ours'])" \
        "$WORK/out/eval/realsense${tag}_$split.json" "$split"
    done
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage weights; then (do_weights); fi
if repro_stage test; then
  (do_test "")
  (do_test _hpm-matched --hpm_match_view)
fi
if repro_stage score; then (do_score); fi
