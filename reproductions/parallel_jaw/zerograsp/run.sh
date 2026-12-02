#!/usr/bin/env bash
# ZeroGrasp (CVPR 2025)
#
# Runs the official implementation with the released weights, trained on the synthetic
# ZeroGrasp-11B dataset, on the GraspNet-1Billion test split, RealSense (scenes 100-189, 256
# views each), and retrains the model on GraspNet-1Billion, RealSense, with the training code of
# the official implementation. g1b_dump.py, added by code.patch, runs the steps of demo.py for
# each object of each frame with the ground-truth label images as instance masks. It writes two
# sets of predictions: cd/ with the reconstruction-based collision filter and nocd/ with NMS
# only. The predictions are evaluated with the GraspPanda evaluator.
#
# Stages:
#   code        clone sh8/ZeroGrasp at 152f67c with its submodule, check out
#               octree_feature_extractor at 5e84aea and apply code.patch: g1b_dump.py,
#               g1b_train_data.py, configs/g1b_train.yaml, training hooks in main.py, and an
#               elif in fetch_data that enables .json camera files
#   env         create the conda environment repro-zerograsp (Python 3.11, PyTorch 2.2.0+cu121,
#               as in the Dockerfile) and build the extensions with CUDA 12.1. Requires the code
#               stage
#   weights     download epoch=1-step=80000.ckpt from Google Drive with gdown and verify its
#               SHA-256
#   dump        run g1b_dump.py on scenes SCENE_L to SCENE_R - 1, both sets of predictions (GPU)
#   score       run python -m tools.compare_with_official on both sets of predictions for test
#               seen, test similar and test novel (CPU, requires GraspPanda in the active
#               environment)
#   cache       build the label and geometry caches of g1b_train_data.py for training (CPU)
#   train       train on GraspNet-1Billion, RealSense, scenes 0-99: 20 epochs, AdamW, learning
#               rate 1e-3 halved every 5000 steps, batch size 4 with gradient accumulation over
#               4 steps. Save the weights every 800 steps to weights/trained/, resume from the
#               newest file and retry up to 5 times (GPU)
#   dump-self   run g1b_dump.py with the weights SELF_CKPT, output in out/dump_self (GPU)
#   score-self  run python -m tools.compare_with_official on out/dump_self (CPU)
#   all         code, env, weights, dump, score
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ for dump, models/ and dex_models/ for score. cache and train read scenes/ (training
#   scenes 0-99, RealSense), models/, grasp_label/ and collision_label/.
#
# Time (one RTX 3090): dump 4 to 6 s per frame, about 30 h for the 23,040 frames (23 h with four
#   processes on one GPU). score about 6 min per set of predictions. train about 56 h.
# GPU memory, allocated by PyTorch: dump 1.1 to 2.5 GiB. Training 2.88 GiB at batch size 1,
#   5.41 GiB at batch size 2, about 11 to 13 GB at batch size 4.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   SCENE_L, SCENE_R            scenes of dump, end exclusive   default: 100, 190
#   VARIANTS                    sets of predictions of score    default: cd nocd
#   SCORE_WORKERS               processes of score              default: 4
#   ZG_CACHE                    folder of the training caches
#                               default: $GRASPPANDA_REPRO/zerograsp/g1b_cache
#   ZG_ACCUM                    gradient accumulation steps     default: 4
#   SELF_CKPT                   weights of dump-self
#                               default: weights/trained/epoch=19-step=32000.ckpt
#   CUDA_HOME                   CUDA 12 toolkit of env          default: /usr/local/cuda-12.1
#   TORCH_CUDA_ARCH_LIST        CUDA architecture of env        default: 8.6
#   MAX_JOBS                    parallel compile jobs of env    default: 4
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: bash run.sh [help|check|code|env|weights|dump|score|cache|train|dump-self|score-self|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init zerograsp "$@"
C=$WORK/code
COMMIT=152f67c27269ff3f089783bd2f041d67641fa506
# model.py calls the interface of octree_feature_extractor at 5e84aea. The submodule pointer of
# the repository is d602008.
OFE_COMMIT=5e84aea2c637de5585bcf14f5fd127b3ab0f5bf6
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
CKPT="$WORK/weights/epoch=1-step=80000.ckpt"
CKPT_SHA=0460111a60b31b7b35f6a256e17a95be96ff31bc4abfec3f9a341df93213bc65
ZG_CACHE=${ZG_CACHE:-$WORK/g1b_cache}
SELF_CKPT=${SELF_CKPT:-$WORK/weights/trained/epoch=19-step=32000.ckpt}
CU=${CUDA_HOME:-/usr/local/cuda-12.1}
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stages)"
  "$G1B/scenes/scene_0000/realsense|GraspNet-1Billion training scenes (cache and train stages)"
  "$G1B/grasp_label|GraspNet-1Billion grasp labels (cache and train stages)"
  "$G1B/collision_label|GraspNet-1Billion collision labels (cache and train stages)"
  "$CU/bin/nvcc|CUDA 12.1 toolkit for the env stage, or set CUDA_HOME"
)
case "$STAGE" in
  help | -h | --help | check | all | code | env | weights | dump | score | cache | train | dump-self | score-self) ;;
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
  conda activate "$(repro_env zerograsp)"
}

do_env() { # builds the feature extractor from the submodule, requires the code stage
  [ -d "$C/submodules/octree_feature_extractor" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env zerograsp) " && return 0
  conda create -y -n "$(repro_env zerograsp)" -c conda-forge --override-channels python=3.11
  activate
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
  export MAX_JOBS="${MAX_JOBS:-4}"
  pip install ninja cmake "setuptools<70"
  pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
  pip install torch-scatter -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
  pip install -U xformers==0.0.24 --index-url https://download.pytorch.org/whl/cu121
  cd "$C"
  pip install --no-build-isolation -r requirements.txt
  (cd submodules/octree_feature_extractor && pip install --no-build-isolation .)
  pip install graspnetAPI --no-deps
  pip install transforms3d autolab_core cvxopt grasp_nms
  pip install torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
  # requirements.txt does not pin ocnn. ocnn 2.3 requires a newer Triton than PyTorch 2.2
  # provides. The previous pip steps replace numpy, scipy and setuptools, and this step restores
  # the pinned versions.
  pip install "ocnn==2.2.6" "numpy<2" scipy==1.10.1 opencv-python-headless==4.7.0.72 \
    scikit-learn==1.2.2 scikit-image==0.21.0 "setuptools<70"
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/sh8/ZeroGrasp.git "$C"
  cd "$C"
  git reset -q --hard "$COMMIT"
  rm -f g1b_dump.py g1b_train_data.py configs/g1b_train.yaml # the files code.patch adds
  git submodule init
  # .gitmodules holds the SSH address of the submodule, replaced by the HTTPS address
  git config submodule.submodules/octree_feature_extractor.url \
    https://github.com/TRI-ML/octree_feature_extractor.git
  git submodule update --recursive
  git -C submodules/octree_feature_extractor checkout -q "$OFE_COMMIT"
  git apply "$HERE/code.patch"
}

do_weights() {
  mkdir -p "$WORK/weights"
  if [ ! -f "$CKPT" ]; then
    activate
    pip install -q gdown
    gdown 1xUmFdgT_Ozu4zIPIsh_1SJMcegeQUWqQ -O "$WORK/weights/"
  fi
  repro_sha256 "$CKPT" "$CKPT_SHA"
}

do_dump() { # DUMP_CKPT and DUMP_DIR are set by dump-self
  activate
  cd "$C"
  OMP_NUM_THREADS=4 python g1b_dump.py \
    --graspnet_root "$G1B" --camera realsense --scene_l "${SCENE_L:-100}" --scene_r "${SCENE_R:-190}" \
    --dump_dir "${DUMP_DIR:-$WORK/out/dump}" \
    --config configs/demo.yaml --checkpoint "${DUMP_CKPT:-$CKPT}" --img_height 720 --img_width 1280
}

score_dumps() { # <dump folder> <prefix of the outputs>
  local v split
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  for v in ${VARIANTS:-cd nocd}; do
    for split in test_seen test_similar test_novel; do
      GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
        python -m tools.compare_with_official --predictions "$1/$v" --camera realsense \
        --split "$split" --workers "${SCORE_WORKERS:-4}" --out "$WORK/out/$2_${v}_$split.npy"
    done
  done
}

# Training on GraspNet-1Billion. dump-self loads the weights of the last training step.
do_cache() {
  activate
  cd "$C"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python g1b_train_data.py "$G1B" "$ZG_CACHE" 0 100
}

do_train() {
  local last
  activate
  cd "$C"
  mkdir -p "$WORK/weights/trained" "$WORK/out/train"
  last=$(ls -t "$WORK"/weights/trained/*.ckpt 2>/dev/null | head -1 || true)
  echo "resume from: ${last:-none}"
  WANDB_MODE=disabled ZG_CKPT_DIR="$WORK/weights/trained" ZG_ACCUM="${ZG_ACCUM:-4}" ZG_LIMIT_VAL=0 \
    OMP_NUM_THREADS=2 python main.py \
    --mode training --project_name zerograsp --run_name g1b_realsense --config configs/g1b_train.yaml \
    --train_dataset_url "g1b:$G1B|$ZG_CACHE" ${last:+--checkpoint "$last"}
}

do_dump_self() {
  [ -f "$SELF_CKPT" ] || {
    echo "missing $SELF_CKPT: run the train stage or set SELF_CKPT" >&2
    exit 1
  }
  DUMP_CKPT=$SELF_CKPT DUMP_DIR=$WORK/out/dump_self do_dump
}

# Each stage runs in a subshell with its own conda environment.
case "$STAGE" in
  code) (do_code) ;;
  env) (do_env) ;;
  weights) (do_weights) ;;
  dump) (do_dump) ;;
  score) (score_dumps "$WORK/out/dump" score) ;;
  cache) (do_cache) ;;
  train)
    for attempt in 1 2 3 4 5; do
      if (do_train); then break; fi
      if [ "$attempt" = 5 ]; then
        echo "training failed 5 times" >&2
        exit 1
      fi
      echo "train attempt $attempt failed, resuming from the newest checkpoint"
      sleep 60
    done
    ;;
  dump-self) (do_dump_self) ;;
  score-self) (score_dumps "$WORK/out/dump_self" score_self) ;;
  all)
    (do_code)
    (do_env)
    (do_weights)
    (do_dump)
    (score_dumps "$WORK/out/dump" score)
    ;;
esac
