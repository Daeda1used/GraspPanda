#!/usr/bin/env bash
# M2T2 (CoRL 2023)
#
# Runs the official implementation with the released weights m2t2.pth, trained on the simulated
# data of M2T2, on the GraspNet-1Billion test split, RealSense (scenes 100-189, 256 views each).
# g1b_dump.py applies the data loading and the inference loop of demo.py to GraspNet-1Billion
# frames and converts the grasps to the graspnetAPI convention. It writes two sets of
# predictions: dump/ with width 0.08 m (Panda aperture) and dump_offsetwidth/ with the predicted
# contact offset as width. The predictions are evaluated with the GraspPanda evaluator. No
# collision filter. g1b_dump.py is distributed under the NVIDIA License (LICENSE-NVIDIA).
#
# Stages:
#   code     clone NVlabs/M2T2 at be2e5f6 and copy g1b_dump.py into the clone
#   env      create the conda environment repro-m2t2 (Python 3.10, PyTorch 2.0.1+cu118), build
#            pointnet2_ops with CUDA 11.8 and install m2t2 from code/
#   weights  download m2t2.pth from Hugging Face (wentao-yuan/m2t2 at revision a20325d) and
#            verify its SHA-256
#   dump     run g1b_dump.py on scenes SCENE_L to SCENE_R - 1 with the evaluation settings of
#            config.yaml and NUM_RUNS forward passes per frame (GPU)
#   score    run python -m tools.compare_with_official on both sets of predictions for test
#            seen, test similar and test novel (CPU, requires GraspPanda in the active
#            environment)
#   all      code, env, weights, dump, score
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ (RealSense images, camK.npy, camera_poses.npy, cam0_wrt_table.npy) for dump,
#   models/ and dex_models/ for score.
#
# Time (one RTX 3090): dump 9.9 h for the 23,040 frames (1.54 s per frame). score about 5 min
#   per split.
# GPU memory: 0.9 GB during dump (nvidia-smi), 0.48 GiB allocated by PyTorch.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   SCENE_L, SCENE_R            scenes of dump, end exclusive   default: 100, 190
#   NUM_RUNS                    forward passes per frame        default: 1
#   G1B_BOUNDS                  scene bounds in the table frame in meters, minimum x, y, z, then
#                               maximum x, y, z                 default: -0.6,-0.7,-0.05,0.6,0.5,0.5
#   CUDA_HOME                   CUDA 11 toolkit of env          default: /usr/local/cuda-11.8
#   TORCH_CUDA_ARCH_LIST        CUDA architecture of env        default: 8.6
#   MAX_JOBS                    parallel compile jobs of env    default: 4
#   SCORE_WORKERS               processes of score              default: 4
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: bash run.sh [help|check|code|env|weights|dump|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init m2t2 "$@"
C=$WORK/code
COMMIT=be2e5f6feae2f961615ab0f7b643f0f98b0c3a50
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
CKPT=$WORK/weights/m2t2.pth
CKPT_SHA=e35c3cb11e06f46c5d406bdfc756bc06f48b256dd6d638408d9a5ff13deb97fb
NUM_RUNS=${NUM_RUNS:-1}
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
  "$CU/bin/nvcc|CUDA 11.8 toolkit for the env stage, or set CUDA_HOME"
)
case "$STAGE" in
  help | -h | --help | check | all | code | env | weights | dump | score) ;;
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
  conda activate "$(repro_env m2t2)"
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/NVlabs/M2T2.git "$C"
  git -C "$C" reset -q --hard "$COMMIT"
  cp "$HERE/g1b_dump.py" "$C/g1b_dump.py"
}

do_env() {
  [ -d "$C/.git" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env m2t2) " && return 0
  conda create -y -n "$(repro_env m2t2)" -c conda-forge --override-channels python=3.10
  activate
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
  export MAX_JOBS="${MAX_JOBS:-4}"
  pip install "setuptools<70" wheel ninja
  pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
  cd "$C"
  pip install --no-build-isolation pointnet2_ops/
  pip install -r requirements.txt
  pip install --no-build-isolation .
  pip install graspnetAPI --no-deps
  pip install transforms3d autolab_core "numpy<2"
}

do_weights() { # Hugging Face revision of the file with the SHA-256 value CKPT_SHA
  repro_fetch \
    https://huggingface.co/wentao-yuan/m2t2/resolve/a20325dcd19cd1b838274974d0ebe35bfe383796/m2t2.pth \
    "$CKPT" "$CKPT_SHA"
}

do_dump() {
  activate
  cd "$C"
  G1B_ROOT="$G1B" G1B_CAMERA=realsense G1B_DUMP="$WORK/out/dump" \
    G1B_SCENE_L="${SCENE_L:-100}" G1B_SCENE_R="${SCENE_R:-190}" \
    OMP_NUM_THREADS=4 python g1b_dump.py \
    eval.checkpoint="$CKPT" eval.num_runs="$NUM_RUNS" \
    hydra.run.dir="$WORK/out/hydra" hydra.output_subdir=null
}

do_score() {
  local v split
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  for v in dump dump_offsetwidth; do
    for split in test_seen test_similar test_novel; do
      GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
        python -m tools.compare_with_official --predictions "$WORK/out/$v" --camera realsense \
        --split "$split" --workers "${SCORE_WORKERS:-4}" --out "$WORK/out/score_${v}_$split.npy"
    done
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage weights; then (do_weights); fi
if repro_stage dump; then (do_dump); fi
if repro_stage score; then (do_score); fi
