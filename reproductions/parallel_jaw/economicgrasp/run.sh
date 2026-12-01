#!/usr/bin/env bash
# EconomicGrasp (ECCV 2024)
#
# Runs test.py of the official implementation with the released RealSense weights
# (economicgrasp_realsense.tar of release v1) on the RealSense test split of GraspNet-1Billion
# (scenes 100-189, 256 frames each) and scores the predictions with the GraspPanda evaluator.
# Arguments of the test command of the README: collision filter off (--collision_thresh 0),
# batch size 4 and num_point 20000, the defaults of test.py.
# code.patch: EG_SKIP_EVAL, which skips the graspnetAPI evaluation at the end of test.py.
#
# Stages:
#   code           clone iSEE-Laboratory/EconomicGrasp at 7361bb6 and apply code.patch
#   env            create the conda environment repro-economicgrasp as a clone of repro-cgnet
#                  (Python 3.10, PyTorch 2.5.1+cu121) and build MinkowskiEngine, pointnet2 and knn
#                  from libs/ of code/ with the CUDA 12.x toolkit in CUDA_HOME. MinkowskiEngine is
#                  built with the CUDA 12 step of the README. Without repro-cgnet, the env stage
#                  of ../contact-graspnet-gc6d/run.sh runs first.
#   weights        download economicgrasp_realsense.tar from the GitHub release v1 and verify its
#                  SHA-256
#   infer [SPLIT]  run test.py --inference on SPLIT (seen, similar or novel) or, without SPLIT,
#                  on the three splits (GPU)
#   score          run python -m tools.compare_with_official on test seen, test similar and test
#                  novel (CPU). Requires GraspPanda in the active environment (pip install -e .).
#   all            code, env, weights, infer, score
#
# Data: GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b.
#   infer reads scenes/ (RealSense images of scenes 100-189). score reads models/ and
#   dex_models/.
#
# Time (one RTX 3090): env 5 min with repro-cgnet present, infer 1.8 h for seen and 1.3 h for
#   similar and novel together, score 3 to 4 min per split with 8 workers.
# GPU memory: 1.6 GB (infer).
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion folder                    default: $GRASPPANDA_DATA/graspnet1b
#   EG_SKIP_EVAL                skip the graspnetAPI evaluation of test.py  default: 1
#   CUDA_HOME                   CUDA 12.x toolkit of the env stage          default: /usr/local/cuda-12.1
#   TORCH_CUDA_ARCH_LIST        compute capability of the build             default: 8.6 (RTX 3090)
#   MAX_JOBS                    parallel compile jobs                       default: 16
#   SCORE_WORKERS               processes of the score stage                default: 8
#   The variables of reproductions/common.sh apply.
#   With EG_SKIP_EVAL empty, test.py runs its graspnetAPI evaluation after inference. With the
#   graspnetAPI fork of repro-economicgrasp it prints AP, AP0.8 and AP0.4 and exits with an
#   IndexError at line 113.
#
# Usage: bash run.sh [help|check|code|env|weights|infer [SPLIT]|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init economicgrasp "$@"
C=$WORK/code
COMMIT=7361bb6
G1B=$(realpath -m "${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}") # absolute: stages cd into code/
CKPT=$WORK/weights/economicgrasp_realsense.tar
CKPT_URL=https://github.com/iSEE-Laboratory/EconomicGrasp/releases/download/v1/economicgrasp_realsense.tar
CKPT_SHA=33c99bf43d599bd259c53c090badd83771ca34b8bebdb4a27a9a45a80df32223
CU=${CUDA_HOME:-/usr/local/cuda-12.1}
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
  "$CU/bin/nvcc|CUDA 12.1 toolkit for the env stage, or set CUDA_HOME"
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

build() { # setup.py install that compiles the CUDA sources without a visible GPU
  (cd "$1" && CUDA_VISIBLE_DEVICES="" python -c "import torch, runpy, sys; torch.cuda.is_available = lambda: True; \
sys.argv = ['setup.py', 'install'] + sys.argv[1:]; runpy.run_path('setup.py', run_name='__main__')" "${@:2}")
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/iSEE-Laboratory/EconomicGrasp.git "$C"
  git -C "$C" reset -q --hard "$COMMIT"
  git -C "$C" apply "$HERE/code.patch"
}

do_env() {
  [ -d "$C/.git" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  "$CU/bin/nvcc" --version 2>/dev/null | grep -q 'release 12\.' || {
    echo "$CU/bin/nvcc is not a CUDA 12.x compiler: set CUDA_HOME to a CUDA 12.x toolkit" \
      "(default /usr/local/cuda-12.1)" >&2
    exit 1
  }
  base_env cgnet contact-graspnet-gc6d env
  conda env list | grep -q "^$(repro_env economicgrasp) " ||
    conda create -y -n "$(repro_env economicgrasp)" --clone "$(repro_env cgnet)"
  activate economicgrasp
  conda install -y openblas-devel -c anaconda
  pip install "setuptools==59.8.0" ninja
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
  export MAX_JOBS="${MAX_JOBS:-16}"
  local B=$WORK/build f
  rm -rf "$B"
  mkdir -p "$B"
  cp -r "$C/libs/MinkowskiEngine" "$C/libs/pointnet2" "$C/libs/knn" "$B/"
  # README: "Change the Minkowski Engine code based on step5 in Minkowski-CUDA12" (the thrust
  # headers that CUDA 12 no longer includes implicitly). Applied to the build copy only.
  for f in src/3rdparty/concurrent_unordered_map.cuh src/convolution_kernel.cuh src/coordinate_map_gpu.cu src/spmm.cu; do
    sed -i '1i #include <thrust/execution_policy.h>\n#include <thrust/unique.h>\n#include <thrust/remove.h>\n#include <thrust/sort.h>\n#include <thrust/reduce.h>\n#include <thrust/count.h>' \
      "$B/MinkowskiEngine/$f"
  done
  build "$B/MinkowskiEngine" --force_cuda --blas_include_dirs="$CONDA_PREFIX/include" --blas=openblas
  build "$B/pointnet2"
  build "$B/knn"
  python -c "import MinkowskiEngine as ME, pointnet2._ext, knn_pytorch; print('ME', ME.__version__)"
}

do_weights() {
  repro_fetch "$CKPT_URL" "$CKPT" "$CKPT_SHA"
}

do_infer() {
  local mode=$1
  case "$mode" in
    seen | similar | novel) ;;
    *)
      echo "infer: SPLIT is seen, similar or novel" >&2
      exit 2
      ;;
  esac
  activate economicgrasp
  mkdir -p "$WORK/out" # test.py creates only the last level of --save_dir
  cd "$C"
  EG_SKIP_EVAL=${EG_SKIP_EVAL-1} OMP_NUM_THREADS=4 python test.py \
    --model economicgrasp --save_dir "$WORK/out/dump" --checkpoint_path "$CKPT" --camera realsense \
    --dataset_root "$G1B" --test_mode "$mode" --inference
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
      python -m tools.compare_with_official --predictions "$WORK/out/dump" --camera realsense \
      --split "$split" --workers "${SCORE_WORKERS:-8}" --out "$WORK/out/score_$split.npy"
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage weights; then (do_weights); fi
if repro_stage infer; then
  if [ "$STAGE" = infer ] && [ -n "${2:-}" ]; then
    (do_infer "$2")
  else
    for split in seen similar novel; do
      (do_infer "$split")
    done
  fi
fi
if repro_stage score; then (do_score); fi
