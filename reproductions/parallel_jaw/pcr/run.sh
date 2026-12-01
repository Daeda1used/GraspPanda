#!/usr/bin/env bash
# PCR / Generalizing-Grasp (CVPR 2024)
#
# Runs the official implementation with the released weights trained with the
# physical-constrained regularization (log_phy) on the GraspNet-1Billion test split, RealSense,
# then the released contact-score joint optimization (C-SJO) with ground-truth masks on the
# same predictions. evaluate.py of the official implementation evaluates both with the protocol
# of the paper: one TSDF-fused point cloud per scene (fusion_scenes), top 5 grasps per object,
# test novel without scene 187. The values are not comparable with the top-50 AP of
# graspnetAPI. Collision filter off (--collision_thresh 0, as in command_test.sh).
#
# Stages:
#   code       clone mahaoxiang822/Generalizing-Grasp at 45fdb5f and apply code.patch:
#              arguments of evaluate.py for dataset root, dump folder, camera and process
#              count, knn operator without the THC API, collections.abc for
#              torch._six.container_abcs
#   env        create the conda environment repro-pcr (Python 3.8, PyTorch 1.13.1+cu117) and
#              build MinkowskiEngine 0.5.4 (02fc608) and the pointnet2 and knn operators of
#              code/ with CUDA 11.8. Requires the code stage
#   weights    download log_phy.zip from Google Drive with gdown and verify its SHA-256
#   infer      run test.py with the arguments of command_test.sh on the 90 fused test scenes
#              (GPU)
#   eval [D]   run evaluate.py on out/D, D = dump_phy (default) | dump_csjo (CPU)
#   csjo       download log_contactnet.zip and log_scorenet.zip and run optimization.py with
#              the arguments of csjo.sh on out/dump_phy, output in out/dump_csjo (GPU)
#   all        code, env, weights, infer, eval dump_phy, csjo, eval dump_csjo
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/, models/ and dex_models/.
#   TSDF-fused scenes fusion_scenes/ in the same folder: fusion_scenes.zip (868,858,502 bytes)
#   from the Google Drive link of the repository README, unzipped there. The stages read scenes
#   100 to 189.
#
# Time (one RTX 3090): infer about 0.3 s per scene. eval about 5 min with 6 processes. csjo
#   about 6 min per scene, 9.4 h for the 90 scenes.
# GPU memory: 1.21 GB during csjo.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   CUDA_HOME                   CUDA 11 toolkit of env          default: /usr/local/cuda-11.8
#   TORCH_CUDA_ARCH_LIST        CUDA architecture of env        default: 8.6
#   MAX_JOBS                    parallel compile jobs of env    default: 3
#   EVAL_PROC                   processes of eval               default: 6
#
# Usage: bash run.sh [help|check|code|env|weights|infer|eval [D]|csjo|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init pcr "$@"
C=$WORK/code
COMMIT=45fdb5f533f97588666f95ece2d8a6c9bb7f980a
ME_COMMIT=02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
CKPT=$WORK/weights/log_phy/checkpoint.tar
ZIP_SHA=b1e96376b70c50581c31fb6ee101241414d262589afe745708ee29fdbf0333d6
CKPT_SHA=5f08c3cffc2ecd335b24825539bc10bc5afb03e443f1b28ffff273b647fb62ea
FUSION_GDRIVE=12YODD0ZUu6XTudU1fZBhVtAmIpMZk8xQ
FUSION_ZIP_SHA=cedcb719b1223525debbd880abe0d56015c9c9c3938803ceaea47e38c6fcfee1 # fusion_scenes.zip
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/fusion_scenes/scene_0100/realsense/points.npy|fusion_scenes.zip, Google Drive id $FUSION_GDRIVE (repository README), unzipped in $G1B"
  "$G1B/models|GraspNet-1Billion object models (eval stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (eval stage)"
  "$CU/bin/nvcc|CUDA 11.8 toolkit for the env stage, or set CUDA_HOME"
)
case "$STAGE" in
  help | -h | --help | check | all | code | env | weights | infer | eval | csjo) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
repro_common_stages

activate() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$(repro_env pcr)"
}

check_fusion() {
  [ -f "$G1B/fusion_scenes/scene_0100/realsense/points.npy" ] || {
    echo "missing $G1B/fusion_scenes: download fusion_scenes.zip (Google Drive id $FUSION_GDRIVE," \
      "SHA-256 $FUSION_ZIP_SHA) and unzip it in $G1B" >&2
    exit 1
  }
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/mahaoxiang822/Generalizing-Grasp.git "$C"
  git -C "$C" reset -q --hard "$COMMIT"
  git -C "$C" apply "$HERE/code.patch"
}

do_env() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env pcr) " && return 0
  [ -d "$C/.git" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  conda create -y -n "$(repro_env pcr)" -c conda-forge --override-channels python=3.8 openblas
  activate
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
  export MAX_JOBS="${MAX_JOBS:-3}"
  pip install "setuptools<70" wheel ninja
  pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
  pip install "numpy<1.24" scipy open3d==0.17.0 Pillow tqdm tensorboard==2.11.2 transforms3d \
    autolab_core cvxopt trimesh grasp_nms
  pip install graspnetAPI --no-deps
  local B f
  B=$(mktemp -d "$WORK/build.XXXXXX")
  git clone https://github.com/NVIDIA/MinkowskiEngine.git "$B/me"
  git -C "$B/me" checkout -q "$ME_COMMIT"
  # thrust headers that CUDA 11.8 with gcc 11 does not include implicitly
  for f in src/convolution_kernel.cuh src/coordinate_map_gpu.cu src/spmm.cu \
    src/3rdparty/concurrent_unordered_map.cuh; do
    sed -i '1i #include <thrust/execution_policy.h>\n#include <thrust/sort.h>\n#include <thrust/unique.h>\n#include <thrust/remove.h>\n#include <thrust/count.h>' "$B/me/$f"
  done
  (cd "$B/me" && python setup.py install --blas=openblas --blas_include_dirs="$CONDA_PREFIX/include" \
    --blas_library_dirs="$CONDA_PREFIX/lib")
  cp -r "$C/pointnet2" "$B/pointnet2"
  (cd "$B/pointnet2" && python setup.py install)
  # utils/label_generation.py imports knn at test time. setup.py builds the CUDA code only if
  # torch reports a GPU.
  cp -r "$C/knn" "$B/knn"
  (cd "$B/knn" && CUDA_VISIBLE_DEVICES="" python -c \
    "import torch, runpy, sys; torch.cuda.is_available = lambda: True; sys.argv = ['setup.py', 'install']; runpy.run_path('setup.py', run_name='__main__')")
  rm -rf "$B"
}

do_weights() {
  mkdir -p "$WORK/weights"
  if [ ! -f "$CKPT" ]; then
    activate
    pip install -q gdown
    gdown 1WJj54l7MxFO1kgXoXA9tF6FCfB2okKr3 -O "$WORK/weights/log_phy.zip"
    repro_sha256 "$WORK/weights/log_phy.zip" "$ZIP_SHA"
    python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
      "$WORK/weights/log_phy.zip" "$WORK/weights"
    rm "$WORK/weights/log_phy.zip"
  fi
  repro_sha256 "$CKPT" "$CKPT_SHA"
}

do_infer() {
  check_fusion
  activate
  mkdir -p "$WORK/out" # test.py creates only the last level of --dump_dir
  cd "$C"
  OMP_NUM_THREADS=4 python test.py --dump_dir "$WORK/out/dump_phy" \
    --checkpoint_path "$CKPT" --collision_thresh 0 --camera realsense --dataset_root "$G1B"
}

do_eval() { # [DUMP]: dump_phy (default) or dump_csjo, output in out/eval_<dump>.log
  local d=${1:-dump_phy}
  activate
  cd "$C"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python evaluate.py \
    --dataset_root "$G1B" --dump_dir "$WORK/out/$d" --camera realsense \
    --proc "${EVAL_PROC:-6}" 2>&1 | tee "$WORK/out/eval_$d.log"
}

# Contact-score joint optimization with ground-truth masks, the released variant (csjo.sh).
do_csjo() {
  check_fusion
  activate
  local w=$WORK/weights z
  if [ ! -f "$w/log_contactnet/checkpoint.tar" ]; then
    pip install -q gdown
    gdown 1yMZ5rgloo0xbYvuR46t3sSKMvaVpOavx -O "$w/"
    gdown 1didqsuweIbWb6UhL15IMhs2HrDhvC3EQ -O "$w/"
    for z in log_contactnet log_scorenet; do
      python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
        "$w/$z.zip" "$w"
      rm "$w/$z.zip"
    done
  fi
  repro_sha256 "$w/log_contactnet/checkpoint.tar" \
    608660731b6f9159d5a9a1e848ecfb917821763927673cae79271138e2844fcb
  repro_sha256 "$w/log_scorenet/checkpoint.tar" \
    0719e5d6307fd531c00f27d9d9b8d350fb859f0b3e1d0d7a268351c6a958e798
  cd "$C"
  OMP_NUM_THREADS=4 python optimization.py \
    --save_dir "$WORK/out/dump_phy" --dump_dir "$WORK/out/dump_csjo" \
    --c_checkpoint_path "$w/log_contactnet/checkpoint.tar" \
    --s_checkpoint_path "$w/log_scorenet/checkpoint.tar" --camera realsense --dataset_root "$G1B"
}

# Each stage runs in a subshell with its own conda environment.
case "$STAGE" in
  code) (do_code) ;;
  env) (do_env) ;;
  weights) (do_weights) ;;
  infer) (do_infer) ;;
  eval) (do_eval "${2:-dump_phy}") ;;
  csjo) (do_csjo) ;;
  all)
    (do_code)
    (do_env)
    (do_weights)
    (do_infer)
    (do_eval dump_phy)
    (do_csjo)
    (do_eval dump_csjo)
    ;;
esac
