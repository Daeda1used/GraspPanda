#!/usr/bin/env bash
# Contact-GraspNet (ICRA 2021), PyTorch port by the GraspClutter6D authors
#
# Runs the port with its two sets of released weights (trained on GraspNet-1Billion and on
# GraspClutter6D) on the GraspClutter6D test split, RealSense D435, 235 scenes x 13 views. The
# predictions are evaluated with graspclutter6dAPI through test.py of the port, with the
# collision filter of the port off (--collision_thresh 0) and on (--collision_thresh 0.01).
#
# Stages:
#   env          create the conda environment repro-cgnet (Python 3.10, PyTorch 2.5.1+cu121,
#                SeungBack/graspnetAPI at d71df90, SeungBack/graspclutter6dAPI at a7798be)
#   code         clone SeungBack/gc6d-contact-graspnet at 2caa95b
#   weights      download train_g1b_rs.pth and train_gc6d_rs.pth from Google Drive with gdown
#                and verify their SHA-256
#   infer CKPT   run test.py --infer on the test split, CKPT = g1b | gc6d (GPU)
#   eval CKPT    run test.py --eval with collision filter off, then on (CPU)
#   all          env, code, weights, then infer and eval for g1b and gc6d
#
# Data:
#   GraspClutter6D (https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D) in
#   $GRASPPANDA_DATA/graspclutter6d. Inference reads scenes/ and split_info/. The evaluation
#   also reads grasp_label/, collision_label/, models_m/ and dex_models/.
#
# Time (one RTX 3090): env about 10 min. Inference 1 h 42 min (g1b) and 2 h 01 min (gc6d).
#   Evaluation on the CPU with 6 processes, per set of weights: 20 to 35 min with collision
#   filter off, 4.9 to 5.5 h with collision filter on.
# GPU memory: 3168 MiB during inference (nvidia-smi). The evaluation uses no GPU.
#
# Options:
#   GRASPPANDA_GRASPCLUTTER6D_ROOT  GraspClutter6D root  default: $GRASPPANDA_DATA/graspclutter6d
#   EVAL_WORKERS                    processes of eval    default: 6
#
# Usage: bash run.sh [help|check|env|code|weights|infer CKPT|eval CKPT|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init contact-graspnet-gc6d "$@"
C=$WORK/code
REPO=https://github.com/SeungBack/gc6d-contact-graspnet.git
COMMIT=2caa95b9d0d88d086209cc9c4b20ba478e5c7010
API_COMMIT=a7798be8eeee77bf6f328ddeab9f7d6c31e6c977    # SeungBack/graspclutter6dAPI
G1BAPI_COMMIT=d71df904f447bfc9a0cef9fa57fb271ba78348db # SeungBack/graspnetAPI
export GC6D_ROOT=${GRASPPANDA_GRASPCLUTTER6D_ROOT:-$DATA_ROOT/graspclutter6d} # read by test.py
declare -A GDRIVE=([gc6d]=1-RTDg_1GlvOAMRIkd9aSXmLubaloFvsa [g1b]=1biNXRIZ6V--ivLIYGgjojXIzrCiJeZXl)
declare -A SHA=(
  [gc6d]=8ed013efd976123c0dee0141edb87cae33a48673e3338188b39f70e50c4d1f56
  [g1b]=1f1870194e08b840a1fca7441a4c0ca4a1f784e91e52f1534ee4c48528be1453
)
NEEDS=(
  "$GC6D_ROOT/scenes|GraspClutter6D, https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D"
  "$GC6D_ROOT/grasp_label|GraspClutter6D grasp labels (eval stage)"
  "$GC6D_ROOT/collision_label|GraspClutter6D collision labels (eval stage)"
  "$GC6D_ROOT/models_m|GraspClutter6D object models in meters (eval stage)"
  "$GC6D_ROOT/dex_models|GraspClutter6D dex_models (eval stage)"
  "$GC6D_ROOT/split_info|GraspClutter6D split files"
)
case "$STAGE" in
  help | -h | --help | check | all | env | code | weights | infer | eval) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
repro_common_stages

activate() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$(repro_env cgnet)"
}

do_env() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env cgnet) " && return 0
  conda create -y -n "$(repro_env cgnet)" -c conda-forge --override-channels python=3.10
  activate
  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  pip install "git+https://github.com/SeungBack/graspnetAPI.git@$G1BAPI_COMMIT"
  pip install "git+https://github.com/SeungBack/graspclutter6dAPI.git@$API_COMMIT"
  pip install tensorboardX easydict tqdm packaging PyYAML ruamel.yaml open3d h5py scipy trimesh \
    matplotlib autolab-core gdown
}

do_code() {
  [ -d "$C/.git" ] || git clone "$REPO" "$C"
  git -C "$C" checkout -q "$COMMIT"
}

do_weights() {
  activate
  mkdir -p "$WORK/weights"
  local c f
  for c in gc6d g1b; do
    f=$WORK/weights/train_${c}_rs.pth
    [ -f "$f" ] || gdown "${GDRIVE[$c]}" -O "$f"
    repro_sha256 "$f" "${SHA[$c]}"
  done
}

do_infer() {
  local c=$1
  activate
  cd "$C"
  OMP_NUM_THREADS=4 python test.py \
    --model_config "configs/train_${c}.yaml" --model_checkpoint "$WORK/weights/train_${c}_rs.pth" \
    --test_dataset gc6d --camera realsense-d435 --split test --infer \
    --dump_dir "$WORK/out/${c}_to_gc6d/dump"
}

do_eval() {
  local c=$1 thr
  local d=$WORK/out/${c}_to_gc6d
  activate
  cd "$C"
  for thr in 0 0.01; do # 0: collision filter off; 0.01: collision filter on, written to dump_cd/
    # The collision filter of the port (ModelFreeCollisionDetectorGPU) runs on the device of its
    # points. --device cpu keeps the whole stage on the CPU.
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python test.py \
      --model_config "configs/train_${c}.yaml" --device cpu \
      --test_dataset gc6d --camera realsense-d435 --split test --eval \
      --num_workers "${EVAL_WORKERS:-6}" --collision_thresh "$thr" --dump_dir "$d/dump"
    # test.py writes both results to the same file name
    mv "$d/dump/eval_results_test_realsense-d435.json" "$d/eval_cd${thr}.json"
  done
}

# Each stage runs in a subshell with its own conda environment.
case "$STAGE" in
  env) (do_env) ;;
  code) (do_code) ;;
  weights) (do_weights) ;;
  infer) (do_infer "${2:?checkpoint: g1b or gc6d}") ;;
  eval) (do_eval "${2:?checkpoint: g1b or gc6d}") ;;
  all)
    (do_env)
    (do_code)
    (do_weights)
    for ckpt in g1b gc6d; do
      (do_infer "$ckpt")
      (do_eval "$ckpt")
    done
    ;;
esac
