#!/usr/bin/env bash
# SuctionNet-1Billion baseline (RA-L 2021)
#
# Runs the official implementation with the three released RealSense models on the RealSense test
# split of SuctionNet-1Billion and evaluates the predictions with suctionnetAPI. results.json has
# one entry per model:
#   rgbd    DeepLabV3+ ResNet-101, RGB-D input
#   depth   DeepLabV3+ ResNet-101, depth input
#   fcn     FCN of Zeng et al. (ResNet-101), RGB-D input
# The other suction reproductions call the env, data and eval stages of this script.
#
# Stages:
#   env                     Creates the conda environment repro-suction: Python 3.8, PyTorch
#                           1.13.1+cu117, Open3D 0.17.0, suctionnetAPI and suctionnms at pinned
#                           commits.
#   code                    Clones the official implementation at the pinned commit and applies
#                           code.patch.
#   weights                 Downloads the three released checkpoints from Google Drive, verifies
#                           their SHA-256 and extracts them with unzip. A zip file found in the
#                           folder of a checkpoint is used if its SHA-256 matches.
#   data                    Downloads dense_point_clouds.zip (dense object point clouds of the
#                           evaluator) from Google Drive, verifies its SHA-256, extracts it and
#                           verifies each file against the archive.
#   infer <model> [split]   Writes the predictions of rgbd, depth or fcn on one split (default:
#                           all three splits).
#   eval <model> [splits]   Evaluates the splits (default: all three). <model> is a model name or
#                           a prediction folder.
#   all                     env, code, weights, data, then infer and eval for each model.
# Splits: seen, similar and novel, or test_seen, test_similar and test_novel.
#
# Data: $GRASPPANDA_DATA/suctionnet1b/ with scenes/ (test scenes 100-189) and models/ of
#   GraspNet-1Billion (https://graspnet.net/datasets.html). The data stage adds
#   dense_point_clouds/ and keeps the archive in archives/.
# Outputs: $GRASPPANDA_REPRO/suctionnet-baseline/out/<model>/ with the predictions and
#   $EVAL_NAME/res_<split>.npy. Each result has a res_<split>.json that names its predictions and
#   dense point clouds. A result is reused while both are unchanged. Otherwise it is renamed to
#   res_<split>.stale-<time>.npy and the split is evaluated again. The infer stage recomputes
#   every view.
#
# Time (one RTX 3090): inference 4.8-7.4 h per split for rgbd and depth, 12.9 h for three splits
#   of fcn. A split has 7680 views. Inference takes at least 1.7 s per view and is dominated by
#   CPU work (normal estimation and grid sampling). Evaluation on the CPU: 0.21-0.45 h per split
#   with 15 processes.
# GPU memory: 2.0 GB per inference process for rgbd and depth, 4.9 GB for fcn.
#
# Options:
#   EVAL_PROC         CPU processes of the evaluation (default: 6). The scores do not depend
#                     on it.
#   EVAL_NAME         Name of the result folder inside the prediction folder (default: eval).
#   FORCE_EVAL        1 evaluates a split again when a current result exists (default: 0).
#   OMP_NUM_THREADS   CPU threads of an inference process (default: 1).
#
# Usage: bash run.sh [help|check|env|code|weights|data|infer <model> [split]|eval <model> [splits]|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init suctionnet-baseline "$@"
DATA_ROOT=$(realpath -m "$DATA_ROOT"); WORK=$(realpath -m "$WORK")   # absolute: the stages change directory
DATA=$DATA_ROOT/suctionnet1b   # dataset root of the inference and of the evaluator
GN1B="GraspNet-1Billion, https://graspnet.net/datasets.html"
TEST="GraspNet-1Billion test scenes 100-189, https://graspnet.net/datasets.html"
NEEDS=(
  "$DATA/scenes/scene_0100|$TEST"
  "$DATA/scenes/scene_0189|$TEST"
  "$DATA/models|$GN1B"
  "$DATA/dense_point_clouds|bash run.sh data"
)
STAGES=(env code weights data infer eval)
repro_common_stages

ENV=$(repro_env suction)
E=$(repro_env_prefix suction)
PY=$E/bin/python
EVAL_NAME=${EVAL_NAME:-eval}   # results in <prediction folder>/$EVAL_NAME/res_<split>.npy
EVAL_PROC=${EVAL_PROC:-6}
COMMIT=93d604dd752d2ef865c80c8ecba96218560b516f
API_COMMIT=0dac9f7e5b2f7ea801cddf9655cb82a259681976     # graspnet/suctionnetAPI
NMS_COMMIT=06e62eda4f7132c974bdacc3caf90bafbdb4a6a7     # intrepidChw/suctionnms
DENSE_GDRIVE=1VuyNiJKwwt_lUlTk7BPT_uZsEI8o_Y2W          # dense_point_clouds.zip
DENSE_SHA=7788ba18d781b6905248263b25e09fe46e749145a095be575245ad76ba0cc7b7

declare -A MODEL=( [rgbd]=deeplabv3plus_resnet101 [depth]=deeplabv3plus_resnet101_depth [fcn]=convnet_resnet101 )
declare -A CKPT=( [rgbd]=rgbd_realsense/realsense-deeplabplus-RGBD [depth]=depth_realsense/realsense-deeplabplus-depth [fcn]=fcn_realsense/realsense-convnet-RGBD )
declare -A GDRIVE=( [rgbd]=18TbctdhpNXEKLYDWFzI9cT1Wnhe-tn9h [depth]=1q2W2AV663PNT4_TYo5zZtYxjenZJ7GAb [fcn]=1hgYYIvw5Xy-r5C8IitKizswtuMV_EqPP )
declare -A ZIP=( [rgbd]=realsense-deeplabplus-RGBD.zip [depth]=realsense-deeplabplus-depth.zip [fcn]=realsense-convnet-RGBD.zip )
declare -A ZIPSHA=( [rgbd]=6a8cd0660826267826b015bfe114d6c734afcd7a7507ff1bdfc93ac4a24f2b1c [depth]=5e91edc5388ccc1037bbb976e862f1c67a8a86e059d9100268b9476708ad0453 [fcn]=09b0e05c51cc7c703bac23dc47fc47dc5c650fe8c71057f416181eca757006bc )
declare -A SHA=( [rgbd]=e97b531e9e69773d3aa2366defb244c2041cd4dd883c347b80b665cc784211e6 [depth]=5be3150078548bf5f6219d8f05811b0a105c411ae26abb236e87ab751ac689f6 [fcn]=310fff6c951a655f2d00ab8355fd6f600f4a51ca209f8623adda8bddfbb2d492 )

need_env() {  # <stage>: stop unless the conda environment exists
  [ -x "$PY" ] || { echo "$1: the conda environment $ENV is missing. Run: bash run.sh env" >&2; exit 2; }
}

stage_env() {  # shared by all suction reproductions: Python 3.8, PyTorch 1.13.1, suctionnetAPI and suctionnms
  if [ ! -x "$PY" ]; then
    conda create -y -q -n "$ENV" -c conda-forge --override-channels python=3.8 openblas=0.3 numpy=1.23
    E=$(repro_env_prefix suction)   # path of the new environment
    PY=$E/bin/python
  fi
  "$PY" -c "import torch, torchvision" 2>/dev/null || "$E/bin/pip" install -q torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
  "$E/bin/pip" install -q scipy scikit-learn tqdm matplotlib open3d==0.17.0 multiprocess opencv-python==4.8.1.78 \
    Cython pillow h5py tensorboard trimesh transforms3d==0.3.1 ninja gdown==5.2.2 point-cloud-utils==0.30.4
  mkdir -p "$WORK/src"
  if ! "$PY" -c "import suction_nms" 2>/dev/null; then
    [ -d "$WORK/src/suctionnms" ] || git clone -q https://github.com/intrepidChw/suctionnms.git "$WORK/src/suctionnms"
    git -C "$WORK/src/suctionnms" checkout -q "$NMS_COMMIT" && (cd "$WORK/src/suctionnms" && MAX_JOBS=8 "$E/bin/pip" install -q .)
  fi
  if ! "$PY" -c "import suctionnetAPI" 2>/dev/null; then
    [ -d "$WORK/src/suctionnetAPI" ] || git clone -q https://github.com/graspnet/suctionnetAPI.git "$WORK/src/suctionnetAPI"
    git -C "$WORK/src/suctionnetAPI" checkout -q "$API_COMMIT" && (cd "$WORK/src/suctionnetAPI" && "$E/bin/pip" install -q .)
  fi
}

stage_code() {
  [ -d "$WORK/code/.git" ] || git clone -q https://github.com/graspnet/suctionnet-baseline.git "$WORK/code"
  cd "$WORK/code"
  if [ "$(git rev-parse HEAD)" != "$COMMIT" ] || git diff --quiet; then
    git checkout -q "$COMMIT" && git apply "$HERE/code.patch"   # import path for torchvision 0.14
  fi
}

stage_weights() {
  local v f d z
  need_env weights
  command -v unzip >/dev/null || { echo "weights: unzip is missing. Install it and run the stage again." >&2; exit 2; }
  for v in rgbd depth fcn; do
    f="$WORK/weights/${CKPT[$v]}"; d=$(dirname "$f"); z="$d/${ZIP[$v]}"
    if [ ! -f "$f" ] || ! echo "${SHA[$v]}  $f" | sha256sum -c --quiet -; then
      mkdir -p "$d"
      # a zip file placed in $d is used if its SHA-256 matches
      { [ -f "$z" ] && echo "${ZIPSHA[$v]}  $z" | sha256sum -c --status -; } \
        || (cd "$d" && "$E/bin/gdown" -q --no-cookies "https://drive.google.com/uc?id=${GDRIVE[$v]}" -O "${ZIP[$v]}")
      repro_sha256 "$z" "${ZIPSHA[$v]}"
      (cd "$d" && unzip -q -o "${ZIP[$v]}" && rm -f "${ZIP[$v]}")
      repro_sha256 "$f" "${SHA[$v]}"
    fi
  done
}

stage_data() {  # dense object point clouds of the evaluator: suctionnetAPI loads <root>/dense_point_clouds/<object>.npz
  local d n=dense_point_clouds.zip
  need_env data
  for d in scenes models; do
    [ -e "$DATA/$d" ] || echo "data: $DATA/$d is missing (see $HERE/README.md)" >&2
  done
  # dense_point_clouds.zip (1.26 GB) is the Google Drive link "dense point clouds (for evaluation)" on
  # https://graspnet.net/suction. Each of its 88 files is extracted and verified against the archive
  # (size and CRC-32). The archive stays in archives/.
  mkdir -p "$DATA/archives"
  [ -f "$DATA/archives/$n" ] || "$E/bin/gdown" -q --no-cookies "https://drive.google.com/uc?id=$DENSE_GDRIVE" -O "$DATA/archives/$n"
  repro_sha256 "$DATA/archives/$n" "$DENSE_SHA"
  "$PY" -I "$HERE/unzip_checked.py" "$DATA/archives/$n" "$DATA"
  echo "data: $(find "$DATA/dense_point_clouds" -name '*.npz' | wc -l) dense point clouds in $DATA/dense_point_clouds"
}

stage_infer() {  # <rgbd|depth|fcn> <test_seen|test_similar|test_novel>
  local v=$1 split=$2 osplit=$2 out="$WORK/out/$1"
  [ -n "${MODEL[$v]:-}" ] || { echo "infer: unknown model $v (rgbd, depth, fcn)" >&2; exit 2; }
  need_env infer
  [ -d "$WORK/code/neural_network" ] || { echo "infer: the official implementation is missing. Run: bash run.sh code" >&2; exit 2; }
  case "$split" in
    test_seen | test_similar | test_novel) ;;
    *) echo "infer: unknown split $split (seen, similar, novel)" >&2; exit 2 ;;
  esac
  # inference.py names the split test_similiar and saves under that name. suctionnetAPI reads test_similar.
  [ "$split" = test_similar ] && osplit=test_similiar
  mkdir -p "$out"   # the link may exist, also when another split runs in parallel
  [ -L "$out/test_similar" ] || ln -s test_similiar "$out/test_similar" 2>/dev/null || [ -L "$out/test_similar" ]
  cd "$WORK/code/neural_network"
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONUNBUFFERED=1 "$PY" inference.py --model "${MODEL[$v]}" \
    --checkpoint_path "$WORK/weights/${CKPT[$v]}" --split "$osplit" --camera realsense \
    --dataset_root "$DATA" --save_dir "$out"
}

stage_eval() {  # <model | prediction folder> [seen similar novel], called by the other suction reproductions
  # The raw result of a split is saved as <dump>/$EVAL_NAME/res_<split>.npy with res_<split>.json. A saved
  # result is reused while its json matches the predictions and dense point clouds on disk. The summary
  # lines are printed when all three splits are current.
  local dump=$1; shift; [ -d "$dump" ] || dump="$WORK/out/$dump"
  [ -d "$dump" ] || { echo "eval: no prediction folder $dump" >&2; exit 2; }
  [ -d "$DATA/dense_point_clouds" ] || { echo "eval: $DATA/dense_point_clouds is missing. Run: bash $HERE/run.sh data" >&2; exit 2; }
  need_env eval
  mkdir -p "$dump/$EVAL_NAME"
  OMP_NUM_THREADS=1 "$PY" "$HERE/evaluate.py" "$DATA" "$dump" "$EVAL_PROC" "$EVAL_NAME" "${@:-seen similar novel}"
}

case "$STAGE" in
  env) stage_env ;;
  code) stage_code ;;
  weights) stage_weights ;;
  data) stage_data ;;
  infer)
    [ $# -ge 2 ] || { echo "usage: bash run.sh infer <rgbd|depth|fcn> [seen|similar|novel]" >&2; exit 2; }
    if [ $# -ge 3 ]; then stage_infer "$2" "test_${3#test_}"; else for s in test_seen test_similar test_novel; do stage_infer "$2" "$s"; done; fi ;;
  eval)
    [ $# -ge 2 ] || { echo "usage: bash run.sh eval <rgbd|depth|fcn|prediction folder> [seen similar novel]" >&2; exit 2; }
    shift; stage_eval "$@" ;;
  all)
    stage_env; stage_code; stage_weights; stage_data
    for v in rgbd depth fcn; do
      for s in test_seen test_similar test_novel; do stage_infer "$v" "$s"; done
      mkdir -p "$WORK/out/$v/$EVAL_NAME"   # tee opens its log before stage_eval creates the folder
      stage_eval "$v" 2>&1 | tee -a "$WORK/out/$v/$EVAL_NAME/eval.log"
    done ;;
  *) echo "unknown stage '$STAGE' (see: bash run.sh help)" >&2; exit 2 ;;
esac
