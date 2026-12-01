#!/usr/bin/env bash
# Diffusion-Suction (IROS 2025)
#
# Trains the model with the official implementation on the RealSense training scenes of
# SuctionNet-1Billion and evaluates it on the RealSense test split with suctionnetAPI. The
# repository provides no weights and reads Parcel-Suction h5 files. code.patch adds the
# SuctionNet-1Billion pipeline:
#   train/tools/suctionnet/sn1b_to_h5.py        Converts SuctionNet-1Billion views to h5 files
#                                               with the keys of the repository's loader.
#   train/tools/suctionnet/infer_suctionnet.py  tools/aaaa/test_ap_l.py with output in the layout
#                                               of suctionnetAPI.
#   train/tools/aaaa/train.py                   Reads its parameters from DS_* variables and
#                                               keeps the value of CUDA_VISIBLE_DEVICES.
#   train/models/model.py                       Gradient checkpointing over the 20 DDIM steps
#                                               during training.
# code.patch has no context lines. The code stage applies it with git apply --unidiff-zero.
#
# Stages:
#   env     Creates the conda environment repro-suction (../suctionnet-baseline/run.sh env) and
#           builds pointnet2_ops. The build requires a CUDA 11 toolkit in CUDA_HOME and GCC 11
#           or older.
#   code    Clones the official implementation at the pinned commit and applies code.patch.
#   data    Downloads the dense point clouds of the evaluator (../suctionnet-baseline/run.sh
#           data) and writes one h5 file per view of scenes 0-189.
#   train   Trains 500 epochs with the schedule of train.py at batch size 4. Does nothing after a
#           complete run. An interrupted run resumes from the latest periodic checkpoint.
#   infer   Writes the predictions of the checkpoint with the lowest validation loss on scenes
#           100-189. Keeps the views predicted with the same checkpoint. Stops if out/dump/
#           holds predictions of another checkpoint, which out/dump/CHECKPOINT.sha256 names.
#   eval    Evaluates seen, similar and novel (default: all three) with
#           ../suctionnet-baseline/run.sh eval. test_seen, test_similar and test_novel are
#           accepted. Stops if out/dump/ holds predictions of another checkpoint.
#   all     env, code, data, train, infer, eval.
#
# Data: $GRASPPANDA_DATA/suctionnet1b/ with scenes/ (scenes 0-189, of which 0-99 for training)
#   and models/ of GraspNet-1Billion (https://graspnet.net/datasets.html), and seal_label/,
#   wrench_label/ and suction_collision_label/ of SuctionNet-1Billion
#   (https://graspnet.net/suction). The data stage adds dense_point_clouds/ and writes 48640 h5
#   files (14 GB) to $GRASPPANDA_REPRO/diffusion-suction/h5/.
# Outputs: $GRASPPANDA_REPRO/diffusion-suction/ with weights/trained/ (checkpoints and training
#   log), out/dump/ (predictions) and out/dump/$EVAL_NAME/res_<split>.npy. A result is reused
#   while its predictions and the dense point clouds are unchanged (see
#   ../suctionnet-baseline/run.sh help).
#
# Time (one RTX 3090): h5 conversion about 3.6 s per view per CPU process, 5.0 h for the 25600
#   training views with 5 processes. Training about 3.7 min per epoch of 1024 views, 30.8 h for
#   500 epochs. Inference 0.78 s per view, 5.0 h for the 23040 test views. Evaluation on the
#   CPU: 0.33-0.37 h per split with 15 processes.
# GPU memory: 5.1 GB for training at batch size 4, about 10.2 GB at batch size 8.
#
# Options:
#   BATCH_SIZE             Training batch size (default: 4, train.py of the repository: 8).
#   CONV_PROC              CPU processes of the h5 conversion (default: 5).
#   CKPT                   Checkpoint of infer and eval (default: weights/trained/checkpoint.tar).
#   FORCE                  1 makes train start from scratch and keep the finished run as
#                          weights/trained.<time>, and makes infer replace predictions of
#                          another checkpoint and keep them as out/dump.<time> (default: 0).
#   EVAL_PROC              CPU processes of the evaluation (default: 6).
#   EVAL_NAME              Name of the result folder in out/dump/ (default: eval).
#   FORCE_EVAL             1 evaluates a split again when a current result exists (default: 0).
#   CUDA_HOME              CUDA 11 toolkit for the build (default: /usr/local/cuda-11.8).
#   CC, CXX                C and C++ compiler for the build.
#   MAX_JOBS               Parallel compile jobs (default: 8).
#   TORCH_CUDA_ARCH_LIST   Target architecture of the build (default: compute capability of the
#                          visible GPU).
#
# Usage: bash run.sh [help|check|env|code|data|train|infer|eval [splits]|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init diffusion-suction "$@"
DATA_ROOT=$(realpath -m "$DATA_ROOT"); WORK=$(realpath -m "$WORK")   # absolute: the stages change directory
export GRASPPANDA_DATA=$DATA_ROOT GRASPPANDA_REPRO=${WORK%/*}       # the same folders for ../suctionnet-baseline/run.sh
DATA=$DATA_ROOT/suctionnet1b
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
GN1B="GraspNet-1Billion, https://graspnet.net/datasets.html"
SN1B="SuctionNet-1Billion labels, https://graspnet.net/suction"
NEEDS=(
  "$DATA/scenes/scene_0000|GraspNet-1Billion training scenes 0-99, train_1 to train_4 on https://graspnet.net/datasets.html"
  "$DATA/scenes/scene_0189|GraspNet-1Billion test scenes 100-189, https://graspnet.net/datasets.html"
  "$DATA/models|$GN1B"
  "$DATA/seal_label|$SN1B"
  "$DATA/wrench_label|$SN1B"
  "$DATA/suction_collision_label|$SN1B"
  "$DATA/dense_point_clouds|bash run.sh data"
  "$CU/bin/nvcc|CUDA 11 toolkit for the build of pointnet2_ops, set CUDA_HOME"
)
STAGES=(env code data train infer eval)
repro_common_stages

BASE=$HERE/../suctionnet-baseline           # provides the env, data and eval stages
E=$(repro_env_prefix suction)
PY=$E/bin/python
H5=$WORK/h5
COMMIT=c91f0c76b54aedeb22c29f0ecf100efe9198c827
P2_COMMIT=b5ceb6d9ca0467ea34beb81023f96ee82228f626   # erikwijmans/Pointnet2_PyTorch (pointnet2_ops)
CONV_PROC=${CONV_PROC:-5}
export PYTHONDONTWRITEBYTECODE=1   # the repository tracks __pycache__ files
export EVAL_NAME=${EVAL_NAME:-eval}   # results in out/dump/$EVAL_NAME, as in ../suctionnet-baseline/run.sh
TRAINED=$WORK/weights/trained
DUMP=$WORK/out/dump

stage_env() {
  bash "$BASE/run.sh" env
  E=$(repro_env_prefix suction)   # path of the new environment
  PY=$E/bin/python
  if ! "$PY" -c "import torch, pointnet2_ops._ext" 2>/dev/null; then
    # models/backbone2/pointnet2/pointnet2_utils.py imports pointnet2_ops._ext of Pointnet2_PyTorch.
    # The build targets TORCH_CUDA_ARCH_LIST (default: compute capability of the visible GPU, 8.6 on
    # an RTX 3090). setup.py of pointnet2_ops lists 3.7 to 7.5.
    case "$("$CU/bin/nvcc" --version 2>/dev/null)" in  # extensions for PyTorch 1.13.1+cu117 require CUDA 11
      *"release 11."*) ;;
      *) echo "env: $CU/bin/nvcc is not a CUDA 11 compiler. Set CUDA_HOME to a CUDA 11 toolkit, for example 11.8." >&2; exit 1 ;;
    esac
    local arch=${TORCH_CUDA_ARCH_LIST:-}
    [ -n "$arch" ] || arch=$("$PY" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())') \
      || { echo "env: no GPU is visible. Set TORCH_CUDA_ARCH_LIST (8.6 for an RTX 3090)." >&2; exit 1; }
    mkdir -p "$WORK/src"
    [ -d "$WORK/src/Pointnet2_PyTorch" ] || git clone -q https://github.com/erikwijmans/Pointnet2_PyTorch.git "$WORK/src/Pointnet2_PyTorch"
    cd "$WORK/src/Pointnet2_PyTorch" && git checkout -q "$P2_COMMIT" && git checkout -q -- pointnet2_ops_lib/setup.py
    sed -i 's/os.environ\["TORCH_CUDA_ARCH_LIST"\] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"/os.environ["TORCH_CUDA_ARCH_LIST"] = "'"$arch"'"/' pointnet2_ops_lib/setup.py
    cd pointnet2_ops_lib && CUDA_HOME="$CU" PATH="$CU/bin:$PATH" MAX_JOBS=${MAX_JOBS:-8} \
      "$E/bin/pip" install -q --no-build-isolation .
  fi
}

stage_code() {
  [ -d "$WORK/code/.git" ] || git clone -q https://github.com/TAO-TAO-TAO-TAO-TAO/Diffusion_Suction.git "$WORK/code"
  cd "$WORK/code"
  if [ ! -f train/tools/suctionnet/sn1b_to_h5.py ]; then git checkout -q "$COMMIT" && git apply --unidiff-zero "$HERE/code.patch"; fi
}

stage_data() {
  local d r
  [ -f "$WORK/code/train/tools/suctionnet/sn1b_to_h5.py" ] || { echo "data: the patched code is missing. Run: bash run.sh code" >&2; exit 2; }
  for d in seal_label wrench_label suction_collision_label; do   # read by sn1b_to_h5.py
    [ -d "$DATA/$d" ] || { echo "data: $DATA/$d is missing (SuctionNet-1Billion labels, https://graspnet.net/suction)" >&2; exit 2; }
  done
  bash "$BASE/run.sh" data                  # dense point clouds of the evaluator
  cd "$WORK/code/train/tools/suctionnet"
  for r in 0-100 100-190; do
    OMP_NUM_THREADS=1 "$PY" sn1b_to_h5.py --dataset_root "$DATA" --out "$H5" --scenes "$r" --proc "$CONV_PROC"
  done
  [ "$(find "$H5" -name '*.h5' | wc -l)" = 48640 ] || { echo "data: expected 48640 h5 files in $H5" >&2; exit 1; }
}

train_done() {  # the 500-epoch run is complete: log_train.txt ends with EPOCH 499 and its loss line
  [ -f "$TRAINED/checkpoint.tar" ] && [ -f "$TRAINED/log_train.txt" ] || return 1
  local last; last=$(grep -aE '^\*+ EPOCH [0-9]+ \*+$' "$TRAINED/log_train.txt" | tail -n 1 | grep -oE '[0-9]+' || true)
  [ "$last" = 499 ] && tail -n 1 "$TRAINED/log_train.txt" | grep -q '^train loss1:'
}

stage_train() {
  # Schedule of train.py: 500 epochs, Adam 1e-3 x 0.7 every 80 epochs, a new chunk every 3 epochs,
  # validation every 10 epochs after epoch 50, checkpoint.tar at the lowest validation loss and one
  # checkpoint every 50 epochs. Mapping to SuctionNet-1Billion: cycle = scene, file = view. Training
  # on 24 chunks of 4 scenes x 256 views (repository script: 24 chunks of 20 x 50), validation on
  # views 0-127 of scenes 96-99 (repository script: cycles 480-489). Batch size 4 (BATCH_SIZE,
  # repository: 8), learning rate unchanged.
  if train_done; then
    # A second start of train.py resumes from the newest periodic checkpoint with a new optimizer,
    # truncates log_train.txt and overwrites checkpoint.tar at the next validation.
    if [ "${FORCE:-0}" != 1 ]; then
      echo "train: complete (log_train.txt ends after EPOCH 499, checkpoint.tar SHA-256 $(sha256sum "$TRAINED/checkpoint.tar" | cut -d' ' -f1)). FORCE=1 trains again from scratch and keeps this run as weights/trained.<time>."
      return 0
    fi
    local keep; keep="$TRAINED.$(date +%Y%m%d-%H%M%S)"
    mv "$TRAINED" "$keep"; echo "train: FORCE=1. The finished run is kept as $keep. Training from scratch."
  fi
  mkdir -p "$TRAINED"
  # After an interruption: resume from the newest periodic <epoch>_checkpoint.tar. train.py restores
  # the weights and the epoch. It does not restore the optimizer state or the lowest validation loss.
  local resume=() last; last=$(ls "$TRAINED/" 2>/dev/null | grep -E '^[0-9]+_checkpoint.tar$' | sort -n | tail -1 || true)
  if [ -n "$last" ]; then
    resume=(DS_CHECKPOINT_PATH="$TRAINED/$last")
    # train.py opens log_train.txt with 'w': the log of the interrupted part is copied first
    if [ -f "$TRAINED/log_train.txt" ]; then cp -p "$TRAINED/log_train.txt" "$TRAINED/log_train.before-resume-$(date +%Y%m%d-%H%M%S).txt"; fi
  fi
  cd "$WORK/code/train/tools/aaaa"
  env "${resume[@]}" DS_BATCH_SIZE="${BATCH_SIZE:-4}" DS_DATASET_DIR="$H5" DS_TRAIN_CYCLES=0,96,4 DS_TRAIN_SCENES=0,256 \
      DS_TEST_CYCLES=96,100 DS_TEST_SCENES=0,128 DS_LOG_DIR="$TRAINED" \
      OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 "$PY" train.py
}

dump_checkpoint() {  # SHA-256 of the checkpoint of $DUMP: first field of CHECKPOINT.sha256, "unknown", or "none" (no predictions)
  if [ -f "$DUMP/CHECKPOINT.sha256" ]; then head -n 1 "$DUMP/CHECKPOINT.sha256" | cut -d' ' -f1
  elif [ -n "$(find "$DUMP" -name '*.npz' -print -quit 2>/dev/null)" ]; then echo unknown
  else echo none; fi
}

stage_infer() {
  local ck sha have n keep
  ck=$(realpath -m "${CKPT:-$TRAINED/checkpoint.tar}")   # absolute: the stage changes directory
  sha=$(sha256sum "$ck" | cut -d' ' -f1)
  # infer_suctionnet.py skips each view whose file exists. A prediction folder is continued only
  # with the checkpoint that started it.
  have=$(dump_checkpoint)
  if [ "$have" != none ] && [ "$have" != "$sha" ]; then
    if [ "${FORCE:-0}" != 1 ]; then
      echo "infer: $DUMP holds predictions of checkpoint $have, and $ck is $sha. FORCE=1 keeps the existing predictions as out/dump.<time> and writes new ones." >&2
      exit 3
    fi
    keep="$DUMP.$(date +%Y%m%d-%H%M%S)"
    mv "$DUMP" "$keep"; echo "infer: FORCE=1. The predictions of checkpoint $have are kept as $keep."
  fi
  mkdir -p "$DUMP"
  [ -f "$DUMP/CHECKPOINT.sha256" ] || echo "$sha  $ck" > "$DUMP/CHECKPOINT.sha256"
  n=$(find "$DUMP" -path '*/suction/*' -name '[0-9][0-9][0-9][0-9].npz' | wc -l)
  echo "infer: checkpoint $sha. $n of 23040 views exist in $DUMP and are kept."
  cd "$WORK/code/train/tools/suctionnet"
  OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 "$PY" infer_suctionnet.py --checkpoint "$ck" \
    --h5_dir "$H5" --dump_dir "$DUMP" --scenes 100-190
}

stage_eval() {  # [seen similar novel]
  local ck sha have
  ck=$(realpath -m "${CKPT:-$TRAINED/checkpoint.tar}")
  sha=$(sha256sum "$ck" | cut -d' ' -f1)
  have=$(dump_checkpoint)
  if [ "$have" = none ]; then echo "eval: no predictions in $DUMP. Run the infer stage first." >&2; exit 3; fi
  if [ "$have" != "$sha" ]; then
    echo "eval: $DUMP holds predictions of checkpoint $have, and $ck is $sha. Run the infer stage first. FORCE=1 replaces the predictions." >&2
    exit 3
  fi
  mkdir -p "$DUMP/$EVAL_NAME"
  { echo "eval: predictions of checkpoint $sha ($ck)"; bash "$BASE/run.sh" eval "$DUMP" "$@"; } 2>&1 | tee -a "$DUMP/$EVAL_NAME/eval.log"
}

case "$STAGE" in
  env) stage_env ;;
  code) stage_code ;;
  data) stage_data ;;
  train) stage_train ;;
  infer) stage_infer ;;
  eval) shift; stage_eval "$@" ;;
  all) stage_env; stage_code; stage_data; stage_train; stage_infer; stage_eval ;;
  *) echo "unknown stage '$STAGE' (see: bash run.sh help)" >&2; exit 2 ;;
esac
