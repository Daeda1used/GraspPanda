#!/usr/bin/env bash
# GIGA (RSS 2021): retrained weights on the GIGA clutter-removal protocol.
#
# Trains GIGA with the official implementation at commit c7a98b4 on the training data of
# ../giga-data and evaluates the retrained weights with the eval stage of ../giga/run.sh. A
# finished training is skipped when the script runs again. An interrupted training restarts from
# the first epoch.
#
# Stages (work folder: $GRASPPANDA_REPRO/giga-self):
#   env    Runs ../giga/run.sh env, which creates the conda environment repro-clutter-removal.
#   code   Clones GIGA at c7a98b4 into code/, applies ./code.patch and builds the ConvONets
#          extensions. The patch reads the number of DataLoader workers of scripts/train_giga.py
#          from GIGA_NUM_WORKERS (official implementation: 16).
#   data   Checks the training data folders in $GIGA_DATA. Exits with status 1 if one is missing;
#          ../giga-data/run.sh generate creates them.
#   train  Runs scripts/train_giga.py --dataset <processed> --dataset_raw <raw> --savedir
#          weights/trained/giga_<scene> for each scene type with the defaults of the script: 10
#          epochs, batch size 32, learning rate 2e-4, validation split 0.1, no augmentation.
#          Writes the log to out/train_giga_<scene>.log.
#   eval   Links the checkpoint selected by CKPT as weights/giga_<scene>.pt for each scene type
#          of SCENES and runs ../giga/run.sh with GIGA_SELF=1, 100 rounds for each of seeds 0-4.
#          Exits if a training has not finished. Finished seeds are reused. The stage writes the
#          SHA-256 of the checkpoint to out/<scene>/checkpoint.sha256 and exits if out/<scene>
#          holds results of another checkpoint.
#
# Data: $GIGA_DATA (default $GRASPPANDA_DATA/giga) with data_<scene>_train_raw (including occ/)
#   and data_<scene>_train_processed_dex_noise for packed and pile, 105.7 GB.
#   ../giga-data/run.sh generates them.
# Time: training 29.7 h (pile) and 64.7 h (packed) for 10 epochs with NW=3 on one RTX 3090.
#   Evaluation 7 min per scene type.
# GPU memory: 2.7 GB for training at batch size 32, 0.9 GB per evaluation job.
#
# Options:
#   NW=8                   DataLoader workers of the training
#   SCENES="packed pile"   scene types for training and evaluation
#   CKPT=best              evaluated checkpoint: best (highest validation accuracy) or last (last
#                          epoch)
#   GIGA_DATA=<dir>        folder of the training data
#   JOBS=3                 evaluation jobs in parallel
#
# Usage: bash run.sh [help|check|env|code|data|train|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init giga-self "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | train | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
GIGA_DATA=${GIGA_DATA:-$DATA_ROOT/giga}
GET_DATA="bash $(cd "$HERE/../giga-data" && pwd)/run.sh generate"   # generates the training data
NEEDS=()
for scene in packed pile; do
  NEEDS+=("$GIGA_DATA/data_${scene}_train_raw/occ|$GET_DATA"
    "$GIGA_DATA/data_${scene}_train_processed_dex_noise/scenes|$GET_DATA")
done
repro_common_stages

NW=${NW:-8}
SCENES=${SCENES:-packed pile}
CKPT=${CKPT:-best}
case $CKPT in best | last) ;; *) echo "CKPT must be best or last" >&2; exit 2 ;; esac
COMMIT=c7a98b481d6f1b12f4b262e206659bc53348984f
PY=$(repro_env_prefix clutter-removal)/bin/python

prepare() {
  bash "$HERE/../giga/run.sh" env
  [ -d "$WORK/code/.git" ] || git clone https://github.com/UT-Austin-RPL/GIGA.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if git -C "$WORK/code" diff --quiet -- scripts/train_giga.py; then
    git -C "$WORK/code" apply "$HERE/code.patch"
  fi
  if [ ! -e "$WORK/code/src/vgn/ConvONets/utils/libmcubes/mcubes.cpython-38-x86_64-linux-gnu.so" ]; then
    (cd "$WORK/code" && "$PY" scripts/convonet_setup.py build_ext --inplace)
  fi
  mkdir -p "$WORK/weights/trained" "$WORK/out"
}

data() {  # exits if a data folder is missing
  local need
  for need in "${NEEDS[@]}"; do
    if [ ! -e "${need%%|*}" ]; then
      echo "training data missing in $GIGA_DATA: run bash ../giga-data/run.sh generate" >&2
      exit 1
    fi
  done
  echo "training data found in $GIGA_DATA"
}

train() {
  export PYTHONPATH=$WORK/code/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
    GIGA_NUM_WORKERS=$NW
  local scene raw proc dst p
  for scene in $SCENES; do
    raw=$GIGA_DATA/data_${scene}_train_raw
    proc=$GIGA_DATA/data_${scene}_train_processed_dex_noise
    dst=$WORK/weights/trained/giga_$scene
    [ -f "$dst/.done" ] && continue
    for p in "$raw/grasps.csv" "$raw/occ" "$raw/mesh_pose_list" "$proc/grasps.csv" "$proc/scenes"; do
      [ -e "$p" ] || { echo "training data missing: $p ($GET_DATA)" >&2; exit 1; }
    done
    rm -rf "$dst"
    (cd "$WORK/code" && "$PY" scripts/train_giga.py --dataset "$proc" --dataset_raw "$raw" \
      --savedir "$dst" --silence) >"$WORK/out/train_giga_$scene.log" 2>&1
    touch "$dst/.done"
  done
}

# ../giga/run.sh reuses finished seeds, so $1 (a results folder) must hold results of $2 only.
same_checkpoint() {  # results-folder checkpoint
  local sum
  sum=$(sha256sum <"$2" | cut -d' ' -f1)
  if [ -f "$1/checkpoint.sha256" ] && [ "$(cut -d' ' -f1 "$1/checkpoint.sha256")" != "$sum" ]; then
    echo "$1 holds results of another checkpoint ($(cut -d' ' -f3- "$1/checkpoint.sha256")):" \
      "move it away to score $2" >&2
    exit 1
  fi
  mkdir -p "$1"
  echo "$sum  $2" >"$1/checkpoint.sha256"
}

evaluate() {
  local scene d ck
  for scene in $SCENES; do
    d=$WORK/weights/trained/giga_$scene
    if [ ! -f "$d/.done" ]; then
      echo "the training of giga_$scene has not finished: bash run.sh train" >&2
      exit 1
    fi
    if [ "$CKPT" = best ]; then ck=$(ls "$d"/best_*.pt | tail -1); else ck=$(ls -v "$d"/vgn_*.pt | tail -1); fi
    same_checkpoint "$WORK/out/$scene" "$ck"
    ln -sfn "$ck" "$WORK/weights/giga_$scene.pt"
  done
  GIGA_ID=giga-self GIGA_TYPE=giga GIGA_SELF=1 SCENES="$SCENES" bash "$HERE/../giga/run.sh" all
}

case "$STAGE" in
  env) bash "$HERE/../giga/run.sh" env ;;
  code) prepare ;;
  data) data ;;
  train) prepare; train ;;
  eval) prepare; evaluate ;;
  all) prepare; data; train; evaluate ;;
esac
