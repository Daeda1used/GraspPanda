#!/usr/bin/env bash
# CADGrasp (NeurIPS 2025): training data and training of the IBS diffusion model
#
# Generates the training data of the IBS diffusion model (LASDiffusion) and trains the model with the
# official implementation (matthewmzy/CADGrasp at ce234ac), for the 1/1000 setting of the DexGraspNet 2.0
# benchmark (paper Table 1). The IBS model has no released weights. The grasp-point network of that
# setting (DexGraspNet2.0-ckpts/SCALING_GRASP_OURS_1000/ckpt/ckpt_50000.pth, loaded by
# experiment_bashes/main_result.sh) is part of the released DexGraspNet 2.0 weights.
# graspness_sample.py: cadgrasp/baseline/network/graspness_sample.py, which baseline/network/model.py
# imports, is not in the main branch at ce234ac. setup takes the file from the dev branch (c556d46,
# identical to src/network/graspness_sample.py of DexGraspNet 2.0 at 26ecd76) and renames its imports
# from src. to cadgrasp.baseline.
# code.patch: in thirdparty/LASDiffusion, gradient accumulation, resuming from recent/last.ckpt, the
# view-filter switch, an mmap read of the IBS files, a num_workers option, a checkpoint at optimizer
# step 300, a STOP file and a check of the training-set size. In the simulator, a headless Isaac Gym
# simulation without a graphics device (ISAACGYM_GRAPHICS_DEVICE=<id> sets one).
#
# Stages (fps to train run setup first):
#   setup     Runs the setup stage of ../dexgraspnet2 (conda environment repro-dexgn2 and its data
#             folder, both shared with this method). Clones the code with its four submodules and
#             installs it with pip install --no-deps -e. Applies code.patch, adds graspness_sample.py
#             and copies the released 1/1000 network (SHA-256 verified).
#   fps       README Step 3.2 (2): farthest-point sampling (FPS) of the training grasps of scenes 0-99
#             in NCPU processes on the CPU. The optional Isaac Gym success filter of Step 3.2 (1) is
#             not applied.
#   ibs       README Step 3.2 (3): IBS voxels on the GPU, one scene per call. SHARD=k/N computes every
#             N-th scene, starting at scene k (one shard per GPU). Exits with status 3 if a scene of the
#             shard has no IBS file. Run setup once before starting several shards in parallel.
#   netin     Network input of the training scenes 0-99 with the script of README Step 3.1. IBS_Dataset
#             and annotate_ibs_for_view.py read it.
#   annotate  Stage 4 of src/cadgrasp/ibs/scripts/README.md: the IBS visible from each camera view
#             (ibsdata/scene_valid_ids), read by the training with the view filter. ANN_WORKERS processes
#             on the GPU for the scenes ANN_START to ANN_END.
#   train     LASDiffusion with the settings of train.sh: 4 items x 16 IBS = 64 samples per GPU, learning
#             rate 6e-5, 130 epochs (paper App. A.1). c GPUs (CUDA_VISIBLE_DEVICES) x k = 8 / c
#             accumulated batches give the 512 samples per optimizer step of train.sh (8 GPUs). c is 1,
#             2, 4 or 8. Resumes from the last checkpoint. View filter on (LAS_VIEW_FILTER=0: off).
#   predict   Exits with status 2. At ce234ac the launcher of README Step 5
#             (predict_dexterous_all_cates.py) calls src/eval/predict_dexterous_all.py, and the
#             repository holds this script under src/cadgrasp/baseline/eval/ (README.md, Notes).
#   isaac     Exits with status 2. The launcher of README Step 6
#             (evaluate_dexterous_all_cates.py) calls src/eval/evaluate_dexterous_all.py. Step 7
#             (print_dexterous_results.py) prints the results of Step 6.
#   all       setup to train, then the message of predict and isaac
#
# Data: https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0 extracted into
#   $GRASPPANDA_DATA/dexgraspnet2 (see ../dexgraspnet2): DexGraspNet2.0-ckpts/
#   (DexGraspNet2.0-ckpts.tar), the training scenes scenes/scene_0000 to scene_0099 (scenes_0.tar.gz),
#   dex_grasps_new/ (dex_grasps_new.tar.gz) and meshdata/ (meshdata.tar.gz, read by ibs). The generated
#   data (fps_sampled_indices, ibsdata, network inputs) is written to the data folder of ../dexgraspnet2
#   under $GRASPPANDA_REPRO.
# Time (one RTX 3090): ibs about 0.27 s per grasp (127 s for the 479 grasps of scene 0; 413,435 grasps
#   after FPS); annotate about 31 s per scene with one process; train 1.70 s per 64-sample step on one
#   GPU. 130 epochs are 101,530 optimizer steps of 512 samples (view filter on), an estimated 4, 8 or
#   16 days on 4, 2 or 1 GPUs.
# GPU memory: ibs 3.45 GB on scene 0 and 8-11 GB on the scenes with the most grasps; annotate 3.6 GB
#   per process; train 19.4 GB per GPU (15.69 GiB allocated, 18.10 GiB reserved).
# Disk: IBS voxels 79.38 GB; network inputs of the training scenes 16.39 GB; checkpoints about 0.3 GB
#   each, about 42 GB for 130 epochs.
#
# Options:
#   NCPU=16                    processes of fps and netin
#   SHARD=k/N                  ibs: every N-th scene, starting at scene k (default: 0/1)
#   ANN_WORKERS=1              annotate: processes on the GPU
#   ANN_START=0 ANN_END=100    annotate: scene range
#   LAS_VIEW_FILTER=1          train: 1 with the view filter, 0 without
#   LAS_EXPECT_ITEMS=<n>       train: expected number of training items (default: 24972 with the view
#                              filter, 25088 without; empty: no check)
#   NW=<n>                     train: data-loader workers (default: the rule of the official trainer,
#                              which gives 1)
#
# Usage: bash run.sh [help|check|setup|fps|ibs|netin|annotate|train|predict|isaac|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init cadgrasp "$@"
COMMIT=ce234ac421fe5778d0d23ba74bdb686784a7c966
DGN2=$HERE/../dexgraspnet2/run.sh
SRC=$DATA_ROOT/dexgraspnet2               # the extracted dataset, read only
DATA=$(dirname "$WORK")/dexgraspnet2/data # the data folder of ../dexgraspnet2, ./data of the code
DGN=$WORK/weights/DexGraspNet2.0-ckpts/SCALING_GRASP_OURS_1000/ckpt/ckpt_50000.pth
HF=https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0
NEEDS=(
  "$SRC/DexGraspNet2.0-ckpts/SCALING_GRASP_OURS_1000/ckpt/ckpt_50000.pth|DexGraspNet2.0-ckpts.tar of $HF"
  "$SRC/scenes/scene_0000/realsense|the training scenes 0000-0099 of $HF, in scenes_0.tar.gz"
  "$SRC/dex_grasps_new|dex_grasps_new.tar.gz of $HF"
  "$SRC/meshdata|meshdata.tar.gz of $HF (ibs)"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|CUDA 11 toolkit for the environment of ../dexgraspnet2 (CUDA_HOME, default /usr/local/cuda-11.8)"
)
case "$STAGE" in
  help | -h | --help | check | all | setup | fps | ibs | netin | annotate | train | predict | isaac) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
# predict and isaac exit with status 2: at ce234ac the launchers of README Steps 5 and 6 start
# `python src/eval/...` through os.system, and the repository holds these scripts under
# src/cadgrasp/baseline/eval/ (README.md, Notes). Both stages exit with status 2 before anything is
# written.
not_provided() {
  echo "The predict and isaac stages do not run. At ce234ac the launchers of README Steps 5 and 6" >&2
  echo "call scripts under src/eval/, a folder that the repository does not contain (README.md, Notes)." >&2
}
case "$STAGE" in
  predict | isaac)
    not_provided
    exit 2
    ;;
esac
repro_common_stages

E=$(repro_env_prefix dexgn2)
PY=$E/bin/python
bash "$DGN2" setup
[ -d "$WORK/code/.git" ] || git clone --recursive https://github.com/matthewmzy/CADGrasp.git "$WORK/code"
# checkout and submodules only when needed: ibs shards started together would race on git's locks
if [ "$(git -C "$WORK/code" rev-parse HEAD)" != "$COMMIT" ] || [ ! -e "$WORK/code/thirdparty/LASDiffusion/.git" ]; then
  git -C "$WORK/code" checkout -q "$COMMIT" && git -C "$WORK/code" submodule update --init --recursive
fi
"$PY" -c "import cadgrasp" 2>/dev/null || "$E/bin/pip" install --no-deps -e "$WORK/code"
# code.patch spans the CADGrasp repository and its LASDiffusion submodule: patch -p1, unless already applied
(cd "$WORK/code" && { patch -p1 -R --dry-run -s -f <"$HERE/code.patch" >/dev/null 2>&1 || patch -p1 -N -s <"$HERE/code.patch"; })
ln -sfn "$DATA" "$WORK/code/data"
# graspness_sample.py (see the header): the file of the dev branch, imports renamed.
# src/network/graspness_sample.py of DexGraspNet 2.0 at 26ecd76 has the same bytes and is the source if
# the clone lacks the dev commit; the SHA-256 check covers both sources
GS=$WORK/code/src/cadgrasp/baseline/network/graspness_sample.py
if [ ! -s "$GS" ]; then
  CAD_DEV=c556d4694197ed803e755f7c0e9132dfc7c545c7
  DGN2_COMMIT=26ecd76121e3c8218ad53db9840cf34f6b81b076
  DGN2_CODE=$(dirname "$WORK")/dexgraspnet2/code
  if git -C "$WORK/code" cat-file -e "$CAD_DEV:src/network/graspness_sample.py" 2>/dev/null; then
    git -C "$WORK/code" show "$CAD_DEV:src/network/graspness_sample.py" >"$GS.orig"
  elif [ -d "$DGN2_CODE/.git" ]; then
    git -C "$DGN2_CODE" show "$DGN2_COMMIT:src/network/graspness_sample.py" >"$GS.orig"
  else
    curl -fsSL "https://raw.githubusercontent.com/PKU-EPIC/DexGraspNet2/$DGN2_COMMIT/src/network/graspness_sample.py" -o "$GS.orig"
  fi
  echo "5ce157563d06f4c985f6ace81bc94518e75ecd22f907203f0bb91a01d2395a18  $GS.orig" | sha256sum -c --quiet
  sed 's/^from src\./from cadgrasp.baseline./' "$GS.orig" >"$GS.new" && mv "$GS.new" "$GS" && rm -f "$GS.orig"
fi
# grasp-point network of the 1/1000 setting: released weights (DexGraspNet2.0-ckpts.tar, SCALING_GRASP_OURS_1000)
if [ ! -s "$DGN" ]; then
  mkdir -p "$WORK/weights/DexGraspNet2.0-ckpts"
  cp -r "$SRC/DexGraspNet2.0-ckpts/SCALING_GRASP_OURS_1000" "$WORK/weights/DexGraspNet2.0-ckpts/"
fi
echo "1a34734edd894e2800b45396abf4829ea9cffb0f0f7a2362e6abbe2de3418319  $DGN" | sha256sum -c --quiet

train_scenes() { # training scenes 0-99 in the data folder: links to every file of the scenes of the dataset
  local i s o f
  for i in $(seq -f %04g 0 99); do
    s=$SRC/scenes/scene_$i
    o=$DATA/scenes/scene_$i
    [ -d "$s/realsense" ] || {
      echo "missing $s: extract the training scenes of $HF into $SRC" >&2
      exit 3
    }
    mkdir -p "$o/realsense"
    for f in "$s"/realsense/*; do [ -e "$o/realsense/${f##*/}" ] || ln -s "$f" "$o/realsense/"; done
    for f in "$s"/*; do [ "${f##*/}" = realsense ] || [ -e "$o/${f##*/}" ] || ln -s "$f" "$o/"; done
  done
}

cd "$WORK/code"
if repro_stage fps; then
  train_scenes
  OMP_NUM_THREADS=2 "$PY" src/cadgrasp/ibs/scripts/batch_fps_sample_grasps.py --scene_start 0 --scene_end 100 \
    --num_workers "${NCPU:-16}"
fi
if repro_stage ibs; then # scenes already written are skipped by the script
  SH=${SHARD:-0/1}
  for i in $(seq "${SH%/*}" "${SH#*/}" 99); do
    "$PY" src/cadgrasp/ibs/scripts/batch_calculate_ibs.py --scene_start "$i" --scene_end $((i + 1)) --device cuda:0
  done
  # the script reports a scene that fails (e.g. without meshdata) and exits 0: check the files of the shard
  miss=0
  for i in $(seq "${SH%/*}" "${SH#*/}" 99); do
    [ -s "$DATA/ibsdata/ibs/scene_$(printf %04d "$i").npy" ] || {
      echo "ibs: no IBS file for scene_$(printf %04d "$i")" >&2
      miss=$((miss + 1))
    }
  done
  [ "$miss" = 0 ] || exit 3
fi
if repro_stage netin; then
  train_scenes
  PATH=$E/bin:$PATH OMP_NUM_THREADS=2 "$PY" -m src.cadgrasp.baseline.preprocess.compute_network_input_all \
    --dataset graspnet --scene_id_start 0 --scene_id_end 100 --n_cpu "${NCPU:-16}"
fi
if repro_stage annotate; then # views already written are skipped by the script
  GIDS=$(seq -s, 1 "${ANN_WORKERS:-1}" | sed 's/[0-9]\+/0/g') # --gpu_ids 0 repeated: all on the one GPU
  "$PY" src/cadgrasp/ibs/scripts/annotate_ibs_for_view.py --scene_start "${ANN_START:-0}" --scene_end "${ANN_END:-100}" \
    --gpu_ids "$GIDS" --ibs_path "$DATA/ibsdata" --scene_path "$DATA/scenes" --output_path "$DATA/ibsdata/scene_valid_ids"
fi
if repro_stage train; then
  # train.sh: 8 GPUs x --batch_size 4 items x --ibs_load_per_scene 16 = 64 samples per GPU, 512 per step.
  # This stage: c GPUs (CUDA_VISIBLE_DEVICES) x k accumulated batches with c * k = 8 (code.patch: the loss
  # of each batch is divided by the number of batches in its group, k or fewer at the end of an epoch;
  # clip, step, EMA and zero_grad on the last batch of the group; no DDP gradient sync before it). The
  # network normalizes with GroupNorm (no BatchNorm), and the optimizer step uses the mean of the c x k
  # batch gradients. Random draws differ from an 8-GPU run. 130 epochs (paper App. A.1; default of
  # train.py: 200000). Checkpoints (about 0.3 GB each): one per epoch in
  # weights/LASDiffusion/LEAP_dif/history, the 10 most recent and last.ckpt in .../recent, and
  # sanity_step300.ckpt at optimizer step 300. A resumed run (continue_training) restores model, EMA,
  # optimizer and epoch; the checkpoint does not store the random states. To change c,
  # `touch weights/LASDiffusion/LEAP_dif/STOP`: the run ends after the checkpoint of the current epoch,
  # and a relaunch recomputes k.
  C=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
  K=$((8 / C))
  [ $((C * K)) = 8 ] || {
    echo "CUDA_VISIBLE_DEVICES lists $C GPUs. The train stage requires 1, 2, 4 or 8 GPUs." >&2
    exit 2
  }
  RESF=$WORK/weights/LASDiffusion
  mkdir -p "$RESF/LEAP_dif"
  rm -f "$RESF/LEAP_dif/STOP"
  # View filter, on by default: LAS_VIEW_FILTER, read by the trainer (code.patch). 1: use_view_filter=True
  # with the annotation in LAS_VALID_IDS_PATH (src/cadgrasp/ibs/scripts/README.md, Stage 4 "View
  # Annotation (LASDiffusion Training Prerequisite)"). 0: the default of the trainer
  # (thirdparty/LASDiffusion/network/model_trainer.py: use_view_filter=False); train.sh does not set it.
  # Items with ibs_load_per_scene 16: with the filter, the views with at least 16 visible IBS (24,972 for
  # scenes 0-99); without it, 98 of the 100 scenes x 256 views = 25,088 (scene_0023 has 8 IBS,
  # scene_0056 13). The run stops if the count differs from LAS_EXPECT_ITEMS (default: these counts;
  # empty: no check). A resumed run keeps the setting it started with.
  export LAS_VIEW_FILTER=${LAS_VIEW_FILTER:-1} LAS_VALID_IDS_PATH=$DATA/ibsdata/scene_valid_ids
  case "$LAS_VIEW_FILTER" in
    1) export LAS_EXPECT_ITEMS=${LAS_EXPECT_ITEMS-24972} ;;
    0) export LAS_EXPECT_ITEMS=${LAS_EXPECT_ITEMS-25088} ;;
    *)
      echo "LAS_VIEW_FILTER must be 1 or 0." >&2
      exit 2
      ;;
  esac
  VF=$RESF/LEAP_dif/view_filter
  [ -s "$VF" ] || echo "$LAS_VIEW_FILTER" >"$VF"
  [ "$(cat "$VF")" = "$LAS_VIEW_FILTER" ] || {
    echo "The run in $RESF/LEAP_dif started with LAS_VIEW_FILTER=$(cat "$VF"). It does not resume with $LAS_VIEW_FILTER." >&2
    exit 2
  }
  printf '%s GPUs %s: c=%s k=%s num_workers=%s view_filter=%s items=%s\n' "$(date '+%F %T')" "$CUDA_VISIBLE_DEVICES" \
    "$C" "$K" "${NW:-released}" "$LAS_VIEW_FILTER" "$LAS_EXPECT_ITEMS" >>"$RESF/LEAP_dif/launches.log"
  (cd "$WORK/code/thirdparty/LASDiffusion" && PYTHONPATH=$WORK/code/thirdparty:$PWD "$PY" train.py --verbose False \
    --batch_size 4 --ibs_load_per_scene 16 --lr 6e-5 --model_mode diffusion --name LEAP_dif --continue_training True \
    --training_epoch 130 --accumulate_grad "$K" ${NW:+--num_workers "$NW"} --sanity_ckpt_step 300 \
    --results_folder "$RESF" --ibs_path "$DATA/ibsdata" --scene_pc_path "$DATA/scenes")
fi
if [ "$STAGE" = all ]; then not_provided; fi # all ends after train
