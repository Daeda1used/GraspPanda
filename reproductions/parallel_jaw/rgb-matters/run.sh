#!/usr/bin/env bash
# RGB Matters / RGBD-Grasp (ICRA 2021)
#
# Runs the official implementation with the released RGB-only weights kn_no_norm_76800.pth,
# trained on Kinect images, on the RealSense test split of GraspNet-1Billion (scenes 100-189,
# 256 views each). dump_graspnet.py, added by code.patch, runs the network call of demo.py and
# convert_grasp() (AVN heatmap, FAS width and depth search, collision and empty-grasp filters,
# NMS) on each frame and saves the grasps in the graspnetAPI layout. The predictions are
# evaluated with the GraspPanda evaluator. Collision filter on: the collision and empty-grasp
# filters of FAS.
#
# Stages:
#   code     clone GouMinghao/rgb_matters at 2e17672 and apply code.patch
#   env      create the conda environment repro-pn2 (Python 3.8, PyTorch 1.13.1+cu117), shared
#            with ../fgc-graspnet and ../pointnetgpd
#   weights  download kn_no_norm_76800.pth and rs_norm_56400.pth from the Google Drive folder
#            of the repository README with gdown and verify their SHA-256
#   dump     run dump_graspnet.py in SHARDS parallel processes (CPU with DEVICE=cpu)
#   score    run python -m tools.compare_with_official on test seen, test similar and test
#            novel (CPU, requires GraspPanda in the active environment)
#   all      code, env, weights, dump, score
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ of all 190 scenes for dump (the graspnetAPI index with split="all" reads
#   object_id_list.txt of each scene), models/ and dex_models/ for score.
#
# Time (CPU): dump 3.6 h with 16 processes (FAS=demo), about 12.5 h with 6 processes
#   (FAS=default, 10 to 12 s per frame and process). score 16 min with 8 processes
#   (FAS=default), about 21 min with 6 processes (FAS=demo).
# GPU memory: none with DEVICE=cpu.
#
# Options:
#   FAS                         demo: convert_grasp() arguments of demo.py, at most 30 grasps
#                               per frame. default: defaults of convert_grasp(), at most 200
#                               grasps per frame                default: demo
#   DEVICE                      device of the network. With cuda:0 and FAS=demo the collision
#                               check also runs on the GPU      default: cpu
#   SHARDS                      parallel processes of dump      default: 6
#   CAMERA                      camera of the test split        default: realsense
#   WEIGHT                      RGB-only weights in weights/    default: kn_no_norm_76800.pth
#   SCORE_WORKERS               processes of score              default: 6
#   TORCH_HOME                  download folder of torchvision
#                               default: $GRASPPANDA_REPRO/rgb-matters/torch
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: [FAS=default] bash run.sh [help|check|code|env|weights|dump|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init rgb-matters "$@"
C=$WORK/code
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
FAS=${FAS:-demo}
DEVICE=${DEVICE:-cpu}
SHARDS=${SHARDS:-6}
CAMERA=${CAMERA:-realsense}
WEIGHT=${WEIGHT:-kn_no_norm_76800.pth}
DUMP=$WORK/out/dump_${CAMERA}_${WEIGHT%.pth}_fas-$FAS
declare -A GDRIVE=(
  [kn_no_norm_76800.pth]=1r3-4qLo17qrNjaAErqmtXxhbd38CLPLv
  [rs_norm_56400.pth]=1H4JF3saXgbP5FfYlaXctbsF-6onx_MUz
)
declare -A SHA=(
  [kn_no_norm_76800.pth]=1755845de6dc68645fc6eeed7f24d232e3acf40af310506c471f91c08c2f0f51
  [rs_norm_56400.pth]=ad8e782c0e248193bb19aa6ecb7d9e4ee8021a5318cc4868ebc3509f37430e37
)
NEEDS=(
  "$G1B/scenes/scene_0189/$CAMERA|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/scenes/scene_0000/object_id_list.txt|GraspNet-1Billion training scenes (the graspnetAPI index of the dump stage reads all 190 scenes)"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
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
  conda activate "$(repro_env pn2)"
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/GouMinghao/rgb_matters "$C"
  git -C "$C" checkout -q 2e176728f6dae5e878447240ce6a2423bf770f36
  [ -f "$C/dump_graspnet.py" ] || git -C "$C" apply "$HERE/code.patch"
}

do_env() { # the environment is shared with ../fgc-graspnet and ../pointnetgpd
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env pn2) " && return 0
  conda create -y -n "$(repro_env pn2)" -c conda-forge --override-channels python=3.8 pip
  activate
  pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
  SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True \
    pip install graspnetAPI==1.2.11 ipdb==0.13.13 gdown==5.2.0
  pip install numpy==1.23.5 numba==0.56.4 llvmlite==0.39.1 scipy==1.10.1 open3d==0.17.0 \
    opencv-python==4.8.1.78 tensorboard==2.14.0 pyyaml tqdm transforms3d==0.3.1 trimesh==4.12.2 \
    Pillow==10.4.0
}

do_weights() {
  local f
  activate
  mkdir -p "$WORK/weights"
  for f in kn_no_norm_76800.pth rs_norm_56400.pth; do
    [ -f "$WORK/weights/$f" ] || gdown "${GDRIVE[$f]}" -O "$WORK/weights/$f"
    repro_sha256 "$WORK/weights/$f" "${SHA[$f]}"
  done
}

do_dump() {
  activate
  # FastPose loads the ImageNet ResNet-50 of torchvision at construction
  export TORCH_HOME=${TORCH_HOME:-$WORK/torch}
  local gpu=$CUDA_VISIBLE_DEVICES s pids=() p n
  if [ "$DEVICE" = cpu ]; then gpu=""; fi # DEVICE=cpu hides the GPUs from the processes
  mkdir -p "$WORK/out"
  cd "$C"
  for ((s = 0; s < SHARDS; s++)); do
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python -u dump_graspnet.py --dataset_root "$G1B" --resume "$WORK/weights/$WEIGHT" \
      --camera "$CAMERA" --dump_dir "$DUMP" --fas "$FAS" --device "$DEVICE" --shard "$s" \
      --num_shards "$SHARDS" >"$WORK/out/$(basename "$DUMP")_shard$s.log" 2>&1 &
    pids+=("$!")
  done
  for p in "${pids[@]}"; do wait "$p" || true; done # the frame count reports a failed process
  n=$(find "$DUMP" -name '[0-9][0-9][0-9][0-9].npy' 2>/dev/null | wc -l || true)
  [ "$n" = 23040 ] || {
    echo "$n of 23040 frames written, see $WORK/out/$(basename "$DUMP")_shard*.log" >&2
    exit 1
  }
}

do_score() {
  local split
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  for split in test_seen test_similar test_novel; do
    [ -f "$WORK/out/eval/$(basename "$DUMP")_$split.json" ] && continue
    GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
      python -m tools.compare_with_official --predictions "$DUMP" --camera "$CAMERA" \
      --split "$split" --workers "${SCORE_WORKERS:-6}" \
      --out "$WORK/out/eval/$(basename "$DUMP")_$split.npy"
  done
  for split in test_seen test_similar test_novel; do
    python -c "import json, sys; print(sys.argv[2], json.load(open(sys.argv[1]))['ours'])" \
      "$WORK/out/eval/$(basename "$DUMP")_$split.json" "$split"
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage weights; then (do_weights); fi
if repro_stage dump; then (do_dump); fi
if repro_stage score; then (do_score); fi
