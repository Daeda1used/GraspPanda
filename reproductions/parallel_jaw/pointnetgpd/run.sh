#!/usr/bin/env bash
# PointNetGPD (ICRA 2019), revision by the GraspNet-1Billion authors
#
# Runs graspnet/PointNetGPD_revised with its classifier main_lr_5.model on the GraspNet-1Billion
# test split (scenes 100-189, 256 views each), RealSense or Kinect. inference.py samples 2000
# grasps per frame in Darboux frames, applies its model-free collision filter (voxel size
# 0.005, approach distance 0.03, threshold 0.01) and the PointNet classifier, and writes the
# grasps in the graspnetAPI layout. The predictions are evaluated with the GraspPanda
# evaluator.
#
# Stages:
#   code     clone graspnet/PointNetGPD_revised at d9d47f6, apply code.patch and verify the
#            SHA-256 of assets/learned_models/main_lr_5.model. code.patch changes inference.py:
#            arguments for paths, camera, model, GPU and scene range, frame shards, existing
#            frames skipped, network under no_grad in chunks of crops, (G, 17) float32 output,
#            unused import of model.dataset removed (it requires python-pcl)
#   env      create the conda environment repro-pn2 (Python 3.8, PyTorch 1.13.1+cu117), shared
#            with ../fgc-graspnet and ../rgb-matters
#   infer    run inference.py in SHARDS parallel processes on the 23,040 frames (GPU)
#   filter   run unit_axes.py: copy the predictions without the grasps whose rotation matrix is
#            not orthonormal, counts in <dump>_unit/unit_axes.json
#   score    run python -m tools.compare_with_official on the filtered predictions for test
#            seen, test similar and test novel (CPU, requires GraspPanda in the active
#            environment)
#   all      code, env, infer, filter, score
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ for infer, models/ and dex_models/ for score.
#
# Time (one RTX 3090): infer with 5 processes 6.7 h for RealSense and about 9 h for Kinect.
#   Normals, Darboux frames and the collision filter run on the CPU. filter and score about
#   15 min.
# GPU memory: about 0.8 GB per inference process, of which PyTorch allocates 0.21 GiB with
#   chunks of 32 crops.
#
# Options:
#   CAMERA                      realsense | kinect              default: realsense
#   MODEL                       classifier in learned_models/   default: main_lr_5
#   SHARDS                      parallel processes of infer     default: 5
#   SCORE_WORKERS               processes of score              default: 8
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: [CAMERA=kinect] bash run.sh [help|check|code|env|infer|filter|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init pointnetgpd "$@"
C=$WORK/code
COMMIT=d9d47f6315b44b8c3f87d42f43f798b51526006c
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
SHARDS=${SHARDS:-5}
CAMERA=${CAMERA:-realsense}
MODEL=${MODEL:-main_lr_5}
DUMP=$WORK/out/dump_${CAMERA}_$MODEL
UNIT=${DUMP}_unit
NEEDS=(
  "$G1B/scenes/scene_0189/$CAMERA|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
)
case "$STAGE" in
  help | -h | --help | check | all | code | env | infer | filter | score) ;;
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

ndone() { find "$DUMP" -name '[0-9][0-9][0-9][0-9].npy' 2>/dev/null | wc -l || true; }

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/graspnet/PointNetGPD_revised "$C"
  git -C "$C" checkout -q "$COMMIT"
  if git -C "$C" diff --quiet -- inference.py; then
    git -C "$C" apply "$HERE/code.patch"
  fi
  repro_sha256 "$C/assets/learned_models/main_lr_5.model" \
    af9fa3ea58efa14d1e8161b14233058a9208df563dbcb4c23f3c484615bbbcbf
}

do_env() { # the environment is shared with ../fgc-graspnet and ../rgb-matters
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

do_infer() {
  if [ "$(ndone)" = 23040 ]; then # inference.py loads the model on the GPU before it skips frames
    echo "all 23040 frames exist in $DUMP"
    return 0
  fi
  activate
  mkdir -p "$WORK/out"
  cd "$C"
  local s pids=() p
  for ((s = 0; s < SHARDS; s++)); do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python inference.py --dataset_root "$G1B" \
      --camera "$CAMERA" --dump_dir "$DUMP" --model "assets/learned_models/$MODEL.model" \
      --scene_start 100 --scene_end 190 --shard "$s" --num_shards "$SHARDS" --chunk 32 \
      >"$WORK/out/$(basename "$DUMP")_shard$s.log" 2>&1 &
    pids+=("$!")
  done
  for p in "${pids[@]}"; do wait "$p" || true; done # the frame count reports a failed process
  local n
  n=$(ndone)
  [ "$n" = 23040 ] || {
    echo "$n of 23040 frames written, see $WORK/out/$(basename "$DUMP")_shard*.log" >&2
    exit 1
  }
}

do_filter() {
  [ -f "$UNIT/unit_axes.json" ] && return 0
  activate
  python "$HERE/unit_axes.py" "$DUMP" "$UNIT"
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
    [ -f "$WORK/out/eval/$(basename "$UNIT")_$split.json" ] && continue
    GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
      python -m tools.compare_with_official --predictions "$UNIT" --camera "$CAMERA" \
      --split "$split" --workers "${SCORE_WORKERS:-8}" \
      --out "$WORK/out/eval/$(basename "$UNIT")_$split.npy"
  done
  for split in test_seen test_similar test_novel; do
    python -c "import json, sys; print(sys.argv[2], json.load(open(sys.argv[1]))['ours'])" \
      "$WORK/out/eval/$(basename "$UNIT")_$split.json" "$split"
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage infer; then (do_infer); fi
if repro_stage filter; then (do_filter); fi
if repro_stage score; then (do_score); fi
