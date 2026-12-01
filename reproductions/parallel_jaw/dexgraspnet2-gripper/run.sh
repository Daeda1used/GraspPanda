#!/usr/bin/env bash
# DexGraspNet 2.0 (CoRL 2024), parallel-gripper model
#
# Runs the official implementation with the released weights OURS_gripper on the RealSense views
# of the GraspNet-1Billion test split (paper Table 2). src/eval/eval_gripper.py writes 1024
# grasps per view in the graspnetAPI layout, and the predictions are evaluated with the
# GraspPanda evaluator. The released configuration sets data.render: 1. The input is rendered
# depth (realsense/depth_gt of the DexGraspNet 2.0 scenes).
#
# Stages:
#   setup    run the setup stage of ../../dexterous/dexgraspnet2: conda environment repro-dexgn2,
#            clone at 26ecd76, data folder with links into the dataset
#   weights  copy OURS_gripper from the dataset and verify its SHA-256, link est/ next to the
#            checkpoint to out/est (eval_gripper.py writes its predictions there)
#   infer    run src/eval/eval_gripper.py --ckpt ... --split test_<split> --eval 0 (GPU)
#   score    run python -m tools.compare_with_official --predictions out/est --camera realsense
#            --split test_<split> (CPU, requires GraspPanda in the active environment)
#   authors-scene SPLIT SCENE
#            optional, not part of all: run GraspNetEval(root='data').eval_scene of graspnetAPI
#            on one scene
#   all      setup, weights, infer, score
#
# Data:
#   https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0 in $GRASPPANDA_DATA/dexgraspnet2:
#   DexGraspNet2.0-ckpts/ (DexGraspNet2.0-ckpts.tar), scenes/ with scenes 0100-0189 (depth_gt,
#   label_gt, edge_gt, meta) and meshdata/ (meshdata.tar.gz).
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b for
#   score: scenes/ (annotations of scenes 100-189), models/ and dex_models/.
#
# Time (one RTX 3090): inference 3 h 39 min for test seen (240 batches of 32 views). Each split
#   has 240 batches.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root      default: $GRASPPANDA_DATA/graspnet1b
#   WORKERS                     processes of score          default: 8
#   GRASPPANDA_CACHE            cache of the evaluator      default: ~/.cache/grasppanda
#   CUDA_HOME                   CUDA 11 toolkit of setup    default: /usr/local/cuda-11.8
#
# Usage: bash run.sh [help|check|setup|weights|infer|score|all] [seen|similar|novel]
#        bash run.sh authors-scene seen 100
#   Without a split, a stage runs on the three test splits.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init dexgraspnet2-gripper "$@"
SPLITS=${2:-seen similar novel}
DGN2=$HERE/../../dexterous/dexgraspnet2/run.sh
SRC=$DATA_ROOT/dexgraspnet2/DexGraspNet2.0-ckpts/OURS_gripper
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
CODE=$(dirname "$WORK")/dexgraspnet2/code # clone of ../../dexterous/dexgraspnet2
D=$(dirname "$WORK")/dexgraspnet2/data    # data folder of the clone (./data)
W=$WORK/weights/OURS_gripper
HF=https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0
NEEDS=(
  "$SRC/ckpt/ckpt_50000.pth|DexGraspNet2.0-ckpts.tar of $HF"
  "$DATA_ROOT/dexgraspnet2/scenes/scene_0100/realsense/depth_gt|test scenes of $HF"
  "$DATA_ROOT/dexgraspnet2/meshdata|meshdata.tar.gz of $HF (infer stage, pose refinement)"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|CUDA 11 toolkit for the environment of ../../dexterous/dexgraspnet2, or set CUDA_HOME"
  "$G1B/scenes/scene_0189/realsense/annotations|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html (score stage)"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
)
case "$STAGE" in
  help | -h | --help | check | all | setup | weights | infer | score | authors-scene) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
for s in $SPLITS; do
  case $s in
    seen | similar | novel) ;;
    *)
      echo "unknown split '$s': seen, similar or novel" >&2
      exit 2
      ;;
  esac
done
if [ "$STAGE" = authors-scene ]; then # arguments are validated before setup runs
  : "${2:?usage: bash run.sh authors-scene <split> <scene id>}" "${3:?usage: bash run.sh authors-scene <split> <scene id>}"
fi
NEED_GRASPPANDA=1   # check reports whether the active Python environment imports grasppanda
repro_common_stages

E=$(repro_env_prefix dexgn2)
PY=$E/bin/python
if repro_stage setup || repro_stage infer || [ "$STAGE" = authors-scene ]; then
  bash "$DGN2" setup # environment, clone and data folder with links to scenes 0100-0189
fi
if repro_stage weights || repro_stage infer; then
  mkdir -p "$W/ckpt" "$WORK/out/est"
  [ -s "$W/ckpt/ckpt_50000.pth" ] || cp "$SRC/ckpt/ckpt_50000.pth" "$W/ckpt/"
  [ -s "$W/config.yaml" ] || cp "$SRC/config.yaml" "$W/"
  sha256sum -c --quiet <<SUMS
536fd996ac351a54d93fb042a6b2080aaf123b12abe58e4d3be18f1105e730c5  $W/ckpt/ckpt_50000.pth
b8d79a1b7dd6779934f1401758531e6372624385da16ed51b81e3d22e2e31e0b  $W/config.yaml
SUMS
  ln -sfn "$WORK/out/est" "$W/est" # eval_gripper.py writes est/ next to the checkpoint folder
fi
if repro_stage infer; then
  for s in $SPLITS; do
    (cd "$CODE" && PATH=$E/bin:$PATH "$PY" src/eval/eval_gripper.py --ckpt "$W/ckpt/ckpt_50000.pth" \
      --split "test_$s" --eval 0 2>&1 | tee "$WORK/out/infer_test_$s.log")
  done
fi
if repro_stage score; then
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  for s in $SPLITS; do
    GRASPPANDA_GRASPNET1B_ROOT="$G1B" python -m tools.compare_with_official \
      --predictions "$WORK/out/est" --camera realsense --split "test_$s" --workers "${WORKERS:-8}" \
      --out "$WORK/out/ours_test_$s" 2>&1 | tee "$WORK/out/score_test_$s.log"
  done
fi
if [ "$STAGE" = authors-scene ]; then
  # The --eval path of eval_gripper.py (GraspNetEval(root='data').eval_scene) on one scene.
  # graspnetAPI reads data/dex_models, linked to dex_models/ of GraspNet-1Billion.
  [ -e "$D/dex_models" ] || ln -s "$G1B/dex_models" "$D/dex_models"
  s=${2:?usage: bash run.sh authors-scene <split> <scene id>}
  scene=${3:?usage: bash run.sh authors-scene <split> <scene id>}
  cd "$CODE" && "$PY" -c "
import sys, numpy as np
from graspnetAPI.graspnet_eval import GraspNetEval
s, sid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
acc = GraspNetEval(root='data', camera='realsense', split='test_' + s).eval_scene(scene_id=sid, dump_folder=out + '/est')
a = np.array(acc); np.save(out + f'/authors_eval_scene_{sid:04d}.npy', a); print('scene', sid, 'AP', a.mean() * 100)
" "$s" "$scene" "$WORK/out" 2>&1 | grep -v Warning | tee "$WORK/out/authors_eval_scene_$scene.log"
fi
