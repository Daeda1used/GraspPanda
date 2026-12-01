#!/usr/bin/env bash
# GraRe (arXiv 2026)
#
# Runs the official implementation with the released weights for RNGNet on the GraspNet-1Billion
# test split, RealSense (scenes 100-189, 256 views each), with lambda 0.5 (row RNGNet /
# RealSense of Table 1 of the paper). The frozen detector is RNGNet with its released RealSense
# weights, NMS 3 cm / 30 deg, no collision filter. GraRe computes the test features (analytic
# labels and local geometry, MobileSAM object clouds, frozen Point-MAE pooling) and re-ranks the
# detector candidates. The GraspPanda evaluator evaluates the detector candidates and the
# re-ranked candidates.
#
# Stages:
#   code        clone GraRe at 86a2361 and, into code/external/, graspnetAPI (eb57dd2), MobileSAM
#               (f706ad9) and RNGNet (b3ad0f0)
#   env         create the conda environment repro-grare (Python 3.12, PyTorch 2.12.1+cu130) and
#               install GraRe, graspnetAPI and MobileSAM from code/
#   weights     download the GraRe weights for RNGNet / RealSense (Hugging Face, revision
#               7716a85) and pretrain.pth of Point-MAE (GitHub release). Verify the SHA-256 of
#               these files and of the MobileSAM and RNGNet weights in the clones
#   assets      create the GraRe asset workspace out/assets (symbolic links) and its paths file
#   dump SHARD  detector candidates on the test split, shard 0 or 1 (GPU)
#   labels      test features, step 1: analytic labels and local geometry (CPU)
#   objfeat     test features, steps 2 and 3: MobileSAM object clouds, then the pooled stage (GPU)
#   pooled      test features, step 3: frozen Point-MAE pooling, skips existing outputs (GPU)
#   rerank      run grare.cli.rerank with the arguments that grare-run builds for
#               configs/rngnet_realsense.yaml, lambda 0.5 (GPU)
#   score [W]   run python -m tools.compare_with_official on the detector candidates, the
#               re-ranked candidates or both, W = detector | grare | both (CPU, requires
#               GraspPanda in the active environment)
#   clean       delete the feature archives (about 29 GB), which no stage after rerank reads.
#               Not part of all
#   all         code, env, weights, assets, dump 0, dump 1, labels, objfeat, rerank, score
#
# Data:
#   GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b:
#   scenes/ and models/ for dump and the features, models/ and dex_models/ for score.
#
# Time (one RTX 3090): dump about 2 h per shard. labels on the CPU 5.2 h for scenes 100-139
#   (WORKERS=4) and 7.4 h for scenes 140-189 (WORKERS=3), selected with PATTERN and run in
#   parallel. MobileSAM about 9 h. Point-MAE about 1.7 h. rerank about 1.1 h. score 10 to 35 min
#   per set of predictions.
# GPU memory: about 0.6 GB per dump shard. Memory allocated by PyTorch: up to 3.5 GiB for
#   MobileSAM, 2.6 GiB for Point-MAE with batch size 256 and 2 GiB for rerank.
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion root          default: $GRASPPANDA_DATA/graspnet1b
#   WORKERS                     processes of labels             default: 6
#   PATTERN                     candidate files of labels       default: scene_*/realsense/*.npy
#   PMAE_BS                     batch size of pooled            default: 256
#   SCORE_WORKERS               processes of score              default: 4
#   GRASPPANDA_CACHE            cache of the evaluator          default: ~/.cache/grasppanda
#
# Usage: bash run.sh [help|check|env|code|weights|assets|dump SHARD|labels|objfeat|pooled|rerank|
#   score [W]|clean|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init grare "$@"
C=$WORK/code
GRARE_COMMIT=86a2361aba96e61d176d43f95e934da99d732cf0
RNGNET_COMMIT=b3ad0f0963f478a46d63eb66bde49d0416499caa
G1B=${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}
A=$WORK/out/assets
WORKERS=${WORKERS:-6}
# Hugging Face revision of the files with the SHA-256 values of SHA
HF=https://huggingface.co/jibaoyuan/grare-graspnet/resolve/7716a85a61b999546cb110f42e3136f91f4af2a2
declare -A SHA=(
  [weights/rngnet_realsense/best.pt]=08e70630e9155da8e49edc490b7810b1cd81a30b4634980a6c2f734601d4bd75
  [weights/rngnet_realsense/summary.json]=a60a5fb938ddf69f4a8c9a094d3d7bcb97895264c3cd0f78af1f1895591d9456
  [weights/rngnet_realsense/history.json]=1ee01ebc16977087574f60e0e8df6033f9d265f0287d1e33514155fbd4c6cbf3
  [weights/point_mae_pretrain.pth]=27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20
  [code/external/MobileSAM/weights/mobile_sam.pt]=6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f
  [code/external/RNGNet/realsense.pth]=0974f68d9e28b8adbeb18ef2cfab9e055f36f8c9d13b41a84e6d18f415bfedf8
)
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
)
case "$STAGE" in
  help | -h | --help | check | all | env | code | weights | assets | dump | labels | objfeat | pooled | rerank | score | clean) ;;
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

activate() { # conda environment, paths file of GraRe, and the GraRe clone as working directory
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$(repro_env grare)"
  source "$A/grare_paths.env"
  cd "$C"
}

do_env() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q "^$(repro_env grare) " && return 0
  [ -d "$C/external/RNGNet" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  conda create -y -n "$(repro_env grare)" -c conda-forge --override-channels python=3.12
  conda activate "$(repro_env grare)"
  python -m pip install --upgrade pip
  python -m pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.12.1+cu130 torchvision==0.27.1+cu130
  cd "$C"
  python -m pip install -e '.[test,detectors,hub]'
  SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True python -m pip install -e external/graspnetAPI
  python -m pip install -e external/MobileSAM
  python -m pip install grasp_nms
  python -m pip install -e '.[prepare]'
}

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/Minakanmi-Yuki/grare.git "$C"
  git -C "$C" checkout -q "$GRARE_COMMIT"
  mkdir -p "$C/external"
  [ -d "$C/external/graspnetAPI" ] || git clone https://github.com/graspnet/graspnetAPI "$C/external/graspnetAPI"
  [ -d "$C/external/MobileSAM" ] || git clone https://github.com/ChaoningZhang/MobileSAM.git "$C/external/MobileSAM"
  [ -d "$C/external/RNGNet" ] || git clone https://github.com/THU-VCLab/RNGNet "$C/external/RNGNet"
  git -C "$C/external/RNGNet" checkout -q "$RNGNET_COMMIT"
  git -C "$C/external/graspnetAPI" checkout -q eb57dd2092d8dbe05312a29c3d0c22f3226efbfc
  git -C "$C/external/MobileSAM" checkout -q f706ad9c4eb7f219c00d9050e46328518ffb65d2
}

do_weights() {
  local f
  for f in best.pt summary.json history.json; do # weights, training summary and history
    repro_fetch "$HF/checkpoints/rngnet_realsense/$f" "$WORK/weights/rngnet_realsense/$f" \
      "${SHA[weights/rngnet_realsense/$f]}"
  done
  repro_fetch https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth \
    "$WORK/weights/point_mae_pretrain.pth" "${SHA[weights/point_mae_pretrain.pth]}"
  cd "$WORK"
  for f in "${!SHA[@]}"; do repro_sha256 "$f" "${SHA[$f]}"; done
}

do_assets() {
  mkdir -p "$A"/{backbones,detector_checkpoints/rngnet,detector_dumps,grare_data,grare_output/checkpoints/rngnet_realsense}
  ln -sfn "$G1B" "$A/graspnet"
  ln -sfn "$C/external/MobileSAM/weights/mobile_sam.pt" "$A/backbones/mobile_sam.pt"
  ln -sfn "$WORK/weights/point_mae_pretrain.pth" "$A/backbones/point_mae_pretrain.pth"
  ln -sfn "$C/external/RNGNet/realsense.pth" "$A/detector_checkpoints/rngnet/realsense.pth"
  ln -sfn "$WORK/weights/rngnet_realsense/best.pt" "$A/grare_output/checkpoints/rngnet_realsense/best.pt"
  (cd "$C" && bash scripts/prepare_data_assets.sh --workspace "$A" --graspnet-root "$A/graspnet" \
    --detector-dumps "$A/detector_dumps" >/dev/null)
}

# The RNGNet runner of GraRe, called directly. grare-dump adds --skip-existing.
do_dump() {
  local shard=$1
  activate
  python scripts/detectors/run_rngnet_split.py \
    --dataset_root "$GRASPNET_ROOT" --checkpoint_path "$A/detector_checkpoints/rngnet/realsense.pth" \
    --dump_dir "$GRARE_DUMP_ROOT/rngnet/test" --camera realsense --split test \
    --data_workers 3 --prefetch-factor 4 --center-num 48 --local-k 10 --collision_thresh 0.0 \
    --seed 0 --index-shard-count 2 --index-shard-id "$shard" --tf32 --cudnn-benchmark
}

# grare-feature step 1 (CPU only): analytic labels and local geometry. PATTERN selects a subset
# of the dump files (default: all).
do_labels() {
  activate
  local L=$GRARE_DATA_ROOT/relabeled/rngnet/realsense
  CUDA_VISIBLE_DEVICES="" python -m grare.cli.prepare --stage labels \
    --input-root "$GRARE_DUMP_ROOT/rngnet/test" --pattern "${PATTERN:-scene_*/realsense/*.npy}" \
    --input-format detector-dump --output-root "$L/local_cloud/test" --detector rngnet \
    --dataset-root "$GRASPNET_ROOT" --camera realsense --split test --omit-object-cloud \
    --num-workers "$WORKERS"
}

# grare-feature steps 2 and 3 (GPU): MobileSAM object clouds, then frozen Point-MAE pooling.
do_objfeat() {
  activate
  local L=$GRARE_DATA_ROOT/relabeled/rngnet/realsense
  python -m grare.cli.prepare --stage object \
    --input-root "$L/local_cloud/test" --output-root "$L/local_cloud/test" \
    --object-cloud-root "$L/object_cloud/test" --detector rngnet --dataset-root "$GRASPNET_ROOT" \
    --camera realsense --split test --sam-checkpoint "$GRARE_SAM_CKPT" --omit-object-cloud \
    --num-workers 1
  do_pooled
}

# grare-feature step 3 (frozen Point-MAE, skips existing outputs). Batch size 256 by default
# (GraRe default: 2048, about 4 GiB of activations).
do_pooled() {
  activate
  local L=$GRARE_DATA_ROOT/relabeled/rngnet/realsense
  python -m grare.cli.precompute_object \
    --archive-root "$L/local_cloud/test" --object-cloud-root "$L/object_cloud/test" \
    --output-root "$L/object_pooled/test" --pmae-ckpt "$GRARE_POINT_MAE_CKPT" \
    --batch-size "${PMAE_BS:-256}"
}

# The command that grare-run --dry-run prints for configs/rngnet_realsense.yaml.
do_rerank() {
  activate
  local L=$GRARE_DATA_ROOT/relabeled/rngnet/realsense
  local O=$GRARE_OUTPUT_ROOT/predictions/rngnet_realsense_lambda_0p5
  python -m grare.cli.rerank \
    --input-root "$L/local_cloud/test" --camera realsense --output-root "$O" \
    --checkpoint "$GRARE_OUTPUT_ROOT/checkpoints/rngnet_realsense/best.pt" \
    --object-pooled-root "$L/object_pooled/test" --require-object-pooled --device cuda --num-workers 1 \
    --rescoring-score-weight 0.5 --save-path "$O/rerank_summary.json" \
    --save-records-path "$O/rerank_records.jsonl"
}

do_score() {
  local which=${1:-both} name split names=()
  cd "$REPO_ROOT"
  python -c "import grasppanda" 2>/dev/null || {
    echo "score: requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
  [ "$which" != grare ] && names+=(detector:"$A/detector_dumps/rngnet/test")
  [ "$which" != detector ] && names+=(grare:"$A/grare_output/predictions/rngnet_realsense_lambda_0p5")
  for name in "${names[@]}"; do
    for split in test_seen test_similar test_novel; do
      GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
        python -m tools.compare_with_official --predictions "${name#*:}" --camera realsense \
        --split "$split" --workers "${SCORE_WORKERS:-4}" --out "$WORK/out/score_${name%%:*}_$split.npy"
    done
  done
}

do_clean() {
  rm -rf "$A/grare_data/relabeled/rngnet/realsense/local_cloud" \
    "$A/grare_data/relabeled/rngnet/realsense/object_cloud"
}

# Each stage runs in a subshell with its own conda environment.
case "$STAGE" in
  env) (do_env) ;;
  code) (do_code) ;;
  weights) (do_weights) ;;
  assets) (do_assets) ;;
  dump) (do_dump "${2:?shard: 0 or 1}") ;;
  labels) (do_labels) ;;
  objfeat) (do_objfeat) ;;
  pooled) (do_pooled) ;;
  rerank) (do_rerank) ;;
  score) (do_score "${2:-both}") ;;
  clean) (do_clean) ;;
  all)
    (do_code)
    (do_env)
    (do_weights)
    (do_assets)
    (do_dump 0)
    (do_dump 1)
    (do_labels)
    (do_objfeat)
    (do_rerank)
    (do_score both)
    ;;
esac
