#!/usr/bin/env bash
# GraspSAM (ICRA 2025) on Grasp-Anything.
#
# Trains GraspSAM-t (EfficientSAM ViT-t with adapters) with the official implementation and runs
# eval.py on the New (unseen) and Base (seen) objects. A top-1 grasp is correct if its IoU
# exceeds 0.25 and the angle difference is below 30 degrees. GraspSAM weights are not released.
#
# Stages:
#   code     Clone GraspSAM at the pinned commit and apply code.patch (crop_size=1024 for
#            Grasp-Anything, scalar indices in eval.py, gradient accumulation
#            GRASPSAM_ACCUM_STEPS).
#   env      Create the conda environment repro-ga2 (Python 3.10, PyTorch 2.1.1+cu118, also
#            used by GraspMamba).
#   weights  Download the EfficientSAM ViT-t backbone checkpoint, verify its SHA-256 and link it
#            as code/pretrained_checkpoints, the path that build_grasp_sam.py reads.
#   train    Run the training command of the README (train.py --root <Grasp-Anything> --save
#            --sam-encoder-type eff_vit_t_w_ad) with --dataset-name grasp_anything --seen
#            --epochs 50, batch size 8 as MICRO x ACCUM and the default learning rate 1e-5.
#            One checkpoint per epoch:
#            weights/trained/seen_eff_vit_t_w_ad_default/grasp_anything/<time>/epoch<N>.pth.
#   eval     Run eval.py on New and, with --seen-set, on Base with the checkpoint CKP.
#            Logs: out/eval/<TAG>_new.log and out/eval/<TAG>_base.log.
#
# Data:
#   $GRASPPANDA_DATA/grasp-anything/ with image/, mask/ and grasp_label_positive/
#   (download form: https://airvlab.github.io/grasp-anything/docs/download/).
#
# Time and GPU memory (one RTX 3090):
#   train  about 35 min per epoch (50 epochs), 15.1 GB reserved by PyTorch with MICRO=4
#
# Options:
#   MICRO=<n>   Samples per forward pass of the train stage (default: 4).
#   ACCUM=<n>   Gradient-accumulation steps of the train stage (default: 2).
#   CKP=<file>  Checkpoint of the eval stage (default: epoch49.pth of the newest training run).
#   TAG=<name>  Prefix of the log names of the eval stage (default: eval).
#
# Usage: bash run.sh [help|check|code|env|weights|train|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init graspsam "$@"
GA=$DATA_ROOT/grasp-anything
GA_FORM="download form: https://airvlab.github.io/grasp-anything/docs/download/"
NEEDS=("$GA/image|$GA_FORM" "$GA/mask|$GA_FORM" "$GA/grasp_label_positive|$GA_FORM")
STAGES=(code env weights train eval)
repro_common_stages

ENV=$(repro_env ga2)
PY=$(repro_env_prefix ga2)/bin/python
PIP=$(repro_env_prefix ga2)/bin/pip
COMMIT=bce5a1db83f5036c1f9bd529271ca9cc03fb6701
MICRO=${MICRO:-4}
ACCUM=${ACCUM:-2}
ESAM_SHA=dff858b19600a46461cbb7de98f796b23a7a888d9f5e34c0b033f7d6eb9e4e6a
E=$WORK/weights/pretrained_checkpoints/efficient_sam/efficient_sam_vitt.pt

# 1. code and code.patch
if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/gist-ailab/GraspSAM.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
  git -C "$WORK/code" diff --quiet || git -C "$WORK/code" checkout -q -- .
  git -C "$WORK/code" apply "$HERE/code.patch"
fi

# 2. env (also used by GraspMamba, which installs a superset of these packages)
if repro_stage env; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.10 pip
  if ! "$PY" -c "import torch, timm, cv2, skimage, matplotlib, imageio, einops" 2>/dev/null; then
    "$PIP" install torch==2.1.1+cu118 torchvision==0.16.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    "$PIP" install "numpy<2" "setuptools<70" timm==0.9.10 opencv-python-headless==4.9.0.80 scikit-image matplotlib \
      imageio tqdm einops
  fi
fi

# 3. backbone checkpoint
if repro_stage weights; then
  repro_fetch https://github.com/yformer/EfficientSAM/raw/main/weights/efficient_sam_vitt.pt "$E" "$ESAM_SHA"
  ln -sfn ../weights/pretrained_checkpoints "$WORK/code/pretrained_checkpoints"
fi

if repro_stage train; then
  cd "$WORK/code"
  mkdir -p "$WORK/out/train" "$WORK/weights/trained"
  GRASPSAM_ACCUM_STEPS=$ACCUM "$PY" -u train.py --root "$GA" --save \
    --sam-encoder-type eff_vit_t_w_ad --dataset-name grasp_anything --seen --epochs 50 --batch-size "$MICRO" \
    --gpu-num 0 --save-dir "$WORK/weights/trained" 2>&1 | tee -a "$WORK/out/train/train.log"
fi

if repro_stage eval; then
  RUNS=$WORK/weights/trained/seen_eff_vit_t_w_ad_default/grasp_anything
  RUN=$(find "$RUNS" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1 || true)
  CKP=${CKP:-${RUN:+$RUN/epoch49.pth}}
  : "${CKP:?set CKP=<checkpoint>: no training run found under $RUNS}"
  echo "evaluating $CKP"
  cd "$WORK/code"
  mkdir -p "$WORK/out/eval"
  "$PY" -u eval.py --root "$GA" --dataset_name grasp_anything --ckp_path "$CKP" \
    --gpu-num 0 2>&1 | tee "$WORK/out/eval/${TAG:-eval}_new.log"
  "$PY" -u eval.py --root "$GA" --dataset_name grasp_anything --ckp_path "$CKP" \
    --gpu-num 0 --seen-set 2>&1 | tee "$WORK/out/eval/${TAG:-eval}_base.log"
fi
