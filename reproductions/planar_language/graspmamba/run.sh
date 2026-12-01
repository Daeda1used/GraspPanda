#!/usr/bin/env bash
# GraspMamba (IROS 2025) on Grasp-Anything.
#
# Trains GraspMamba with the official implementation and the settings of run_training.sh, and
# runs evaluate_test.py on the seen and unseen objects. A grasp is correct if its IoU exceeds
# 0.25 and the angle difference is below 30 degrees. GraspMamba weights are not released. The
# train and eval stages print a warning if the main revision of a Hub model differs from the
# revision of the measured values.
#
# Stages:
#   code   Clone Grasp_Mamba at the pinned commit and apply code.patch (gradient accumulation
#          GRASPMAMBA_ACCUM_STEPS, the network constructor call of train_network.py in
#          evaluate_test.py, GRASPMAMBA_EVAL_TOPK and GRASPMAMBA_EVAL_HELDOUT for top-k and the
#          held-out 10% of seen).
#   env    Create the conda environment repro-ga2 (Python 3.10, PyTorch 2.1.1+cu118 as in the
#          Dockerfile of the repository, mamba-ssm 1.1.4, causal-conv1d 1.1.3.post1,
#          transformers 4.44.0, also used by GraspSAM). mamba-ssm and causal-conv1d are built
#          with the toolkit in CUDA_HOME.
#   train  Run train_network.py with the settings of run_training.sh (graspmamba, input 224,
#          RGB only, --dataset grasp-anything --seen 1, split 0.9, Adam 1e-4 with 500-step
#          warm-up, gradient clipping 1.0, 50 epochs x 1000 batches of 8, seed 123). The batch
#          of 8 runs as MICRO x ACCUM, and the batches per epoch are multiplied by ACCUM.
#          Checkpoints: weights/trained/<time>_training_grasp_mamba/. SigLIP and
#          MambaVision-L-1K are loaded from the Hugging Face Hub and cached in weights/hf/.
#   eval   Run evaluate_test.py with the checkpoint MODEL five times: top-5 on all seen and all
#          unseen files (the released settings), top-1 on unseen, top-5 and top-1 on the
#          held-out 10% of seen. Logs: out/eval/.
#
# Data:
#   $GRASPPANDA_DATA/grasp-anything/ with image/, mask/, scene_description/ and
#   grasp_label_positive/ (download form: https://airvlab.github.io/grasp-anything/docs/download/).
#
# Time and GPU memory (one RTX 3090):
#   train  11 h, 7.7 GB with MICRO=2
#   eval   3 h for the five runs
#
# Options:
#   MICRO=<n>        Samples per forward pass of the train stage (default: 2).
#   ACCUM=<n>        Gradient-accumulation steps of the train stage (default: 4).
#   MODEL=<file>     Checkpoint of the eval stage (default: the epoch with the best validation
#                    accuracy of the newest training run).
#   CUDA_HOME=<dir>  CUDA 11.x toolkit for the env stage (default: /usr/local/cuda-11.8). The
#                    stage exits if the toolkit is not CUDA 11.
#
# Usage: bash run.sh [help|check|code|env|train|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init graspmamba "$@"
GA=$DATA_ROOT/grasp-anything
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
GA_FORM="download form: https://airvlab.github.io/grasp-anything/docs/download/"
NEEDS=("$GA/image|$GA_FORM" "$GA/mask|$GA_FORM" "$GA/scene_description|$GA_FORM" "$GA/grasp_label_positive|$GA_FORM"
  "$CU/bin/nvcc|CUDA 11.x toolkit for the env stage; set CUDA_HOME")
STAGES=(code env train eval)
repro_common_stages

ENV=$(repro_env ga2)
PY=$(repro_env_prefix ga2)/bin/python
PIP=$(repro_env_prefix ga2)/bin/pip
COMMIT=3b62f6623a749df6e9a5430ea2e2315709bae068
MICRO=${MICRO:-2}
ACCUM=${ACCUM:-4}
export HF_HOME=$WORK/weights/hf PYTHONDONTWRITEBYTECODE=1 # the repository tracks .pyc files

if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/Eric-nguyen1402/Grasp_Mamba.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
  git -C "$WORK/code" diff --quiet || git -C "$WORK/code" checkout -q -- .
  git -C "$WORK/code" apply "$HERE/code.patch"
fi

# GraspSAM uses the same environment and a subset of these packages.
if repro_stage env; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.10 pip
  if ! "$PY" -c "import mamba_ssm, causal_conv1d, transformers, clip, seaborn" 2>/dev/null; then
    # PyTorch 2.1.1+cu118 builds CUDA extensions with a CUDA 11.x toolkit only
    case $("$CU/bin/nvcc" --version 2>/dev/null) in
      *"release 11."*) ;;
      *)
        echo "CUDA_HOME=$CU is not a CUDA 11 toolkit; set CUDA_HOME=/usr/local/cuda-11.8" >&2
        exit 1
        ;;
    esac
    "$PIP" install torch==2.1.1+cu118 torchvision==0.16.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    "$PIP" install "numpy<2" "setuptools<70" wheel einops timm==0.9.10 transformers==4.44.0 sentencepiece protobuf \
      "git+https://github.com/openai/CLIP.git" opencv-python-headless==4.9.0.80 scikit-image matplotlib seaborn \
      ruamel.yaml tensorboardX torchsummary imageio tqdm packaging ninja wandb
    CUDA_HOME=$CU "$PIP" install --no-build-isolation causal-conv1d==1.1.3.post1 mamba-ssm==1.1.4
  fi
fi

# wandb.log() is a no-op while no run is active (train_network.py does not call wandb.init)
if repro_stage train || repro_stage eval; then
  WB=$(mktemp -d "$WORK/wandb_shim.XXXXXX")
  trap 'rm -rf "$WB"' EXIT
  cat > "$WB/sitecustomize.py" <<'EOF'
try:
    import wandb
    _log = wandb.log
    def _quiet(*a, **k):
        if wandb.run is None:
            return None
        return _log(*a, **k)
    wandb.log = _quiet
except Exception:
    pass
EOF
fi

# The code loads both Hub models by name, which resolves to the main revision of the Hub. A warning
# is printed if main is not the revision of the measured values.
hub_revisions() {
  local model rev ref
  while read -r model rev; do
    ref=$HF_HOME/hub/models--${model/\//--}/refs/main
    if [ -f "$ref" ] && [ "$(cat "$ref")" != "$rev" ]; then
      echo "warning: the main revision of $model is $(cat "$ref"), not $rev (the revision of the measured values)" >&2
    fi
  done <<'EOF'
google/siglip-base-patch16-224 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed
nvidia/MambaVision-L-1K 63df00c6368147afe70d0cd7936571cf2c5695a8
EOF
}

if repro_stage train; then
  cd "$WORK/code"
  mkdir -p "$WORK/out/train" "$WORK/weights/trained"
  PYTHONPATH=$WB GRASPMAMBA_ACCUM_STEPS=$ACCUM "$PY" -u train_network.py \
    --network graspmamba --input-size 224 --use-depth 0 --use-rgb 1 --use-dropout 1 --dropout-prob 0.1 \
    --channel-size 32 --iou-threshold 0.25 --dataset grasp-anything --dataset-path "$GA" --split 0.9 \
    --ds-rotate 0.0 --num-workers 4 --batch-size "$MICRO" --epochs 50 --batches-per-epoch $((1000 * ACCUM)) \
    --optim adam --lr 0.0001 --description training_grasp_mamba --logdir "$WORK/weights/trained" \
    --random-seed 123 --seen 1 --add-file-path "$GA" 2>&1 | tee -a "$WORK/out/train/train.log"
  hub_revisions
fi

# The checkpoint of the epoch with the best validation accuracy of the newest training run.
# train_network.py saves every improvement and every tenth epoch as epoch_<NN>_iou_<x.xx>. Its log.log has
# "Beginning Epoch NN" and, after validation, "<correct>/<total> = <accuracy>".
best_checkpoint() {
  local run epoch
  run=$(find "$WORK/weights/trained" -maxdepth 1 -name '*_training_grasp_mamba' -type d 2>/dev/null | sort | tail -1)
  [ -n "$run" ] || return 0
  epoch=$(awk '/Beginning Epoch/ {e = $NF} / = [0-9.]+$/ && e != "" && ($NF + 0 > best + 0 || b == "") {best = $NF; b = e}
    END {print b}' "$run/log.log")
  find "$run" -maxdepth 1 -name "epoch_${epoch}_iou_*" | head -1
}

if repro_stage eval; then
  MODEL=${MODEL:-$(best_checkpoint)}
  : "${MODEL:?set MODEL=<checkpoint>: no trained checkpoint found under $WORK/weights/trained}"
  echo "evaluating $MODEL"
  cd "$WORK/code"
  mkdir -p "$WORK/out/eval"
  # evaluate_test.py with the released settings (top-5, all seen and all unseen files), then top-1 and
  # the held-out 10% of seen
  run_eval() {
    env PYTHONPATH="$WB" GRASPMAMBA_EVAL_TOPK="$3" GRASPMAMBA_EVAL_HELDOUT="$4" \
      "$PY" -u evaluate_test.py --dataset grasp-anything --dataset-path "$GA" --seen "$1" \
      --model-path "$MODEL" 2>&1 | tee "$WORK/out/eval/$2.log"
  }
  run_eval 1 released_seen_top5 5 0
  run_eval 0 released_unseen_top5 5 0
  run_eval 0 unseen_top1 1 0
  run_eval 1 heldout_seen_top5 5 1
  run_eval 1 heldout_seen_top1 1 1
  grep -H "IOU Results" "$WORK"/out/eval/*.log
  hub_revisions
fi
