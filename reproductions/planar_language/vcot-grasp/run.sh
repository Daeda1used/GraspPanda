#!/usr/bin/env bash
# VCoT-Grasp (IROS 2026) on VCoT-GraspSet.
#
# Runs eval_cli.py of the official implementation with the released weights (Hugging Face
# zhanghr2001/VCoT-Grasp, one branch per action head) on test_seen (3000 samples) and
# test_unseen (1487 samples), with the flags of scripts/eval.sh
# (--test-split all --use-bbox --action-head <head>).
#
# Stages:
#   code     Clone VCoT-Grasp at the pinned commit and link ../mllm_data/grasp_anything, the
#            dataset path of constants.py, to $GRASPPANDA_DATA/grasp-anything.
#   env      Create the conda environment repro-vcot (Python 3.9, PyTorch 2.2.0+cu121,
#            transformers 4.48.3, as in the README and requirements.txt of the repository).
#            flash-attn and deepspeed are used for training only and are not installed.
#   weights  Download the checkpoint of HEAD and google/paligemma2-3b-mix-224 at pinned
#            revisions and verify the SHA-256 of the checkpoint. PaliGemma2 is a gated model and
#            requires a Hugging Face login (see Options). The model loads the PaliGemma2 base
#            weights before the checkpoint, and the processor reads the PaliGemma2 tokenizer.
#            code/pretrained, the cache_dir of the code, is linked to weights/paligemma.
#   eval     Run eval_cli.py. Results: out/<head>/results/{seen,unseen}.txt. The stage exits
#            with status 3 if the main revision of PaliGemma2 is not the pinned revision.
#
# Data:
#   $GRASPPANDA_DATA/grasp-anything/ with image/, mask/, scene_description/ and
#   grasp_label_positive/ (download form: https://airvlab.github.io/grasp-anything/docs/download/).
#   The test lists are part of the repository (split/vcot/).
#
# Time and GPU memory (one RTX 3090):
#   eval  42 min for the MLP head, 87 min for the LM and diffusion heads together, 7.4 GB (MLP
#         head, bfloat16)
#
# Options:
#   HEAD=<head>           Action head: MLP (default, branch main), LM_pretrained (branch
#                         lm_pretrain, LM head with a pretrained token) or Diffusion (branch
#                         diffusion).
#   HF_TOKEN=<token>      Hugging Face token of an account that accepted the PaliGemma2 license.
#                         Without HF_TOKEN, log in after the env stage:
#     "$(conda info --base)/envs/${REPRO_ENV_PREFIX:-repro-}vcot/bin/hf" auth login
#   HF_TOKEN_PATH=<file>  Token file of `hf auth login` (default:
#                         ${HF_HOME:-$HOME/.cache/huggingface}/token).
#
# Usage: [HEAD=MLP|LM_pretrained|Diffusion] bash run.sh [help|check|code|env|weights|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init vcot-grasp "$@"
GA=$DATA_ROOT/grasp-anything
GA_FORM="download form: https://airvlab.github.io/grasp-anything/docs/download/"
NEEDS=("$GA/image|$GA_FORM" "$GA/mask|$GA_FORM" "$GA/scene_description|$GA_FORM" "$GA/grasp_label_positive|$GA_FORM")
# token file of `hf auth login` (HF_HOME is set to the work folder below)
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}
[ -n "${HF_TOKEN:-}" ] || NEEDS+=("$HF_TOKEN_PATH|bash run.sh env, then \"$(repro_env_prefix vcot)/bin/hf\" auth login, or export HF_TOKEN; the account must have accepted the PaliGemma2 license")
STAGES=(code env weights eval)
repro_common_stages

ENV=$(repro_env vcot)
PY=$(repro_env_prefix vcot)/bin/python
PIP=$(repro_env_prefix vcot)/bin/pip
HF=$(repro_env_prefix vcot)/bin/hf # the Hugging Face CLI of the environment
ENV_DONE=$(repro_env_prefix vcot)/.repro-env-complete
COMMIT=8fea4b3887f3d582970dd68ce0cb252b5bb7e2d8
HEAD=${HEAD:-MLP}
case $HEAD in
  MLP)
    BRANCH=main VCOT_REV=6a84502b4a332104a3f06ec1e713601cb13ff3be WDIR=vcot OSUB=mlp
    SHA1=9d599a9aa224f618ac723baa4fc9046ad937747dbb92646911b82f6635c236c5
    SHA2=15fba3b3da165d7d182911d8e16e1d0d7f866f608ded8107b81889698536250d
    ;;
  LM_pretrained)
    BRANCH=lm_pretrain VCOT_REV=c0b3e57ae4304031a5d08bbf3427d8cbf0d8b404 WDIR=vcot_lm_pretrain OSUB=lm_pretrained
    SHA1=1020b1c0a188d07acc5464417f93ee64dfc062bb246768d0324cb4d004d15dc5
    SHA2=7f25085bf2a2c565dc67755c3b6ca6bfa44c0ad81f6cdbbaf6dea6222d19f44f
    ;;
  Diffusion)
    BRANCH=diffusion VCOT_REV=e3800e15305d5c9ce334458c1a6f529aeec36e16 WDIR=vcot_diffusion OSUB=diffusion
    SHA1=a67efe745e3ead613f7d6d9feec746d49a974f13f548842b737fdabef0cb547a
    SHA2=196182a08715c3c5e7404926c6e872433f79801318365f8c6863a0a3a5a6f70a
    ;;
  *)
    echo "unknown HEAD $HEAD (MLP, LM_pretrained or Diffusion)" >&2
    exit 2
    ;;
esac
PG_REV=8e40ab4cc5df93dfb7fd2fff754bcdff8b62ee78
export HF_HOME=$WORK/weights/hf

if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/zhanghr2001/VCoT-Grasp.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
  git -C "$WORK/code" diff --quiet || git -C "$WORK/code" checkout -q -- .
  ln -sfn ../weights/paligemma "$WORK/code/pretrained"
  mkdir -p "$WORK/mllm_data"
  ln -sfn "$GA" "$WORK/mllm_data/grasp_anything" # constants.py: ../mllm_data/grasp_anything/{image,mask,...}
fi

# an interrupted env stage is repeated on the next run (ENV_DONE is written last)
if repro_stage env && [ ! -f "$ENV_DONE" ]; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.9 pip
  "$PIP" install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
  # accelerate, peft and timm at the versions of the measured results. model/diffusion imports timm,
  # which requirements.txt does not list.
  "$PIP" install transformers==4.48.3 accelerate==1.10.1 peft==0.17.1 "numpy>=1.23.5,<2.0.0" pillow \
    opencv-python-headless pandas tensorboardX sentencepiece timm==1.0.30
  touch "$ENV_DONE"
fi

if repro_stage weights; then
  mkdir -p "$WORK/weights/$WDIR" "$WORK/weights/paligemma"
  [ -f "$WORK/weights/$WDIR/model-00002-of-00002.safetensors" ] ||
    "$HF" download zhanghr2001/VCoT-Grasp --revision "$VCOT_REV" --local-dir "$WORK/weights/$WDIR" # branch $BRANCH
  "$HF" download google/paligemma2-3b-mix-224 --revision "$PG_REV" --cache-dir "$WORK/weights/paligemma" >/dev/null
  printf '%s  %s\n%s  %s\n' "$SHA1" "$WORK/weights/$WDIR/model-00001-of-00002.safetensors" \
    "$SHA2" "$WORK/weights/$WDIR/model-00002-of-00002.safetensors" | sha256sum -c -
fi

if repro_stage eval; then
  OUT=$WORK/out/$OSUB
  mkdir -p "$OUT"
  cd "$WORK/code"
  "$PY" -u eval_cli.py --load-checkpoint-dir "$WORK/weights/$WDIR" --test-split all --use-bbox \
    --action-head "$HEAD" --visualize-dir "$OUT/visualize" --result-dir "$OUT/results" --device cuda:0 2>&1 |
    tee "$OUT/eval.log"
  cat "$OUT/results/seen.txt" "$OUT/results/unseen.txt"
  # the code loads PaliGemma2 by name, which resolves to the main revision. Exit if main is not the
  # pinned revision.
  REF=$WORK/weights/paligemma/models--google--paligemma2-3b-mix-224/refs/main
  if [ -f "$REF" ] && [ "$(cat "$REF")" != "$PG_REV" ]; then
    echo "PaliGemma2 main is $(cat "$REF"), not the pinned $PG_REV" >&2
    exit 3
  fi
fi
