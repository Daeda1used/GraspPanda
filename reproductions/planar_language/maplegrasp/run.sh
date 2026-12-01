#!/usr/bin/env bash
# MapleGrasp (WACV 2026) on OCID-VLG.
#
# Clones the official implementation and verifies that the config of the training and
# evaluation commands of its README is present. The config
# (config/OCID-VLG/maplegrasp_multiple_r50.yaml) and MapleGrasp weights are not released, and
# the script runs no training or evaluation. With the config, the commands of the README are
# `python train_maplegrasp.py --config <config>` (stage 1, then stage 2) and
# `python test.py --config <config>`. The code base is that of CROG: environment, CLIP RN50 and
# OCID-VLG as in ../crog.
#
# Stages:
#   code  Clone MapleGrasp at the pinned commit. Exits with status 2 if the config is absent.
#
# Data:
#   None. Training and evaluation read $GRASPPANDA_DATA/ocid-vlg/, as for CROG.
#
# Time and GPU memory:
#   code  seconds, no GPU
#
# Options:
#   The common variables of reproductions/common.sh.
#
# Usage: bash run.sh [help|check|code|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init maplegrasp "$@"
COMMIT=c1b1f48e7ff24caaf39daa127d47d9469b93c7a1
CFG=config/OCID-VLG/maplegrasp_multiple_r50.yaml
STAGES=(code)
NEEDS=("$WORK/code/$CFG|absent from the repository at c1b1f48, see README.md")
repro_common_stages

if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/vineet2104/MapleGrasp.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
  if [ ! -f "$WORK/code/$CFG" ]; then
    echo "MapleGrasp: $CFG is absent from the repository at $COMMIT. Training and evaluation require it." >&2
    exit 2
  fi
fi
