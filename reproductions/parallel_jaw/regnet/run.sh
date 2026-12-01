#!/usr/bin/env bash
# REGNet (ICRA 2021)
#
# Downloads the official implementation and the released weights. The released weights are
# trained on the simulated dataset of REGNet. The script runs no evaluation.
#
# Stages:
#   code     clone zhaobinglei/REGNet_for_3D_Grasping at cacfee5
#   weights  read score_20.model and region_20.model from commit 7fe0bf2 of the repository and
#            verify their SHA-256
#   all      code, weights
#
# Data: none.
#
# Time: under 1 min.
# GPU memory: none.
#
# Options: the common variables of reproductions/common.sh.
#
# Usage: bash run.sh [help|check|code|weights|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init regnet "$@"
C=$WORK/code
declare -A SHA=(
  [score_20]=05aa2176eb3b93f57c0857f8fee32c797a4f346eacbf6234ebe15b98ee4fedb5
  [region_20]=d4c91e45c19bc3aab536f74dc509d5668b53195c85db302762d96482e2c0353a
)
case "$STAGE" in
  help | -h | --help | check | all | code | weights) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
repro_common_stages

do_code() {
  [ -d "$C/.git" ] || git clone https://github.com/zhaobinglei/REGNet_for_3D_Grasping "$C"
  git -C "$C" checkout -q cacfee5d722e25f7d9bad803421775d8ffbbcea2
}

do_weights() {
  local f
  mkdir -p "$WORK/weights"
  for f in score_20 region_20; do # absent from the tree at the pinned commit, present in 7fe0bf2
    # a temporary file keeps a failed git call from leaving an empty file
    if [ ! -s "$WORK/weights/$f.model" ]; then
      git -C "$C" show "7fe0bf2:assets/models/final/$f.model" >"$WORK/weights/$f.model.tmp"
      mv "$WORK/weights/$f.model.tmp" "$WORK/weights/$f.model"
    fi
    repro_sha256 "$WORK/weights/$f.model" "${SHA[$f]}"
  done
}

if repro_stage code; then (do_code); fi
if repro_stage weights; then (do_weights); fi
if [ "$STAGE" = all ]; then
  echo "REGNet: code and weights are in $WORK. The script runs no evaluation."
fi
