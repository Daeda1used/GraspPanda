#!/usr/bin/env bash
# VGN (CoRL 2020): single-view weights released with GIGA, on the GIGA clutter-removal protocol.
#
# Calls ../giga/run.sh with GIGA_TYPE=vgn. That script runs the GIGA implementation at commit
# c7a98b4 with the weights data/models/vgn_{packed,pile}.pt of GIGA's data.zip, which the GIGA
# authors trained on single side views. ../vgn-pvgn/run.sh runs the weights and the protocol of
# the VGN paper.
#
# Stages: env, code, data, weights and eval of ../giga/run.sh (bash ../giga/run.sh help).
#   eval  Runs scripts/sim_grasp_multiple.py --type vgn on packed/test and pile/test, 100 rounds
#         for each of seeds 0-4, and writes out/summary.json in $GRASPPANDA_REPRO/vgn.
#
# Data: none. The data stage downloads GIGA's data.zip with gdown.
# Time: 27 min for the eval stage with JOBS=2 on one RTX 3090.
# GPU memory: about 0.9 GB per evaluation job.
#
# Options:
#   JOBS=3                 evaluation jobs in parallel
#   SCENES="packed pile"   scene types
#
# Usage: bash run.sh [help|check|env|code|data|weights|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init vgn "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | weights | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages
GIGA_TYPE=vgn GIGA_ID=vgn exec bash "$HERE/../giga/run.sh" "$@"
