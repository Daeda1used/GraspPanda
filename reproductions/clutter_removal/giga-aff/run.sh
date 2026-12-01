#!/usr/bin/env bash
# GIGA-Aff (RSS 2021): released weights on the GIGA clutter-removal protocol.
#
# Calls ../giga/run.sh with GIGA_TYPE=giga_aff. That script runs the official implementation of
# GIGA at commit c7a98b4 with the weights data/models/giga_aff_{packed,pile}.pt of GIGA's
# data.zip. GIGA-Aff is the GIGA model without the occupancy branch.
#
# Stages: env, code, data, weights and eval of ../giga/run.sh (bash ../giga/run.sh help).
#   eval  Runs scripts/sim_grasp_multiple.py --type giga_aff on packed/test and pile/test, 100
#         rounds for each of seeds 0-4, and writes out/summary.json in $GRASPPANDA_REPRO/giga-aff.
#
# Data: none. The data stage downloads GIGA's data.zip with gdown.
# Time: 31 min for the eval stage with JOBS=2 on one RTX 3090.
# GPU memory: 0.9 GB per evaluation job.
#
# Options:
#   JOBS=3                 evaluation jobs in parallel
#   SCENES="packed pile"   scene types
#
# Usage: bash run.sh [help|check|env|code|data|weights|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init giga-aff "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | weights | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages
GIGA_TYPE=giga_aff GIGA_ID=giga-aff exec bash "$HERE/../giga/run.sh" "$@"
