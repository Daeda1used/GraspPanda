#!/usr/bin/env bash
# VN-EdgeGraspNet (ICRA 2023): released weights on the EdgeGrasp clutter-removal protocol.
#
# Calls ../edgegrasp/run.sh with EDGE_VN=1. That script runs test_clutter_grasp.py --vn of the
# official implementation at commit 4a38e4a with the weights vn_edge_pretrained_para/ (epoch 105)
# of the repository and ./code.patch, which has the content of ../edgegrasp/code.patch.
#
# Stages: env, code and eval of ../edgegrasp/run.sh (bash ../edgegrasp/run.sh help).
#   eval  Runs packed and pile scenes, 100 rounds for each of 5 runs, and writes
#         out/summary_s$SAMPLES.json in $GRASPPANDA_REPRO/vn-edgegrasp. At most 1500 edges are
#         classified per observation. The paper classifies 4000 edges with 64 approach points
#         and 2000 with 32.
#
# Data: none. The repository contains the weights and the object models.
# Time: 2.9 h with SAMPLES=64 and 1.8 h with SAMPLES=32 (packed then pile, JOBS=1) on one RTX
#   3090.
# GPU memory: 3.8 GB per process with SAMPLES=32. With SAMPLES=64, PyTorch allocates between
#   4.6 GiB and 7.2 GiB in addition to the CUDA context.
#
# Options:
#   SAMPLES=64   approach points: 64 (Table I of the paper) or 32 (Table III). The test script
#                defaults to 32.
#   JOBS=1       scene types in parallel
#
# Usage: bash run.sh [help|check|env|code|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init vn-edgegrasp "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages
EDGE_VN=1 EDGE_ID=vn-edgegrasp EDGE_PATCH=$HERE/code.patch exec bash "$HERE/../edgegrasp/run.sh" "$@"
