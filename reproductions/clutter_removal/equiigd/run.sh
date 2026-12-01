#!/usr/bin/env bash
# EquiIGD (arXiv 2025): released and retrained weights on the GIGA clutter-removal protocol.
#
# Calls ../equigiga/run.sh with EQUI_MODEL=equi_igd. That script runs train_equiigd.py and
# sim_grasp_multiple.py --type equi_igd of the official implementation of Equivariant Volumetric
# Grasping at commit 08b2e77, with the conda environment repro-equivg, the clone in
# $GRASPPANDA_REPRO/equigiga/code and ../equigiga/code.patch. The repository contains released
# EquiIGD weights for pile scenes only.
#
# Stages: env, code, data, train and eval of ../equigiga/run.sh (bash ../equigiga/run.sh help).
#   train  Saves the checkpoints to weights/trained/equi_igd_<scene>/ in
#          $GRASPPANDA_REPRO/equiigd.
#   eval   Writes out/equi_igd[_last|_official]_summary.json.
#
# Data: none for the released weights. For the train stage: $GIGA_DATA (default
#   $GRASPPANDA_DATA/giga) with data_<scene>_train_raw (including occ/) and
#   data_<scene>_train_processed_dex_noise, 105.7 GB. ../giga-data/run.sh generates them.
# Time: evaluation of the released pile weights 22 min (5 seeds, JOBS=2) on one RTX 3090.
#   Training 1.3 h per pile epoch and 2.7 h per packed epoch: 16.1 h for the 12 epochs of the
#   pile model, 32.8 h for the packed model.
# GPU memory: 9.4 GB for training at batch size 128, 1.8 GB per evaluation job.
#
# Options: NW, JOBS, SCENES, CKPT, GIGA_DATA, EPOCHS, BS, MICRO, OCC_CACHE and SAVE_AT of
#   ../equigiga/run.sh. EPOCHS is at least 2. After a run with other values of EPOCHS or BS,
#   delete weights/trained/equi_igd_<scene> to train again.
#
# Usage: bash run.sh [help|check|env|code|data|train|eval|all]
#   CKPT=official bash run.sh eval   evaluates the released pile weights
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init equiigd "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | train | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
GIGA_DATA=${GIGA_DATA:-$DATA_ROOT/giga}
GET_DATA="bash $(cd "$HERE/../giga-data" && pwd)/run.sh generate"   # generates the training data
NEEDS=("$(command -v gfortran || echo gfortran)|Fortran compiler for the env stage (escnn's py3nj)")
for scene in packed pile; do
  NEEDS+=("$GIGA_DATA/data_${scene}_train_raw/occ|training only: $GET_DATA"
    "$GIGA_DATA/data_${scene}_train_processed_dex_noise/scenes|training only: $GET_DATA")
done
repro_common_stages
EQUI_MODEL=equi_igd EQUI_ID=equiigd exec bash "$HERE/../equigiga/run.sh" "$@"
