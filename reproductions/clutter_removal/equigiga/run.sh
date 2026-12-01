#!/usr/bin/env bash
# EquiGIGA (arXiv 2025): released and retrained weights on the GIGA clutter-removal protocol.
#
# Runs the official implementation of Equivariant Volumetric Grasping at commit 08b2e77: packed
# and pile scenes in PyBullet, one fixed side view with dex depth noise, 100 rounds for each of
# seeds 0-4. The retrained weights are trained on the training data of ../giga-data.
# ../equiigd/run.sh calls this script with EQUI_MODEL=equi_igd. A finished training is skipped
# when the script runs again. An interrupted training restarts from the first epoch.
#
# Stages (work folder: $GRASPPANDA_REPRO/equigiga):
#   env    Creates the conda environment repro-equivg as a clone of repro-clutter-removal,
#          which ../giga/run.sh env creates, and installs escnn 1.0.11, einops 0.8.1, urchin
#          0.0.29, POT 0.9.4 and fpsample 0.3.3. dataset/dataset_voxel.py imports fpsample, and
#          requirements.txt does not list it. py3nj 0.2.1, a dependency of escnn, is built from
#          source and requires gfortran.
#   code   Clones Equivariant-Volumetric-Grasping at 08b2e77 into
#          $GRASPPANDA_REPRO/equigiga/code, the clone of both models, and applies
#          ../equigiga/code.patch. The patch adds the variables EQUI_MICRO_BATCH, EQUI_OCC_CACHE
#          and EQUI_SAVE_AT. Downloads GIGA's data.zip (object models, the file of
#          ../giga/run.sh) with gdown, verifies its SHA-256 and links the object models as
#          code/data/urdfs.
#   data   Checks the training data folders in $GIGA_DATA. Exits with status 1 if one is missing;
#          ../giga-data/run.sh generate creates them.
#   train  Runs the training command of the official README for each scene type:
#          train_<equigiga|equiigd>.py --dataset <processed> --dataset_raw <raw>
#          --num-workers $NW --epochs 12 --batch-size 128. Saves the checkpoints of the last
#          epoch and of the highest validation AP to weights/trained/<model>_<scene>/. After a
#          run with other values of EPOCHS or BS, delete that folder to train again.
#   eval   Runs the validation command of the official README on the checkpoint selected by
#          CKPT, one process per scene type and seed: sim_grasp_multiple.py --num-view 1
#          --sideview --add-noise dex --force --best --num-rounds 100 --type <model>. Writes the
#          result and log of each seed to out/<model>_<scene>[_last|_official]/ and the mean and
#          population standard deviation over the seeds to
#          out/<model>[_last|_official]_summary.json. Finished seeds are reused. The stage
#          writes the SHA-256 of the checkpoint to checkpoint.sha256 in the results folder and
#          exits if the folder holds results of another checkpoint.
#
# Data: none for the released weights. For the train stage: $GIGA_DATA (default
#   $GRASPPANDA_DATA/giga) with data_<scene>_train_raw (including occ/) and
#   data_<scene>_train_processed_dex_noise, 105.7 GB. ../giga-data/run.sh generates them.
# Time: evaluation 19 min for packed and pile with JOBS=3 on one RTX 3090. Training 18.7 h for
#   the pile model (12 epochs, NW=8), 20.2 h for the packed model (12 epochs, NW=4).
# GPU memory: 8.7 GB for training at batch size 128, 0.9 GB per evaluation job.
#
# Options:
#   CKPT=best              evaluated checkpoint: best (highest validation AP), last (last epoch)
#                          or official (released weights in code/checkpoints). best and last
#                          require a finished training.
#   SCENES="packed pile"   scene types for training and evaluation
#   JOBS=3                 evaluation jobs in parallel
#   NW=8                   DataLoader workers of the training
#   GIGA_DATA=<dir>        folder of the training data
#   EPOCHS=12, BS=128      epochs and batch size, the values of the official README. EquiIGD
#                          requires EPOCHS of at least 2.
#   OCC_CACHE=0            occupancy files that the data loader keeps open: 0 none, N at most N,
#                          -1 all, as in the official implementation (EQUI_OCC_CACHE)
#   MICRO=0                chunk size for gradient accumulation within a batch, 0 disables it
#                          (EQUI_MICRO_BATCH)
#   SAVE_AT=0              iteration after which an additional copy of the weights is saved, 0
#                          disables it (EQUI_SAVE_AT)
#   EQUI_MODEL=equi_giga   model: equi_giga or equi_igd. The work folder is
#                          $GRASPPANDA_REPRO/equigiga or equiigd.
#
# Usage: bash run.sh [help|check|env|code|data|train|eval|all]
#   CKPT=official bash run.sh eval   evaluates the released weights
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init "${EQUI_ID:-$(echo "${EQUI_MODEL:-equi_giga}" | tr -d _)}" "$@"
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

MODEL=${EQUI_MODEL:-equi_giga}
CODE=$(dirname "$WORK")/equigiga/code   # one clone serves both models
NW=${NW:-8}
JOBS=${JOBS:-3}
SCENES=${SCENES:-packed pile}
CKPT=${CKPT:-best}
case $CKPT in best | last | official) ;; *) echo "CKPT must be best, last or official" >&2; exit 2 ;; esac
EPOCHS=${EPOCHS:-12}       # README: --epochs 12
BS=${BS:-128}              # README: --batch-size 128
MICRO=${MICRO:-0}          # >0: split each batch of $BS into chunks of $MICRO (gradient accumulation, same step)
OCC_CACHE=${OCC_CACHE:-0}  # EQUI_OCC_CACHE: 0 = no occupancy-file cache, N = at most N open, -1 = all open (official implementation)
SAVE_AT=${SAVE_AT:-0}      # EQUI_SAVE_AT: N > 0 also saves the weights after iteration N (<savedir>/early/)
COMMIT=08b2e77823c961716428eb14c751a9d1d193d5c9
ASSETS=$(dirname "$WORK")/_assets/giga-vgn
URDFS=$ASSETS/giga_data/data/urdfs
declare -A OSHA=(   # released weights in the repository at $COMMIT
  [full_equigiga_packed_dex.pt]=0cc57e288c05ea68dad064b647a41b189acfd660fd8199d47dfbd537a8a4ce8e
  [full_equigiga_pile_dex.pt]=0d1a5c12083508240888aa3af6226715d30e3a96c758e060a79090763fd27686
  [full_equiigd_pile_dex_randview.pt]=94637c858864cdd9b994d4ba59953744bf994cb65645115b8590017731be2277
)
PY=$(repro_env_prefix equivg)/bin/python
case $MODEL in
  equi_giga) TRAIN=train_equigiga.py ;;
  equi_igd) TRAIN=train_equiigd.py ;;
  *) echo "EQUI_MODEL must be equi_giga or equi_igd" >&2; exit 2 ;;
esac

# 1. env -----------------------------------------------------------------------------------------
make_env() {
  [ -x "$PY" ] && return 0
  bash "$HERE/../giga/run.sh" env
  conda create -y -p "$(repro_env_prefix equivg)" --clone "$(repro_env_prefix clutter-removal)"
  # fpsample: imported by dataset/dataset_voxel.py, not in requirements.txt
  "$PY" -m pip install --only-binary=:all: pot==0.9.4 fpsample==0.3.3
  "$PY" -m pip install escnn==1.0.11 einops==0.8.1 urchin==0.0.29
}

# 2. code ----------------------------------------------------------------------------------------
get_code() {
  [ -d "$CODE/.git" ] || git clone https://github.com/mousecpn/Equivariant-Volumetric-Grasping.git "$CODE"
  git -C "$CODE" checkout -q "$COMMIT"
  if git -C "$CODE" diff --quiet -- dataset/dataset_voxel.py train_equigiga.py train_equiigd.py; then
    git -C "$CODE" apply "$HERE/code.patch"
  fi
  if [ ! -d "$URDFS" ]; then   # same data.zip and sha256 as ../giga/run.sh
    mkdir -p "$ASSETS/giga_data"
    if [ ! -f "$ASSETS/giga_drive_data.zip" ]; then
      "$(dirname "$PY")/gdown" 13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD -O "$ASSETS/giga_drive_data.zip"
    fi
    repro_sha256 "$ASSETS/giga_drive_data.zip" b4bb801df0616818b82b778d54959eab728d21003007be9ff5192b951571d247
    (cd "$ASSETS/giga_data" && unzip -q ../giga_drive_data.zip)
  fi
  mkdir -p "$CODE/data" "$WORK/weights/trained" "$WORK/out"
  ln -sfn "$URDFS" "$CODE/data/urdfs"
}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 EQUI_MICRO_BATCH=$MICRO \
  EQUI_OCC_CACHE=$OCC_CACHE EQUI_SAVE_AT=$SAVE_AT

# 3+4. data and train ----------------------------------------------------------------------------
get_data() {  # exits if a data folder is missing
  local scene p
  for scene in packed pile; do
    for p in "$GIGA_DATA/data_${scene}_train_raw/occ" \
      "$GIGA_DATA/data_${scene}_train_processed_dex_noise/scenes"; do
      if [ ! -e "$p" ]; then
        echo "training data missing in $GIGA_DATA: run bash ../giga-data/run.sh generate" >&2
        exit 1
      fi
    done
  done
  echo "training data found in $GIGA_DATA"
}

train() {
  local scene raw proc dst p
  for scene in $SCENES; do
    raw=$GIGA_DATA/data_${scene}_train_raw
    proc=$GIGA_DATA/data_${scene}_train_processed_dex_noise
    dst=$WORK/weights/trained/${MODEL}_$scene
    [ -f "$dst/.done" ] && continue
    echo "$(date '+%F %T') $MODEL $scene: training data from $GIGA_DATA"
    for p in "$raw/grasps.csv" "$raw/setup.json" "$raw/occ" "$proc/grasps.csv" "$proc/scenes"; do
      [ -e "$p" ] || { echo "training data missing: $p ($GET_DATA)" >&2; exit 1; }
    done
    rm -rf "$dst"
    (cd "$CODE" && "$PY" "$TRAIN" --dataset "$proc" --dataset_raw "$raw" --num-workers "$NW" \
      --epochs "$EPOCHS" --batch-size "$BS" --savedir "$dst" --silence) >"$WORK/out/train_${MODEL}_$scene.log" 2>&1
    touch "$dst/.done"
  done
}

# 5. eval ----------------------------------------------------------------------------------------
ckpt() {  # scene -> checkpoint path
  # CKPT=official: released weights in the repository (code/checkpoints/full_<model>_<scene>_dex*.pt)
  if [ "$CKPT" = official ]; then
    ls "$CODE"/checkpoints/full_"${MODEL/_/}"_"$1"_dex*.pt 2>/dev/null | head -1
    return 0
  fi
  local d=$WORK/weights/trained/${MODEL}_$1
  if [ "$CKPT" = best ]; then ls "$d"/best_*.pt | tail -1; else ls -v "$d"/*.pt | grep -v /best_ | tail -1; fi
}

one() {  # scene seed
  set -euo pipefail   # bash -c does not inherit -e: a failed run must not be marked done
  local scene=$1 seed=$2 d=$WORK/out/${MODEL}_$1$SUFFIX
  [ -f "$d/seed$seed.json" ] && return 0
  mkdir -p "$d"
  cd "$CODE"
  "$PY" sim_grasp_multiple.py --num-view 1 --object-set "$scene/test" --scene "$scene" \
    --num-rounds 100 --sideview --add-noise dex --force --best --model "$(ckpt "$scene")" \
    --type "$MODEL" --seeds "$seed" --result-path "$d/seed$seed.json.tmp" --logdir "$d/seed$seed" \
    --silence >"$d/seed$seed.log" 2>&1
  rm -rf "$d/seed$seed"/*/scenes "$d/seed$seed"/*/meshes
  mv "$d/seed$seed.json.tmp" "$d/seed$seed.json"
}

# Finished seeds are reused, so $1 (a results folder) must hold results of $2 only.
same_checkpoint() {  # results-folder checkpoint
  local sum
  sum=$(sha256sum <"$2" | cut -d' ' -f1)
  if [ -f "$1/checkpoint.sha256" ] && [ "$(cut -d' ' -f1 "$1/checkpoint.sha256")" != "$sum" ]; then
    echo "$1 holds results of another checkpoint ($(cut -d' ' -f3- "$1/checkpoint.sha256")):" \
      "move it away to score $2" >&2
    exit 1
  fi
  mkdir -p "$1"
  echo "$sum  $2" >"$1/checkpoint.sha256"
}

evaluate() {
  case $CKPT in best) SUFFIX= ;; *) SUFFIX=_$CKPT ;; esac   # one results folder per CKPT
  export -f one ckpt
  export WORK PY MODEL CODE CKPT SUFFIX
  local todo="" scene seed c
  for scene in $SCENES; do
    if [ "$CKPT" != official ] && [ ! -f "$WORK/weights/trained/${MODEL}_$scene/.done" ]; then
      echo "the training of ${MODEL}_$scene has not finished: skipped"
      continue
    fi
    c=$(ckpt "$scene") || true
    if [ -z "$c" ]; then echo "no checkpoint for $MODEL $scene ($CKPT): skipped"; continue; fi
    if [ "$CKPT" = official ]; then repro_sha256 "$c" "${OSHA[$(basename "$c")]}"; fi
    same_checkpoint "$WORK/out/${MODEL}_$scene$SUFFIX" "$c"
    todo="$todo $scene"
  done
  if [ -z "$todo" ]; then
    echo "nothing to evaluate for $MODEL with CKPT=$CKPT and SCENES=\"$SCENES\"" \
      "(train first, or CKPT=official for the released weights)" >&2
    exit 1
  fi
  for scene in $todo; do for seed in 0 1 2 3 4; do echo "$scene $seed"; done; done |
    xargs -r -P "$JOBS" -L 1 bash -c 'one $0 $1'
  for scene in $todo; do echo "$scene: $(ckpt "$scene")"; done >"$WORK/out/${MODEL}${SUFFIX}_checkpoints.txt"
  "$PY" - "$WORK/out" "$MODEL" "$SUFFIX" <<'PY'
import json, sys, numpy as np, pathlib
out, model, suffix = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
res = {"type": model, "protocol": "GIGA protocol: 1 side view, dex noise, 100 rounds for each of seeds 0-4, --best --force"}
for scene in ["packed", "pile"]:
    f = [out / f"{model}_{scene}{suffix}" / f"seed{s}.json" for s in range(5)]
    if not all(p.exists() for p in f): continue
    runs = [json.load(open(p)) for p in f]
    g = [r["gsr"]["val"][0] for r in runs]; d = [r["dr"]["val"][0] for r in runs]
    res[scene] = {"gsr_mean": np.mean(g), "gsr_std": np.std(g), "dr_mean": np.mean(d), "dr_std": np.std(d),
                  "gsr_per_seed": g, "dr_per_seed": d}
if "packed" in res and "pile" in res:
    p, q = res["packed"], res["pile"]
    res["line"] = f"{p['gsr_mean']:.1f}/{p['dr_mean']:.1f} · {q['gsr_mean']:.1f}/{q['dr_mean']:.1f}"
elif "pile" in res:
    q = res["pile"]; res["line"] = f"— · {q['gsr_mean']:.1f}/{q['dr_mean']:.1f}"
elif "packed" in res:
    p = res["packed"]; res["line"] = f"{p['gsr_mean']:.1f}/{p['dr_mean']:.1f} · —"
res["checkpoints"] = (out / f"{model}{suffix}_checkpoints.txt").read_text()
json.dump(res, open(out / f"{model}{suffix}_summary.json", "w"), indent=1)
print(res.get("line", res))
PY
}

case "$STAGE" in
  env) make_env ;;
  code) make_env; get_code ;;
  data) get_data ;;
  train) make_env; get_code; train ;;
  eval) make_env; get_code; evaluate ;;
  all) make_env; get_code; get_data; train; evaluate ;;
esac
