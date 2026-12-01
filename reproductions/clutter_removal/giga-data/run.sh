#!/usr/bin/env bash
# GIGA training data for packed and pile scenes.
#
# Generates the training data of GIGA (RSS 2021) with the scripts of the official implementation
# at commit c7a98b4. ../giga-self, ../equigiga and ../equiigd train on this data. Each generation
# process seeds NumPy with a random integer below 1000 plus its rank, as in the official script,
# and the generated data differs between runs.
#
# Stages:
#   generate [K]      Runs gen for both scene types in parallel with K processes each (default
#                     16), then merge, then post with 12 processes per scene type.
#   gen <scene> <K>   Splits the trials that are missing from $GIGA_TOTAL over K single-process
#                     runs of scripts/generate_data_parallel.py, started through
#                     ./gen_buffered.py. Each run writes its own folder under
#                     $GIGA_DATA/parts/<scene>/.
#   merge <scene>     Joins the folders of parts/<scene>/ into $GIGA_DATA/data_<scene>_train_raw
#                     and writes merge_report.json. Skipped if that file exists.
#   post <scene> <N>  Runs clean_balance_data.py, construct_dataset_parallel.py --single-view
#                     --add-noise dex and save_occ_data_parallel.py <raw> 100000 2 with N
#                     processes. Skipped if $GIGA_DATA/.post_<scene>.done exists.
#   all               Runs generate with K=16.
# The stages generate, gen, merge and post first run the env, code and data stages of
# ../giga/run.sh. <scene> is pile or packed.
#
# Data: written to $GIGA_DATA (default $GRASPPANDA_DATA/giga):
#   data_<scene>_train_raw/                   grasps.csv, scenes/, mesh_pose_list/, occ/, setup.json
#   data_<scene>_train_processed_dex_noise/   grasps.csv, scenes/, point_clouds/
# Time: 29 h for generate with K=16, on CPU.
# GPU memory: none.
# Disk: 105.7 GB for the data.
#
# Options:
#   GIGA_DATA=<dir>       output folder
#   GIGA_TOTAL=4000000    grasp trials per scene type
#
# Usage: bash run.sh [help|check|generate [K]|all]
#        bash run.sh gen <scene> <K> | merge <scene> | post <scene> <N>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init giga-data "$@"
case "$STAGE" in
  help | -h | --help | check | generate | gen | merge | post | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
GIGA_DATA=${GIGA_DATA:-$DATA_ROOT/giga}
NEEDS=()
for scene in pile packed; do
  NEEDS+=("$GIGA_DATA/data_${scene}_train_raw/occ|bash run.sh generate"
    "$GIGA_DATA/data_${scene}_train_processed_dex_noise/scenes|bash run.sh generate")
done
repro_common_stages

CODE=$WORK/code
ASSETS=$(dirname "$WORK")/_assets/giga-vgn
PY=$(repro_env_prefix clutter-removal)/bin/python
TOTAL=${GIGA_TOTAL:-4000000}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# GIGA at commit c7a98b4 with the ConvONets extensions (required by save_occ_data_parallel.py) and
# the object models of GIGA's data.zip, created by ../giga/run.sh in the work folder of this script.
prepare() {
  local stage
  for stage in env code data; do GIGA_ID=giga-data bash "$HERE/../giga/run.sh" "$stage"; done
  mkdir -p "$CODE/data"
  ln -sfn "$ASSETS/giga_data/data/urdfs" "$CODE/data/urdfs"
  export PYTHONPATH=$CODE/src
}

trials() {  # scene: grasp rows already in parts/<scene>/*
  local n=0 f
  for f in "$GIGA_DATA"/parts/"$1"/*/grasps.csv; do
    [ -f "$f" ] && n=$((n + $(tail -n +2 "$f" | wc -l)))
  done
  echo "$n"
}

gen() {  # scene K
  local scene=$1 k=$2 have left per batch i root t=0
  mkdir -p "$GIGA_DATA/parts/$scene" "$WORK/logs"
  have=$(trials "$scene")
  left=$((TOTAL - have))
  if [ "$left" -le 0 ]; then echo "$(date '+%F %T') $scene has $have trials, nothing to do"; return; fi
  per=$(((left + k - 1) / k))
  batch=$(date +%m%d%H%M)
  echo "$(date '+%F %T') $scene: $have trials present, $left to go, $k processes x $per"
  cd "$CODE"   # the simulator reads data/urdfs relative to here
  for i in $(seq -w 1 "$k"); do
    root=$GIGA_DATA/parts/$scene/${batch}_$i
    ("$PY" "$HERE/gen_buffered.py" --scene "$scene" --object-set "$scene/train" \
      --num-grasps "$per" --num-proc 1 --save-scene "$root" \
      >"$WORK/logs/gen_${scene}_${batch}_$i.log" 2>&1 && touch "$root/.done") &
  done
  # progress line every 10 minutes: scenes so far / target
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
    if [ $((t % 600)) -eq 0 ]; then
      echo "$(date '+%F %T') $scene scenes $(find "$GIGA_DATA/parts/$scene" -path '*/scenes/*.npz' | wc -l) / $((TOTAL / 120))"
    fi
    sleep 30
    t=$((t + 30))
  done
  wait
  echo "$(date '+%F %T') $scene generation finished: $(trials "$scene") trials"
}

merge() {  # scene
  local scene=$1 out=$GIGA_DATA/data_${1}_train_raw
  # merge moves the scene files out of parts/ and runs once per scene type
  if [ -f "$out/merge_report.json" ]; then
    echo "$(date '+%F %T') $scene: already merged into $out (merge_report.json), skipped"
    return 0
  fi
  if [ -e "$out/grasps.csv" ]; then
    echo "$out has grasps.csv but no merge_report.json: an earlier merge stopped part-way," \
      "and the scene files it moved are in $out; resolve this before merging again" >&2
    exit 1
  fi
  "$PY" - "$GIGA_DATA/parts/$scene" "$out" <<'PY'
import json, sys, shutil, filecmp
from pathlib import Path
import numpy as np
parts, out = Path(sys.argv[1]), Path(sys.argv[2])
roots = sorted(p for p in parts.iterdir() if (p / "grasps.csv").exists())
(out / "scenes").mkdir(parents=True, exist_ok=True)
(out / "mesh_pose_list").mkdir(parents=True, exist_ok=True)
shutil.copy(roots[0] / "setup.json", out / "setup.json")
report = {"parts": [], "rows": 0, "rows_dropped": 0, "scenes": 0, "scenes_dropped": 0}
header = None
with open(out / "grasps.csv", "w") as csv:
    for r in roots:
        assert filecmp.cmp(r / "setup.json", out / "setup.json", shallow=False), r
        ok = {f.stem for f in (r / "scenes").iterdir() if f.suffix == ".npz"}
        ok &= {f.stem for f in (r / "mesh_pose_list").iterdir() if f.suffix == ".npz"}
        bad = set()
        if not (r / ".done").exists():  # stopped process: its newest files may be cut short
            newest = sorted((r / "scenes").glob("*.npz"), key=lambda f: f.stat().st_mtime)[-3:]
            for f in newest:
                try:
                    np.load(f)["depth_imgs"]; np.load(r / "mesh_pose_list" / f.name, allow_pickle=True)["pc"]
                except Exception:
                    bad.add(f.stem)
        ok -= bad
        lines = (r / "grasps.csv").read_text().splitlines(keepends=True)
        header = header or lines[0]
        assert lines[0] == header, r
        keep = [l for l in lines[1:] if l.endswith("\n") and l.count(",") == 9 and l.split(",", 1)[0] in ok]
        used = {l.split(",", 1)[0] for l in keep}
        if r == roots[0]:
            csv.write(header)
        csv.writelines(keep)
        for sid in used:
            for sub in ("scenes", "mesh_pose_list"):
                dst = out / sub / f"{sid}.npz"
                assert not dst.exists(), dst
                shutil.move(str(r / sub / f"{sid}.npz"), dst)
        info = {"part": r.name, "finished": (r / ".done").exists(), "rows": len(keep),
                "rows_dropped": len(lines) - 1 - len(keep), "scenes": len(used),
                "scenes_dropped": len(ok | bad) - len(used)}
        report["parts"].append(info)
        for key in ("rows", "rows_dropped", "scenes", "scenes_dropped"):
            report[key] += info[key]
(out / "merge_report.json").write_text(json.dumps(report, indent=1))
print(f"merged {len(roots)} parts into {out}: {report['rows']} rows, {report['scenes']} scenes, "
      f"dropped {report['rows_dropped']} rows / {report['scenes_dropped']} scenes")
PY
}

post() {  # scene N
  local scene=$1 n=$2 raw=$GIGA_DATA/data_${1}_train_raw proc=$GIGA_DATA/data_${1}_train_processed_dex_noise
  local want got mark=$GIGA_DATA/.post_$1.done
  if [ -f "$mark" ]; then
    echo "$(date '+%F %T') $scene: post-processing already done ($mark), skipped"
    return 0
  fi
  cd "$CODE"
  # clean_balance_data.py rewrites grasps.csv in place: keep a copy with every trial
  [ -f "$raw/grasps_all_trials.csv" ] || cp "$raw/grasps.csv" "$raw/grasps_all_trials.csv"
  "$PY" scripts/clean_balance_data.py "$raw"
  "$PY" scripts/construct_dataset_parallel.py --num-proc "$n" --single-view --add-noise dex "$raw" "$proc"
  "$PY" scripts/save_occ_data_parallel.py "$raw" 100000 2 --num-proc "$n"
  # The process pool of save_occ_data_parallel.py does not report a failed scene: count the files.
  want=$(find "$raw/mesh_pose_list" -name '*.npz' | wc -l)
  got=$(find "$raw/occ" -name '0001.npz' 2>/dev/null | wc -l)
  if [ "$got" -ne "$want" ]; then echo "occupancy files for $got of $want scenes" >&2; exit 1; fi
  touch "$mark"
  echo "$(date '+%F %T') $scene post-processing finished: $want scenes with occupancy"
}

need_scene() {
  case "${1:-}" in pile | packed) ;; *) echo "scene must be pile or packed (bash run.sh help)" >&2; exit 2 ;; esac
}

case "$STAGE" in
  generate | all)
    k=16
    [ "$STAGE" = generate ] && k=${2:-16}
    prepare
    gen pile "$k" &
    a=$!
    gen packed "$k" &
    b=$!
    wait "$a"
    wait "$b"
    merge pile
    merge packed
    post pile 12 &
    a=$!
    post packed 12 &
    b=$!
    wait "$a"
    wait "$b"
    ;;
  gen) need_scene "${2:-}"; prepare; gen "$2" "${3:?number of processes}" ;;
  merge) need_scene "${2:-}"; prepare; merge "$2" ;;
  post) need_scene "${2:-}"; prepare; post "$2" "${3:?number of processes}" ;;
esac
