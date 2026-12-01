#!/usr/bin/env bash
# EquiGraspFlow (CoRL 2024): grasp generation on ACRONYM Laptop, Mug, Bowl and Pencil.
#
# Runs the official implementation (bdlim99/EquiGraspFlow at 514035e) with the two released models
# on the test split of the paper, 3 Super-Fibonacci rotations per object: full point clouds
# (Table 1) and partial point clouds (Table 5). The EMD is computed by the test scripts of the
# repository. Grasp success is measured in Isaac Gym with the evaluator of SE(3)-DiffusionFields.
#
# Stages (env, code, weights and data run before emd and isaac; completed steps are skipped):
#   env      Runs ../se3dif/run.sh env for the conda environment repro-grasp-generation: Python
#            3.8, torch 2.0.1+cu117, open3d 0.16, roma, omegaconf, numpy below 1.24. The repository
#            specifies Python 3.10 and numpy 1.26.
#   code     Clones the repository at 514035e and applies ./code.patch. With EGF_SAVE_DIR set,
#            test_full.py saves the generated grasps, the target grasps and the rotated test
#            meshes (meters) per object, and test_partial.py saves grasps_pred, grasps_target,
#            vertices, triangles, the partial point clouds (pcs), num_rots and num_views. The
#            metrics are unchanged.
#   weights  Downloads equigraspflow_full and equigraspflow_partial from Google Drive and verifies
#            their SHA-256. Both models were trained with SO(3) augmentation (their yml files).
#   data     Downloads the dataset of the repository from Google Drive to
#            $GRASPPANDA_DATA/equigraspflow (ACRONYM grasps, meshes and splits of the 4
#            categories, 797 files, 0.75 GB) and verifies its content.
#   emd      Runs test_full.py, or test_partial.py for the partial model, with
#            --train_result_path <weights> --checkpoint model_best_val_loss.pkl. For each object
#            and rotation, the script generates as many grasps as the object has ground-truth
#            grasps and computes the SE(3) EMD (metrics/emd.py). The partial point clouds are
#            rendered by open3d on a virtual X display (Xvfb) with the Mesa CPU renderer.
#   isaac    Runs the Isaac Gym evaluator of SE(3)-DiffusionFields (../se3dif: free-floating
#            Franka hand, close, squeeze, lift) on the first 100 generated grasps per object,
#            rotation and viewpoint, one process per pair of object and rotation. SHARD=k/n runs
#            every n-th pair from the k-th, and the shard that finishes last merges the results.
#            A shard with a pair without a result exits with status 1, and a new run retries the
#            missing pairs. EGF_ISAAC_OUT=<dir> evaluates the grasps of another method saved in
#            the same layout (../6dof-graspnet).
#   all      Runs emd and isaac (default). Without MODEL, runs emd for both models, then isaac
#            for both.
#
# Data (under $GRASPPANDA_DATA):
#   equigraspflow/      downloaded by the data stage (Google Drive folder
#                       1H1PeUbyxvNtzoWc6Le2pKqOqp2WLSnau)
#
# Requirements:
#   Isaac Gym Preview 4: IsaacGym_Preview_4_Package.tar.gz from https://developer.nvidia.com/isaac-gym,
#   with its path in ISAACGYM_TAR. A GRASPPANDA_REPRO path without dots (Isaac Gym derives the format
#   of an asset from the first dot of its path). A CUDA 11.8 toolkit (CUDA_HOME) and g++ 11 or older
#   for the env stage. xvfb-run and Mesa for the partial model (Debian and Ubuntu:
#   apt install xvfb libgl1-mesa-dri libglx-mesa0).
#
# Time (one RTX 3090):
#   emd      16 min (full), 41 min (partial)
#   isaac    6.6 h with 6 parallel shards (full, 39.2 h summed)
#            7.2 h with 8 parallel shards (partial, 57.4 h summed)
#
# Options:
#   MODEL=<name>           equigraspflow_full (default) or equigraspflow_partial. The all stage
#                          without MODEL runs both.
#   SHARD=k/n              Shard k of n of the isaac stage (default 0/1).
#   EGF_ISAAC_OUT=<dir>    Folder of another method with grasps/<Category>_<index>.npz (arrays
#                          grasps_pred, vertices, triangles) for the isaac stage.
#   ISAACGYM_TAR=<file>    Path of IsaacGym_Preview_4_Package.tar.gz.
#   CUDA_HOME=<dir>        CUDA 11.8 toolkit (default /usr/local/cuda-11.8).
#
# Usage: bash run.sh [help|check|env|code|weights|data|emd|isaac|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init equigraspflow "$@"
ISAACGYM_TAR=${ISAACGYM_TAR:-}
NEEDS=(
  "$DATA_ROOT/equigraspflow|dataset of the repository: the data stage downloads it"
  "${ISAACGYM_TAR:-$(dirname "$WORK")/_isaacgym/isaacgym}|isaac stage: set ISAACGYM_TAR to IsaacGym_Preview_4_Package.tar.gz, https://developer.nvidia.com/isaac-gym"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|env stage (../se3dif/run.sh env): a CUDA 11.8 toolkit, set CUDA_HOME to it"
  "$(command -v xvfb-run || echo xvfb-run)|partial model: xvfb-run and Mesa (Debian and Ubuntu: apt install xvfb libgl1-mesa-dri libglx-mesa0)"
)
case "$STAGE" in
  help | -h | --help | check | env | code | weights | data | emd | isaac | all) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

if [ "$STAGE" = all ] && [ -z "${MODEL:-}" ]; then # Table 1 and Table 5
  for m in equigraspflow_full equigraspflow_partial; do MODEL=$m bash "$HERE/run.sh" emd; done
  for m in equigraspflow_full equigraspflow_partial; do MODEL=$m bash "$HERE/run.sh" isaac; done
  exit 0
fi
E=$(repro_env_prefix grasp-generation)
PY=$E/bin/python
COMMIT=514035e2bd713b5393c74c7b2615e46cb4b94a8d
DATA=$DATA_ROOT/equigraspflow
MODEL=${MODEL:-equigraspflow_full}
SE3=$HERE/../se3dif/run.sh
SE3_CODE=$(dirname "$WORK")/se3dif/code # evaluator of SE(3)-DiffusionFields, cloned by ../se3dif/run.sh isaac-install

bash "$SE3" env
if [ "$STAGE" = env ]; then exit 0; fi
[ -d "$WORK/code/.git" ] || git clone https://github.com/bdlim99/EquiGraspFlow.git "$WORK/code"
# checked out only when needed, because parallel shards run this too and a checkout takes the git index lock
[ "$(git -C "$WORK/code" rev-parse HEAD)" = "$COMMIT" ] || git -C "$WORK/code" checkout -q "$COMMIT"
git -C "$WORK/code" diff --quiet && git -C "$WORK/code" apply "$HERE/code.patch"
if [ "$STAGE" = code ]; then exit 0; fi

# weights (Google Drive folder 1H-MXRVcTekdEfzXU_suSw7Afi-7o8I39)
W=$WORK/weights
if [ ! -s "$W/equigraspflow_full/model_best_val_loss.pkl" ]; then
  (mkdir -p "$W" && cd "$W" && "$E/bin/gdown" --folder 1H-MXRVcTekdEfzXU_suSw7Afi-7o8I39 -O .)
fi
sha256sum -c --quiet <<EOF
2862d53730d53f32d98f3035a527a9c1c6fbb4f47e5721e6c593a3ac0d625ae1  $W/equigraspflow_full/model_best_val_loss.pkl
5578de930431b62084c3a23c2a98dce2f1346243a1b1b7fdc96685afa1dea73a  $W/equigraspflow_partial/model_best_val_loss.pkl
EOF
if [ "$STAGE" = weights ]; then exit 0; fi

# data (Google Drive folder 1H1PeUbyxvNtzoWc6Le2pKqOqp2WLSnau)
if [ "$(find "$DATA" -type f 2>/dev/null | wc -l)" -lt 797 ]; then
  (mkdir -p "$DATA" && "$E/bin/gdown" --folder 1H1PeUbyxvNtzoWc6Le2pKqOqp2WLSnau -O "$DATA")
fi
# the folder download of gdown omits this file, which is fetched by its Drive id
F1=$DATA/grasps/Bowl/Bowl_9bc687dcffc25b955d20b6ca8788556a_0.000651343559225736.h5
[ -s "$F1" ] || (cd "$(dirname "$F1")" && "$E/bin/gdown" 1NAtvWRl7S4eq4W0HrgsnHBecbVYDW0xx -O "$(basename "$F1")")
[ "$(find "$DATA" -type f | wc -l)" -eq 797 ] || {
  echo "$DATA holds $(find "$DATA" -type f | wc -l) files, 797 expected: delete it and run the data stage again" >&2
  exit 3
}
# content check: SHA-256 over the sorted list of the SHA-256 of the 797 files (relative paths)
[ "$(cd "$DATA" && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum | cut -d' ' -f1)" = "cd4d768f8d7e769e8c61465cf05fc993a6b16e01981faf0b779835cbae3fa637" ] ||
  {
    echo "the content of the dataset differs from the expected SHA-256" >&2
    exit 3
  }
if [ "$STAGE" = data ]; then exit 0; fi

OUT=$WORK/out/$MODEL
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if repro_stage emd; then
  if [ ! -f "$OUT/emd.done" ]; then
    T=$(mktemp -d)
    trap 'rm -rf "$T"' EXIT
    ln -s "$DATA" "$T/dataset" # the loaders read the relative path 'dataset'
    TEST=test_full
    if [ "$MODEL" = equigraspflow_partial ]; then TEST=test_partial; fi # Table 1 (full) / Table 5 (partial)
    XV=()
    LAUNCH=()
    if [ "$TEST" = test_partial ]; then
      # The partial point clouds come from the depth render of the open3d Visualizer (utils/partial_point_cloud.py),
      # which requires an X display. The script uses a virtual display (Xvfb) with the Mesa CPU renderer.
      command -v xvfb-run >/dev/null || {
        echo "xvfb-run and Mesa are required for the partial point clouds (Debian and Ubuntu:" \
          "apt install xvfb libgl1-mesa-dri libglx-mesa0)" >&2
        exit 3
      }
      XV=(xvfb-run -a -s "-screen 0 1024x768x24" env __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1)
      # GLFW of open3d cannot be initialized again after about 210 Visualizer windows in one process (Xvfb
      # -maxclients has no effect), and the test set requires 249. Each call of get_partial_point_clouds runs
      # unchanged in a forked child with a new GLFW instance, and the result is passed back.
      cat >"$T/partial_launcher.py" <<'PY'
import os, pickle, runpy, sys
script = sys.argv[1]; sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(script))
import numpy as np, loaders.acronym as la
_orig = la.get_partial_point_clouds
def _forked(*a, **k):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r)
        # The numpy random state returns to the parent, so the draws continue as in one process. test_partial.py
        # seeds numpy with 1, and the point clouds are those of the seeded script.
        try: out = pickle.dumps(('ok', _orig(*a, **k), np.random.get_state()))
        except BaseException as e: out = pickle.dumps(('err', repr(e), np.random.get_state()))
        with os.fdopen(w, 'wb') as f: f.write(out)
        os._exit(0)
    os.close(w)
    with os.fdopen(r, 'rb') as f: tag, res, st = pickle.loads(f.read())
    os.waitpid(pid, 0); np.random.set_state(st)
    if tag != 'ok': raise RuntimeError(res)
    return res
la.get_partial_point_clouds = _forked
runpy.run_path(script, run_name='__main__')
PY
      LAUNCH=("$T/partial_launcher.py")
    fi
    (cd "$T" && EGF_SAVE_DIR="$OUT/grasps" ${XV[@]+"${XV[@]}"} "$PY" ${LAUNCH[@]+"${LAUNCH[@]}"} "$WORK/code/$TEST.py" \
      --train_result_path "$W/$MODEL" --checkpoint model_best_val_loss.pkl --device 0 \
      --logdir "$OUT/test_results" --run run) 2>&1 | tee "$OUT/$TEST.log"
    touch "$OUT/emd.done"
  fi
  grep -h "object type:" "$OUT"/test_*.log | grep -v "object index" | tee "$OUT/emd_summary.txt"
fi

if repro_stage isaac; then
  # EGF_ISAAC_OUT=<dir>: evaluates the grasps of another method saved in the same layout
  # (<dir>/grasps/<Cat>_<idx>.npz with grasps_pred, vertices, triangles), e.g. 6-DoF GraspNet on these inputs
  if [ -n "${EGF_ISAAC_OUT:-}" ]; then OUT=$EGF_ISAAC_OUT; fi
  bash "$SE3" isaac-install
  export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} # gym_38.so needs libpython3.8
  # Isaac Gym's gymtorch is compiled on first use, under GRASPPANDA_REPRO as in ../se3dif/run.sh
  export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$(dirname "$WORK")/_torch_extensions/$(repro_env grasp-generation)}
  if [ -n "${T:-}" ]; then rm -rf "$T"; fi
  T=$(mktemp -d)
  trap 'rm -rf "$T"' EXIT
  cat >"$T/egf_isaac.py" <<'PY'
# Success test for one saved object and one of its rotations with the Isaac Gym grasp evaluator of
# SE(3)-DiffusionFields (GraspingGymEnv and GraspController). The object is the saved test-frame mesh in place of an
# ACRONYM id. One rotation per process: a second GraspSuccessEvaluator (create_sim) in the same process ends in a
# segmentation fault.
import isaacgym  # noqa: F401
import argparse, json, os, numpy as np, torch, trimesh
from isaac_evaluation.grasp_quality_evaluation import grasps_sucess as gs
from isaac_evaluation.grasp_sim.objects import object as obj_mod
ap = argparse.ArgumentParser(); ap.add_argument('--npz'); ap.add_argument('--rot', type=int); ap.add_argument('--n_sim', type=int, default=100)
ap.add_argument('--work'); a = ap.parse_args()
d = np.load(a.npz); r = a.rot
mesh_path = os.path.join(a.work, f'obj_rot{r}.obj')
trimesh.Trimesh(d['vertices'][r], d['triangles'], process=False).export(mesh_path)
fake = lambda data_type, _p=mesh_path: type('D', (), {'avail_obj': [type('G', (), {
    'mesh_scale': 1.0, 'mesh_type': 'EGF', 'mesh_fname': _p})()]})()
gs.AcronymGraspsDirectory = fake; obj_mod.AcronymGraspsDirectory = fake   # both modules look the mesh up
ev = gs.GraspSuccessEvaluator(n_envs=20, idxs=[0] * 20, obj_class='EGF', viewer=False, enable_rel_trafo=False)
H = torch.tensor(d['grasps_pred'][r][:a.n_sim]).float()
assert H.shape[0] == a.n_sim and H.shape[0] % 20 == 0, H.shape   # full 20-env batches only
print(json.dumps({'npz': os.path.basename(a.npz), 'rot': r, 'n': int(H.shape[0]), 'success': ev.eval_set_of_grasps(H) / H.shape[0]}), flush=True)
PY
  # SHARD=k/N (default 0/1): every N-th (object, rotation) pair from the k-th, each shard with its own part file and
  # log, so that N processes can share the work; the shard that finishes last merges. Resumable: pairs already in a
  # part are skipped. A pair left without a result line stops the shard before the merge; a new run retries those.
  SH=${SHARD:-0/1}
  K=${SH%/*}
  N=${SH#*/}
  [ "$K" -ge 0 ] && [ "$K" -lt "$N" ] || {
    echo "bad SHARD=$SH" >&2
    exit 2
  }
  PART="$OUT/isaac_success.s${K}of${N}.jsonl.part"
  LOG="$OUT/isaac.s${K}of${N}.log"
  if [ -s "${PART%.part}" ]; then
    echo "shard $SH already finished (${PART%.part}); not run again"
    exit 0
  fi
  touch "$PART"
  "$PY" -c "import numpy as np, sys; [print(f, np.load(f)['grasps_pred'].shape[0]) for f in sys.argv[1:]]" "$OUT"/grasps/*.npz >"$T/rots.txt"
  i=-1
  fails=0
  while read -r f R; do
    for r in $(seq 0 $((R - 1))); do # one process per (object, rotation): one Isaac Gym simulation per process
      i=$((i + 1))
      [ $((i % N)) = "$K" ] || continue
      grep -qF "{\"npz\": \"${f##*/}\", \"rot\": $r," "$PART" && continue
      W2=$(mktemp -d /tmp/egf_isaac_XXXXXXXX) # no dot in the path: Isaac Gym takes the asset format from the first dot
      (cd "$SE3_CODE" && SE3DIF_DATA=/ PYTHONPATH="$SE3_CODE" "$PY" "$T/egf_isaac.py" \
        --npz "$f" --rot "$r" --work "$W2" 2>>"$LOG" </dev/null | grep '^{' >>"$PART") ||
        echo "isaac failed on $f rot $r" >>"$LOG"
      rm -rf "$W2"
      grep -qF "{\"npz\": \"${f##*/}\", \"rot\": $r," "$PART" || fails=$((fails + 1))
    done
  done <"$T/rots.txt"
  if [ "$fails" != 0 ]; then
    echo "shard $SH: $fails (object, rotation) pairs without a result (see $LOG); run the stage again to retry them" >&2
    exit 1
  fi
  mv "$PART" "${PART%.part}"
  (
    flock 9
    for k in $(seq 0 $((N - 1))); do [ -f "$OUT/isaac_success.s${k}of${N}.jsonl" ] || exit 0; done
    for k in $(seq 0 $((N - 1))); do cat "$OUT/isaac_success.s${k}of${N}.jsonl"; done >"$OUT/isaac_success.jsonl"
  ) 9>"$OUT/isaac_success.lock"
  [ -f "$OUT/isaac_success.jsonl" ] || {
    echo "shard $SH done; the shard that finishes last merges"
    exit 0
  }
  "$PY" - "$OUT/isaac_success.jsonl" <<'PY' | tee "$OUT/isaac_summary.txt"
import json, sys, collections, numpy as np
by = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l); by[r['npz']].append(r['success'])
cat = collections.defaultdict(list)
for k, v in by.items(): cat[k.split('_')[0]].append(np.mean(v))   # per object: mean over its rotations
print({k: round(100 * float(np.mean(v)), 2) for k, v in cat.items()})   # per category: mean over objects
PY
fi
