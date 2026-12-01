#!/usr/bin/env bash
# GraspGen-X (CVPR 2026): grasp generation and coverage on ACRONYM test objects, Franka gripper.
#
# Runs the official implementation (NVlabs/GraspGenX at 16349a5) with the released checkpoints
# (Hugging Face adithyamurali/GraspGenXModel, release/gen epoch_736 and release/dis epoch_1056,
# NVIDIA Open Model License) and gripper descriptions (Hugging Face dataset
# adithyamurali/gripper_descriptions) on the ACRONYM test objects with the Franka gripper, and
# computes the coverage of the ACRONYM ground-truth grasps. The benchmark of the paper (Table 1:
# zero-shot mAUC of the precision-coverage curve over 10 unseen test grippers) requires the
# ground-truth grasps of the test grippers and evaluation code, which are not released.
#
# Stages (code, env, weights and meshes run before infer and coverage-radius; completed steps are
# skipped):
#   code      Clones NVlabs/GraspGenX at 16349a5.
#   env       Creates the conda environment repro-graspgenx: Python 3.11, torch 2.6.0+cu124,
#             diffusers 0.43.0, `pip install -e ".[training]"`. Inference uses PyTorch. The
#             optional TensorRT path is not built.
#   weights   Downloads the checkpoints and the gripper descriptions from Hugging Face and
#             verifies the SHA-256 of the checkpoints.
#   meshes    Builds watertight meshes of the ACRONYM test objects of all categories with
#             ../se3dif/run.sh meshes <list>.
#   infer     Per ACRONYM test object: GraspGenXSampler.run_inference as in
#             scripts/demo_object_mesh.py, with remove_outliers=False, grasp_threshold=-1, 2000
#             grasps and 2000 surface points, gripper franka_panda. Saves the grasps with their
#             coverage of the successful ACRONYM grasps within 1 cm, as ../graspgen does, and
#             writes out/<gripper>/coverage_summary.json.
#   all       Runs the stages above in order (default).
#   coverage-radius   Computes the coverage at RADIUS from the saved grasps and writes
#             out/<gripper>/coverage_summary_r<RADIUS>.json.
#
# Data (under $GRASPPANDA_DATA; download commands and SHA-256 in ../graspgen/README.md):
#   acronym/grasps/     ACRONYM grasp files from acronym.tar.gz (1.7 GB),
#                       https://github.com/NVlabs/acronym
#   acronym/splits/     ACRONYM split files <Category>.json from
#                       https://huggingface.co/kuldeepbarad/GraspLDM/tree/main/splits
#   shapenetsem/ShapeNetSem-backup/models-OBJ/models/
#                       ShapeNetSem meshes from ShapeNetSem.zip (12.2 GB),
#                       https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated access)
#
# Requirements:
#   cmake, make and unzip for the meshes stage.
#
# Time (one RTX 3090):
#   infer     22 min for 857 objects
# GPU memory:
#   infer     0.9 GB allocated by PyTorch
#
# Options:
#   GRIPPER=franka_panda   Name of the gripper description.
#   SHARDS=1               Parallel processes of infer.
#   RADIUS=0.02            Matching radius of coverage-radius in meters (compute_recall default).
#
# Usage: bash run.sh [help|check|code|env|weights|meshes|infer|all|coverage-radius]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init graspgen-x "$@"
NEEDS=(
  "$DATA_ROOT/acronym/grasps|acronym.tar.gz, see https://github.com/NVlabs/acronym"
  "$DATA_ROOT/acronym/splits|the split files <Category>.json of https://huggingface.co/kuldeepbarad/GraspLDM/tree/main/splits"
  "$DATA_ROOT/shapenetsem/ShapeNetSem-backup/models-OBJ/models|ShapeNetSem.zip, https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated)"
  "$(command -v cmake || echo cmake)|meshes stage: cmake and make, to build Manifold"
  "$(command -v make || echo make)|meshes stage: cmake and make, to build Manifold"
)
case "$STAGE" in
  help | -h | --help | check | code | env | weights | meshes | infer | all | coverage-radius) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

ENV=$(repro_env graspgenx)
E=$(repro_env_prefix graspgenx)
PY=$E/bin/python
COMMIT=16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
GRIPPER=${GRIPPER:-franka_panda}
SHARDS=${SHARDS:-1}
ACR=$DATA_ROOT/acronym
WT=$(dirname "$WORK")/_acronym-watertight # built by ../se3dif/run.sh meshes
export GRASPGENX_CHECKPOINT_DIR=$WORK/weights/graspgenx_checkpoints GRASPGENX_GRIPPER_CFG_DIR=$WORK/weights/gripper_descriptions

[ -d "$WORK/code/.git" ] || git clone https://github.com/NVlabs/GraspGenX.git "$WORK/code"
git -C "$WORK/code" checkout -q "$COMMIT"
if [ "$STAGE" = code ]; then exit 0; fi
if ! "$PY" -c "import torch, graspgenx" 2>/dev/null; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.11 pip
  "$E/bin/pip" install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124 # diffusers >= 0.38 needs torch >= 2.6
  (cd "$WORK/code" && "$E/bin/pip" install -e ".[training]" "diffusers==0.43.0")
fi
if [ "$STAGE" = env ]; then exit 0; fi

# weights: the file lists need network access; they are fetched until a download has completed (marker
# weights/.download_complete), and the SHA-256 check runs every time
if [ ! -f "$WORK/weights/.download_complete" ]; then
  "$PY" - <<'PY'
import json, os, urllib.request
for kind, repo, dest in [("models", "adithyamurali/GraspGenXModel", os.environ["GRASPGENX_CHECKPOINT_DIR"]),
                         ("datasets", "adithyamurali/gripper_descriptions", os.environ["GRASPGENX_GRIPPER_CFG_DIR"])]:
    for x in json.load(urllib.request.urlopen(f"https://huggingface.co/api/{kind}/{repo}/tree/main?recursive=true")):
        if x["type"] != "file": continue
        p = os.path.join(dest, x["path"])
        if os.path.exists(p) and os.path.getsize(p) == x["size"]: continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(f"https://huggingface.co/{'datasets/' if kind == 'datasets' else ''}{repo}/resolve/main/{x['path']}", p + ".part"); os.replace(p + ".part", p)
PY
  touch "$WORK/weights/.download_complete"
fi
sha256sum -c --quiet <<EOF || {
8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44  $GRASPGENX_CHECKPOINT_DIR/release/gen/epoch_736.pth
cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e  $GRASPGENX_CHECKPOINT_DIR/release/dis/epoch_1056.pth
EOF
  echo "a checkpoint is missing or differs: delete $WORK/weights/.download_complete and run the weights stage again" >&2
  exit 1
}
if [ "$STAGE" = weights ]; then exit 0; fi

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
# meshes of the ACRONYM split test objects that have a grasp file (ACRONYM's recipe, ../se3dif/run.sh meshes)
"$PY" - "$ACR" >"$T/meshlist" <<'PY'
import glob, json, os, sys
acr = sys.argv[1]
for o in sorted({s.replace('.json', '.h5') for f in glob.glob(f'{acr}/splits/*.json') for s in json.load(open(f))['test']}):
    if os.path.exists(f'{acr}/grasps/{o}'): print(*o.split('_')[:2])
PY
bash "$HERE/../se3dif/run.sh" meshes "$T/meshlist"
if [ "$STAGE" = meshes ]; then exit 0; fi

OUT=$WORK/out/$GRIPPER
mkdir -p "$OUT/grasps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cat >"$T/infer.py" <<'PY'
import argparse, glob, json, os, sys, time, h5py, numpy as np, torch, trimesh
import trimesh.transformations as tra
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.metrics import compute_recall
from graspgenx.utils.checkpoint_io import load_model_cfg          # what scripts/demo_object_pc.py re-exports
from graspgenx._setup_dependencies import get_checkpoints_version_dir
def _resolve_default_checkpoints():                                # scripts/demo_object_pc.py, without its viser import
    r = get_checkpoints_version_dir()
    return str(r) if (r / 'gen' / 'config.yaml').is_file() else str(r.parent / 'GraspGenXModel' / r.name)
ap = argparse.ArgumentParser(); ap.add_argument('--gripper'); ap.add_argument('--acr'); ap.add_argument('--meshes')
ap.add_argument('--out'); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--shards', type=int, default=1)
a = ap.parse_args()
root = _resolve_default_checkpoints()
cfg = load_model_cfg(os.path.join(root, 'gen'), os.path.join(root, 'dis'), None, None)
sampler = GraspGenXSampler(cfg, a.gripper, assets_dir='assets')
objs = sorted({s.replace('.json', '.h5') for f in glob.glob(f'{a.acr}/splits/*.json') for s in json.load(open(f))['test']})
for k, o in enumerate(objs):
    if k % a.shards != a.shard: continue
    f = os.path.join(a.out, o.replace('.h5', '.npz'))
    if os.path.exists(f) or not os.path.exists(f'{a.acr}/grasps/{o}'): continue
    c, i = o.split('_')[:2]; mp = f'{a.meshes}/{c}/{i}.obj'
    if not os.path.exists(mp): print(json.dumps({'obj': o, 'skip': 'no mesh'})); continue
    h = h5py.File(f'{a.acr}/grasps/{o}', 'r'); scale = float(h['object/scale'][()])
    gt = np.array(h['grasps/transforms'])[np.array(h['grasps/qualities/flex/object_in_gripper']) == 1]
    np.random.seed(k); torch.manual_seed(k)
    mesh = trimesh.load(mp, force='mesh'); mesh.apply_scale(scale)
    xyz, _ = trimesh.sample.sample_surface(mesh, 2000); xyz = np.array(xyz)
    T_sub = tra.translation_matrix(-xyz.mean(axis=0)); xyz = tra.transform_points(xyz, T_sub)
    t0 = time.time()
    try:
      g, conf = GraspGenXSampler.run_inference(xyz, sampler, grasp_threshold=-1.0, num_grasps=2000, topk_num_grasps=2000, remove_outliers=False)  # -1/-1 would mean top 100
    except Exception as e:   # e.g. no points left after the sampler's outlier removal: log it, go on
      print(json.dumps({'k': k, 'obj': o, 'error': repr(e)[:200]}), flush=True); continue
    g = g.cpu().numpy(); conf = conf.cpu().numpy(); g[:, 3, 3] = 1
    order = np.argsort(-conf); g = np.linalg.inv(T_sub)[None] @ g[order]; conf = conf[order]
    cov = {n: (compute_recall(gt, g[:n], radius=0.01) if len(gt) else float('nan')) for n in (10, 100, 500, 1000, len(g))}
    np.savez(f + '.part.npz', grasps=g, conf=conf, scale=scale, mesh=mp, n_gt=len(gt), coverage=json.dumps(cov),
             seconds=time.time() - t0, peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    os.replace(f + '.part.npz', f)
    print(json.dumps({'k': k, 'obj': o, 'n': len(g), 'cov_all': round(cov[len(g)], 4), 's': round(time.time() - t0, 2)}), flush=True)
PY
if repro_stage infer; then
  pids=()
  for s in $(seq 0 $((SHARDS - 1))); do
    (cd "$WORK/code" && "$PY" "$T/infer.py" --gripper "$GRIPPER" --acr "$ACR" --meshes "$WT/meshes" \
      --out "$OUT/grasps" --shard "$s" --shards "$SHARDS" >"$OUT/infer_shard$s.log" 2>&1) &
    pids+=($!)
  done
  fails=0
  for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
  if [ "$fails" != 0 ]; then
    echo "$fails infer processes failed (see $OUT/infer_shard*.log); run the stage again to resume" >&2
    exit 1
  fi
  "$PY" - "$OUT" <<'PY'
import glob, json, sys, numpy as np
fs = sorted(glob.glob(f'{sys.argv[1]}/grasps/*.npz')); d = [np.load(f) for f in fs]
cov = [json.loads(str(x['coverage'])) for x in d]
r = {'objects': len(fs), 'coverage_all_2000_mean': float(np.nanmean([list(c.values())[-1] for c in cov])),
     'coverage_top100_mean': float(np.nanmean([c['100'] for c in cov])),
     'seconds_per_object': float(np.mean([x['seconds'] for x in d])), 'peak_alloc_mib': float(max(x['peak_mib'] for x in d)),
     'note': 'coverage only; the paper metric needs the ground truth of the test grippers and the Isaac Sim test'}
json.dump(r, open(f'{sys.argv[1]}/coverage_summary.json', 'w'), indent=1); print(r)
PY
fi

# coverage at another matching radius from the saved grasps (paper: 1 cm, default of compute_recall: 2 cm):
# RADIUS=0.02 bash run.sh coverage-radius -> out/<gripper>/coverage_summary_r<RADIUS>.json.
# Objects without positive ground truth count as NaN and are left out, as in coverage_summary.json.
if [ "$STAGE" = coverage-radius ]; then
  (
    cd "$WORK/code" && "$PY" - "$OUT" "$ACR" "${RADIUS:-0.02}" <<'PY'
import glob, json, os, sys, h5py, numpy as np
sys.path.insert(0, os.getcwd())
from graspgenx.metrics import compute_recall
out, acr, r = sys.argv[1], sys.argv[2], float(sys.argv[3]); cov, n_gt0 = [], 0
for f in sorted(glob.glob(f'{out}/grasps/*.npz')):
    d = np.load(f); h = h5py.File(f'{acr}/grasps/' + os.path.basename(f).replace('.npz', '.h5'), 'r')
    gt = np.array(h['grasps/transforms'])[np.array(h['grasps/qualities/flex/object_in_gripper']) == 1]
    if len(gt) == 0: n_gt0 += 1; continue
    cov.append(compute_recall(gt, d['grasps'], radius=r))
res = {'radius_m': r, 'objects_inferred': len(cov) + n_gt0, 'objects_without_positive_gt': n_gt0, 'objects_scored': len(cov),
       'coverage_all_2000_mean': float(np.mean(cov))}
json.dump(res, open(f'{out}/coverage_summary_r{r}.json', 'w'), indent=1); print(res)
PY
  )
fi
