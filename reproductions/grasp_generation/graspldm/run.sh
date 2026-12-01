#!/usr/bin/env bash
# GraspLDM (IEEE Access 2024): grasp generation and grasp success on ACRONYM test objects.
#
# Runs the official implementation (kuldeepbrd1/graspLDM at 7476874) with the released
# full-point-cloud weights fpc_1a_latentc3_z4_pc64 on the full-point-cloud benchmark of the paper:
# ACRONYM test objects of the 63-category set, 3 randomly rotated point clouds per object, 100
# grasps per point cloud, grasp success in Isaac Gym, median of the per-object success rates
# (Fig. 5a, Table 1). Grasp success is measured with the evaluator of SE(3)-DiffusionFields
# (../se3dif).
#
# Settings:
#   Generation    InferenceLDM with DDPM, 1000 steps and EMA weights (use_fast_sampler=False), as
#                 in InferenceLDM.infer(): preprocessing of the dataset class, then
#                 generate_grasps(). infer_on_pointcloud() is not called.
#   Point clouds  1024 points sampled on the scaled ACRONYM mesh, a random SO(3) rotation and the
#                 PointcloudJitter of the config (sigma 0.005, clip 0.005). Rotations and jitter
#                 are seeded per object. mesh.sample() draws from the unseeded global state of
#                 numpy.
#   Objects       The categories of the 63-category config with a released split file (23
#                 categories): 230 test objects with more than 100 successful grasps.
#   EMD           The infer stage also writes an EMD: 100 generated against 100 random
#                 ground-truth grasps, linear sum assignment, mean over 500 draws, with the
#                 distance |dt| + 1 - cos dR of SE(3)-DiffusionFields.
#
# Stages (env, code, weights and meshes run before the other stages; completed steps are skipped):
#   env              Runs ../se3dif/run.sh env for the conda environment repro-grasp-generation.
#   code             Clones kuldeepbrd1/graspLDM at 7476874.
#   weights          Downloads checkpoints, configs and split files from Hugging Face
#                    (kuldeepbarad/GraspLDM) and verifies the SHA-256 of the checkpoints.
#   meshes           Builds watertight meshes of the test objects with
#                    ../se3dif/run.sh meshes <list>.
#   infer            Generates 3 point clouds x 100 grasps per test object. Writes
#                    out/<model>/grasps/<object>.npz and out/<model>/emd_summary.json.
#   isaac            Runs ../se3dif/run.sh isaac-npz on the 300 grasps of every object. Writes
#                    out/<model>/isaac_summary.txt with median_success, the median over all
#                    objects.
#   gtfilter-inputs  Draws 100 successful ACRONYM grasps (flex object_in_gripper = 1) per object
#                    in the fixed order of gt_selection.json. The paper drops the objects whose
#                    ground-truth grasps fail more than 75% of the time.
#   gtfilter-isaac   Runs the same evaluator on these grasps. SHARD=k/n as for isaac.
#   gtfilter-merge   Writes out/<model>/gt_filter.json with graspldm_median_filtered, the median
#                    success rate over the objects that the filter keeps.
#   all              Runs the stages above in order (default). With SHARD set, run the stages one
#                    by one.
#
# Data (under $GRASPPANDA_DATA; download commands and SHA-256 in ../se3dif/README.md):
#   acronym/grasps/     ACRONYM grasp files from acronym.tar.gz (1.7 GB),
#                       https://github.com/NVlabs/acronym
#   shapenetsem/ShapeNetSem-backup/models-OBJ/models/
#                       ShapeNetSem meshes from ShapeNetSem.zip (12.2 GB),
#                       https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated access)
#
# Requirements:
#   Isaac Gym Preview 4: IsaacGym_Preview_4_Package.tar.gz from https://developer.nvidia.com/isaac-gym,
#   with its path in ISAACGYM_TAR. A GRASPPANDA_REPRO path without dots. cmake, make and unzip.
#   A CUDA 11.8 toolkit (CUDA_HOME) and g++ 11 or older.
#
# Time (one RTX 3090):
#   infer            1.2 h with SHARDS=2
#   isaac            11.3 h with 6 parallel shards (67.2 h summed)
#   gtfilter-isaac   100 grasps per object, a third of the grasps of isaac
# GPU memory:
#   infer            0.2 GB allocated by PyTorch per process
#
# Options:
#   MODEL=fpc_1a_latentc3_z4_pc64   Name of the released model.
#   SHARDS=2               Parallel processes of infer.
#   SHARD=k/n              Shard k of n of isaac and gtfilter-isaac (default 0/1).
#   ISAACGYM_TAR=<file>    Path of IsaacGym_Preview_4_Package.tar.gz.
#   CUDA_HOME=<dir>        CUDA 11.8 toolkit (default /usr/local/cuda-11.8).
#   TORCH_CUDA_ARCH_LIST   Target architecture of the PVCNN operators (default: compute capability
#                          of the visible GPU).
#
# Usage: bash run.sh [help|check|env|code|weights|meshes|infer|isaac|gtfilter-inputs|gtfilter-isaac|
#                     gtfilter-merge|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init graspldm "$@"
ISAACGYM_TAR=${ISAACGYM_TAR:-}
NEEDS=(
  "$DATA_ROOT/acronym/grasps|acronym.tar.gz, see https://github.com/NVlabs/acronym"
  "$DATA_ROOT/shapenetsem/ShapeNetSem-backup/models-OBJ/models|ShapeNetSem.zip, https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated)"
  "${ISAACGYM_TAR:-$(dirname "$WORK")/_isaacgym/isaacgym}|isaac stages: set ISAACGYM_TAR to IsaacGym_Preview_4_Package.tar.gz, https://developer.nvidia.com/isaac-gym"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|env and infer stages: a CUDA 11.8 toolkit, set CUDA_HOME to it"
  "$(command -v cmake || echo cmake)|meshes stage: cmake and make, to build Manifold"
  "$(command -v make || echo make)|meshes stage: cmake and make, to build Manifold"
)
case "$STAGE" in
  help | -h | --help | check | env | code | weights | meshes | infer | isaac | gtfilter-inputs | gtfilter-isaac | gtfilter-merge | all) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

E=$(repro_env_prefix grasp-generation)
PY=$E/bin/python
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
gpu_arch() { # compute capability of the first visible GPU, e.g. 8.6 (8.6 when nvidia-smi cannot tell)
  local a
  a=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null) || a=
  case "$a" in
    [0-9].[0-9] | [0-9][0-9].[0-9]) echo "$a" ;;
    *) echo 8.6 ;;
  esac
}
ARCH=${TORCH_CUDA_ARCH_LIST:-$(gpu_arch)}
COMMIT=747687402eaebd8fb3ca8d954ed0cf8b772d070e
SHARDS=${SHARDS:-2}
MODEL=${MODEL:-fpc_1a_latentc3_z4_pc64}
ACR=$DATA_ROOT/acronym
WT=$(dirname "$WORK")/_acronym-watertight # built by ../se3dif/run.sh meshes
SE3=$HERE/../se3dif/run.sh
# The .npz files of infer keep the absolute mesh paths, which Isaac Gym reads later. The paths must have no dot (Isaac
# Gym derives the format of an asset from the first dot of its full path). This is verified before the long stages.
case "$STAGE" in
  all | infer)
    case "$WT" in
      *.*)
        echo "Isaac Gym needs asset paths without a dot, and $WT has one: set GRASPPANDA_REPRO to a path without dots" >&2
        exit 2
        ;;
    esac
    ;;
esac

bash "$SE3" env
if [ "$STAGE" = env ]; then exit 0; fi
[ -d "$WORK/code/.git" ] || git clone https://github.com/kuldeepbrd1/graspLDM.git "$WORK/code"
# checked out only when needed, because parallel shards run this too and a checkout takes the git index lock
[ "$(git -C "$WORK/code" rev-parse HEAD)" = "$COMMIT" ] || git -C "$WORK/code" checkout -q "$COMMIT"
if [ "$STAGE" = code ]; then exit 0; fi

# weights: Hugging Face kuldeepbarad/GraspLDM (checkpoints, configs and splits). The file list needs network access:
# it is fetched until a download has completed (marker .download_complete); the SHA-256 check runs every time.
W=$WORK/weights
if [ ! -f "$W/.download_complete" ]; then
  "$PY" - "$W" <<'PY'
import json, os, sys, urllib.request
dest = sys.argv[1]; repo = "kuldeepbarad/GraspLDM"
files = [x for x in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")) if x["type"] == "file"]
for x in files:
    p = os.path.join(dest, x["path"])
    if os.path.exists(p) and os.path.getsize(p) == x["size"]: continue
    os.makedirs(os.path.dirname(p), exist_ok=True)
    urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{x['path']}", p + ".part"); os.replace(p + ".part", p)
PY
  touch "$W/.download_complete"
fi
G=$W/checkpoints/generation
sha256sum -c --quiet <<EOF || {
30d5224635de058c47919ceb81ba57e2a4b311b063660e6e9ea914e216dbcbc8  $G/fpc_1a_latentc3_z4_pc64/ddm/checkpoints/last.ckpt
f7c6759f52c2fe0895bd54fee24425f720fa4d67fd8454e25cb6e338a03b05d7  $G/fpc_1a_latentc3_z4_pc64/vae/checkpoints/last.ckpt
1cb9d2683e0d750df0c163b4ad4d5d9288ec9d7bb2b4246d11f90250dd856f28  $G/ppc_1a_partial_63cat8k_filtered_latentc3_z16_pc256_180k/ddm/checkpoints/last.ckpt
6f0e017b0790fcb742797dbd6c3a31cb9c48ba62020ebffd08408c3f395d44e7  $G/ppc_1a_partial_63cat8k_filtered_latentc3_z16_pc256_180k/vae/checkpoints/last.ckpt
EOF
  echo "a checkpoint is missing or differs: delete $W/.download_complete and run the weights stage again" >&2
  exit 1
}
if [ "$STAGE" = weights ]; then exit 0; fi

# data: ACRONYM layout (grasps/<h5>, meshes/<Cat>/<id>.obj, splits/<Cat>.json); the released splits are ACRONYM's
T0=$(mktemp -d)
trap 'rm -rf "$T0"' EXIT
L=$WT/graspldm
mkdir -p "$L"
ln -sfn "$ACR/grasps" "$L/grasps"
ln -sfn ../meshes "$L/meshes"
ln -sfn "$W/splits" "$L/splits"
# meshes of the test objects that have a grasp file, built with ACRONYM's recipe by ../se3dif/run.sh meshes (which
# skips meshes already there); then each must exist, except those Manifold cannot make (failed_manifold.txt)
"$PY" - "$L" >"$T0/meshlist" <<'PY'
import json, os, sys
L = sys.argv[1]
for f in sorted(os.listdir(f"{L}/splits")):
    for o in json.load(open(f"{L}/splits/{f}"))["test"]:
        if os.path.exists(f"{L}/grasps/{o.replace('.json', '.h5')}"): print(*o.split("_")[:2])
PY
bash "$SE3" meshes "$T0/meshlist"
miss=$(while read -r c i; do [ -f "$L/meshes/$c/$i.obj" ] || grep -q "$i" "$WT/failed_manifold.txt" 2>/dev/null || echo "$c $i"; done <"$T0/meshlist")
[ -z "$miss" ] || {
  echo "test objects without a mesh:" >&2
  echo "$miss" >&2
  exit 3
}
if [ "$STAGE" = meshes ]; then exit 0; fi

OUT=$WORK/out/$MODEL
mkdir -p "$OUT/grasps"
export PYTHONPATH=$WORK/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# the PVCNN ops are compiled on first use, with this toolkit, under GRASPPANDA_REPRO, as ../se3dif/run.sh does for
# gymtorch of Isaac Gym (torch default: ~/.cache/torch_extensions)
export CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=$ARCH
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$(dirname "$WORK")/_torch_extensions/$(repro_env grasp-generation)}
T=$(mktemp -d)
trap 'rm -rf "$T" "$T0"' EXIT
cat >"$T/infer_emd.py" <<'PY'
import argparse, json, os, time, h5py, numpy as np, torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from tools.inference import InferenceLDM
ap = argparse.ArgumentParser()
ap.add_argument('--exp_root'); ap.add_argument('--model'); ap.add_argument('--data'); ap.add_argument('--out')
ap.add_argument('--shard', type=int); ap.add_argument('--shards', type=int)
a = ap.parse_args()
inf = InferenceLDM(exp_name=a.model, exp_out_root=a.exp_root, data_root=a.data, load_dataset=False,
                   use_fast_sampler=False, num_inference_steps=None, data_split='test', use_ema_model=True)
# The config lists 63 categories, but only 23 of them have a released split file (the Hugging Face splits are
# ACRONYM's); the dataset asserts on the others, so keep the categories that have one (then build it as __init__ would).
cats = inf.config.data.train.args.filter_categories
avail = [c for c in dict.fromkeys(cats) if os.path.exists(os.path.join(a.data, 'splits', c + '.json'))]
print('categories with a split file:', len(avail), 'of', len(set(cats)), flush=True)
inf.config.data.train.args.filter_categories = avail
inf._patch_data_root(a.data); inf._patch_data_split('test', load_dataset=True)
ds = inf.dataset = inf.build_dataset(config=inf.config, split='test')
names = list(ds.grasp_infos)
def emd(Hs, Hg, rng, iters=500, n=100):   # distance of SE(3)-DiffusionFields (|dt| + 1 - cos(angle)), 100 against 100 grasps, 500 draws
    Hs = Hs[rng.choice(len(Hs), n, replace=False)]; out = []
    for _ in range(iters):
        G = Hg[rng.integers(0, len(Hg), n)]
        dt = np.linalg.norm(G[None, :, :3, 3] - Hs[:, None, :3, 3], axis=-1)
        cos = (np.clip((np.einsum('kji,bjl->bkil', G[:, :3, :3], Hs[:, :3, :3])[..., [0, 1, 2], [0, 1, 2]].sum(-1) - 1) / 2, -1, 1))
        D = dt + (1 - cos); r, c = linear_sum_assignment(D); out.append(D[r, c].mean())
    return float(np.mean(out)), float(np.std(out))
for k in range(a.shard, len(names), a.shards):
    name = names[k]; f = os.path.join(a.out, name.replace('.h5', '.npz'))
    if os.path.exists(f): continue
    rng = np.random.default_rng(k); torch.manual_seed(k)
    item = super(type(ds), ds).__getitem__(k, num_grasps=100, ratio_bad_grasps=0.0)   # mesh (scaled) and metadata
    mesh, info = item['mesh'], ds.grasp_infos[name]
    h = h5py.File(os.path.join(a.data, 'grasps', name), 'r')
    good = np.array(h['grasps/transforms'])[np.array(h['grasps/qualities/flex/object_in_gripper']) == 1]
    Hs, Rs, conf, t0 = [], [], [], time.time()
    for r in range(3):
        R = Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix()
        pc = mesh.sample(1024) @ R.T
        pc = pc + np.clip(rng.normal(0, 0.005, pc.shape), -0.005, 0.005)                 # PointcloudJitter
        # as InferenceLDM.infer(): the preprocessing of the dataset class (center, fixed scaling), then generate_grasps()
        # (infer_on_pointcloud() refers to PC_MEAN/PC_STD attributes that the repository does not define)
        pc_n, _, metas = ds.preprocess_data(torch.tensor(pc, dtype=torch.float32), torch.zeros((1, 7)))
        res = inf.generate_grasps(pc_n, metas=metas, num_grasps=100)
        H = res['grasps'][0].detach().cpu().numpy()
        H_obj = np.einsum('ij,njk->nik', np.block([[R.T, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]), H)
        Hs.append(H_obj); Rs.append(R); conf.append(res['confidence'][0, :, 0].detach().cpu().numpy())
    Hs = np.stack(Hs); e = [emd(Hs[r], good, rng) for r in range(3)]
    np.savez(f + '.part.npz', H_obj=Hs, R=np.stack(Rs), confidence=np.stack(conf), emd=np.array(e),
             mesh_path=info['mesh_path'], mesh=info['mesh_path'], scale=info['obj_scale'], category=info['mesh_category'],
             seconds=time.time() - t0, peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    os.replace(f + '.part.npz', f)
    print(json.dumps({'k': k, 'obj': name, 'emd': [round(x[0], 4) for x in e], 's': round(time.time() - t0, 1)}), flush=True)
PY
if repro_stage infer; then
  case "$("$CU/bin/nvcc" --version 2>/dev/null)" in # the PVCNN ops need a CUDA 11 toolkit, as torch 2.0.1+cu117
    *"release 11."*) ;;
    *)
      echo "the PVCNN ops require a CUDA 11 toolkit (tested with 11.8) and $CU is not one: set CUDA_HOME" >&2
      exit 3
      ;;
  esac
  pids=()
  for s in $(seq 0 $((SHARDS - 1))); do
    (cd "$WORK/code" && "$PY" "$T/infer_emd.py" --exp_root "$G" --model "$MODEL" --data "$L" \
      --out "$OUT/grasps" --shard "$s" --shards "$SHARDS" >"$OUT/infer_shard$s.log" 2>&1) &
    pids+=($!)
    sleep 60 # the first process compiles the PVCNN ops; let it finish before the next one starts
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
r = {'objects': len(fs), 'emd_mean': float(np.mean([x['emd'][:, 0].mean() for x in d])),
     'emd_median': float(np.median([x['emd'][:, 0].mean() for x in d])),
     'seconds_per_object': float(np.mean([x['seconds'] for x in d])), 'peak_alloc_mib': float(max(x['peak_mib'] for x in d))}
json.dump(r, open(f'{sys.argv[1]}/emd_summary.json', 'w'), indent=1); print(r)
PY
fi

if repro_stage isaac; then
  # Isaac Gym evaluator of SE(3)-DiffusionFields on all 300 grasps (3 clouds x 100) of every object.
  # isaac_summary.txt holds the median of the per-object success rates over all objects (median_success). The paper
  # reports that median over the objects its ground-truth filter keeps (gtfilter-merge below: graspldm_median_filtered).
  bash "$SE3" isaac-npz "$OUT/grasps" H_obj 300
fi

# ------------------------------------------------- ground-truth filter of the paper
# The paper drops "the objects ... for which the ground truth grasps fail more than 75% of the time". The filter runs
# with this evaluator and these meshes on 100 successful ACRONYM grasps (flex object_in_gripper = 1) per object
# through the isaac-npz stage. The median is then computed over the kept objects.
G2=$OUT/gt_check
if repro_stage gtfilter-inputs; then
  [ -f "$OUT/isaac_success.jsonl" ] || {
    echo "the isaac stage has not finished (all its shards): $OUT/isaac_success.jsonl is missing" >&2
    exit 3
  }
  mkdir -p "$G2/grasps"
  "$PY" - "$OUT" "$G2" "$ACR" "$HERE/gt_selection.json" <<'PY'
import json, os, sys, h5py, numpy as np
out, g2, acr, selection = sys.argv[1:5]
objs = [json.loads(l)['npz'] for l in open(f'{out}/isaac_success.jsonl')]
sel = json.load(open(selection)); first = sel['first']
def write(k, rng):
    d = np.load(f'{out}/grasps/{k}'); h = h5py.File(f'{acr}/grasps/' + k.replace('.npz', '.h5'), 'r')
    good = np.array(h['grasps/transforms'])[np.array(h['grasps/qualities/flex/object_in_gripper']) == 1]
    np.savez(f'{g2}/grasps/{k}', grasps=good[rng.choice(len(good), min(100, len(good)), replace=False)], mesh=d['mesh'], scale=d['scale'])
# the fixed draw order: the objects of 'first', then 30 objects drawn with seed 0 (equal to 'drawn' for the object
# set of gt_selection.json), each with its 100 grasps from the same generator; then the other objects,
# sorted, with seed 1
rng = np.random.default_rng(0); rest = sorted(set(objs) - set(first)); drawn = list(rng.choice(rest, 30, replace=False))
if drawn != sel['drawn']:
    print('warning: the object set differs from the object set of gt_selection.json, so the ground-truth draws '
          'differ from that order', file=sys.stderr)
first = [k for k in first if k in set(objs)]
for k in first + drawn: write(k, rng)
rng1 = np.random.default_rng(1)
for k in sorted(set(objs) - set(first) - set(drawn)): write(k, rng1)
print(len(os.listdir(f'{g2}/grasps')), 'objects')
PY
fi
if repro_stage gtfilter-isaac; then REQUIRE_FULL=1 bash "$SE3" isaac-npz "$G2/grasps" grasps 100; fi
if repro_stage gtfilter-merge; then
  "$PY" - "$OUT" "$G2" "$WT" <<'PY'
import collections, json, sys, numpy as np
out, g2, wt = sys.argv[1:4]
def rate(path):   # success rate per object, from either line format of the isaac-npz stage
    r = {}
    for l in open(path):
        x = json.loads(l); r[x['npz']] = x['succ'] / x['n'] if 'succ' in x else x['success']
    return r
gt = rate(f'{g2}/isaac_success.jsonl'); ldm = rate(f'{out}/isaac_success.jsonl')
assert set(gt) == set(ldm), (len(gt), len(ldm))
keys = sorted(ldm); g = np.array([gt[k] for k in keys]); l = np.array([ldm[k] for k in keys]); keep = g >= 0.25
res = {'objects': len(keys), 'gt_median': float(np.median(g)), 'gt_mean': float(g.mean()), 'n_dropped': int((~keep).sum()), 'n_kept': int(keep.sum()),
       'graspldm_median_all': float(np.median(l)), 'graspldm_median_filtered': float(np.median(l[keep])),
       'graspldm_mean_all': float(l.mean()), 'graspldm_mean_filtered': float(l[keep].mean()),
       'ratio_ldm_over_gt_kept_median': float(np.median(l[keep] / g[keep])),
       'dropped_by_category': dict(collections.Counter(k.split('_')[0] for k, kp in zip(keys, keep) if not kp))}
# per category (all objects): objects, ground-truth and GraspLDM median success
cat = collections.defaultdict(list)
for i, k in enumerate(keys): cat[k.split('_')[0]].append(i)
res['by_category_all'] = {c: {'objects': len(ix), 'gt_median': float(np.median(g[ix])), 'graspldm_median': float(np.median(l[ix]))}
                          for c, ix in sorted(cat.items(), key=lambda x: -len(x[1]))}
# by mesh recipe: meshes built without 'manifold -s' (fallback_no_sharp.txt) against the others
fb = set(x.split()[1] for x in open(f'{wt}/fallback_no_sharp.txt') if x.strip())
isfb = np.array([k.split('_')[1] in fb for k in keys])
res['by_mesh_recipe_all'] = {grp: {'objects': int(m.sum()), 'gt_median': float(np.median(g[m])), 'graspldm_median': float(np.median(l[m])),
                                   'top_categories': dict(collections.Counter(k.split('_')[0] for k, x in zip(keys, m) if x).most_common(4))}
                             for grp, m in (('fallback_no_sharp', isfb), ('manifold_s', ~isfb))}
res['graspldm_range_all'] = [float(l.min()), float(l.max())]
json.dump({**res, 'gt_success': gt, 'graspldm_success': ldm, 'dropped': [k for k, kp in zip(keys, keep) if not kp]},
          open(f'{out}/gt_filter.json', 'w'), indent=1); print(json.dumps(res))
PY
fi
