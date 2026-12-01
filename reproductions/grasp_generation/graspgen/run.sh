#!/usr/bin/env bash
# GraspGen (ICRA 2026): grasp generation and coverage on ACRONYM test objects.
#
# Runs the official implementation (NVlabs/GraspGen at 2dd8852) with the released Franka weights
# (Hugging Face adithyamurali/GraspGenModels) on the inputs of the object benchmark of the paper
# (Fig. 3, Franka-ACRONYM): full point clouds of ACRONYM test objects, 2,000 generated grasps per
# object ranked by the discriminator. The script computes the coverage axis of the
# precision-coverage curve. The precision axis requires a grasp test in Isaac Sim with an
# evaluation script and the list of the 815 test objects, which are not released.
#
# Stages (code, env, weights and meshes run before infer and coverage-radius; completed steps are
# skipped):
#   code      Clones NVlabs/GraspGen at 2dd8852.
#   env       Creates the conda environment repro-graspgen: Python 3.10, torch 2.1.0+cu121,
#             torch-cluster and torch-scatter (pt21cu121), `pip install -e .`, pointnet2_ops built
#             as in install_pointnet.sh. Also installs flash-attn 2.7.2, open3d 0.18,
#             opencv-python, pybullet and remotezip for DGS-Net (dexterous family), which shares
#             the environment.
#   weights   Downloads the checkpoints from Hugging Face (without sample_data) and verifies
#             their SHA-256.
#   meshes    Builds watertight meshes of the ACRONYM test objects of all categories with
#             ../se3dif/run.sh meshes <list>.
#   infer     Per object: 2000 surface points of the mesh at the scale of its grasp file, then
#             GraspGenSampler.run_inference with num_grasps=2000, grasp_threshold=-1,
#             topk_num_grasps=2000 and remove_outliers=False, as scripts/demo_object_mesh.py calls
#             the diffusion model. Saves out/<gripper>/grasps/<object>.npz (object frame, meters)
#             with the coverage of the ranked grasps against the successful ACRONYM grasps
#             (grasp_gen.metrics.compute_recall, 1 cm) and writes
#             out/<gripper>/coverage_summary.json.
#   all       Runs the stages above in order (default).
#   coverage-radius   Computes the coverage at RADIUS from the saved grasps and writes
#             out/<gripper>/coverage_summary_r<RADIUS>.json.
#
# Data (under $GRASPPANDA_DATA; download commands and SHA-256 in README.md):
#   acronym/grasps/     ACRONYM grasp files from acronym.tar.gz (1.7 GB),
#                       https://github.com/NVlabs/acronym
#   acronym/splits/     ACRONYM split files <Category>.json from
#                       https://huggingface.co/kuldeepbarad/GraspLDM/tree/main/splits
#   shapenetsem/ShapeNetSem-backup/models-OBJ/models/
#                       ShapeNetSem meshes from ShapeNetSem.zip (12.2 GB),
#                       https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated access)
#
# Requirements:
#   cmake, make and unzip for the meshes stage. A CUDA 12.1 toolkit (CUDA_HOME) and g++ 12 or
#   older for the operators.
#
# Time (one RTX 3090):
#   infer     59 min for 857 objects
# GPU memory:
#   infer     0.6 GB allocated by PyTorch
#
# Options:
#   GRIPPER=franka_panda   Gripper of the checkpoint graspgen_<GRIPPER>.
#   SHARDS=1               Parallel processes of infer.
#   RADIUS=0.02            Matching radius of coverage-radius in meters (compute_recall default).
#   CUDA_HOME=<dir>        CUDA 12.1 toolkit (default /usr/local/cuda-12.1).
#   CXX=<compiler>         g++ for the operators (default /usr/bin/g++, as in install_pointnet.sh).
#   TORCH_CUDA_ARCH_LIST   Target architecture of the operators (default: compute capability of
#                          the visible GPU).
#
# Usage: bash run.sh [help|check|code|env|weights|meshes|infer|all|coverage-radius]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init graspgen "$@"
NEEDS=(
  "$DATA_ROOT/acronym/grasps|acronym.tar.gz, see https://github.com/NVlabs/acronym"
  "$DATA_ROOT/acronym/splits|the split files <Category>.json of https://huggingface.co/kuldeepbarad/GraspLDM/tree/main/splits"
  "$DATA_ROOT/shapenetsem/ShapeNetSem-backup/models-OBJ/models|ShapeNetSem.zip, https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated)"
  "${CUDA_HOME:-/usr/local/cuda-12.1}/bin/nvcc|env stage: a CUDA 12.1 toolkit, set CUDA_HOME to it"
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

ENV=$(repro_env graspgen)
E=$(repro_env_prefix graspgen)
PY=$E/bin/python
PIP=$E/bin/pip
COMMIT=2dd8852e1be60f5f9d277fafcc621835cdf59110
GRIPPER=${GRIPPER:-franka_panda}
SHARDS=${SHARDS:-1}
CU=${CUDA_HOME:-/usr/local/cuda-12.1}
gpu_arch() { # compute capability of the first visible GPU, e.g. 8.6 (8.6 when nvidia-smi cannot tell)
  local a
  a=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null) || a=
  case "$a" in
    [0-9].[0-9] | [0-9][0-9].[0-9]) echo "$a" ;;
    *) echo 8.6 ;;
  esac
}
ARCH=${TORCH_CUDA_ARCH_LIST:-$(gpu_arch)}
ACR=$DATA_ROOT/acronym
WT=$(dirname "$WORK")/_acronym-watertight # built by ../se3dif/run.sh meshes

[ -d "$WORK/code/.git" ] || git clone https://github.com/NVlabs/GraspGen.git "$WORK/code"
git -C "$WORK/code" checkout -q "$COMMIT"
if [ "$STAGE" = code ]; then exit 0; fi
if ! "$PY" -c "import torch, torch_cluster, torch_scatter, spconv.pytorch, flash_attn, pointnet2_ops, grasp_gen, open3d" 2>/dev/null; then
  case "$("$CU/bin/nvcc" --version 2>/dev/null)" in # torch 2.1.0+cu121 builds its extensions with a CUDA 12 toolkit
    *"release 12."*) ;;
    *)
      echo "the operators require a CUDA 12 toolkit (tested with 12.1) and $CU is not one: set CUDA_HOME" >&2
      exit 3
      ;;
  esac
  export CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=$ARCH MAX_JOBS=4
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.10 pip
  "$PIP" install "setuptools>=45,<78" wheel ninja
  "$PIP" install torch==2.1.0+cu121 torchvision==0.16.0+cu121 --index-url https://download.pytorch.org/whl/cu121
  "$PIP" install torch-cluster torch-scatter -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
  (cd "$WORK/code" && "$PIP" install -e .)
  GXX=${CXX:-/usr/bin/g++} # as install_pointnet.sh; CXX selects another g++ (CUDA 12.1 accepts g++ 12 or older)
  (cd "$WORK/code/pointnet2_ops" && CC="$GXX" CXX="$GXX" CUDAHOSTCXX="$GXX" "$PIP" install --no-build-isolation .)
  # for DGS-Net (dexterous family), which runs in this environment too
  "$PIP" install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.2.post1/flash_attn-2.7.2.post1+cu12torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
  "$PIP" install open3d==0.18.0 opencv-python==4.10.0.84 pybullet==3.2.7 PyYAML==6.0.2 gdown remotezip
fi
if [ "$STAGE" = env ]; then exit 0; fi

# weights: the file list needs network access; it is fetched until a download has completed (marker
# .download_complete), and the SHA-256 check runs every time
W=$WORK/weights
if [ ! -f "$W/.download_complete" ]; then
  "$PY" - "$W" <<'PY'
import json, os, sys, urllib.request
dest, repo = sys.argv[1], "adithyamurali/GraspGenModels"
for x in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")):
    if x["type"] != "file" or x["path"].startswith("sample_data/"): continue
    p = os.path.join(dest, x["path"])
    if os.path.exists(p) and os.path.getsize(p) == x["size"]: continue
    os.makedirs(os.path.dirname(p), exist_ok=True)
    urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{x['path']}", p + ".part"); os.replace(p + ".part", p)
PY
  touch "$W/.download_complete"
fi
sha256sum -c --quiet <<EOF || {
0597583b89b322d42ceb4e596967d6ed68d1b56cba4039895909ccd5bdc66eff  $W/checkpoints/graspgen_franka_panda_gen.pth
e47d703c63b54c2d11fbc1effd43898f251b4147250888541e3b16e9c0d19e1c  $W/checkpoints/graspgen_franka_panda_dis.pth
fe8497108e39d8fc50be06cd7df22a2f680e0495e713d24c3104616f291e00dd  $W/checkpoints/graspgen_robotiq_2f_140_gen.pth
52f68d3cd3decb71499e084fdb88808d174419a72cd9ef38f821083a4409895d  $W/checkpoints/graspgen_robotiq_2f_140_dis.pth
EOF
  echo "a checkpoint is missing or differs: delete $W/.download_complete and run the weights stage again" >&2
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
import argparse, glob, json, os, time, h5py, numpy as np, torch, trimesh
import trimesh.transformations as tra
from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
from grasp_gen.metrics import compute_recall
ap = argparse.ArgumentParser(); ap.add_argument('--cfg'); ap.add_argument('--acr'); ap.add_argument('--meshes')
ap.add_argument('--out'); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--shards', type=int, default=1)
a = ap.parse_args()
objs = sorted({s.replace('.json', '.h5') for f in glob.glob(f'{a.acr}/splits/*.json') for s in json.load(open(f))['test']})
objs = [o for o in objs if os.path.exists(f'{a.acr}/grasps/{o}')]
sampler = GraspGenSampler(load_grasp_cfg(a.cfg))
for k, o in enumerate(objs):
    if k % a.shards != a.shard: continue
    f = os.path.join(a.out, o.replace('.h5', '.npz'))
    if os.path.exists(f): continue
    c, i = o.split('_')[:2]; mp = f'{a.meshes}/{c}/{i}.obj'
    if not os.path.exists(mp): print(json.dumps({'obj': o, 'skip': 'no mesh'})); continue
    h = h5py.File(f'{a.acr}/grasps/{o}', 'r'); scale = float(h['object/scale'][()])
    gt = np.array(h['grasps/transforms'])[np.array(h['grasps/qualities/flex/object_in_gripper']) == 1]
    np.random.seed(k); torch.manual_seed(k)
    mesh = trimesh.load(mp, force='mesh'); mesh.apply_scale(scale)            # as load_mesh_data() in the demo
    xyz, _ = trimesh.sample.sample_surface(mesh, 2000); xyz = np.array(xyz)
    T_sub = tra.translation_matrix(-xyz.mean(axis=0)); xyz = tra.transform_points(xyz, T_sub)
    t0 = time.time()
    try:
      g, conf = GraspGenSampler.run_inference(xyz, sampler, grasp_threshold=-1.0, num_grasps=2000, topk_num_grasps=2000, remove_outliers=False)  # -1/-1 would mean top 100
    except Exception as e:   # e.g. no points left after the sampler's outlier removal: log it, go on
      print(json.dumps({'k': k, 'obj': o, 'error': repr(e)[:200]}), flush=True); continue
    g = g.cpu().numpy() if torch.is_tensor(g) else np.asarray(g); conf = conf.cpu().numpy() if torch.is_tensor(conf) else np.asarray(conf)
    order = np.argsort(-conf); g = np.linalg.inv(T_sub)[None] @ g[order]; conf = conf[order]   # back to the object frame
    cov = {n: (compute_recall(gt, g[:n], radius=0.01) if len(gt) else float('nan')) for n in (10, 100, 500, 1000, len(g))}
    np.savez(f + '.part.npz', grasps=g, conf=conf, scale=scale, mesh=mp, n_gt=len(gt), coverage=json.dumps(cov),
             seconds=time.time() - t0, peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    os.replace(f + '.part.npz', f)
    print(json.dumps({'k': k, 'obj': o, 'n': len(g), 'cov_all': round(cov[len(g)], 4), 's': round(time.time() - t0, 2)}), flush=True)
PY
if repro_stage infer; then
  pids=()
  for s in $(seq 0 $((SHARDS - 1))); do
    (cd "$WORK/code" && "$PY" "$T/infer.py" --cfg "$W/checkpoints/graspgen_$GRIPPER.yml" --acr "$ACR" \
      --meshes "$WT/meshes" --out "$OUT/grasps" --shard "$s" --shards "$SHARDS" >"$OUT/infer_shard$s.log" 2>&1) &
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
     'note': 'coverage only (x-axis of Fig. 3); precision needs the Isaac Sim grasp test'}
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
from grasp_gen.metrics import compute_recall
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
