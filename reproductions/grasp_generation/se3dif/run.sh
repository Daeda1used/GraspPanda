#!/usr/bin/env bash
# SE(3)-DiffusionFields (ICRA 2023): grasp generation and grasp success on the ACRONYM mugs.
#
# Runs the official implementation (robotgradient/grasp_diffusion at 59b633c) with the released
# point-cloud weights grasp_dif_mugs on the object benchmark of the paper: ACRONYM mugs, 200
# generated grasps per mug, grasp success in Isaac Gym (free-floating Franka hand, close, lift) and
# EMD to the ACRONYM grasps (Sec. IV-A, App. III-A).
#
# Stages (a stage first runs the stages above it; completed steps are skipped; isaac does not run
# infer):
#   env      Creates the conda environment repro-grasp-generation, shared by the Python 3.8
#            methods of the family: Python 3.8 (supported by Isaac Gym Preview 4), torch
#            2.0.1+cu117, pytorch3d 0.7.4, theseus-ai 0.1.3 built with CUDA 11.8, mesh_to_sdf
#            (TheCamusean fork at 3a4a4c6), open3d 0.16, roma 1.8.0, pytorch-lightning 1.8.0,
#            diffusers 0.24.
#   code     Clones the repository at 59b633c and applies ./code.patch, which reads the data and
#            weight folders from the variables SE3DIF_DATA and SE3DIF_MODELS.
#   weights  Downloads grasp_dif_mugs, grasp_dif_multi and partial_grasp_dif from Hugging Face and
#            verifies their SHA-256.
#   meshes   Builds watertight mug meshes from the ShapeNetSem models-OBJ meshes with the recipe of
#            the repository (scripts/create_data, from the ACRONYM README): `manifold -s`, then
#            `simplify -m -r 0.02`, with hjwdzh/Manifold at 81fd342 (Release build). A mesh for
#            which this fails, or whose extent leaves the range 0.8 to 1.25 of the input extent,
#            is built without -s and listed in fallback_no_sharp.txt. A mesh that fails both ways
#            is listed in failed_manifold.txt and skipped by later runs. Delete that file to
#            retry.
#   infer    For every ACRONYM mug, in the order of AcronymGraspsDirectory:
#            EvaluatePointConditionedGeneratedGrasps draws a random object rotation, samples N_GEN
#            grasps with Grasp_AnnealedLD (batch 100, T=70, T_fit=50, k_steps=2, the settings of
#            scripts/evaluate/evaluate_pointcloud_6d_grasp_poses.py) and computes the EMD (1000
#            rounds of linear sum assignment, dataset against dataset, then samples against
#            dataset). numpy and torch are seeded with the mug index. SHARDS processes share the
#            mugs.
#   isaac    Runs GraspSuccessEvaluator on the first N_SIM grasps of every mug with the rotation
#            of infer, one process with 20 environments per mug. SHARD=k/n runs every n-th mug
#            from the k-th, and the shard that finishes last merges the results. A shard with a
#            mug without a result exits with status 1, and a new run retries the missing mugs.
#   all      Runs the stages above in order (default).
# Stages for the other methods of the family:
#   meshes <list>              Builds the watertight meshes of the objects in <list> (lines
#                              "<Category> <id>"). Runs without the stages above and without
#                              Python.
#   isaac-install              Installs Isaac Gym Preview 4 into the environment and clones the
#                              evaluator.
#   isaac-npz <dir> <key> <n>  Runs the evaluator on the first <n> grasps (array <key>, object
#                              frame, meters) of every <dir>/*.npz, which also holds the path of
#                              the watertight mesh ('mesh') and its scale ('scale').
#
# Data (under $GRASPPANDA_DATA; download commands and SHA-256 in README.md):
#   acronym/grasps/     ACRONYM grasp files from acronym.tar.gz (1.7 GB),
#                       https://github.com/NVlabs/acronym
#   shapenetsem/ShapeNetSem-backup/models-OBJ/models/
#                       ShapeNetSem meshes from ShapeNetSem.zip (12.2 GB),
#                       https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated access)
#
# Requirements:
#   Isaac Gym Preview 4: IsaacGym_Preview_4_Package.tar.gz from https://developer.nvidia.com/isaac-gym,
#   with its path in ISAACGYM_TAR. A GRASPPANDA_REPRO path without dots (Isaac Gym derives the format
#   of an asset from the first dot of its path). cmake, make and unzip. A CUDA 11.8 toolkit
#   (CUDA_HOME) and g++ 11 or older.
#
# Time (one RTX 3090):
#   infer    1.6 h with SHARDS=2
#   isaac    7.8 h with 4 parallel shards (30.5 h summed)
# GPU memory:
#   infer    0.6 GB allocated by PyTorch per process (2.8 GB in nvidia-smi for two processes)
#
# Options:
#   MODEL=grasp_dif_mugs   Name of the released model.
#   CLASS=Mug              ACRONYM category.
#   N_GEN=200              Grasps generated per object.
#   N_SIM=200              Grasps simulated per object.
#   SHARDS=2               Parallel processes of infer.
#   SHARD=k/n              Shard k of n of the isaac and isaac-npz stages (default 0/1).
#   REQUIRE_FULL=0         1: isaac-npz requires exactly <n> grasps per object, a multiple of 20.
#   ISAACGYM_TAR=<file>    Path of IsaacGym_Preview_4_Package.tar.gz.
#   CUDA_HOME=<dir>        CUDA 11.8 toolkit (default /usr/local/cuda-11.8).
#   TORCH_CUDA_ARCH_LIST   Target architecture of the compiled extensions (default: compute
#                          capability of the visible GPU).
#
# Usage: bash run.sh [help|check|env|code|weights|meshes|infer|isaac|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init se3dif "$@"
ISAACGYM_TAR=${ISAACGYM_TAR:-}
ISAAC_ROOT=$(dirname "$WORK")/_isaacgym # Isaac Gym, extracted once for every method that needs it
NEEDS=(
  "$DATA_ROOT/acronym/grasps|acronym.tar.gz, see https://github.com/NVlabs/acronym"
  "$DATA_ROOT/shapenetsem/ShapeNetSem-backup/models-OBJ/models|ShapeNetSem.zip, https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive (gated)"
  "${ISAACGYM_TAR:-$ISAAC_ROOT/isaacgym}|isaac stage: set ISAACGYM_TAR to IsaacGym_Preview_4_Package.tar.gz, https://developer.nvidia.com/isaac-gym"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|env stage: a CUDA 11.8 toolkit, set CUDA_HOME to it"
  "$(command -v cmake || echo cmake)|meshes stage: cmake and make, to build Manifold"
  "$(command -v make || echo make)|meshes stage: cmake and make, to build Manifold"
)
case "$STAGE" in
  help | -h | --help | check | env | code | weights | meshes | infer | isaac | all | isaac-install | isaac-npz) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

ENV=$(repro_env grasp-generation)
E=$(repro_env_prefix grasp-generation)
PY=$E/bin/python
PIP=$E/bin/pip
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
# torch extensions compiled on first use (gymtorch of Isaac Gym, PVCNN operators of GraspLDM) are built under
# GRASPPANDA_REPRO, one folder per environment (torch default: ~/.cache/torch_extensions)
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$(dirname "$WORK")/_torch_extensions/$ENV}
COMMIT=59b633c5bdfec1c9c5505ea0f4f8d963beeed252
MODEL=${MODEL:-grasp_dif_mugs}
CLASS=${CLASS:-Mug}
N_GEN=${N_GEN:-200} # the EMD is computed on the 200 simulated samples (the appendix says N = 1000)
N_SIM=${N_SIM:-200}
SHARDS=${SHARDS:-2}
ACR=$DATA_ROOT/acronym
SNS=$DATA_ROOT/shapenetsem/ShapeNetSem-backup/models-OBJ/models
WT=$(dirname "$WORK")/_acronym-watertight # meshes/<Cat>/<id>.obj and link trees, read by other methods
MANI=$(dirname "$WORK")/_manifold         # src/ (git) and bin/ (Release build)
no_dot() { # Isaac Gym takes an asset's format from the first dot of its full path
  case "$1" in
    *.*)
      echo "Isaac Gym needs asset paths without a dot, and $1 has one: set GRASPPANDA_REPRO to a path without dots" >&2
      exit 2
      ;;
  esac
}
# verified before the long stages. isaac-install gives other methods the evaluator, whose gripper model lies under
# GRASPPANDA_REPRO too
case "$STAGE" in all | infer | isaac | isaac-install | isaac-npz) no_dot "$WT" ;; esac
need_dir() { # stop unless the dataset folder <dir> exists
  [ -d "$1" ] || {
    echo "missing $1 (see README.md, Data)" >&2
    exit 3
  }
}

# ---------------------------------------------------------------- watertight meshes (no Python needed)
build_manifold() {
  [ -x "$MANI/bin/simplify" ] && return 0
  [ -d "$MANI/src/.git" ] || git clone --recursive https://github.com/hjwdzh/Manifold "$MANI/src"
  git -C "$MANI/src" checkout -q 81fd342e578e29fc15fb75d2b4d1e3c821fe33cb
  local B
  B=$(mktemp -d)
  (cd "$B" && cmake "$MANI/src" -DCMAKE_BUILD_TYPE=Release && make -j4)
  mkdir -p "$MANI/bin"
  cp "$B/manifold" "$B/simplify" "$MANI/bin/"
  rm -rf "$B"
}
watertight() { # <Cat> <id>: ACRONYM mesh recipe (NVlabs/acronym README, scripts/create_data/simplify.sh of the
  # repository): manifold -s, then simplify -m -r 0.02. On some ShapeNetSem meshes `manifold -s` writes a few vertices
  # near 1e19 and simplify aborts or keeps them. These meshes are built without -s (listed in fallback_no_sharp.txt).
  local dst=$WT/meshes/$1/$2.obj T
  [ -s "$dst" ] && return 0
  grep -qxF "$1 $2" "$WT/failed_manifold.txt" 2>/dev/null && return 0 # failed before; delete the list to retry
  [ -s "$SNS/$2.obj" ] || { # a missing input stops the stage and is not listed as failed
    echo "missing $SNS/$2.obj (ShapeNetSem; see README.md, Data)" >&2
    return 1
  }
  ext() { awk '$1=="v"{for(i=2;i<=4;i++){if(n==0||$i<lo[i])lo[i]=$i; if(n==0||$i>hi[i])hi[i]=$i}; n++} END{m=0; for(i=2;i<=4;i++) if(hi[i]-lo[i]>m) m=hi[i]-lo[i]; print m}' "$1"; }
  sane() { awk -v a="$(ext in.obj)" -v b="$(ext out.obj)" 'BEGIN{r=b/a; exit !(r>0.8 && r<1.25)}'; }
  mkdir -p "$WT/meshes/$1"
  T=$(mktemp -d)
  cp "$SNS/$2.obj" "$T/in.obj"
  (
    cd "$T"
    if timeout 300 "$MANI/bin/manifold" in.obj temp.watertight.obj -s >log 2>&1 &&
      timeout 300 "$MANI/bin/simplify" -i temp.watertight.obj -o out.obj -m -r 0.02 >>log 2>&1 && [ -s out.obj ] && sane; then
      :
    else
      rm -f out.obj
      echo "$1 $2" >>"$WT/fallback_no_sharp.txt"
      timeout 300 "$MANI/bin/manifold" in.obj temp.watertight.obj >log 2>&1 &&
        timeout 300 "$MANI/bin/simplify" -i temp.watertight.obj -o out.obj -m -r 0.02 >>log 2>&1
    fi
    [ -s out.obj ] && sane && cp out.obj "$dst.part" && mv "$dst.part" "$dst"
  ) || echo "$1 $2" >>"$WT/failed_manifold.txt"
  rm -rf "$T"
}
export -f watertight
export WT SNS MANI
build_meshes() { # stdin: "<Cat> <id>" lines. ShapeNetSem and Manifold are needed only for meshes not built yet.
  local todo
  todo=$(while read -r c i; do
    [ -s "$WT/meshes/$c/$i.obj" ] || grep -qxF "$c $i" "$WT/failed_manifold.txt" 2>/dev/null || echo "$c $i"
  done)
  [ -n "$todo" ] || return 0
  need_dir "$SNS"
  build_manifold
  echo "$todo" | xargs -P 6 -L 1 bash -c 'watertight $0 $1'
}
if [ "$STAGE" = meshes ] && [ -n "${2:-}" ]; then # bash run.sh meshes <list>: one "<Cat> <id>" per line
  sort -u "$2" | build_meshes
  exit 0
fi

# ---------------------------------------------------------------- env (the Python 3.8 methods of this family)
need_cuda() { # stop unless $CU is a CUDA 11 toolkit, as torch 2.0.1+cu117 needs for building extensions
  case "$("$CU/bin/nvcc" --version 2>/dev/null)" in
    *"release 11."*) ;;
    *)
      echo "theseus-ai requires a CUDA 11 toolkit (tested with 11.8) and $CU is not one: set CUDA_HOME" >&2
      exit 3
      ;;
  esac
}
make_env() {
  "$PY" -c "import torch, pytorch3d, theseus, open3d, roma, mesh_to_sdf, pytorch_lightning, diffusers" 2>/dev/null && return 0
  need_cuda
  if [ ! -x "$PY" ]; then
    conda create -y -n "$ENV" -c conda-forge --override-channels python=3.8 pip scikit-sparse=0.4.12 suitesparse
  fi
  "$PIP" install "pip<24.1" # pytorch-lightning 1.8.0 has a legacy specifier that pip >= 24.1 rejects
  "$PIP" install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117
  "$PIP" install --no-deps --no-index -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt201/download.html pytorch3d==0.7.4
  "$PIP" install fvcore iopath
  CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=$ARCH MAX_JOBS=4 \
    "$PIP" install --no-build-isolation theseus-ai==0.1.3 "numpy<1.24" tqdm configargparse h5py pyglet==1.5.27 \
    scikit-learn trimesh==3.17.1 matplotlib tensorboard natsort gdown==5.2.2 huggingface_hub omegaconf tensorboardX \
    pyyaml scipy roma==1.8.0 pandas openpyxl open3d==0.16.0 rtree
  "$PIP" install "git+https://github.com/TheCamusean/mesh_to_sdf@3a4a4c6f9d0fa8df1dd4969a230dec2286d24609" pyrender \
    pytorch-lightning==1.8.0 "diffusers==0.24.0" "huggingface_hub<0.26" einops addict yapf==0.32.0 ninja shapely seaborn \
    opencv-python-headless "trimesh==3.17.1" "numpy<1.24"
}
# Isaac Gym Preview 4 (NVIDIA license, not redistributable): the archive named by ISAACGYM_TAR is extracted once
# under $ISAAC_ROOT and installed in editable mode. It is extracted into isaacgym.part and moved into place when
# complete, so that an interrupted extraction leaves no partial tree.
isaac_install() {
  if [ ! -d "$ISAAC_ROOT/isaacgym/python" ] && [ ! -f "$ISAACGYM_TAR" ]; then
    echo "Isaac Gym Preview 4 is required: download IsaacGym_Preview_4_Package.tar.gz from" >&2
    echo "https://developer.nvidia.com/isaac-gym, set ISAACGYM_TAR to its path and run this stage again." >&2
    exit 3
  fi
  mkdir -p "$ISAAC_ROOT"
  (
    flock 9
    if [ ! -d "$ISAAC_ROOT/isaacgym/python" ]; then
      echo "c51d77ac1144b91b356f439c7313d8d59468147e37187ebffe7cdbc3154fdb8f  $ISAACGYM_TAR" | sha256sum -c --quiet - >/dev/null 2>&1 ||
        echo "warning: the SHA-256 of $ISAACGYM_TAR differs from the package of the recorded results" >&2
      rm -rf "$ISAAC_ROOT/isaacgym.part"
      mkdir "$ISAAC_ROOT/isaacgym.part"
      tar -xzf "$ISAACGYM_TAR" -C "$ISAAC_ROOT/isaacgym.part"
      mv -T "$ISAAC_ROOT/isaacgym.part/isaacgym" "$ISAAC_ROOT/isaacgym"
      rm -rf "$ISAAC_ROOT/isaacgym.part"
    fi
    LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} "$PY" -c 'import os, sys, isaacgym; sys.exit(not os.path.realpath(isaacgym.__file__).startswith(os.path.realpath(sys.argv[1]) + os.sep))' \
      "$ISAAC_ROOT" >/dev/null 2>&1 || "$PIP" install -e "$ISAAC_ROOT/isaacgym/python"
  ) 9>"$ISAAC_ROOT/install.lock"
}
make_env
if [ "$STAGE" = env ]; then exit 0; fi
get_code() { # the evaluator code at $COMMIT with code.patch (the isaac stages of other methods need it too)
  [ -d "$WORK/code/.git" ] || git clone https://github.com/robotgradient/grasp_diffusion.git "$WORK/code"
  # checked out only when needed, because parallel shards run this too and a checkout takes the git index lock
  [ "$(git -C "$WORK/code" rev-parse HEAD)" = "$COMMIT" ] || git -C "$WORK/code" checkout -q "$COMMIT"
  git -C "$WORK/code" diff --quiet && git -C "$WORK/code" apply "$HERE/code.patch"
  return 0
}
if [ "$STAGE" = isaac-install ]; then
  get_code
  isaac_install
  exit 0
fi
if [ "$STAGE" = isaac-npz ]; then
  get_code
  # Success test for other methods of this family: bash run.sh isaac-npz <dir of .npz> <grasp key> <N>
  # Each .npz holds grasps in the ACRONYM object frame (meters), 'mesh' (watertight .obj) and 'scale'.
  # GraspSuccessEvaluator of the official implementation is used unchanged, and its mesh lookup returns that mesh.
  [ $# -ge 4 ] || {
    echo "usage: bash run.sh isaac-npz <dir of .npz> <grasp key> <grasps per object>" >&2
    exit 2
  }
  D=$2
  KEY=$3
  NS=$4
  no_dot "$WT"
  isaac_install
  export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} SE3DIF_DATA=/ PYTHONPATH=$WORK/code
  T=$(mktemp -d)
  trap 'rm -rf "$T"' EXIT
  cat >"$T/isaac_npz.py" <<'PY'
import isaacgym  # noqa: F401
import argparse, json, os, numpy as np, torch
from isaac_evaluation.grasp_quality_evaluation import grasps_sucess as gs
from isaac_evaluation.grasp_sim.objects import object as obj_mod
ap = argparse.ArgumentParser(); ap.add_argument('--npz'); ap.add_argument('--key'); ap.add_argument('--n', type=int); a = ap.parse_args()
d = np.load(a.npz); mesh = str(d['mesh']); scale = float(d['scale'])
fake = lambda data_type: type('D', (), {'avail_obj': [type('G', (), {'mesh_scale': scale, 'mesh_type': 'X', 'mesh_fname': mesh})()]})()
gs.AcronymGraspsDirectory = fake; obj_mod.AcronymGraspsDirectory = fake
# Per-env outcomes, with the evaluator's own criterion (hand-object distance < 0.3); its own count is checked against them.
per = []; _cs = gs.GraspSuccessEvaluator._compute_success
def _rec(self, s):
    for si in s: per.append(bool((si['hand_pos'] - si['obj_pos']).pow(2).sum(-1).pow(.5) < 0.3))
    return _cs(self, s)
gs.GraspSuccessEvaluator._compute_success = _rec
H = d[a.key].reshape(-1, 4, 4)[:a.n]; m = H.shape[0]; pad = (-m) % 20
# The evaluator steps 20 envs at a time and indexes past the end of a shorter last batch. A short last batch is filled
# up to 20 envs with the object's own grasps (cyclic from its first grasp); only the m real grasps are scored.
if pad: H = np.concatenate([H, H[np.arange(pad) % m]])
ev = gs.GraspSuccessEvaluator(n_envs=20, idxs=[0] * 20, obj_class='X', viewer=False, enable_rel_trafo=False)
total = int(ev.eval_set_of_grasps(torch.tensor(H).float())); assert total == sum(per) and len(per) == m + pad, (total, len(per))
print(json.dumps({'npz': os.path.basename(a.npz), 'n': m, 'padded': pad, 'succ': int(sum(per[:m])), 'per_grasp': per[:m]}), flush=True)
PY
  # SHARD=k/N (default 0/1): every N-th object from the k-th, each shard with its own part file and log, so that N
  # processes can share the objects; the shard that finishes last merges. Resumable: objects already in a part are
  # skipped. One process (one Isaac Gym simulation, 20 envs) per object; objects with no grasps get a line with n 0.
  # An object left without a result line stops the shard before the merge; running it again retries only those.
  # REQUIRE_FULL=1: every object must have exactly N grasps, a multiple of 20 (no padding at all), checked first.
  SH=${SHARD:-0/1}
  K=${SH%/*}
  N=${SH#*/}
  [ "$K" -ge 0 ] && [ "$K" -lt "$N" ] || {
    echo "bad SHARD=$SH" >&2
    exit 2
  }
  PART="$D/../isaac_success.s${K}of${N}.jsonl.part"
  LOG="$D/../isaac.s${K}of${N}.log"
  if [ -s "${PART%.part}" ]; then
    echo "shard $SH already finished (${PART%.part}); not run again"
    exit 0
  fi
  touch "$PART"
  "$PY" -c "import numpy as np, sys; [print(f, min(int(sys.argv[2]), np.load(f)[sys.argv[1]].reshape(-1, 4, 4).shape[0])) for f in sys.argv[3:]]" \
    "$KEY" "$NS" "$D"/*.npz >"$T/counts.txt"
  if [ "${REQUIRE_FULL:-0}" = 1 ]; then
    awk -v ns="$NS" '$2 != ns || $2% 20 != 0 {bad++} END {if (bad) {print bad " objects without exactly " ns " grasps"; exit 1}}' "$T/counts.txt"
  fi
  i=-1
  fails=0
  while read -r f n; do
    i=$((i + 1))
    [ $((i % N)) = "$K" ] || continue
    grep -qF "{\"npz\": \"${f##*/}\"," "$PART" && continue
    if [ "$n" = 0 ]; then
      echo "{\"npz\": \"${f##*/}\", \"n\": 0, \"padded\": 0, \"succ\": 0, \"per_grasp\": []}" >>"$PART"
      continue
    fi
    (cd "$WORK/code" && "$PY" "$T/isaac_npz.py" --npz "$f" --key "$KEY" --n "$NS" 2>>"$LOG" </dev/null |
      grep '^{' >>"$PART") || echo "isaac failed on $f" >>"$LOG"
    grep -qF "{\"npz\": \"${f##*/}\"," "$PART" || fails=$((fails + 1))
  done <"$T/counts.txt"
  if [ "$fails" != 0 ]; then
    echo "shard $SH: $fails objects without a result (see $LOG); run the stage again to retry them" >&2
    exit 1
  fi
  mv "$PART" "${PART%.part}"
  (
    flock 9
    for k in $(seq 0 $((N - 1))); do [ -f "$D/../isaac_success.s${k}of${N}.jsonl" ] || exit 0; done
    for k in $(seq 0 $((N - 1))); do cat "$D/../isaac_success.s${k}of${N}.jsonl"; done >"$D/../isaac_success.jsonl"
  ) 9>"$D/../isaac_success.lock"
  [ -f "$D/../isaac_success.jsonl" ] || {
    echo "shard $SH done; the shard that finishes last merges"
    exit 0
  }
  "$PY" - "$D/../isaac_success.jsonl" "$NS" <<'PY' | tee "$D/../isaac_summary.txt"
import collections, json, sys, numpy as np
s, n = collections.defaultdict(int), collections.defaultdict(int)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'succ' in r: s[r['npz']] += r['succ']; n[r['npz']] += r['n']
    else: s[r['npz']] += round(r['success'] * r['n']); n[r['npz']] += r['n']   # lines without per-grasp outcomes
rate = [s[k] / n[k] for k in n if n[k] > 0]; zero = sum(1 for k in n if n[k] == 0)
print(json.dumps({'objects': len(n), 'objects_with_grasps': len(rate), 'objects_without_grasps': zero, 'grasps_per_object_cap': int(sys.argv[2]),
                  'mean_success': float(np.mean(rate)), 'median_success': float(np.median(rate)),
                  'mean_success_no_grasp_as_0': float(np.sum(rate) / len(n)), 'grasps_tested': int(sum(n.values()))}))
PY
  exit 0
fi

# ---------------------------------------------------------------- code: see get_code() above
get_code
if [ "$STAGE" = code ]; then exit 0; fi

# ---------------------------------------------------------------- weights (Hugging Face, SHA-256)
W=$WORK/weights/models
declare -A SHA=(
  [grasp_dif_mugs]=27ced99b100efb0f157b3224b13e8a1443e50802bb3177d49489b51dc6f728a7
  [grasp_dif_multi]=f67f127c32ea5a5a9ca2348bef7b98e571b8a10df92e0ae675d06ab1e000e5ba
  [partial_grasp_dif]=bee255a1c3d15539ea912193b84091412277052b807d6713a5fc881798607299
)
HF=https://huggingface.co/camusean/grasp_diffusion/resolve/main
for m in "${!SHA[@]}"; do
  mkdir -p "$W/$m"
  [ -s "$W/$m/params.json" ] || curl -fsSL --retry 3 -o "$W/$m/params.json" "$HF/$m/params.json"
  repro_fetch "$HF/$m/model.pth" "$W/$m/model.pth" "${SHA[$m]}"
done
if [ "$STAGE" = weights ]; then exit 0; fi

# ---------------------------------------------------------------- meshes of the $CLASS objects and the data root
need_dir "$ACR/grasps"
L=$WT/se3dif # SE3DIF_DATA: grasps/<Cat>/<h5> and meshes -> ../meshes
mkdir -p "$L/grasps/$CLASS"
ln -sfn ../meshes "$L/meshes"
ls "$ACR/grasps" | grep "^${CLASS}_" | while read -r h; do
  ln -sfn "$ACR/grasps/$h" "$L/grasps/$CLASS/$h"
  echo "$CLASS $(echo "$h" | cut -d_ -f2)"
done | sort -u | build_meshes
if [ "$STAGE" = meshes ]; then exit 0; fi
export SE3DIF_DATA=$L SE3DIF_MODELS=$W PYTHONPATH=$WORK/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
NOBJ=$(ls "$L/grasps/$CLASS" | wc -l)
OUT=$WORK/out/$MODEL
mkdir -p "$OUT/grasps"

# ---------------------------------------------------------------- infer: generation and EMD (evaluator code of the repository)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cat >"$T/infer_emd.py" <<'PY'
import argparse, os, sys, time, json, types, numpy as np, torch
# The package __init__ imports the Isaac Gym success evaluator, which requires isaacgym. Generation and EMD do not
# use it, so a stand-in for that module lets EvaluatePointConditionedGeneratedGrasps be imported.
_stub = types.ModuleType('isaac_evaluation.grasp_quality_evaluation.grasps_sucess'); _stub.GraspSuccessEvaluator = None
sys.modules[_stub.__name__] = _stub
from se3dif.models.loader import load_model
from se3dif.samplers import Grasp_AnnealedLD
from isaac_evaluation.grasp_quality_evaluation.evaluate_model import EvaluatePointConditionedGeneratedGrasps
from se3dif.utils import to_numpy
ap = argparse.ArgumentParser()
ap.add_argument('--model'); ap.add_argument('--obj_class'); ap.add_argument('--n_grasps', type=int)
ap.add_argument('--out'); ap.add_argument('--ids', type=int, nargs='+')
a = ap.parse_args()
dev = 'cuda:0'
model = load_model({'device': dev, 'pretrained_model': a.model})            # as get_model() in the evaluation script
gen = Grasp_AnnealedLD(model, batch=100, T=70, T_fit=50, k_steps=2, device=dev)
for i in a.ids:
    f = os.path.join(a.out, f'{a.obj_class}_{i:03d}.npz')
    if os.path.exists(f): continue
    np.random.seed(i); torch.manual_seed(i)
    ev = EvaluatePointConditionedGeneratedGrasps(gen, n_grasps=a.n_grasps, obj_id=i, obj_class=a.obj_class,
                                                 n_envs=20, viewer=False)
    t0 = time.time(); H = ev.generate_grasps(); tg = time.time() - t0
    emd_dd = ev.measure_empirircal_dist_distance()          # dataset vs dataset (printed first by the evaluation script)
    emd = ev.measure_empirircal_dist_distance(H)            # samples vs dataset
    np.savez(f + '.part.npz', H=to_numpy(H), q=ev.q, P=to_numpy(ev.P), emd_mean=emd[0], emd_std=emd[1],
             emd_dd_mean=emd_dd[0], emd_dd_std=emd_dd[1], gen_seconds=tg,
             peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    os.replace(f + '.part.npz', f)
    print(json.dumps({'obj': i, 'emd': float(emd[0]), 'emd_dd': float(emd_dd[0]), 'gen_s': round(tg, 1)}), flush=True)
PY
if repro_stage infer; then
  pids=()
  for s in $(seq 0 $((SHARDS - 1))); do
    ids=$(seq "$s" "$SHARDS" $((NOBJ - 1)) | tr '\n' ' ')
    [ -n "$ids" ] || continue
    # shellcheck disable=SC2086  # $ids is a list of mug indices
    (cd "$WORK/code" && "$PY" "$T/infer_emd.py" --model "$MODEL" --obj_class "$CLASS" \
      --n_grasps "$N_GEN" --out "$OUT/grasps" --ids $ids >"$OUT/infer_shard$s.log" 2>&1) &
    pids+=($!)
  done
  fails=0
  for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
  if [ "$fails" != 0 ]; then
    echo "$fails infer processes failed (see $OUT/infer_shard*.log); run the stage again to resume" >&2
    exit 1
  fi
  "$PY" - "$OUT" "$CLASS" "$NOBJ" <<'PY'
import glob, json, sys, numpy as np
out, cls, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
fs = sorted(glob.glob(f'{out}/grasps/{cls}_*.npz')); assert len(fs) == n, (len(fs), n)
d = [np.load(f) for f in fs]
r = {'objects': n, 'emd_mean_over_objects': float(np.mean([x['emd_mean'] for x in d])),
     'emd_median_over_objects': float(np.median([x['emd_mean'] for x in d])),
     'emd_dataset_vs_dataset': float(np.mean([x['emd_dd_mean'] for x in d])),
     'gen_seconds_per_object': float(np.mean([x['gen_seconds'] for x in d])),
     'peak_alloc_mib': float(max(x['peak_mib'] for x in d))}
json.dump(r, open(f'{out}/emd_summary.json', 'w'), indent=1); print(r)
PY
fi

# ---------------------------------------------------------------- isaac: grasp success in Isaac Gym
if repro_stage isaac; then
  no_dot "$WT"
  isaac_install
  export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-}
  cat >"$T/isaac_success.py" <<'PY'
import isaacgym  # noqa: F401  (must precede torch)
import argparse, json, numpy as np, torch
from isaac_evaluation.grasp_quality_evaluation.grasps_sucess import GraspSuccessEvaluator
ap = argparse.ArgumentParser(); ap.add_argument('--npz'); ap.add_argument('--obj', type=int)
ap.add_argument('--obj_class'); ap.add_argument('--n_sim', type=int); a = ap.parse_args()
d = np.load(a.npz); H = torch.tensor(d['H'][:a.n_sim]).float()
# exactly as EvaluatePointConditionedGeneratedGrasps.evaluate_grasps_success(), viewer off
ev = GraspSuccessEvaluator(n_envs=20, idxs=[a.obj] * 20, obj_class=a.obj_class, rotations=[d['q']] * 20,
                           viewer=False, enable_rel_trafo=False)
print(json.dumps({'obj': a.obj, 'success': ev.eval_set_of_grasps(H) / H.shape[0], 'n': H.shape[0]}), flush=True)
PY
  # SHARD=k/N (default 0/1): every N-th mug from the k-th, each shard with its own part file and log, so that N
  # processes can share the mugs; the shard that finishes last merges. Resumable: mugs already in a part are skipped.
  # A mug left without a result line stops the shard before the merge; running it again retries only those.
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
  fails=0
  for i in $(seq 0 $((NOBJ - 1))); do # one process per mug: one Isaac Gym simulation per process, as in the evaluation script
    [ $((i % N)) = "$K" ] || continue
    grep -qhs "^{\"obj\": $i," "$OUT"/isaac_success*.jsonl.part "$OUT"/isaac_success.s*.jsonl && continue
    f=$(printf "%s/grasps/%s_%03d.npz" "$OUT" "$CLASS" "$i")
    (cd "$WORK/code" && "$PY" "$T/isaac_success.py" --npz "$f" --obj "$i" --obj_class "$CLASS" \
      --n_sim "$N_SIM" 2>>"$LOG" | grep '^{' >>"$PART") || echo "isaac failed on object $i" >>"$LOG"
    grep -qs "^{\"obj\": $i," "$PART" || fails=$((fails + 1))
  done
  if [ "$fails" != 0 ]; then
    echo "shard $SH: $fails mugs without a result (see $LOG); run the stage again to retry them" >&2
    exit 1
  fi
  mv "$PART" "${PART%.part}"
  (
    flock 9 # merge when every shard of this N is done
    for k in $(seq 0 $((N - 1))); do [ -f "$OUT/isaac_success.s${k}of${N}.jsonl" ] || exit 0; done
    "$PY" - "$OUT" "$N" <<'PY'
import json, sys
out, n = sys.argv[1], int(sys.argv[2]); rows = {}
for p in [f"{out}/isaac_success.s{k}of{n}.jsonl" for k in range(n)]:
    for l in open(p): r = json.loads(l); rows.setdefault(r['obj'], l if l.endswith('\n') else l + '\n')
open(f"{out}/isaac_success.jsonl", 'w').writelines(rows[k] for k in sorted(rows))
PY
  ) 9>"$OUT/isaac_success.lock"
  [ -f "$OUT/isaac_success.jsonl" ] || {
    echo "shard $SH done; the shard that finishes last merges"
    exit 0
  }
  "$PY" -c "import json, sys, numpy as np; r = [json.loads(l) for l in open(sys.argv[1])]; s = [x['success'] for x in r]; print({'objects': len(r), 'success_mean': float(np.mean(s)), 'success_median': float(np.median(s))})" \
    "$OUT/isaac_success.jsonl" | tee "$OUT/isaac_summary.txt"
fi
