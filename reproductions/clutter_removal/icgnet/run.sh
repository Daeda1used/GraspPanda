#!/usr/bin/env bash
# ICGNet (ICRA 2024): released weights on the EdgeGrasp clutter-removal protocol.
#
# Runs scripts/test_icgnet.py of the official benchmark repository icg_benchmark at commit
# b0f0bcc: packed and pile scenes in PyBullet, one random view per grasp attempt, Gaussian noise
# on the points, 100 rounds for each of 4 runs. Finished steps are skipped when the script runs
# again.
#
# Stages (work folder: $GRASPPANDA_REPRO/icgnet):
#   env   Creates the conda environment repro-icg as in the section "Pytorch 2.2, Cuda 12.1" of
#         the icg_net README and its conda_cu121.yml: Python 3.10, PyTorch 2.2.2 (CUDA 12.1), PyG
#         2.5.2 with torch-scatter, torch-sparse and torch-cluster, pybullet 3.2.6, Open3D 0.18.0,
#         hydra-core 1.0.5 and omegaconf 2.0.6 (installed with pip 24.0), OpenBLAS from
#         conda-forge. Builds the MinkowskiEngine fork renezurbruegg/MinkowskiEngine at aa5758b
#         with CUDA 12.1 in src/. Clones the model code icg_net at 22bc2e1 into src/icg_net, adds
#         it to sys.path with a .pth file and builds its pointnet2 CUDA extension.
#   code  Clones icg_benchmark at b0f0bcc into code/.
#   data  Downloads two archives of scripts/download_data.py from Google Drive with gdown and
#         verifies their SHA-256. "dataset" holds the object models of packed/test and pile/test
#         of GIGA, of EGAD and of GraspNet and is extracted to
#         $GRASPPANDA_DATA/icg-benchmark/data. "icg_net" holds the checkpoint and is extracted to
#         weights/icgnet/51--0.656/. Writes config_local.yaml, a copy of the released config.yaml
#         with the path of the checkpoint replaced.
#   eval  Runs scripts/test_icgnet.py --scene {packed,pile} --object-set {packed,pile}/test
#         --config <config_local.yaml>, one process per scene type. Defaults of the script: grasp
#         threshold 0.4, full gripper width, 6 orientations, collision checks on, a random view
#         with r in [2, 2.5] x workspace size and theta in [pi/4, pi/3], point noise 0.0008, at
#         most 3 skips per round, 4 runs (seeds 1-4) of 100 rounds, 5 objects. Writes
#         out/summary.json.
#
# Data: none. The data stage downloads the object models (about 40 MB extracted) and the
#   checkpoint.
# Time: 37 min for the eval stage with JOBS=2 on one RTX 3090.
# GPU memory: 0.5 GB per evaluation process.
# Build: requires the CUDA 12.1 toolkit and gcc and g++ up to version 12. With a newer default
#   compiler, install gcc-11 and g++-11 and run the env stage with CC=gcc-11 CXX=g++-11. The
#   recorded results were measured on Ubuntu 22.04 with gcc and g++ 11.4.
#
# Options:
#   JOBS=1                 scene types in parallel
#   CUDA_HOME              CUDA 12.1 toolkit, default /usr/local/cuda-12.1. The env stage checks
#                          the release of its nvcc.
#   TORCH_CUDA_ARCH_LIST   GPU architectures of the compiled extensions, default: the compute
#                          capability of the GPU in use (8.6 on an RTX 3090)
#   CC, CXX                compilers for the env stage
#
# Usage: bash run.sh [help|check|env|code|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init icgnet "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
ICG_DATA=$DATA_ROOT/icg-benchmark
NEEDS=("$ICG_DATA/data/urdfs|bash run.sh data"
  "${CUDA_HOME:-/usr/local/cuda-12.1}/bin/nvcc|CUDA 12.1 toolkit (env stage); set CUDA_HOME")
repro_common_stages

JOBS=${JOBS:-1}
COMMIT=b0f0bcc9e3ae3b10dc24e5ca3fae81f50bb46ec8
ICGNET_COMMIT=22bc2e1a8704e28aa0ed923736af3f3c0ebf4435
ME_COMMIT=aa5758bc73677219c2197bc84853bb787b72bba4
CU=${CUDA_HOME:-/usr/local/cuda-12.1}
E=$(repro_env_prefix icg)
PY=$E/bin/python
BUILD=$WORK/src
CKDIR=$WORK/weights/icgnet/51--0.656

# Exit if CUDA_HOME is not the CUDA 12.1 toolkit, which the extensions require.
cuda_toolkit() {
  local v
  v=$("$CU/bin/nvcc" --version 2>/dev/null) || true
  case $v in
    *"release 12.1,"*) ;;
    *)
      echo "CUDA_HOME=$CU is not the CUDA 12.1 toolkit (no nvcc of release 12.1): set CUDA_HOME" >&2
      exit 1
      ;;
  esac
}

# GPU architectures to build for: TORCH_CUDA_ARCH_LIST, by default the compute capability of the
# GPU in use (8.6 on an RTX 3090)
cuda_arch() {
  if [ -n "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    echo "$TORCH_CUDA_ARCH_LIST"
  else
    "$PY" -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())" || {
      echo "cannot read the GPU's compute capability: set TORCH_CUDA_ARCH_LIST" >&2
      return 1
    }
  fi
}

# 1. env -----------------------------------------------------------------------------------------
if repro_stage env; then
  if [ ! -x "$PY" ]; then
    conda create -y -p "$E" -c conda-forge --override-channels python=3.10 openblas=0.3.21
    "$PY" -m pip install pip==24.0
    "$PY" -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
    "$PY" -m pip install torch_scatter==2.1.2 torch_sparse==0.6.18 torch_cluster==1.6.3 \
      -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
    "$PY" -m pip install torch_geometric==2.5.2 numpy==1.26.4 scipy==1.13.0 open3d==0.18.0 \
      pybullet==3.2.6 hydra-core==1.0.5 omegaconf==2.0.6 pytorch-lightning==2.2.4 torchmetrics==1.4.0 \
      trimesh==4.2.4 scikit-learn==1.4.1.post1 scikit-image==0.23.2 pandas==2.2.1 matplotlib==3.8.4 \
      pillow==10.4.0 pyquaternion==0.9.9 loguru==0.7.2 networkx==3.3 pycollada==0.6 pykdtree mako \
      termcolor==2.4.0 gdown==5.1.0 cython==3.0.10 ninja==1.11.1.1 tqdm pyyaml==6.0.1 \
      setuptools==69.5.1
    "$PY" -m pip install --no-deps urdfpy==0.0.22
  fi
  if ! LD_LIBRARY_PATH=$E/lib "$PY" -c "import MinkowskiEngine" 2>/dev/null; then
    cuda_toolkit
    ARCH=$(cuda_arch)
    mkdir -p "$BUILD"
    if [ ! -d "$BUILD/MinkowskiEngine" ]; then
      git clone https://github.com/renezurbruegg/MinkowskiEngine.git "$BUILD/MinkowskiEngine"
    fi
    git -C "$BUILD/MinkowskiEngine" checkout -q "$ME_COMMIT"
    (cd "$BUILD/MinkowskiEngine" && CUDA_HOME=$CU PATH=$CU/bin:$PATH MAX_JOBS=4 \
      TORCH_CUDA_ARCH_LIST=$ARCH LIBRARY_PATH=$E/lib CPATH=$E/include \
      "$PY" setup.py install --force_cuda --blas=openblas --blas_include_dirs="$E/include" --cuda_home="$CU")
  fi
  if [ ! -d "$BUILD/icg_net/.git" ]; then
    mkdir -p "$BUILD"
    git clone https://github.com/renezurbruegg/icg_net.git "$BUILD/icg_net"
  fi
  git -C "$BUILD/icg_net" checkout -q "$ICGNET_COMMIT"
  echo "$BUILD/icg_net" >"$E/lib/python3.10/site-packages/icg_net_src.pth"
  if ! "$PY" -c "import torch, pointnet2._ext" 2>/dev/null; then
    cuda_toolkit
    ARCH=$(cuda_arch)
    (cd "$BUILD/icg_net/icg_net/third_party/pointnet2" && CUDA_HOME=$CU PATH=$CU/bin:$PATH \
      MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=$ARCH "$PY" setup.py install)
  fi
fi

# 2. code ----------------------------------------------------------------------------------------
if repro_stage code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/renezurbruegg/icg_benchmark.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
fi

# 3. data and checkpoint -------------------------------------------------------------------------
if repro_stage data; then
  mkdir -p "$ICG_DATA" "$WORK/weights"
  get() {  # id file sha
    [ -f "$2" ] || "$E/bin/gdown" "$1" -O "$2"
    repro_sha256 "$2" "$3"
  }
  # archives are fetched (SHA-256 verified), extracted and deleted only if the extracted files are missing
  if [ ! -d "$ICG_DATA/data/urdfs" ]; then
    get 1w5TkzRt-aQwLud1CKozbw6TBuwExVf50 "$ICG_DATA/icg_dataset.zip" \
      0623ce9b270b3b218567d30c4a9008d24da5aae726ab64622b02897da2be3935
    mkdir -p "$ICG_DATA/data" && (cd "$ICG_DATA/data" && unzip -q ../icg_dataset.zip) && rm "$ICG_DATA/icg_dataset.zip"
  fi
  if [ ! -f "$CKDIR/checkpoint.ckpt" ]; then
    get 1RzdhOBX5GV42qbvmjuL31Nf1N90gT-ra "$WORK/weights/icgnet_ckpt.zip" \
      c717ec50f3deb859c2967990fcbac17aada5389d9337165fe3c7461b016584f4
    (cd "$WORK/weights" && unzip -q icgnet_ckpt.zip) && rm "$WORK/weights/icgnet_ckpt.zip"
  fi
  repro_sha256 "$CKDIR/checkpoint.ckpt" 84c7147ace19ff9ad5ee81217dedf22318e1acd743558ccc3c39e8763ae38ffb
  repro_sha256 "$CKDIR/config.yaml" 435eb5ad80182acd1c143e82b94737df7c7b4ccb86aab9c53ba8c8d8f2a0f315
  # config.yaml holds an absolute checkpoint path: write a copy with the local path
  sed -E "s#^  checkpoint: .*/51--0\.656/checkpoint\.ckpt\$#  checkpoint: $CKDIR/checkpoint.ckpt#" \
    "$CKDIR/config.yaml" >"$CKDIR/config_local.yaml"
  grep -qF "  checkpoint: $CKDIR/checkpoint.ckpt" "$CKDIR/config_local.yaml"
fi

# 4. eval ----------------------------------------------------------------------------------------
if repro_stage eval; then
  ln -sfn "$ICG_DATA/data" "$WORK/code/data"
  mkdir -p "$WORK/out"
  export PYTHONPATH=$WORK/code OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=$E/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  one() {  # scene
    set -euo pipefail   # bash -c does not inherit -e: a failed run must not be marked done
    local scene=$1 d=$WORK/out/$1
    [ -f "$d.done" ] && return 0
    rm -rf "$d"
    mkdir -p "$d"
    cd "$WORK/code"
    "$PY" scripts/test_icgnet.py --scene "$scene" --object-set "$scene/test" \
      --config "$CKDIR/config_local.yaml" --logdir "$d" >"$d.log" 2>&1
    touch "$d.done"
  }
  export -f one
  export WORK PY CKDIR
  start=$(date +%s)
  printf "packed\npile\n" | xargs -P "$JOBS" -L 1 bash -c 'one $0'

  "$PY" - "$WORK/out" "$(($(date +%s) - start))" <<'PY'
import json, sys, pathlib
out, secs = pathlib.Path(sys.argv[1]), int(sys.argv[2])
res = {"protocol": "EdgeGrasp protocol in icg_benchmark (test_icgnet.py): random view, point noise, 100 rounds for each of 4 runs (seeds 1-4)",
       "wall_seconds_this_call": secs}
for scene in ["packed", "pile"]:
    (f,) = list((out / scene).glob("*.json"))
    r = json.load(open(f))
    runs = r["all_results"]
    res[scene] = {"gsr_mean": 100 * r["gsr"], "gsr_std": 100 * r["gsr_std"], "dr_mean": 100 * r["dr"],
                  "dr_std": 100 * r["dr_std"], "json": str(f),
                  "gsr_per_run": [100 * x["sucesses"] / x["tries"] for x in runs],  # codespell:ignore sucesses (the key icg_benchmark writes)
                  "dr_per_run": [100 * x["sucesses"] / x["total_objects"] for x in runs],  # codespell:ignore sucesses
                  "skips_per_run": [x["skips"] for x in runs]}
p, q = res["packed"], res["pile"]
res["line"] = f"{p['gsr_mean']:.1f}/{p['dr_mean']:.1f} · {q['gsr_mean']:.1f}/{q['dr_mean']:.1f}"
res["line_std"] = (f"{p['gsr_mean']:.1f}±{p['gsr_std']:.1f}/{p['dr_mean']:.1f}±{p['dr_std']:.1f} · "
                   f"{q['gsr_mean']:.1f}±{q['gsr_std']:.1f}/{q['dr_mean']:.1f}±{q['dr_std']:.1f}")
json.dump(res, open(out / "summary.json", "w"), indent=1)
print(res["line"]); print(res["line_std"])
PY
fi
