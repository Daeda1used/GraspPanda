#!/usr/bin/env bash
# TARGO-Net (IJCV 2026): released weights on the TARGO synthetic test set.
#
# Runs the launcher run_inference.sh (inference_targo.py) of the official implementation at commit
# 52374aa on test_set_gaussian_0.005: 9,000 PyBullet scenes, 1,000 per occlusion bin of width 0.1
# in [0, 0.9), one grasp at the target per scene. A grasp succeeds if the target is lifted.
# Finished steps are skipped when the script runs again.
#
# Stages (work folder: $GRASPPANDA_REPRO/targo):
#   env    Creates the conda environment repro-targo as in the TARGO README: Python 3.10, PyTorch
#          1.13.0 (CUDA 11.7), torchvision 0.14.0, torch-scatter 2.1.0, the packages of
#          requirements.txt at fixed versions, opencv-python-headless (requirements.txt:
#          opencv-python). timm 0.9.16 and a reinstall of PyTorch with --no-deps keep PyTorch
#          1.13.0, setuptools 69.5.1 provides pkg_resources for the setup.py of MinkowskiEngine,
#          and urdfpy is installed with --no-deps. Builds MinkowskiEngine 0.5.4 (NVIDIA, commit
#          02fc608) in src/ with CUDA 11.8 and OpenBLAS from conda-forge.
#   code   Clones TARGO at 52374aa into code/ and builds its extensions in place
#          (convonet_setup.py, chamfer_dist, pointnet2_ops), as in step 3 of the TARGO README.
#   data   Downloads the checkpoints targonet.pt and adapointr.pth from Hugging Face
#          randing2000/TARGO-Net at revision 7367e75 to weights/checkpoints and verifies their
#          SHA-256. Downloads the test set from the Hugging Face dataset randing2000/TARGO at
#          revision 45ae479 to $GRASPPANDA_DATA/targo/test_set_gaussian_0.005 (9.5 GB, 18,004
#          files) and verifies the size of each file. Downloads GIGA's data.zip (object models,
#          the file of ../giga/run.sh) from Google Drive with gdown and verifies its SHA-256.
#   smoke  Runs env and code, downloads the checkpoints and the object models, and runs the quick
#          check of the TARGO README on the bundled one-scene test set. The expected last line is
#          "Success rate: 1.0000". Not part of all.
#   eval   Runs TARGO_PYTHON=<python of the environment> ./run_inference.sh --test_root
#          data/test_set_gaussian_0.005 --result_root out/full with the defaults of the launcher:
#          shape completion on, --best --force, qual_th 0.9, out_th 0.2. The evaluator writes its
#          per-scene inputs to processed_scene_targo/ in the test set folder (2.5 GB) and reuses
#          them. Writes out/summary.json with the success rate of the ranges [0, 0.3), [0.3, 0.6)
#          and [0.6, 0.9) and their mean, computed from the per-bin counts in sr_rate.txt.
#
# Data: none. The data stage downloads all files.
# Time: 6.3 h for the eval stage (about 2.5 s per scene) on one RTX 3090.
# GPU memory: 1.1 GB.
# Build: requires the CUDA 11.8 toolkit and gcc and g++ up to version 11. With a newer default
#   compiler, install gcc-11 and g++-11 and run the env and code stages with CC=gcc-11
#   CXX=g++-11. The recorded results were measured on Ubuntu 22.04 with gcc and g++ 11.4.
#
# Options:
#   CUDA_HOME              CUDA 11.8 toolkit, default /usr/local/cuda-11.8. The env and code
#                          stages check the release of its nvcc.
#   TORCH_CUDA_ARCH_LIST   GPU architectures of the compiled extensions, default: the compute
#                          capability of the GPU in use (8.6 on an RTX 3090)
#   CC, CXX                compilers for the env and code stages
#
# Usage: bash run.sh [help|check|env|code|data|smoke|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init targo "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | data | smoke | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
TARGO_DATA=$DATA_ROOT/targo
NEEDS=("$TARGO_DATA/test_set_gaussian_0.005|bash run.sh data"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|CUDA 11.8 toolkit (env, code); set CUDA_HOME")
repro_common_stages

COMMIT=52374aad6c0296e5f538ab78215a3372982d3ec0
ME_COMMIT=02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
MODEL_REV=7367e757ed518b096b901f184885287f3bd8243e   # Hugging Face randing2000/TARGO-Net
DATA_REV=45ae479029f1a533b2f60bd7d2fbca6bb58d087c    # Hugging Face randing2000/TARGO (dataset)
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
E=$(repro_env_prefix targo)
PY=$E/bin/python
BUILD=$WORK/src
ASSETS=$(dirname "$WORK")/_assets/giga-vgn
want() {  # stage: true for that stage, for all, and for smoke (which needs every stage up to eval)
  repro_stage "$1" || [ "$STAGE" = smoke ]
}
# Exit if CUDA_HOME is not the CUDA 11.8 toolkit, which the extensions require.
cuda_toolkit() {
  local v
  v=$("$CU/bin/nvcc" --version 2>/dev/null) || true
  case $v in
    *"release 11.8,"*) ;;
    *)
      echo "CUDA_HOME=$CU is not the CUDA 11.8 toolkit (no nvcc of release 11.8): set CUDA_HOME" >&2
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
if want env; then
  if [ ! -x "$PY" ]; then
    conda create -y -p "$E" -c conda-forge --override-channels python=3.10 openblas=0.3.21
    "$PY" -m pip install pip==24.0
    "$PY" -m pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 \
      --index-url https://download.pytorch.org/whl/cu117
    "$PY" -m pip install torch-scatter==2.1.0 -f https://data.pyg.org/whl/torch-1.13.0+cu117.html
    # packages of requirements.txt (versions not pinned in TARGO) at fixed versions;
    # opencv-python-headless replaces opencv-python (no GUI); gdown is for GIGA's data.zip
    "$PY" -m pip install numpy==1.26.4 scipy==1.15.3 pandas==2.3.3 matplotlib==3.10.9 Pillow==10.4.0 \
      PyYAML==6.0.4 easydict==1.14 tqdm==4.70.1 tensorboard==2.21.0 pytorch-ignite==0.5.5 timm \
      einops==0.8.2 linear_attention_transformer==0.19.1 torchtyping==0.1.5 trimesh==5.2.2 \
      pybullet==3.2.7 open3d==0.20.0 pyrender==0.1.45 h5py==3.16.0 scikit-image==0.25.2 \
      PyMCubes==0.1.6 pysdf==0.1.9 transforms3d==0.4.2 opencv-python-headless==4.11.0.86 \
      huggingface_hub==2.5.0 Cython==3.3.2 wandb==0.31.2 ninja gdown==5.2.2
    "$PY" -m pip install --no-deps urdfpy==0.0.22 && "$PY" -m pip install lxml pycollada networkx six
    "$PY" -m pip install --force-reinstall --no-deps torch==1.13.0+cu117 torchvision==0.14.0+cu117 \
      --index-url https://download.pytorch.org/whl/cu117
    "$PY" -m pip install --no-deps timm==0.9.16
    "$PY" -m pip install setuptools==69.5.1
  fi
  if ! LD_LIBRARY_PATH=$E/lib "$PY" -c "import torch, MinkowskiEngine" 2>/dev/null; then
    cuda_toolkit
    ARCH=$(cuda_arch)
    mkdir -p "$BUILD"
    if [ ! -d "$BUILD/MinkowskiEngine" ]; then
      git clone https://github.com/NVIDIA/MinkowskiEngine.git "$BUILD/MinkowskiEngine"
    fi
    git -C "$BUILD/MinkowskiEngine" checkout -q "$ME_COMMIT"
    (cd "$BUILD/MinkowskiEngine" && CUDA_HOME=$CU PATH=$CU/bin:$PATH MAX_JOBS=4 \
      TORCH_CUDA_ARCH_LIST=$ARCH LIBRARY_PATH=$E/lib CPATH=$E/include \
      "$PY" setup.py install --force_cuda --blas=openblas --blas_include_dirs="$E/include" --cuda_home="$CU")
  fi
fi

# 2. code ----------------------------------------------------------------------------------------
if want code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/targo-benchmark/targo.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if [ ! -e "$WORK/code/src/shape_completion/pointnet2_ops/pointnet2_ops/_ext.cpython-310-x86_64-linux-gnu.so" ]; then
    cuda_toolkit
    ARCH=$(cuda_arch)
    (cd "$WORK/code" && export CUDA_HOME=$CU PATH=$CU/bin:$PATH MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=$ARCH &&
      "$PY" scripts/convonet_setup.py build_ext --inplace &&
      (cd src/shape_completion/chamfer_dist && "$PY" setup.py build_ext --inplace) &&
      (cd src/shape_completion/pointnet2_ops && "$PY" setup.py build_ext --inplace))
  fi
fi

# 3. checkpoints and data ------------------------------------------------------------------------
if want data; then
  mkdir -p "$WORK/weights" "$TARGO_DATA"
  "$PY" -I - "$WORK/weights" "$TARGO_DATA" "$STAGE" "$MODEL_REV" "$DATA_REV" <<'PY'
import os, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
W, D, model_rev, data_rev = sys.argv[1], sys.argv[2], sys.argv[4], sys.argv[5]
for f in ["checkpoints/targonet.pt", "checkpoints/adapointr.pth"]:
    if not os.path.exists(os.path.join(W, f)):
        hf_hub_download("randing2000/TARGO-Net", f, revision=model_rev, local_dir=W)
if sys.argv[3] == "smoke":
    sys.exit(0)   # the quick check uses the bundled one-scene set only
# snapshot_download lists no files for this dataset repository: list the tree and fetch each file
tree = HfApi().list_repo_tree("randing2000/TARGO", path_in_repo="test_set_gaussian_0.005",
                              repo_type="dataset", revision=data_rev, recursive=True)
files = [(t.path, t.size) for t in tree if getattr(t, "size", None) is not None]
def get(item):
    p, s = item
    out = os.path.join(D, p)
    if not (os.path.exists(out) and os.path.getsize(out) == s):
        hf_hub_download("randing2000/TARGO", p, repo_type="dataset", revision=data_rev, local_dir=D)
with ThreadPoolExecutor(6) as ex:
    list(ex.map(get, files))
bad = [p for p, s in files if os.path.getsize(os.path.join(D, p)) != s]
assert not bad, bad[:5]
print("test set complete:", len(files), "files")
PY
  (cd "$WORK/weights/checkpoints" && sha256sum -c --quiet -) <<'SHA'
37568233668f09f4944d5626c4a255e42fd6d3ba60a3d2bf0b7aa419ebf53bf6  targonet.pt
97677a6204a3cf468569db67a48b1ea45c038ccf5d124b0d01eff2a05338c6b9  adapointr.pth
SHA
  if [ ! -d "$ASSETS/giga_data/data/urdfs" ]; then   # same data.zip and sha256 as ../giga/run.sh
    mkdir -p "$ASSETS/giga_data"
    if [ ! -f "$ASSETS/giga_drive_data.zip" ]; then
      "$E/bin/gdown" 13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD -O "$ASSETS/giga_drive_data.zip"
    fi
    repro_sha256 "$ASSETS/giga_drive_data.zip" b4bb801df0616818b82b778d54959eab728d21003007be9ff5192b951571d247
    (cd "$ASSETS/giga_data" && unzip -q ../giga_drive_data.zip)
  fi
fi

# 4. eval ----------------------------------------------------------------------------------------
if want eval; then
  mkdir -p "$WORK/out" "$WORK/code/data"
  ln -sfn "$ASSETS/giga_data/data/urdfs" "$WORK/code/data/urdfs"
  ln -sfn "$TARGO_DATA/test_set_gaussian_0.005" "$WORK/code/data/test_set_gaussian_0.005"
  ln -sfn "$WORK/weights/checkpoints" "$WORK/code/checkpoints"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 TARGO_PYTHON=$PY \
    LD_LIBRARY_PATH=$E/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  cd "$WORK/code"
  if [ "$STAGE" = smoke ]; then   # README "Quick check": should end with "Success rate: 1.0000"
    ./run_inference.sh --test_root generated_min_test_set --result_root "$WORK/out/smoke"
    exit 0
  fi
  start=$(date +%s)
  if [ ! -f "$WORK/out/full.done" ]; then
    ./run_inference.sh --test_root data/test_set_gaussian_0.005 --result_root "$WORK/out/full" \
      >"$WORK/out/full.log" 2>&1
    touch "$WORK/out/full.done"
  fi

  # 5. summary
  "$PY" - "$WORK/out" "$(($(date +%s) - start))" <<'PY'
import ast, json, re, sys, pathlib
out, secs = pathlib.Path(sys.argv[1]), int(sys.argv[2])
(run,) = sorted((out / "full" / "targo").iterdir())[-1:]
txt = open(run / "sr_rate.txt").read()
# per-bin counts of the evaluation script (bins of width 0.1 in [0, 0.9))
# each range of the paper is the union of three bins
count = ast.literal_eval(re.search(r"occ_level_count_dict: (\{.*\})", txt).group(1))
succ = ast.literal_eval(re.search(r"occ_level_success_dict: (\{.*\})", txt).group(1))
ranges = {"[0,0.3)": ["0-0.1", "0.1-0.2", "0.2-0.3"], "[0.3,0.6)": ["0.3-0.4", "0.4-0.5", "0.5-0.6"],
          "[0.6,0.9)": ["0.6-0.7", "0.7-0.8", "0.8-0.9"]}
res = {"run_dir": str(run), "wall_seconds_this_call": secs, "bins": {}}
for k, keys in ranges.items():
    n, ok = sum(count[x] for x in keys), sum(succ[x] for x in keys)
    res["bins"][k] = {"n": n, "success": ok, "sr": 100.0 * ok / max(1, n)}
res["avg_of_bins"] = sum(b["sr"] for b in res["bins"].values()) / 3
res["overall"] = 100.0 * sum(succ.values()) / max(1, sum(count.values()))
res["scenes_scored"] = sum(count.values())
res["sr_rate_txt"] = txt
b = res["bins"]
res["line"] = (f"{b['[0,0.3)']['sr']:.2f} / {b['[0.3,0.6)']['sr']:.2f} / {b['[0.6,0.9)']['sr']:.2f}, "
               f"avg {res['avg_of_bins']:.2f}")
json.dump(res, open(out / "summary.json", "w"), indent=1)
print(res["line"])
PY
fi
