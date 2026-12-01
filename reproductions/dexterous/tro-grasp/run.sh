#!/usr/bin/env bash
# T(R,O) Grasp++ (CoRL 2026): released eight-hand weights on the validation scenes
#
# Runs the official implementation (Barrybarry-Smith/TROGraspV2 at 449db5a) with the released weights
# for eight hands (ckpt/eight_hand.pth) on the released validation scenes (TRO-val-dataset), for the
# eight hands of paper Table 2. A grasp is a success if it passes the Isaac Gym lift test
# (validation/val_lift.py) and does not collide with the scene point cloud
# (validation/collision_check.py, which also reports the diversity of the successful joint values).
# code.patch: the data paths, experiment paths, steps and hand lists of the test loader,
# convert_before_eval.py and val_lift.py are read from environment variables. val_lift.py runs its
# tasks on the GPU in CUDA_VISIBLE_DEVICES. The headless Isaac Gym simulation is created without a
# graphics device.
#
# Stages (each stage runs env first and skips completed steps):
#   env      Creates two conda environments. install.sh of the repository is not used.
#            repro-tro (python 3.10): torch 2.4.1+cu121, pytorch3d 0.7.8 (wheel), jax 0.6.2, jaxlib
#            0.6.2, jaxlie 1.5.0, jaxls 50a58be, the vendored pyroki, theseus-ai 0.2.3 (--no-deps),
#            torchlie, torchkin, torch-cluster, chamfer_distance, bps_torch, chamferdist, accelerate,
#            viser, pymeshlab.
#            repro-tro-isaac (python 3.8): torch 2.4.1+cu121, pytorch-kinematics, pybullet, pytorch3d
#            0.7.8 built from source.
#   infer    Clones the code and applies code.patch. Downloads the weights and the data (SHA-256
#            verified). Runs `python test.py --config config/val.yaml` per hand with the paths
#            overridden, dataset.num_workers=4 (config: 16) and dataset.batch_size=TRO_BS (config: 10).
#            Writes out/val/<hand>/step_820000.pth, the layout that convert_before_eval.py reads.
#   convert  Runs validation/convert_before_eval.py: simplified object URDFs and val_data.json per
#            scene (CPU).
#   isaac    Runs validation/val_lift.py in repro-tro-isaac, then validation/collision_check.py: success
#            rate and diversity per hand. Hands with out/sim/step_820000/<hand>/sr_lift.json are
#            skipped.
#
# Output: collision_check.py prints avg_sr per hand (out/collision_check.log) and writes
#   out/sim/step_820000/<hand>/sr_final_surface_pc.json. The mean of the eight hands is the unweighted
#   average of these values. The script does not print it.
#
# Data: downloaded by the script from https://huggingface.co/datasets/Barrybarry-Smith/TROV2Dataset
#   into $GRASPPANDA_DATA/trov2 as tar.zst archives (17.2 GB, SHA-256 verified, deleted after
#   extraction). zstd is required. infer fetches TRO-val-dataset (17.3 GB extracted; 1,000 object files
#   of 20 scenes per hand, 200 object files for ability_hand) and object_pc (2.7 GB). convert and isaac
#   also fetch object_urdf (24.0 GB).
#   Weights: Google Drive file 1mLTmTMilaS5hLyWo5OskxEn9P96CAVko, linked in the README (4.9 GB).
#   Isaac Gym Preview 4 (isaac stage): download IsaacGym_Preview_4_Package.tar.gz from
#   https://developer.nvidia.com/isaac-gym and set ISAACGYM_TAR to its path.
# Environment: the CUDA extensions (chamferdist; pytorch3d for python 3.8) are built with the CUDA 12
#   toolkit in CUDA_HOME for TORCH_CUDA_ARCH_LIST. CUDA 12.1 requires a host gcc/g++ of version 12 or
#   older. With a newer default compiler, install gcc-12 and g++-12 and set CC=gcc-12 CXX=g++-12. env
#   exits with status 3 before the build if the toolkit or the compiler does not match.
# Time (one RTX 3090): infer about 15 s per object file of 20 scenes, 2.5 to 5.1 h per hand
#   (ability_hand 35 min); convert 46 min on CPU; isaac 3.5 h for the eight hands.
# GPU memory: about 4.7 GB for inference with TRO_BS=1.
#
# Options:
#   HANDS="xhand leaphand"           hands of the stages (default: ability_hand allegro_hand
#                                    barrett_hand dclaw_gripper leaphand shadow_hand schunk_hand xhand)
#   TRO_BS=1                         object files per inference batch
#   ISAACGYM_TAR=<file>              Isaac Gym Preview 4 archive
#   ISAACGYM_GRAPHICS_DEVICE=<id>    graphics device of the headless simulation (default: -1, none)
#   CUDA_HOME=/usr/local/cuda-12.1   CUDA 12 toolkit of the env stage
#   TORCH_CUDA_ARCH_LIST=8.6         CUDA compute capability (8.6: RTX 3090, 8.0: A100)
#   MAX_JOBS=4                       build processes (default 8 for the pytorch3d build of
#                                    repro-tro-isaac)
#
# Usage: bash run.sh [help|check|env|infer|convert|isaac|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init tro-grasp "$@"
COMMIT=449db5a16754412f3f31f516dbf4a601897f58ff
HANDS=${HANDS:-ability_hand allegro_hand barrett_hand dclaw_gripper leaphand shadow_hand schunk_hand xhand}
DS=$DATA_ROOT/trov2
W=$WORK/weights/ckpt
OUT=$WORK/out
ISAACGYM_TAR=${ISAACGYM_TAR:-}
ISAAC_ROOT=$(dirname "$WORK")/_isaacgym # extracted once, shared by the reproductions that use it
CU=${CUDA_HOME:-/usr/local/cuda-12.1}
JOBS=${MAX_JOBS:-} # build processes: MAX_JOBS when set, else 4 (8 for the pytorch3d build of repro-tro-isaac)
NEEDS=(
  "${ISAACGYM_TAR:-$ISAAC_ROOT/isaacgym/python}|Isaac Gym Preview 4, https://developer.nvidia.com/isaac-gym (ISAACGYM_TAR; isaac stage)"
  "$CU/bin/nvcc|CUDA 12 toolkit for the env stage (CUDA_HOME, default /usr/local/cuda-12.1)"
)
if [ "$STAGE" = check ]; then # zstd as the data step finds it: on PATH or in the base environment of conda
  ZSTD=$(PATH=$(conda info --base 2>/dev/null)/bin:$PATH command -v zstd || true)
  NEEDS+=("${ZSTD:-zstd (not found)}|zstd, to extract the dataset archives")
fi
case "$STAGE" in
  help | -h | --help | check | all | env | infer | convert | isaac) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
repro_common_stages

E=$(repro_env_prefix tro)
EI=$(repro_env_prefix tro-isaac)
PY=$E/bin/python
PYI=$EI/bin/python

# env (see the header): the commands below create each environment if it is missing
need_cuda12() { # torch 2.4.1+cu121 builds extensions with a CUDA 12 toolkit only: exit before the build
  "$CU/bin/nvcc" --version 2>/dev/null | grep 'release 12\.' >/dev/null || {
    echo "CUDA_HOME=$CU is not a CUDA 12 toolkit. Set CUDA_HOME to a CUDA 12 toolkit (default /usr/local/cuda-12.1)." >&2
    exit 3
  }
  # nvcc of CUDA 12.1 accepts a host gcc of version 12 or older (torch passes CC to nvcc as -ccbin)
  local gv
  gv=$(gcc_major)
  if [ -n "$gv" ] && [ "$gv" -gt 12 ]; then
    echo "The host compiler ${CC:-gcc} is gcc $gv. CUDA 12.1 requires gcc 12 or older." >&2
    echo "Install gcc-12 and g++-12 and set CC=gcc-12 CXX=g++-12." >&2
    exit 3
  fi
}
# Major version of the host compiler that nvcc gets (CC, else gcc); empty for clang or no compiler
gcc_major() {
  "${CC:-gcc}" -dM -E -x c /dev/null 2>/dev/null |
    awk '/ __clang__ / {c = 1} / __GNUC__ / {g = $3} END {if (!c) print g}'
}
if ! "$PY" -c "import torch, pytorch3d, jax, pyroki, theseus, torch_cluster, viser, yourdfpy, pymeshlab, gdown" 2>/dev/null; then
  need_cuda12
  [ -d "$WORK/code/.git" ] || git clone https://github.com/Barrybarry-Smith/TROGraspV2.git "$WORK/code" # pyroki is vendored there
  git -C "$WORK/code" checkout -q "$COMMIT"
  export CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6} MAX_JOBS=${JOBS:-4}
  P=$E/bin/pip
  [ -x "$PY" ] || conda create -y -n "$(repro_env tro)" -c conda-forge --override-channels python=3.10 pip suitesparse
  "$P" install torch==2.4.1+cu121 torchvision==0.19.1+cu121 --index-url https://download.pytorch.org/whl/cu121
  "$P" install --no-deps --no-index pytorch3d==0.7.8 \
    -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt241/download.html
  "$P" install fvcore iopath matplotlib loguru tqdm pybullet pytorch-kinematics viser fpsample accelerate tensorboard \
    omegaconf yourdfpy trimesh scipy gdown
  "$P" install pymeshlab # validation/convert_before_eval.py imports it (not in install.sh)
  "$P" install torch-cluster -f https://data.pyg.org/whl/torch-2.4.1+cu121.html
  "$P" install torchlie==0.1.0 torchkin==0.1.1 semantic-version==2.10.0 && "$P" install theseus-ai==0.2.3 --no-deps
  # pinned versions; pyroki requires jax>=0.4.0 and jaxls at its default branch
  "$P" install jax==0.6.2 jaxlib==0.6.2 jaxlie==1.5.0 \
    "jaxls @ git+https://github.com/brentyi/jaxls.git@50a58be88c5ef74532f09e3f55268b4f02c490e3"
  "$P" install -e "$WORK/code/third_party/pyroki"
  "$P" install --no-build-isolation "git+https://github.com/otaheri/chamfer_distance" \
    "git+https://github.com/otaheri/bps_torch" chamferdist
fi
if ! "$PYI" -c "import torch, pytorch_kinematics, termcolor, pytorch3d" 2>/dev/null; then
  need_cuda12
  PI=$EI/bin/pip
  [ -x "$PYI" ] || conda create -y -n "$(repro_env tro-isaac)" -c conda-forge --override-channels python=3.8 pip
  "$PI" install torch==2.4.1+cu121 torchvision==0.19.1+cu121 --index-url https://download.pytorch.org/whl/cu121
  "$PI" install matplotlib loguru tqdm pybullet pytorch-kinematics viser fpsample trimesh scipy "numpy<1.24" termcolor fvcore iopath
  # isaac_main.py imports termcolor; utils/rotation.py imports pytorch3d.transforms. pytorch3d has no
  # python 3.8 wheel for torch 2.4.1 and is built from source as in install.sh, pinned to v0.7.8.
  CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6} MAX_JOBS=${JOBS:-8} FORCE_CUDA=1 \
    "$PI" install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8"
fi
if [ "$STAGE" = env ]; then exit 0; fi

# code
[ -d "$WORK/code/.git" ] || git clone https://github.com/Barrybarry-Smith/TROGraspV2.git "$WORK/code"
git -C "$WORK/code" checkout -q "$COMMIT"
git -C "$WORK/code" apply --reverse --check "$HERE/code.patch" 2>/dev/null || git -C "$WORK/code" apply "$HERE/code.patch"

# weights
if [ ! -s "$W/eight_hand.pth" ]; then
  mkdir -p "$WORK/weights"
  "$E/bin/gdown" -q 1mLTmTMilaS5hLyWo5OskxEn9P96CAVko -O "$WORK/weights/ckpt.zip"
  repro_sha256 "$WORK/weights/ckpt.zip" c1f04ad427af55746b8662abaca329462f770828f0cdf7d1ba1ebe5f643cf5e5
  (cd "$WORK/weights" && "$PY" -c "import zipfile; zipfile.ZipFile('ckpt.zip').extractall('.')") && rm "$WORK/weights/ckpt.zip"
fi
sha256sum -c --quiet <<EOF
7933c59d21bb1ee46c6da7405592b68e7ed734258aae2b73871bdf0d35dcfd76  $W/eight_hand.pth
7916a1046d5873eb390950ece37b136d9e04ea72f30c0e81989e9db957110488  $W/env.ckpt
e4381731632dc687c909f4e208f7392321844153952bb647f19aff3b50f5ed4f  $W/object.ckpt
EOF

# data: each archive is verified against the SHA-256 value below (source: supplementary_sha256sums.txt of
# the dataset); the script exits if an archive differs
B=https://huggingface.co/datasets/Barrybarry-Smith/TROV2Dataset/resolve/main
archive_sha256() {
  case $1 in
    TRO-val-dataset) echo 03fe12733560cce482e928749b3d9aecf210b8fde70c2eb2c69a843407e7b5de ;;
    object_pc) echo 7334a3ca9d6247f356c79caf818a1eeaa360591037ed61c72d12b387cc25609b ;;
    object_urdf) echo 81d6b673fba5fa9f517d72ab3c82c0d56d343e048e4802ce020131b73ffada98 ;;
  esac
}
mkdir -p "$DS/tar_shards"
NEED="TRO-val-dataset object_pc"
[ "$STAGE" = infer ] || NEED="$NEED object_urdf" # URDFs only for convert and isaac
for n in $NEED; do
  [ -f "$DS/.$n.extracted" ] && continue
  f=$DS/tar_shards/$n.tar.zst
  [ -s "$f" ] || { curl -sSfL -C - -o "$f.part" "$B/tar_shards/$n.tar.zst" && mv "$f.part" "$f"; }
  repro_sha256 "$f" "$(archive_sha256 "$n")"
  PATH=$(conda info --base)/bin:$PATH tar -I zstd -xf "$f" -C "$DS" && touch "$DS/.$n.extracted" && rm "$f"
done

export TRO_OBJECT_PC_ROOT=$DS/object_pc TRO_OBJECT_URDF_ROOT=$DS/object_urdf TRO_VAL_ROOT=$DS/TRO-val-dataset \
  TRO_EXP_ROOT=$OUT TRO_STEPS=820000 TRO_HANDS="$HANDS" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4" JAX_PLATFORMS=cpu # pyroki IK: CPU JAX, 4 threads
cd "$WORK/code"
mkdir -p "$OUT"
if repro_stage infer; then
  for h in $HANDS; do
    f=$OUT/val/$h/step_820000.pth
    [ -s "$f" ] && continue
    "$PY" test.py --config config/val.yaml dataset.data_root="$DS/TRO-val-dataset" dataset.hand_type="$h" \
      test.embodiment="$h" test.save_path="$f" test.ckpt="$W/eight_hand.pth" dataset.num_workers=4 dataset.batch_size="${TRO_BS:-1}" \
      vqvae.object_pretrain="$W/object.ckpt" vqvae.env_pretrain="$W/env.ckpt" 2>&1 |
      grep -v "^Test batch" | tee "$OUT/infer_$h.log" | tail -4
    [ -s "$f" ]
  done
fi
if repro_stage convert; then
  TRO_WORKERS=4 "$PY" validation/convert_before_eval.py | tee "$OUT/convert.log"
fi
# Isaac Gym Preview 4 (NVIDIA license, not redistributable) into repro-tro-isaac, as an editable install
isaac_install() {
  if [ ! -d "$ISAAC_ROOT/isaacgym/python" ]; then
    if [ -z "$ISAACGYM_TAR" ]; then
      echo "Isaac Gym Preview 4 is required. Download IsaacGym_Preview_4_Package.tar.gz from" >&2
      echo "https://developer.nvidia.com/isaac-gym and set ISAACGYM_TAR to its path." >&2
      exit 3
    fi
    rm -rf "$ISAAC_ROOT.part"
    mkdir -p "$ISAAC_ROOT.part" "$ISAAC_ROOT"
    tar -xf "$ISAACGYM_TAR" -C "$ISAAC_ROOT.part"
    mv "$ISAAC_ROOT.part/isaacgym" "$ISAAC_ROOT/" && rm -rf "$ISAAC_ROOT.part"
  fi
  LD_LIBRARY_PATH=$EI/lib:${LD_LIBRARY_PATH:-} "$PYI" -c "import isaacgym" >/dev/null 2>&1 ||
    "$EI/bin/pip" install -e "$ISAAC_ROOT/isaacgym/python"
}
if repro_stage isaac; then
  isaac_install
  # hands with sr_lift.json are skipped: the lift test is not deterministic, and a second run overwrites
  # the recorded values
  TODO=""
  for h in $HANDS; do [ -s "$OUT/sim/step_820000/$h/sr_lift.json" ] || TODO="$TODO $h"; done
  [ -n "$TODO" ] || {
    echo "every hand has a result (out/sim/step_820000/<hand>/sr_lift.json)"
    exit 0
  }
  export TRO_HANDS="${TODO# }"
  # val_lift.py starts `python validation/validation/isaac_main.py`: the Isaac environment comes first on PATH
  PATH=$EI/bin:$PATH LD_LIBRARY_PATH=$EI/lib:${LD_LIBRARY_PATH:-} TRO_WORKERS=1 \
    "$PYI" validation/val_lift.py | tee -a "$OUT/val_lift.log"
  "$PY" validation/collision_check.py --sim-root "$OUT/sim" --pred-root "$OUT/val" --steps step_820000 \
    --robot-names $TRO_HANDS --max-workers 1 | tee -a "$OUT/collision_check.log"
fi
