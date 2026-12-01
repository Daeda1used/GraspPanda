#!/usr/bin/env bash
# DexGraspNet 2.0 (CoRL 2024): released LEAP-hand weights on the DexGraspNet 2.0 benchmark
#
# Runs the official implementation (PKU-EPIC/DexGraspNet2 at 26ecd76) with the released weights
# (checkpoint OURS, ckpt_50000.pth of DexGraspNet2.0-ckpts.tar) on the benchmark of paper Table 1:
# GraspNet-1Billion objects in the Dense (scenes 100-189), Loose (200-379) and Random (every 5th of
# 9000-9895) test scenes, and ShapeNet objects in the ACRONYM test scenes with acronym in SPLITS. The
# top-scored grasp of each view goes through the Isaac Gym lift test.
# code.patch: the headless Isaac Gym simulation is created without a graphics device.
#
# Stages (each stage runs env and setup first and skips completed steps):
#   env            Creates the conda environment repro-dexgn2 (python 3.8 for Isaac Gym Preview 4),
#                  shared with ../cadgrasp and ../../parallel_jaw/dexgraspnet2-gripper: torch
#                  2.0.1+cu117, pytorch3d 0.7.4 (wheel), MinkowskiEngine 0.5.4 (NVIDIA 02fc608 with
#                  thrust #include lines added to four source files, CUDA 11.8, conda-forge openblas),
#                  TorchSDF 3f3f83d, torchprimitivesdf c65aae4, nflows 26388ed (nkolot fork), diffusers
#                  0.27.2, graspnetAPI, numpy 1.23.5.
#   isaac-install  Installs Isaac Gym Preview 4 from ISAACGYM_TAR into repro-dexgn2. The archive is
#                  extracted once and shared.
#   setup          Clones the code and applies code.patch. Copies the checkpoints from the dataset to the
#                  work folder (prediction writes its results next to the checkpoint) and verifies their
#                  SHA-256. Creates a data folder of links into the dataset. The dataset folder is not
#                  modified.
#   prep           README "collect network input": src/preprocess/compute_network_input_all.py for the
#                  three GraspNet-1Billion ranges, and for the ACRONYM scenes with acronym in SPLITS.
#                  README "compute edges" (src/preprocess/compute_edges.py) runs for the ACRONYM scenes.
#                  The GraspNet-1Billion scenes of the dataset include realsense/edge_gt (256 maps per
#                  scene).
#   predict        Runs src/eval/predict_dexterous.py per scene with the arguments of
#                  predict_dexterous_all.py: leap_hand.urdf, 1024 grasps, stride 32, strategy ours,
#                  seed 0.
#   isaac          Runs src/eval/evaluate_dexterous_all.py per dataset and split with ISAAC_WORKERS
#                  evaluator processes on the GPU, then print_dexterous_results.py. Writes
#                  out/isaac_results.txt.
#
# Data: https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0 extracted into
#   $GRASPPANDA_DATA/dexgraspnet2:
#     DexGraspNet2.0-ckpts/   DexGraspNet2.0-ckpts.tar
#     scenes/                 test scenes 0100-0189, 0200-0379 and every 5th of 9000-9895
#                             (scenes_*.tar.gz)
#     meshdata/               meshdata.tar.gz (isaac stage)
#     acronym_test_scenes/    acronym_test_scenes.tar.gz (with acronym in SPLITS)
#     acronym/                acronym.tar.gz (with acronym in SPLITS)
#   Isaac Gym Preview 4 (isaac stage): download IsaacGym_Preview_4_Package.tar.gz from
#   https://developer.nvidia.com/isaac-gym and set ISAACGYM_TAR to its path.
# Environment: MinkowskiEngine, TorchSDF and torchprimitivesdf are built with the CUDA 11 toolkit in
#   CUDA_HOME for TORCH_CUDA_ARCH_LIST. CUDA 11.8 requires a host gcc/g++ of version 11 or older. With a
#   newer default compiler, install gcc-11 and g++-11 and set CC=gcc-11 CXX=g++-11. env exits with
#   status 3 before the build if the toolkit or the compiler does not match.
# Time (one RTX 3090): predict 4.6 min per scene on average (3.0 to 6.5 min), isaac about 50 s per
#   scene with two evaluator processes.
# GPU memory: predict allocates 2.44 GiB per step of 32 views, in addition to about 2.9 GiB reserved.
#
# Options:
#   SPLITS="graspnet:dense graspnet:loose graspnet:random"
#                                    splits of predict and isaac (default: these three); add acronym
#                                    for the ShapeNet scenes, which prep then prepares. Their
#                                    evaluation requires files that the dataset does not include
#                                    (README.md, Notes)
#   SCENES="0100 0101"               GraspNet-1Billion scenes that setup links and prep checks
#                                    (default: all test scenes)
#   SMOKE=1                          predict and isaac on one scene per split
#   NCPU=16                          preprocessing processes
#   ISAAC_WORKERS=2                  evaluator processes on the GPU
#   ISAACGYM_TAR=<file>              Isaac Gym Preview 4 archive
#   ISAACGYM_GRAPHICS_DEVICE=<id>    graphics device of the headless simulation (default: -1, none)
#   CUDA_HOME=/usr/local/cuda-11.8   CUDA 11 toolkit of the env stage
#   TORCH_CUDA_ARCH_LIST=8.6         CUDA compute capability (8.6: RTX 3090, 8.0: A100)
#   MAX_JOBS=4                       build processes
#
# Usage: bash run.sh [help|check|env|isaac-install|setup|prep|predict|isaac|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init dexgraspnet2 "$@"
COMMIT=26ecd76121e3c8218ad53db9840cf34f6b81b076
SRC=$DATA_ROOT/dexgraspnet2 # the extracted dataset, read only
DATA=$WORK/data             # ./data of the code: links into SRC plus the preprocessing outputs
W=$WORK/weights
SPLITS=${SPLITS:-graspnet:dense graspnet:loose graspnet:random}
ISAACGYM_TAR=${ISAACGYM_TAR:-}
ISAAC_ROOT=$(dirname "$WORK")/_isaacgym # extracted once, shared by the reproductions that use it
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
HF=https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0
NEEDS=(
  "$SRC/DexGraspNet2.0-ckpts/OURS/ckpt/ckpt_50000.pth|DexGraspNet2.0-ckpts.tar of $HF"
  "$SRC/scenes/scene_0100/realsense|the test scenes of $HF"
  "$SRC/meshdata|meshdata.tar.gz of $HF (isaac stage)"
  "${ISAACGYM_TAR:-$ISAAC_ROOT/isaacgym/python}|Isaac Gym Preview 4, https://developer.nvidia.com/isaac-gym (ISAACGYM_TAR; isaac stage)"
  "$CU/bin/nvcc|CUDA 11 toolkit for the env stage (CUDA_HOME, default /usr/local/cuda-11.8)"
)
case " $SPLITS " in
  *" acronym "*)
    NEEDS+=("$SRC/acronym_test_scenes|acronym_test_scenes.tar.gz of $HF")
    NEEDS+=("$SRC/acronym/meshes|acronym.tar.gz of $HF (isaac stage)")
    ;;
esac
case "$STAGE" in
  help | -h | --help | check | all | env | isaac-install | setup | prep | predict | isaac) ;;
  *)
    echo "unknown stage '$STAGE': see bash run.sh help" >&2
    exit 2
    ;;
esac
repro_common_stages

E=$(repro_env_prefix dexgn2)
PY=$E/bin/python
PIP=$E/bin/pip

# clone_at <url> <folder> <commit>
clone_at() {
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
}

# Major version of the host compiler that nvcc gets (CC, else gcc); empty for clang or no compiler
gcc_major() {
  "${CC:-gcc}" -dM -E -x c /dev/null 2>/dev/null |
    awk '/ __clang__ / {c = 1} / __GNUC__ / {g = $3} END {if (!c) print g}'
}

make_env() {
  local mods="torch, pytorch3d, MinkowskiEngine, torchsdf, torchprimitivesdf, diffusers, graspnetAPI, nflows"
  "$PY" -c "import $mods" 2>/dev/null && return 0
  # torch 2.0.1+cu117 builds extensions with a CUDA 11 toolkit only: exit before the build
  "$CU/bin/nvcc" --version 2>/dev/null | grep 'release 11\.' >/dev/null || {
    echo "CUDA_HOME=$CU is not a CUDA 11 toolkit. Set CUDA_HOME to a CUDA 11 toolkit (default /usr/local/cuda-11.8)." >&2
    exit 3
  }
  # nvcc of CUDA 11.8 accepts a host gcc of version 11 or older (torch passes CC to nvcc as -ccbin)
  local gv
  gv=$(gcc_major)
  if [ -n "$gv" ] && [ "$gv" -gt 11 ]; then
    echo "The host compiler ${CC:-gcc} is gcc $gv. CUDA 11.8 requires gcc 11 or older." >&2
    echo "Install gcc-11 and g++-11 and set CC=gcc-11 CXX=g++-11." >&2
    exit 3
  fi
  [ -x "$PY" ] || conda create -y -n "$(repro_env dexgn2)" -c conda-forge --override-channels python=3.8 pip openblas
  export CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6} MAX_JOBS=${MAX_JOBS:-4}
  "$PIP" install "pip<24.1" "setuptools<70" wheel ninja
  "$PIP" install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117
  "$PIP" install --no-deps --no-index pytorch3d==0.7.4 \
    -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt201/download.html
  "$PIP" install fvcore iopath plotly transforms3d open3d==0.17.0 urdf_parser_py tensorboard coacd rich ikpy einops \
    "diffusers==0.27.2" "huggingface_hub<0.26" wandb PyOpenGL glfw pyglm healpy rtree trimesh h5py scipy "numpy==1.23.5" \
    pytorch-kinematics hydra-core omegaconf termcolor fire loguru scikit-image scikit-learn opencv-python-headless \
    "pytorch-lightning<2.3" k3d gdown "ruamel.yaml<0.18" colorlog setproctitle multiprocess
  "$PIP" install graspnetAPI autolab_core cvxopt grasp_nms --no-deps
  local B=$WORK/build f inc
  clone_at https://github.com/wrc042/TorchSDF.git "$B/TorchSDF" 3f3f83d83dc9a083a1f8a08f1e3f89b8480c2700
  clone_at https://github.com/mzhmxzh/torchprimitivesdf.git "$B/torchprimitivesdf" c65aae4281fd617a8c071a43234c30f6b4eada1a
  (cd "$B/TorchSDF" && "$PIP" install --no-build-isolation -e .)
  (cd "$B/torchprimitivesdf" && "$PIP" install --no-build-isolation -e .)
  "$PIP" install "git+https://github.com/nkolot/nflows.git@26388ed7780e7548ab1a7803ec50b0f0b779f254"
  rm -rf "$B/MinkowskiEngine"
  clone_at https://github.com/NVIDIA/MinkowskiEngine.git "$B/MinkowskiEngine" 02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
  inc='#include <thrust/execution_policy.h>\n#include <thrust/sort.h>\n#include <thrust/unique.h>'
  inc+='\n#include <thrust/remove.h>\n#include <thrust/count.h>'
  for f in src/convolution_kernel.cuh src/coordinate_map_gpu.cu src/spmm.cu src/3rdparty/concurrent_unordered_map.cuh; do
    sed -i "1i $inc" "$B/MinkowskiEngine/$f"
  done
  (cd "$B/MinkowskiEngine" && LIBRARY_PATH=$E/lib CPATH=$E/include "$PY" setup.py install --force_cuda \
    --blas=openblas --blas_include_dirs="$E/include" --blas_library_dirs="$E/lib" --cuda_home="$CU")
  rm -rf "$B/MinkowskiEngine"
}

# Isaac Gym Preview 4 (NVIDIA license, not redistributable) into repro-dexgn2, as an editable install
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
  LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} "$PY" -c "import isaacgym" >/dev/null 2>&1 ||
    "$PIP" install -e "$ISAAC_ROOT/isaacgym/python"
}

make_env
if [ "$STAGE" = env ]; then exit 0; fi
if [ "$STAGE" = isaac-install ]; then
  isaac_install
  exit 0
fi

# code
[ -d "$WORK/code/.git" ] || git clone https://github.com/PKU-EPIC/DexGraspNet2.git "$WORK/code"
# checkout only when needed: callers that start together (../cadgrasp ibs shards) would race on git's index lock
[ "$(git -C "$WORK/code" rev-parse HEAD)" = "$COMMIT" ] || git -C "$WORK/code" checkout -q "$COMMIT"
git -C "$WORK/code" apply --reverse --check "$HERE/code.patch" 2>/dev/null || git -C "$WORK/code" apply "$HERE/code.patch"
# weights
for m in OURS BASELINE_ISAGrasp BASELINE_GraspTTA; do
  [ -s "$W/$m/ckpt/ckpt_50000.pth" ] || {
    mkdir -p "$W"
    cp -r "$SRC/DexGraspNet2.0-ckpts/$m" "$W/"
  }
done
sha256sum -c --quiet <<EOF
a081f8ed57bbf855d63fe29b2f06ae71995c1eea57d78884a501a4c69cab6a4b  $W/OURS/ckpt/ckpt_50000.pth
a329ba221464cde45499a0250dd8683096d967f0788c641c25e2a7f04368d139  $W/BASELINE_ISAGrasp/ckpt/ckpt_50000.pth
f9c12d0e76189dc03798e3b5eee3809360305da470323887dd31c40a4c2a5785  $W/BASELINE_GraspTTA/ckpt/ckpt_50000.pth
EOF

# data folder: links into the dataset; the code reads ./data after changing to its root
mkdir -p "$DATA/scenes"
ln -sfn "$DATA" "$WORK/code/data"
for d in meshdata acronym dex_graspness_new dex_grasps_new gripper_graspness gripper_grasps; do
  [ -e "$SRC/$d" ] && [ ! -e "$DATA/$d" ] && ln -s "$SRC/$d" "$DATA/$d"
done
# ACRONYM test scenes: the preprocessing writes network_input_<split>/ next to them, so a folder of links
mkdir -p "$DATA/acronym_test_scenes"
for s in "$SRC"/acronym_test_scenes/*; do
  [ -e "$s" ] || continue
  [ -e "$DATA/acronym_test_scenes/${s##*/}" ] || ln -s "$s" "$DATA/acronym_test_scenes/"
done
if [ -e "$DATA/meshdata" ]; then ln -sfn meshdata "$DATA/models"; fi
IDS=${SCENES:-$(seq -f %04g 100 189; seq -f %04g 200 379; seq -f %04g 9000 5 9899)}
have=()
missing=0
for i in $IDS; do
  s=$SRC/scenes/scene_$i/realsense
  o=$DATA/scenes/scene_$i/realsense
  if [ -d "$s" ]; then
    mkdir -p "$o"
    for f in "$s"/*; do [ -e "$o/${f##*/}" ] || ln -s "$f" "$o/"; done
    # The other entries of the scene folder (object_id_list.txt, rs_wrt_kn.npy, kinect/): the
    # gripper evaluation of graspnetAPI reads scenes/scene_XXXX/object_id_list.txt.
    for f in "$SRC/scenes/scene_$i"/*; do
      [ "${f##*/}" = realsense ] || [ -e "$DATA/scenes/scene_$i/${f##*/}" ] || ln -s "$f" "$DATA/scenes/scene_$i/"
    done
    have+=("$i")
  else
    missing=$((missing + 1))
  fi
done
echo "test scenes found: ${#have[@]}; not in $SRC/scenes: $missing"
[ -e "$DATA/meshdata" ] || echo "meshdata (object meshes, required by the isaac stage) is not in $SRC"
if [ "$STAGE" = setup ]; then exit 0; fi

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# compute_network_input_all.py and the evaluation launchers run `python src/...` through os.system: the
# python of the environment comes first on PATH. The launchers continue when a child process fails.
export PATH=$E/bin:$PATH
cd "$WORK/code"
NCPU=${NCPU:-16} # preprocessing processes (README: compute_network_input_all.py default 60)
acronym() { case " $SPLITS " in *" acronym "*) return 0 ;; *) return 1 ;; esac }
# Scenes whose object masks (label_gt) are empty in some views: compute_network_input.py stops at the
# first such view and writes no network input, and the official scripts skip these scenes (README, Notes)
EMPTY_MASKS="0235 0240 0246 0309 0346 0347 0362 0364 9540 9745 9760"
if repro_stage prep; then
  for i in "${have[@]}"; do
    [ "$(ls "$SRC/scenes/scene_$i/realsense/edge_gt" | wc -l)" = 256 ] || {
      echo "scene_$i: edge_gt incomplete"
      exit 3
    }
  done
  for r in "100 190" "200 380" "9000 9900"; do
    read -r a b <<<"$r"
    "$PY" src/preprocess/compute_network_input_all.py --dataset graspnet \
      --scene_id_start "$a" --scene_id_end "$b" --n_cpu "$NCPU"
  done
  if acronym; then
    # compute_edges.py rewrites every scene's 256 edge maps: run it only when some are missing
    ne=0
    for sp in dense random loose; do
      for s in "$SRC"/acronym_test_scenes/test_acronym_$sp/*.npz; do
        n=$(basename "$s" .npz)
        [ "$(ls "$DATA/acronym_test_scenes/network_input_$sp/$n/realsense/edge_gt" 2>/dev/null | wc -l)" = 256 ] || ne=$((ne + 1))
      done
    done
    [ "$ne" = 0 ] || "$PY" src/preprocess/compute_edges.py --dataset acronym
    "$PY" src/preprocess/compute_network_input_all.py --dataset acronym --n_cpu "$NCPU"
  fi
  # the launchers do not report the errors of their child processes: check that every input exists
  miss=0
  for i in "${have[@]}"; do
    [ -f "$DATA/scenes/scene_$i/realsense/network_input.npz" ] && continue
    case " $EMPTY_MASKS " in
      *" $i "*) echo "scene_$i: no network input (object masks empty in some views)" ;;
      *)
        echo "missing network_input: scene_$i"
        miss=$((miss + 1))
        ;;
    esac
  done
  if acronym; then
    for sp in dense random loose; do
      for s in "$SRC"/acronym_test_scenes/test_acronym_$sp/*.npz; do
        n=$(basename "$s" .npz)
        [ "$(ls "$DATA/acronym_test_scenes/network_input_$sp/$n/realsense/edge_gt" 2>/dev/null | wc -l)" = 256 ] || {
          echo "missing edges: $n"
          miss=$((miss + 1))
        }
        [ -n "$(ls "$DATA/acronym_test_scenes/network_input_$sp/$n/realsense/"*.npz 2>/dev/null)" ] || {
          echo "missing network_input: $n"
          miss=$((miss + 1))
        }
      done
    done
  fi
  echo "preprocessing check: $miss missing"
  [ "$miss" = 0 ]
fi

# scenes of predict and isaac: GraspNet-1Billion splits as in evaluate_dexterous_all.py
ACR_NAMES=$(
  for i in $(seq 0 99); do echo "scene_dense_$i"; done
  for i in $(seq 0 89); do echo "scene_random_$i"; done
  for i in $(seq 0 29); do echo "scene_loose_$i"; done
)
if [ "${SMOKE:-0}" = 1 ]; then
  GN_SCENES="0100 0200 9000"
  ACR_NAMES="scene_dense_0 scene_random_0 scene_loose_0"
else
  GN_SCENES=""
  for x in $SPLITS; do
    case $x in
      graspnet:dense) GN_SCENES="$GN_SCENES $(seq -f %04g 100 189 | tr '\n' ' ')" ;;
      graspnet:loose) GN_SCENES="$GN_SCENES $(seq -f %04g 200 379 | tr '\n' ' ')" ;;
      graspnet:random) GN_SCENES="$GN_SCENES $(seq -f %04g 9000 5 9899 | tr '\n' ' ')" ;;
    esac
  done
fi
acronym || ACR_NAMES=""
CKPT=$W/OURS/ckpt/ckpt_50000.pth
PRED=(src/eval/predict_dexterous.py --ckpt_path "$CKPT" --device cuda:0
  --urdf_path robot_models/urdf/leap_hand.urdf --meta_path robot_models/meta/leap_hand/meta.yaml
  --camera realsense --grasp_num 1024 --seed 0 --overwrite 1 --stride 32 --strategy ours)
mkdir -p "$WORK/out"
if repro_stage predict; then
  # the commands predict_dexterous_all.py builds (README: predict_dexterous_all_cates.py), without its
  # CUDA_VISIBLE_DEVICES={gpu} prefix: the GPU is the one in CUDA_VISIBLE_DEVICES (cuda:0 inside)
  for i in $GN_SCENES; do
    [ -f "$W/OURS/results/scene_$i/.done" ] && continue
    "$PY" "${PRED[@]}" --scene_id "scene_$i" --scene_num 1 --dataset graspnet --all_scene_ids_acronym None
    # predict_dexterous.py catches its own errors and continues: mark only scenes with grasps; a scene
    # without network input gets no folder, as with the official launcher
    if [ -s "$W/OURS/results/scene_$i/grasps.npz" ]; then
      touch "$W/OURS/results/scene_$i/.done"
    else
      echo "no grasps for scene_$i"
      rmdir "$W/OURS/results/scene_$i" 2>/dev/null || true
    fi
  done
  if [ -n "$ACR_NAMES" ] && [ ! -f "$W/OURS/results_acronym/.done" ]; then # predict_dexterous_all.py --dataset acronym, in one process
    NA=$(echo $ACR_NAMES | wc -w)
    "$PY" "${PRED[@]}" --scene_id 0 --scene_num $((NA + 1)) --dataset acronym --all_scene_ids_acronym $ACR_NAMES
    na=0
    for n in $ACR_NAMES; do
      if [ -s "$W/OURS/results_acronym/$n/grasps.npz" ]; then na=$((na + 1)); else echo "no grasps for $n"; fi
    done
    echo "ACRONYM scenes with grasps: $na of $NA"
    [ "${SMOKE:-0}" = 1 ] || [ "$na" != "$NA" ] || touch "$W/OURS/results_acronym/.done"
  fi
  ln -sfn "$W/OURS/results" "$WORK/out/predictions_OURS"
  ln -sfn "$W/OURS/results_acronym" "$WORK/out/predictions_OURS_acronym"
fi
if repro_stage isaac; then
  [ -e "$DATA/meshdata" ] || {
    echo "meshdata is missing: extract meshdata.tar.gz of $HF into $SRC" >&2
    exit 3
  }
  isaac_install
  export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-}
  # README: evaluate_dexterous_all_cates.py (= evaluate_dexterous_all.py per dataset and split);
  # ISAAC_WORKERS evaluator processes share the GPU (--gpu_list 0 repeated; cuda:0 inside)
  GL=$(for _ in $(seq 1 "${ISAAC_WORKERS:-2}"); do printf "0 "; done)
  if [ "${SMOKE:-0}" = 1 ]; then # the command evaluate_dexterous_all.py builds, for one scene per split
    for x in "graspnet dense scene_0100" "graspnet loose scene_0200" "graspnet random scene_9000" \
      "acronym dense scene_dense_0" "acronym random scene_random_0" "acronym loose scene_loose_0"; do
      read -r ds split scene <<<"$x"
      [ "$ds" = graspnet ] || [ -n "$ACR_NAMES" ] || continue
      "$PY" src/eval/evaluate_dexterous.py --ckpt_path_list "$CKPT" --device cuda:0 \
        --robot_name leap_hand --scene_id "$scene" --seed 0 --evaluator SimulationEvaluator --headless 1 --batch_size 100 \
        --overwrite 0 --dataset "$ds" --split "$split" --strategy ours
    done
    exit 0
  fi
  for ds in graspnet acronym; do
    for split in dense random loose; do # --overwrite 0: scenes already scored are kept
      case " $SPLITS " in *" $ds:$split "* | *" $ds "*) ;; *) continue ;; esac
      "$PY" src/eval/evaluate_dexterous_all.py --ckpt_path_list "$CKPT" --gpu_list $GL \
        --dataset "$ds" --split "$split" --overwrite 0
    done
  done
  mkdir -p "$W/OURS/results_acronym" # print_dexterous_results.py lists this folder in every run
  "$PY" src/eval/print_dexterous_results.py --ckpt_path "$CKPT" | tee "$WORK/out/isaac_results.txt"
fi
