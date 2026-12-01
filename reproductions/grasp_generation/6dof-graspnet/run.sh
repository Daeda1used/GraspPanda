#!/usr/bin/env bash
# 6-DoF GraspNet (ICCV 2019): grasp generation on the EquiGraspFlow benchmark.
#
# Runs the GAN sampler of the official implementation (NVlabs/6dof-graspnet at cd08b6c, TensorFlow)
# with the released ACRONYM_GAN weights (CC BY-NC-SA 2.0) on the inputs of ../equigraspflow: 83
# ACRONYM Laptop, Mug, Bowl and Pencil test objects, 3 rotations per object, full point clouds
# (EquiGraspFlow Table 1b) and partial point clouds from 3 viewpoints (Table 5b). Grasp success is
# measured in Isaac Gym with the evaluator of SE(3)-DiffusionFields, through
# ../equigraspflow/run.sh isaac.
#
# Stages (env, code and weights run before every other stage; completed steps are skipped):
#   env                 Creates the conda environment repro-6dgn: Python 3.8, nvidia-tensorflow
#                       1.15.5+nv21.12 installed with --no-deps, conda-forge cudatoolkit 11.5,
#                       cudnn 8.3 and nccl 2.11, pyrender 0.1.45 (EGL).
#   code                Clones NVlabs/6dof-graspnet at cd08b6c and charlesq34/pointnet2 at 4292663
#                       (into code/pointnet2), converts the three tf_ops wrappers with
#                       lib2to3 -f print and compiles the operators as compile_pointnet_tfops.sh
#                       does, with CUDA 11.8 and -arch from the last entry of TORCH_CUDA_ARCH_LIST.
#   weights             Downloads ACRONYM_GAN, ACRONYM_VAE and ACRONYM_Evaluator from Google Drive
#                       and verifies their SHA-256.
#   egf-inputs-full     Writes, per object, the 3 rotated meshes and a 1024-point cloud on each, in
#                       meters, with the test loader of EquiGraspFlow (AcronymFullPointCloud: test
#                       split, SO(3), 3 rotations, scale 8). Runs ../equigraspflow/run.sh emd first
#                       if its full-cloud outputs are missing.
#   infer-egf-full      Generates 100 grasps per point cloud (4 batches of 25 latents) with the
#                       ACRONYM_GAN sampler, without grasp evaluator and refinement, in the frame
#                       of the point cloud.
#   infer-egf-partial   The same on the partial point clouds that ../equigraspflow saves for its
#                       partial model. Runs its emd stage with MODEL=equigraspflow_partial first if
#                       they are missing.
#   isaac-egf-full      Runs ../equigraspflow/run.sh isaac with EGF_ISAAC_OUT=out/egf_full: the
#                       Isaac Gym evaluator on 100 grasps per input, five batches of 20
#                       environments. SHARD=k/n as in that script.
#   isaac-egf-partial   The same for out/egf_partial.
#   all                 Runs the five stages after weights in order (default). With SHARD set, run
#                       the stages one by one.
#
# Data (under $GRASPPANDA_DATA):
#   equigraspflow/      EquiGraspFlow dataset, downloaded by ../equigraspflow/run.sh data
#
# Requirements:
#   Isaac Gym Preview 4: IsaacGym_Preview_4_Package.tar.gz from https://developer.nvidia.com/isaac-gym,
#   with its path in ISAACGYM_TAR. A GRASPPANDA_REPRO path without dots (Isaac Gym derives the format
#   of an asset from the first dot of its path). A CUDA 11.8 toolkit (CUDA_HOME) and g++ 11 or older.
#   xvfb-run and Mesa for the partial point clouds (see ../equigraspflow).
#
# Time (one RTX 3090):
#   egf-inputs-full     under 1 min (CPU)
#   infer-egf-full      1 min
#   infer-egf-partial   3.4 min
#   isaac-egf-full      5.3 h with 8 parallel shards (41.5 h summed)
#   isaac-egf-partial   9.1 h with 8 parallel shards (65.1 h summed)
# GPU memory:
#   infer-egf-*         2.3 GB in nvidia-smi with TF_MEM_GB=1
#
# Options:
#   SHARD=k/n              Shard k of n of an isaac-egf-* stage (default 0/1).
#   TF_MEM_GB=<GB>         Cap of the TensorFlow GPU memory (default: allocation as needed).
#   ISAACGYM_TAR=<file>    Path of IsaacGym_Preview_4_Package.tar.gz.
#   CUDA_HOME=<dir>        CUDA 11.8 toolkit (default /usr/local/cuda-11.8).
#   TORCH_CUDA_ARCH_LIST   Its last entry sets -arch of the operators (default: compute capability
#                          of the visible GPU).
#
# Usage: bash run.sh [help|check|env|code|weights|egf-inputs-full|infer-egf-full|infer-egf-partial|
#                     isaac-egf-full|isaac-egf-partial|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init 6dof-graspnet "$@"
ISAACGYM_TAR=${ISAACGYM_TAR:-}
NEEDS=(
  "$DATA_ROOT/equigraspflow|EquiGraspFlow dataset: bash ../equigraspflow/run.sh data"
  "${ISAACGYM_TAR:-$(dirname "$WORK")/_isaacgym/isaacgym}|isaac stages: set ISAACGYM_TAR to IsaacGym_Preview_4_Package.tar.gz, https://developer.nvidia.com/isaac-gym"
  "${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|code stage: a CUDA 11.8 toolkit, set CUDA_HOME to it"
  "$(command -v xvfb-run || echo xvfb-run)|partial point clouds: xvfb-run and Mesa (Debian and Ubuntu: apt install xvfb libgl1-mesa-dri libglx-mesa0)"
)
case "$STAGE" in
  help | -h | --help | check | env | code | weights | egf-inputs-full | infer-egf-full | infer-egf-partial | isaac-egf-full | isaac-egf-partial | all) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

if [ "$STAGE" = all ]; then
  for s in egf-inputs-full infer-egf-full infer-egf-partial isaac-egf-full isaac-egf-partial; do bash "$HERE/run.sh" "$s"; done
  exit 0
fi
ENV=$(repro_env 6dgn)
E=$(repro_env_prefix 6dgn)
PY=$E/bin/python
PIP=$E/bin/pip
COMMIT=cd08b6c559e51a187ab65faea6415f51239808b8
PN2=42926632a3c33461aebfbee2d829098b30a23aaa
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
SM=${ARCH##*[; ]} # nvcc takes one architecture: the last entry of the list ("8.0;8.6", "7.5 8.6+PTX" -> 8.6)
SM=${SM%+PTX}
EGF=$HERE/../equigraspflow/run.sh
EGF_WORK=$(dirname "$WORK")/equigraspflow # outputs of ../equigraspflow/run.sh
export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

if ! "$PY" -c "import tensorflow, pyrender" 2>/dev/null; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.8 pip
  conda install -y -n "$ENV" -c conda-forge --override-channels cudatoolkit=11.5 "cudnn=8.3" "nccl=2.11"
  "$PIP" install --no-deps "nvidia-tensorflow==1.15.5+nv21.12" --extra-index-url https://pypi.nvidia.com
  "$PIP" install "numpy<1.19" absl-py astor astunparse "gast==0.3.3" google-pasta keras-applications keras-preprocessing \
    opt-einsum "protobuf<4" "tensorboard<1.16" "tensorflow-estimator==1.15.1" termcolor wrapt grpcio "h5py<3" six wheel
  "$PIP" install pyrender==0.1.45 opencv-python-headless==4.5.5.64 tqdm "python-fcl==0.7.0.5" pyyaml easydict rtree "scipy<1.6" "trimesh==3.17.1" gdown
fi
if [ "$STAGE" = env ]; then exit 0; fi
C=$WORK/code
# checked out only when needed, because parallel shards run this too and a checkout takes the git index lock
[ -d "$C/.git" ] || git clone https://github.com/NVlabs/6dof-graspnet.git "$C"
[ "$(git -C "$C" rev-parse HEAD)" = "$COMMIT" ] || git -C "$C" checkout -q "$COMMIT"
[ -d "$C/pointnet2/.git" ] || git clone https://github.com/charlesq34/pointnet2.git "$C/pointnet2"
[ "$(git -C "$C/pointnet2" rev-parse HEAD)" = "$PN2" ] || git -C "$C/pointnet2" checkout -q "$PN2"
# the test blocks of the three tf_ops wrappers use Python 2 print statements. Each file is converted once, while
# it is unmodified.
for f in tf_ops/sampling/tf_sampling.py tf_ops/grouping/tf_grouping.py tf_ops/3d_interpolation/tf_interpolate.py; do
  if git -C "$C/pointnet2" diff --quiet -- "$f"; then
    (cd "$C/pointnet2" && "$PY" -m lib2to3 -f print -w -n "$f" >/dev/null 2>&1)
  fi
done
if [ ! -s "$C/pointnet2/tf_ops/grouping/tf_grouping_so.so" ] || [ ! -s "$C/pointnet2/tf_ops/sampling/tf_sampling_so.so" ]; then
  case "$("$CU/bin/nvcc" --version 2>/dev/null)" in
    *"release 11."*) ;;
    *)
      echo "the PointNet++ operators require a CUDA 11 toolkit (tested with 11.8) and $CU is not one: set CUDA_HOME" >&2
      exit 3
      ;;
  esac
  TFC=$("$PY" -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))' 2>/dev/null)
  TFL=$("$PY" -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))' 2>/dev/null)
  # shellcheck disable=SC2086  # $TFC and $TFL are lists of compiler flags
  for op in sampling grouping; do
    (cd "$C/pointnet2/tf_ops/$op" && "$CU/bin/nvcc" -std=c++11 -c -o "tf_${op}_g.cu.o" "tf_${op}_g.cu" -I"$CU/include" $TFC -D GOOGLE_CUDA=1 -x cu -Xcompiler -fPIC -arch="sm_${SM//./}" &&
      g++ -std=c++11 -shared -o "tf_${op}_so.so" "tf_${op}.cpp" "tf_${op}_g.cu.o" -I"$CU/include" $TFC -fPIC -L"$E/lib" -lcudart $TFL)
  done
  # shellcheck disable=SC2086
  (cd "$C/pointnet2/tf_ops/3d_interpolation" && g++ -std=c++11 tf_interpolate.cpp -o tf_interpolate_so.so -shared -fPIC $TFC $TFL -O2)
fi
if [ "$STAGE" = code ]; then exit 0; fi

W=$WORK/weights/checkpoints
[ -d "$W/ACRONYM_GAN" ] || (mkdir -p "$WORK/weights" && cd "$WORK/weights" && "$E/bin/gdown" -q --folder 1DMYCz_-RoSZxGtydblpkSMHB9DTCIrkt -O checkpoints)
sha256sum -c --quiet <<EOF
51e07b1b9cd10d52ed828f77f35073aa7ff8d3c32c37f358051db664ceba22dc  $W/ACRONYM_GAN/tf_output/model-2241334.data-00000-of-00001
e27fb52983e78eac8a40a5bc3f1f1fc428a940c035bcd69dca29d34c5d3a1e44  $W/ACRONYM_Evaluator/tf_output/model-733578.data-00000-of-00001
4d1157d160d2b4ba2d9c4a085f7744eb4f582c52e81c8c85421122e4e32af6f6  $W/ACRONYM_VAE/tf_output/model-4004506.data-00000-of-00001
EOF
if [ "$STAGE" = weights ]; then exit 0; fi

# EquiGraspFlow benchmark (CoRL 2024, Table 1b full and Table 5b partial point clouds) on the inputs of
# ../equigraspflow: 83 test objects x 3 Super-Fibonacci rotations (x 3 viewpoints for partial clouds). ACRONYM_GAN
# sampler, 100 grasps per input cloud, evaluated by the isaac stage of ../equigraspflow.
case "$STAGE" in
  *egf-full | egf-inputs-full) V=full ;;
  *egf-partial) V=partial ;;
esac
EO=$WORK/out/egf_$V
mkdir -p "$EO/grasps"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
if [ "$STAGE" = egf-inputs-full ]; then
  [ -f "$EGF_WORK/out/equigraspflow_full/emd.done" ] || MODEL=equigraspflow_full bash "$EGF" emd
  mkdir -p "$EO/inputs"
  ln -s "$DATA_ROOT/equigraspflow" "$T/dataset" # the loader reads 'dataset'
  cat >"$T/dump.py" <<'PY'
import glob, os, sys, numpy as np
from omegaconf import OmegaConf
egf, out = sys.argv[1], sys.argv[2]; sys.path.insert(0, f'{egf}/code')
from loaders import get_dataset
cfg = OmegaConf.load(f'{egf}/weights/equigraspflow_full/equigraspflow_full.yml').data.test.dataset; cfg.split = 'test'
ds = get_dataset(cfg); sc = ds.scale; offs = []
for t, idxs, pcs, meshes in zip(ds.obj_types, ds.obj_idxs_types, ds.pc_list_types, ds.mesh_list_types):
    for i, pc_rots, mesh_rots in zip(idxs, pcs, meshes):
        V = np.stack([np.asarray(m.vertices) / sc for m in mesh_rots]); F = np.asarray(mesh_rots[0].triangles)
        # Same object, rotations and faces as the meshes of ../equigraspflow. The loader centers each mesh on its
        # sampled cloud, so the two differ by a translation below 1 cm, which the assertion verifies.
        ref = np.load(f'{egf}/out/equigraspflow_full/grasps/{t}_{i:03d}.npz'); off = (V - ref['vertices']).mean(axis=1, keepdims=True)
        assert (ref['triangles'] == F).all() and np.allclose(V - off, ref['vertices'], atol=1e-6) and np.abs(off).max() < 0.01, (t, i, off)
        offs.append(float(np.linalg.norm(off, axis=-1).max()))
        np.savez_compressed(f'{out}/{t}_{i:03d}.npz', pcs=np.asarray(pc_rots).transpose(0, 2, 1) / sc, vertices=V, triangles=F)
print(len(glob.glob(f'{out}/*.npz')), 'objects; center offset against ../equigraspflow: max %.4f m, mean %.4f m' % (max(offs), np.mean(offs)))
PY
  (cd "$T" && "$(repro_env_prefix grasp-generation)/bin/python" "$T/dump.py" "$EGF_WORK" "$EO/inputs")
  exit 0
fi
if [ "$STAGE" = infer-egf-$V ]; then
  IN=$EO/inputs
  if [ "$V" = partial ]; then
    IN=$EGF_WORK/out/equigraspflow_partial/grasps
    [ -f "$EGF_WORK/out/equigraspflow_partial/emd.done" ] || MODEL=equigraspflow_partial bash "$EGF" emd
  fi
  [ "$(ls "$IN"/*.npz 2>/dev/null | wc -l)" = 83 ] || {
    echo "inputs missing in $IN (83 objects expected)" >&2
    exit 3
  }
  cat >"$T/infer_egf.py" <<'PY'
import glob, json, os, sys, time, types, numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.join(os.getcwd(), 'pointnet2', 'utils'))
import tensorflow as tf
# train.py, which grasp_estimator imports, requires mayavi or horovod at import time. Inference uses neither.
# The stand-in module for horovod.tensorflow raises if any of its attributes is used.
_h = types.ModuleType('horovod'); _ht = types.ModuleType('horovod.tensorflow')
_ht.__getattr__ = lambda a: (_ for _ in ()).throw(RuntimeError(f'horovod.tensorflow.{a} is a stub'))
_h.tensorflow = _ht; sys.modules['horovod'] = _h; sys.modules['horovod.tensorflow'] = _ht
import yaml   # the code calls yaml.load(f) (PyYAML < 5.1 API, unsafe loader by default) on the args.yaml files of
_yl = yaml.load  # the checkpoints, which hold a !!python/object:argparse.Namespace. That behavior is kept.
yaml.load = lambda stream, Loader=yaml.UnsafeLoader: _yl(stream, Loader=Loader)
import grasp_estimator
inp, out, W = sys.argv[1:4]
cfg = grasp_estimator.joint_config(f'{W}/ACRONYM_GAN/', f'{W}/ACRONYM_Evaluator/')
cfg['grasp_selection_mode'] = 'all'; cfg['num_refine_steps'] = 0; cfg['num_samples'] = 25   # sampler only, 4 x 25
cfg['threshold'] = 0.8; cfg['sample_based_improvement'] = 1   # read by predict_grasps; no effect with mode 'all' and 0 steps
est = grasp_estimator.GraspEstimator(cfg)
# TensorFlow 1 reserves the whole GPU by default: allocate as needed; TF_MEM_GB, if set, caps the allocator (as a
# fraction of the memory of the visible GPU, GPU_TOTAL_MIB)
gpu = tf.GPUOptions(allow_growth=True)
if os.environ.get('TF_MEM_GB'):
    gpu.per_process_gpu_memory_fraction = float(os.environ['TF_MEM_GB']) * 1024 / float(os.environ['GPU_TOTAL_MIB'])
sess = tf.Session(config=tf.ConfigProto(gpu_options=gpu))
est.build_network(); est.load_weights(sess)
for k, f in enumerate(sorted(glob.glob(f'{inp}/*.npz'))):
    o = os.path.join(out, os.path.basename(f))
    if os.path.exists(o): continue
    d = np.load(f); G = []; t0 = time.time()
    for e, pc in enumerate(d['pcs']):
        np.random.seed(1000 * k + e); gl = []
        for _ in range(4):
            g_, _, _ = est.predict_grasps(sess, pc, est.sample_latents(), num_refine_steps=0); gl += list(g_)
        assert len(gl) == 100, len(gl); G.append(np.asarray(gl).reshape(100, 4, 4))
    np.savez_compressed(o + '.part.npz', grasps_pred=np.stack(G), vertices=d['vertices'], triangles=d['triangles'])
    os.replace(o + '.part.npz', o)
    print(json.dumps({'k': k, 'obj': os.path.basename(f), 'entries': len(G), 's': round(time.time() - t0, 2)}), flush=True)
PY
  if [ -n "${TF_MEM_GB:-}" ]; then # the cap as a fraction of the memory of the visible GPU
    GPU_TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}")
    export GPU_TOTAL_MIB
  fi
  (cd "$C" && "$PY" "$T/infer_egf.py" "$IN" "$EO/grasps" "$W" 2>&1 | grep --line-buffered -v -i "warn\|deprecat\|I tensorflow" >"$EO/infer.log")
  [ "$(find "$EO/grasps" -maxdepth 1 -name '*.npz' | wc -l)" = 83 ] || {
    echo "infer wrote $(find "$EO/grasps" -maxdepth 1 -name '*.npz' | wc -l) of 83 objects; see $EO/infer.log" >&2
    exit 1
  }
  exit 0
fi
if [ "$STAGE" = isaac-egf-$V ]; then
  EGF_ISAAC_OUT=$EO bash "$EGF" isaac
fi
