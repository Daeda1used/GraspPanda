#!/usr/bin/env bash
# Det-Seg-Refine (ICRA 2021) on OCID-Grasp.
#
# Runs scripts/evaluate_det_seg_OCID.py of the official implementation with the released
# OCID-Grasp weights on the released test fold (data_split/validation_0.txt, 352 images). The
# script prints "Total Jaccard index" (class-level grasp accuracy) and "Total segmentation IOU".
#
# Stages:
#   code     Clone grasp_det_seg_cnn at the pinned commit and apply code.patch (AT_CHECK ->
#            TORCH_CHECK in the C++/CUDA sources, required by PyTorch >= 1.5).
#   env      Create the conda environment repro-planar (Python 3.8, PyTorch 1.13.1+cu117,
#            inplace_abn v1.1.0, also used by CROG and GR-ConvNet) and build the C++/CUDA
#            extensions of the repository with the toolkit in CUDA_HOME.
#   weights  Download the released checkpoint model_last.pth.tar (505 MB, CC BY-NC-SA 4.0) and
#            verify its SHA-256.
#   data     Download OCID_grasp.zip (5.3 GB), verify its SHA-256, extract it and delete the
#            archive.
#   eval     Run evaluate_det_seg_OCID.py. Log: out/eval.log. One image per test image in
#            out/vis/.
#
# Data:
#   $GRASPPANDA_DATA/ocid-grasp/OCID_grasp/. The data stage downloads it.
#
# Time and GPU memory (one RTX 3090):
#   eval  9 min, 1.7 GB
#
# Options:
#   CUDA_HOME=<dir>              CUDA 11.x toolkit for the env stage (default:
#                                /usr/local/cuda-11.8). The stage exits if the toolkit is not
#                                CUDA 11.
#   TORCH_CUDA_ARCH_LIST=<arch>  GPU architecture of the compiled extensions (default: 8.6, the
#                                RTX 30 series).
#   MAX_JOBS=<n>                 Parallel compile jobs of the env stage (default: 8).
#
# Usage: bash run.sh [help|check|code|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init det-seg-refine "$@"
CU=${CUDA_HOME:-/usr/local/cuda-11.8}
DATA=$DATA_ROOT/ocid-grasp   # parent of OCID_grasp/
STAGES=(code env weights data eval)
NEEDS=("$DATA/OCID_grasp/data_split/validation_0.txt|bash run.sh data downloads OCID_grasp.zip, 5.3 GB"
  "$CU/bin/nvcc|CUDA 11.x toolkit for the env stage; set CUDA_HOME")
repro_common_stages

ENV=$(repro_env planar)
PY=$(repro_env_prefix planar)/bin/python
PIP=$(repro_env_prefix planar)/bin/pip
COMMIT=48aeb67e5a70f54dc22b2397fdd350de73d8222a
SHARE=https://cloud.tugraz.at/public.php/webdav/Grasp_det_seg_cnn   # public share linked in the README of the repository
W=$WORK/weights/model_last.pth.tar
W_SHA=657afdf3c48323e1aa6be6fdb35490b09933e9200e10683e4b3515f013c3ff38
D_SHA=6e13ad126638305b5cb05e1d1a989efc808f39e43540f5e060002c96e0f58566
export CUDA_HOME=$CU PATH=$CU/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6} MAX_JOBS=${MAX_JOBS:-8}

# PyTorch 1.13.1+cu117 builds CUDA extensions with a CUDA 11.x toolkit only
cuda11() {
  case $("$CU/bin/nvcc" --version 2>/dev/null) in
    *"release 11."*) ;;
    *)
      echo "CUDA_HOME=$CU is not a CUDA 11 toolkit; set CUDA_HOME=/usr/local/cuda-11.8" >&2
      exit 1
      ;;
  esac
}

# 1. code at the pinned commit and code.patch (AT_CHECK -> TORCH_CHECK, required by PyTorch >= 1.5)
if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/stefan-ainetter/grasp_det_seg_cnn.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
  git -C "$WORK/code" diff --quiet || git -C "$WORK/code" checkout -q -- .
  git -C "$WORK/code" apply "$HERE/code.patch"
fi

# 2. env
if repro_stage env; then
  if [ ! -x "$PY" ]; then
    conda create -y -n "$ENV" -c conda-forge --override-channels python=3.8 pip
    "$PIP" install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
    "$PIP" install numpy==1.23.5 scipy==1.10.1 opencv-contrib-python==4.7.0.72 Pillow scikit-image==0.19.3 \
      Shapely==1.8.5.post1 umsgpack==0.1.0 future tensorboard setuptools_scm
  fi
  if ! "$PY" -c "import inplace_abn" 2>/dev/null; then
    cuda11
    "$PIP" install --no-build-isolation "git+https://github.com/mapillary/inplace_abn.git@v1.1.0"
  fi
  if ! "$PY" -c "import torch; from grasp_det_seg.utils.nms import nms" 2>/dev/null; then
    cuda11
    B=$(mktemp -d "$WORK/build.XXXXXX")
    git -C "$WORK/code" archive HEAD | tar -x -C "$B"
    (cd "$B" && patch -p1 -s < "$HERE/code.patch")
    # setup.py passes include_dirs=["include/"], which the ninja build resolves from another directory
    (cd "$B" && CPATH="$B/include" SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 "$PIP" install --no-build-isolation .)
    rm -rf "$B"
  fi
fi

# 3. weights (released OCID-Grasp checkpoint, CC BY-NC-SA 4.0)
if repro_stage weights; then
  mkdir -p "$WORK/weights"
  [ -f "$W" ] || curl -L --retry 5 -C - -u "NA7icqiJ5SeNSA6:" -o "$W" "$SHARE/OCID_pretrained/model_last.pth.tar"
  repro_sha256 "$W" "$W_SHA"
fi

# 4. data (OCID_grasp.zip, 5.3 GB; extracted, then the archive is deleted)
if repro_stage data && [ ! -f "$DATA/OCID_grasp/data_split/validation_0.txt" ]; then
  mkdir -p "$DATA"
  curl -L --retry 5 -C - -u "NA7icqiJ5SeNSA6:" -o "$DATA/OCID_grasp.zip" "$SHARE/OCID_grasp/OCID_grasp.zip"
  repro_sha256 "$DATA/OCID_grasp.zip" "$D_SHA"
  (cd "$DATA" && unzip -q -n OCID_grasp.zip && rm OCID_grasp.zip)
fi

# 5. eval: the default config of the repository with its weights and root_path entries set
if repro_stage eval; then
  OUT=$WORK/out
  mkdir -p "$OUT/vis"
  sed -e "s|^weights = .*|weights =|" -e "s|^root_path = .*|root_path = $DATA/OCID_grasp|" \
    "$WORK/code/grasp_det_seg/config/defaults/det_seg_OCID.ini" > "$OUT/det_seg_OCID_eval.ini"
  cd "$WORK/code/scripts"
  "$PY" -m torch.distributed.launch --nproc_per_node=1 --master_port=29613 \
    evaluate_det_seg_OCID.py --log_dir="$OUT" "$OUT/det_seg_OCID_eval.ini" "$W" \
    "$DATA/OCID_grasp/data_split" "$OUT/vis" 2>&1 | tee "$OUT/eval.log"
  grep -E "Total (Jaccard|segmentation)" "$OUT/eval.log"
fi
