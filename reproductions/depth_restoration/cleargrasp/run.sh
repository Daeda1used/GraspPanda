#!/usr/bin/env bash
# ClearGrasp (ICRA 2020): depth restoration on the ClearGrasp test and validation sets.
#
# Runs eval_depth_completion.py of the official implementation at 0688647 with code.patch and
# the released weights, once per split of Table I of the paper:
#   real-known   real-val/d435 (173 images)
#   real-novel   real-test/d415 and real-test/d435 (113 images)
#   syn-known    synthetic-val/* (532 images)
#   syn-novel    synthetic-test/* (408 images)
# The eval stage sets CG_SKIP_VIS=1. With this variable set, code.patch skips
# store_depth_completion_outputs(), which writes the per-image output depth, mask, normals,
# outlines and point-cloud visualizations. The metrics are computed before this call. The
# per-image metrics are in out/<split>/exp-000/computed_errors.csv.
#
# Stages:
#   env      Creates the conda environment repro-depth-restoration (Python 3.8, PyTorch
#            1.13.1+cu117, conda-forge hdf5 2.2.0) with ../dfnet/run.sh env if it does not
#            exist. DFNet and SwinDRNet use the same environment.
#   code     Clones the official implementation at 0688647 and applies code.patch. Builds
#            depth2depth against the hdf5 of the environment, with the Makefile variables on
#            the make command line, and prints the difference between its output on the sample
#            files of the repository and the expected output. Requires make, g++ and the
#            OpenGL, GLU and X11 development files (Ubuntu: build-essential libgl1-mesa-dev
#            libglu1-mesa-dev libx11-dev). The recorded results use g++ 11.4.0.
#   weights  Downloads cleargrasp-checkpoints.zip (0.9 GB), verifies its SHA-256, unpacks it
#            (1.0 GB) and deletes the archive. Requires unzip.
#   data     Downloads cleargrasp-dataset-test-val.tar (1.8 GB), verifies its SHA-256, extracts
#            it (1.8 GB) and deletes the archive.
#   eval     Runs eval_depth_completion.py with the released config.yaml.sample. Only the paths
#            and the file lists differ from the sample.
#
# Data:
#   $GRASPPANDA_DATA/cleargrasp/cleargrasp-dataset-test-val/   written by the data stage
#   Source: https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar
#
# Time (one RTX 3090): eval 1.9 h (real-known 12 min, real-novel 9 min, syn-known 45 min,
#   syn-novel 45 min). depth2depth runs on the CPU.
# GPU memory: 1.3 GiB peak.
#
# Options:
#   Common variables only: ../../common.sh.
#
# Usage: bash run.sh [help|check|env|code|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init cleargrasp "$@"
STAGES=(env code weights data eval)
NEEDS=("$DATA_ROOT/cleargrasp/cleargrasp-dataset-test-val/real-val|bash run.sh data")
repro_common_stages

DATA=$DATA_ROOT/cleargrasp
E=$(repro_env_prefix depth-restoration)
COMMIT=0688647e49380139e440bacbe8562132bb2afbd7
need_env() {
  [ -f "$E/.repro-ready" ] || { echo "run 'bash run.sh env' first (it creates the conda environment)" >&2; exit 1; }
}

if repro_stage env; then
  [ -f "$E/.repro-ready" ] || bash "$HERE/../dfnet/run.sh" env   # same environment as DFNet
fi

if repro_stage code; then
  need_env   # the build links the hdf5 of the environment
  [ -d "$WORK/code/.git" ] || git clone https://github.com/Shreeyak/cleargrasp "$WORK/code"
  cd "$WORK/code"
  if ! git diff --quiet; then :; else git checkout -q "$COMMIT" && git apply "$HERE/code.patch"; fi
  cd api/depth2depth/gaps
  CPATH=$E/include make -j8 USER_LIBS="-L$E/lib -Wl,-rpath,$E/lib -lhdf5" \
    USER_CFLAGS="-DRN_USE_CSPARSE -I$E/include" > /dev/null
  T=$(mktemp -d "$WORK/tmp.XXXXXX")
  bin/x86_64/depth2depth sample_files/input-depth.png "$T/out.png" -xres 256 -yres 144 -fx 185 -fy 185 -cx 128 -cy 72 \
    -inertia_weight 1000 -smoothness_weight 0.001 -tangent_weight 1 -input_normals sample_files/normals.h5 \
    -input_tangent_weight sample_files/occlusion-weight.png > /dev/null
  "$E/bin/python" -c "
import cv2, numpy as np, sys
a = cv2.imread('$T/out.png', -1).astype(float); b = cv2.imread('sample_files/expected-output-depth.png', -1).astype(float)
d = np.abs(a - b) / 4000; print(f'depth2depth, difference from expected-output-depth.png: max {d.max()*1000:.2f} mm, mean {d.mean()*1000:.3f} mm')"
  rm -rf "$T"
fi

if repro_stage weights; then
  W=$WORK/weights
  if [ ! -f "$W/cleargrasp-checkpoints/surface_normals/checkpoint_normals.pth" ]; then
    mkdir -p "$W"
    curl -fL --retry 3 -C - -o "$W/cleargrasp-checkpoints.zip" https://storage.googleapis.com/cleargrasp/cleargrasp-checkpoints.zip
    echo "b2671ea512f02924f0fe72f488cec9a32fc5008409da3ed971327a1b75ab45d9  $W/cleargrasp-checkpoints.zip" | sha256sum -c
    (cd "$W" && unzip -q -o cleargrasp-checkpoints.zip && rm cleargrasp-checkpoints.zip)
  fi
fi

if repro_stage data; then
  if [ ! -d "$DATA/cleargrasp-dataset-test-val/real-val" ]; then
    mkdir -p "$DATA"
    curl -fL --retry 3 -C - -o "$DATA/cleargrasp-dataset-test-val.tar" https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar
    echo "7a420da2821835d071db33d61f562e1f350ec2455b50e031ec44eac3dac40acb  $DATA/cleargrasp-dataset-test-val.tar" | sha256sum -c
    n=$(tar tf "$DATA/cleargrasp-dataset-test-val.tar" | grep -v '/$' | wc -l)
    tar xf "$DATA/cleargrasp-dataset-test-val.tar" -C "$DATA"
    [ "$(find "$DATA/cleargrasp-dataset-test-val" -type f | wc -l)" = "$n" ] && rm "$DATA/cleargrasp-dataset-test-val.tar"
  fi
fi

if repro_stage eval; then
  need_env
  mkdir -p "$WORK/out"
  "$E/bin/python" - "$WORK" "$DATA/cleargrasp-dataset-test-val" <<'PY'
import os, sys, glob, yaml
work, d = sys.argv[1:]
real = lambda p: dict(image=p, depth=p, masks=p, gt_depth=p)
syn = lambda p: dict(image=p + '/rgb-imgs', depth=p + '/depth-imgs-rectified', masks=p + '/segmentation-masks',
                     gt_depth=p + '/depth-imgs-rectified')
splits = {
    'real-known': [real(d + '/real-val/d435/')],
    'real-novel': [real(d + '/real-test/d415/'), real(d + '/real-test/d435/')],
    'syn-known': [syn(p) for p in sorted(glob.glob(d + '/synthetic-val/*'))],
    'syn-novel': [syn(p) for p in sorted(glob.glob(d + '/synthetic-test/*'))],
}
cfg = yaml.safe_load(open(work + '/code/eval_depth_completion/config/config.yaml.sample'))
w = work + '/weights/cleargrasp-checkpoints'
cfg['normals']['pathWeightsFile'] = w + '/surface_normals/checkpoint_normals.pth'
cfg['outlines']['pathWeightsFile'] = w + '/outlines/checkpoint_outlines.pth'
cfg['masks']['pathWeightsFile'] = w + '/mask_segmentation/checkpoint_mask.pth'
cfg['depth2depth']['pathExecutable'] = work + '/code/api/depth2depth/gaps/bin/x86_64/depth2depth'
for name, files in splits.items():
    os.makedirs(f'{work}/out/{name}', exist_ok=True)
    c = dict(cfg, files=files, resultsDir=f'{work}/out/{name}/')
    yaml.safe_dump(c, open(f'{work}/out/{name}/config.yaml', 'w'), sort_keys=False)
PY
  peak() {  # peak GPU memory (MiB) of a pid tree, sampled every 2 s
    local pid=$1 out=$2 max=0 m
    while kill -0 "$pid" 2>/dev/null; do
      m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
          awk -F', ' -v p="$(pgrep -d'|' -P "$pid")|$pid" '$1 ~ "^("p")$" {s+=$2} END {print s+0}')
      [ -n "$m" ] && (( m > max )) && max=$m && echo "$max" > "$out"
      sleep 2
    done
  }
  for s in real-known real-novel syn-known syn-novel; do
    rm -rf "$WORK/out/$s"/exp-*
    start=$(date +%s)
    (cd "$WORK/code/eval_depth_completion" && CG_SKIP_VIS=1 OMP_NUM_THREADS=4 \
      "$E/bin/python" -u eval_depth_completion.py -c "$WORK/out/$s/config.yaml") > "$WORK/out/$s/log.txt" 2>&1 &
    p=$!; peak "$p" "$WORK/out/$s/peak_mem_mib.txt" & wait "$p"
    echo "wall_s $(( $(date +%s) - start ))" >> "$WORK/out/$s/log.txt"
    grep -A7 "Mean Error Stats" "$WORK/out/$s/log.txt"
  done
fi
