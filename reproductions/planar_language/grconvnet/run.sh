#!/usr/bin/env bash
# GR-ConvNet (IROS 2020) on Cornell.
#
# Runs evaluate.py --iou-eval of the official implementation with the two released Cornell
# checkpoints (trained-models/cornell-randsplit-rgbd-grconvnet3-drop1-ch{16,32}) on the last
# 10% of the Cornell images. A top-1 grasp is correct if its IoU exceeds 0.25 and the angle
# difference is below 30 degrees. Each checkpoint is evaluated on two splits:
#   sequential  The command of the README, without shuffling: the last 10% in file order.
#   image-wise  With --ds-shuffle (seed 123): the last 10% of the shuffled images.
#
# Stages:
#   code  Clone robotic-grasping at the pinned commit. The checkpoints are part of the
#         repository.
#   env   Create the conda environment repro-planar (Python 3.8, PyTorch 1.13.1+cu117, also
#         used by Det-Seg-Refine and CROG) and install imageio, tensorboardX, torchsummary and
#         matplotlib 3.7.5.
#   data  Download the 10 Cornell tarballs (4.3 GB) from the Internet Archive, verify their
#         SHA-256, extract them and convert the PCD files to depth TIFFs with
#         generate_cornell_depth of the repository.
#   eval  Verify the SHA-256 of both checkpoints and run evaluate.py for both checkpoints and
#         both splits. Logs: out/eval_<ch16|ch32>_<readme|shuffle>.log.
#
# Data:
#   $GRASPPANDA_DATA/cornell/ with 01/ ... 10/. The data stage downloads it.
#
# Time and GPU memory (one RTX 3090):
#   data  about 11 min of depth conversion on the CPU, after the download
#   eval  about 10 s per evaluation, 0.8 GB
#
# Options:
#   The common variables of reproductions/common.sh.
#
# Usage: bash run.sh [help|check|code|env|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init grconvnet "$@"
DATA=$DATA_ROOT/cornell   # holds 01/ ... 10/
STAGES=(code env data eval)
NEEDS=("$DATA/10|bash run.sh data downloads the Cornell tarballs, 4.3 GB")
repro_common_stages

ENV=$(repro_env planar)
PY=$(repro_env_prefix planar)/bin/python
PIP=$(repro_env_prefix planar)/bin/pip
COMMIT=183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d

# 1. code
if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/skumra/robotic-grasping.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
fi

# 2. env: the environment of ../det-seg-refine/run.sh, created if absent, and the GR-ConvNet packages
if repro_stage env; then
  if [ ! -x "$PY" ]; then
    conda create -y -n "$ENV" -c conda-forge --override-channels python=3.8 pip
    "$PIP" install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
    "$PIP" install numpy==1.23.5 scipy==1.10.1 opencv-contrib-python==4.7.0.72 Pillow scikit-image==0.19.3 \
      Shapely==1.8.5.post1 umsgpack==0.1.0 future tensorboard setuptools_scm
  fi
  # utils/dataset_processing of the repository (image.py, grasp.py, evaluation.py) imports matplotlib.pyplot
  "$PY" -c "import imageio, tensorboardX, torchsummary, skimage, matplotlib" 2>/dev/null ||
    "$PIP" install imageio tensorboardX torchsummary matplotlib==3.7.5
fi

# 3. data: Cornell from the Internet Archive (timestamp, sha256)
if repro_stage data; then
  mkdir -p "$DATA"
  while read -r i ts sha; do
    f=$DATA/data$i.tar.gz
    if [ ! -d "$DATA/$i" ]; then
      [ -f "$f" ] || curl -L --retry 10 -C - -o "$f" \
        "https://web.archive.org/web/${ts}id_/http://pr.cs.cornell.edu/grasping/rect_data/temp/data$i.tar.gz"
      repro_sha256 "$f" "$sha"
      tar xzf "$f" -C "$DATA" && rm "$f"
    fi
  done <<'EOF'
01 20160414082648 901d68495e74b8d9c2a686fc3315d3d2e5678b99f8b6470a7875cfdea27c6978
02 20160414083619 7b45120288dc80c2dc44573232526d77b165fa276dedd147c7de6a3212303e58
03 20160414083133 bff7189b1e9437ef7d490a450d0b8655395af490d88f107c8c6382855e89956f
04 20160414084243 8f05a7b69e0c1c1bf5352e2f40a3271acdb5a320a8464380d506a3e932b772a9
05 20160414084732 9b72b5efcdf30e9112f0005cee66dfc34603413a7ce1d7abfec650383c6a354d
06 20160414085217 30bf1fe5660d68079046fcc0c207bcd2c6d23957047aac8bf7bd7fb34298a367
07 20160414085720 0785b466aa140e23ba1ca74eb2d0adc528b15c9ea50e9f10ee3ed94826492583
08 20160414082018 60da304d3aa697a279225a7c3c1a28b1e8c7e600d77cec17593626fc65ade260
09 20160414082514 8088c62b3708fb23685f45ca4254a3c8e40d3f353e5596e12d9eac8664c082d9
10 20160414081732 3aa519da570b2ccf8135cc664d1ab504213c8772d005d1977dab9e12d3c468af
EOF
  cd "$WORK/code"
  ls "$DATA"/*/pcd*d.tiff >/dev/null 2>&1 || "$PY" -m utils.dataset_processing.generate_cornell_depth "$DATA"
fi

# 4. eval
if repro_stage eval; then
  T=$WORK/code/trained-models
  repro_sha256 "$T/cornell-randsplit-rgbd-grconvnet3-drop1-ch16/epoch_30_iou_0.97" \
    ea6a5d2acc274a2ffe4feba0a03ac6401edd7eb6209c41cdd95826aef1b38c93
  repro_sha256 "$T/cornell-randsplit-rgbd-grconvnet3-drop1-ch32/epoch_19_iou_0.98" \
    e6c03afc0f8266d29ec92141088cc6a557215fabc2681d4ca5a162f451853d28
  OUT=$WORK/out
  mkdir -p "$OUT"
  cd "$WORK/code"
  for m in cornell-randsplit-rgbd-grconvnet3-drop1-ch16/epoch_30_iou_0.97 \
    cornell-randsplit-rgbd-grconvnet3-drop1-ch32/epoch_19_iou_0.98; do
    tag=$(dirname "$m" | sed 's/.*-//')
    "$PY" evaluate.py --network "trained-models/$m" --dataset cornell \
      --dataset-path "$DATA" --iou-eval --num-workers 4 2>&1 | tee "$OUT/eval_${tag}_readme.log"
    "$PY" evaluate.py --network "trained-models/$m" --dataset cornell \
      --dataset-path "$DATA" --iou-eval --ds-shuffle --num-workers 4 2>&1 | tee "$OUT/eval_${tag}_shuffle.log"
  done
  grep -H "IOU Results" "$OUT"/eval_*.log
fi
