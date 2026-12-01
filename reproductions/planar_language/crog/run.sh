#!/usr/bin/env bash
# CROG (CoRL 2023) on OCID-VLG.
#
# Runs test_crog.py of the official implementation on the OCID-VLG test set (multiple split,
# 17,749 expressions) with the released weights and with retrained weights. test_crog.py prints
# IoU, Pr@50 to Pr@90, J@1 and J@5.
#
# Stages:
#   code         Clone CROG at the pinned commit and apply code.patch (gradient accumulation
#                CROG_ACCUM_STEPS and prediction dump CROG_DUMP, both off by default).
#   env          Create the conda environment repro-planar (Python 3.8, PyTorch 1.13.1+cu117,
#                also used by Det-Seg-Refine and GR-ConvNet) and install the CROG packages.
#   weights      Download CLIP RN50 and the released checkpoint (1.8 GB) and verify their
#                SHA-256.
#   data         Download OCID-VLG.zip (5.35 GB) from the Google Drive link of the dataset,
#                verify its SHA-256 and extract it.
#   test-author  Run test_crog.py with the released checkpoint. Log: out/test_author_issue2.log.
#   train        Train with config/OCID-VLG/crog_multiple_r50.yaml (50 epochs, batch size 24 as
#                MICRO x ACCUM, Adam 1e-4, x0.1 at epoch 35) on one GPU. Checkpoints:
#                weights/trained/CROG_multiple_R50/.
#   test         Run test_crog.py with the checkpoint CKPT. Log: out/<TAG>.log.
#   dump         Run test_crog.py with CROG_DUMP on the retrained best and last checkpoints and
#                score the stored predictions with jindex_variants.py (J@1 and J@5 under the
#                released metric and seven variants). Output: out/analysis/.
#
# Data:
#   $GRASPPANDA_DATA/ocid-vlg/ with ARID10/, ARID20/ and refer/. The data stage downloads it.
#
# Time and GPU memory (one RTX 3090):
#   train              59 h, 8.8 GB with MICRO=8 (18.9 GB with MICRO=24 ACCUM=1)
#   test-author, test  1 to 4 h per pass
#
# Options:
#   MICRO=<n>      Samples per forward pass of the train stage (default: 8).
#   ACCUM=<n>      Gradient-accumulation steps of the train stage (default: 3).
#   RESUME=<file>  Checkpoint (last_model.pth) from which the train stage continues.
#   CKPT=<file>    Checkpoint of the test stage (default: the retrained best_jindex_model.pth,
#                  the epoch with the best validation J@1).
#   TAG=<name>     Name of the log of the test stage (default: test).
#   PROCS=<n>      Parallel processes of jindex_variants.py in the dump stage (default: the
#                  number of CPUs).
#
# Usage: bash run.sh [help|check|code|env|weights|data|test-author|train|test|dump|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init crog "$@"
DATA=$DATA_ROOT/ocid-vlg   # holds ARID10/ ARID20/ refer/
STAGES=(code env weights data test-author train test dump)
NEEDS=("$DATA/refer/multiple/test_expressions.json|bash run.sh data downloads OCID-VLG.zip, 5.35 GB")
repro_common_stages

ENV=$(repro_env planar)
PY=$(repro_env_prefix planar)/bin/python
PIP=$(repro_env_prefix planar)/bin/pip
COMMIT=1eeee85de1fe6bffdc66c9ed9a622028ea04578e
MICRO=${MICRO:-8}
ACCUM=${ACCUM:-3}
PROCS=${PROCS:-$(nproc)} # parallel processes of jindex_variants.py in the dump stage
RESUME=${RESUME:-}
VLG_SHA=9ff6fd50e1d9bb002dcd533d1327c5cfae1962d753e83cd090888c48dc2a018f
CLIP_SHA=afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762
AUTHOR_SHA=a15e2e75e415792767f1c7010b048f4939f7d77b83996ecbc5a3f241a6102116
A=$WORK/weights/author_issue2/best_jindex_model.pth

# 1. code and code.patch (CROG_ACCUM_STEPS and CROG_DUMP, both off by default)
if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/HilbertXu/CROG.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
  git -C "$WORK/code" diff --quiet || git -C "$WORK/code" checkout -q -- .
  git -C "$WORK/code" apply "$HERE/code.patch"
fi

# 2. env: the environment of ../det-seg-refine/run.sh, created if absent, and the CROG packages
if repro_stage env; then
  if [ ! -x "$PY" ]; then
    conda create -y -n "$ENV" -c conda-forge --override-channels python=3.8 pip
    "$PIP" install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
    "$PIP" install numpy==1.23.5 scipy==1.10.1 opencv-contrib-python==4.7.0.72 Pillow scikit-image==0.19.3 \
      Shapely==1.8.5.post1 umsgpack==0.1.0 future tensorboard setuptools_scm
  fi
  "$PY" -c "import loguru, ftfy, regex, wandb, lmdb, pycocotools, pyarrow, gdown" 2>/dev/null || {
    "$PIP" install loguru ftfy regex wandb pycocotools pyarrow tqdm gdown
    # lmdb from the binary wheel (the source build requires cffi)
    "$PIP" install --force-reinstall --no-deps --only-binary=:all: lmdb==1.4.1
  }
fi

# 3. weights: CLIP RN50 (clip_pretrain of the config) and the released checkpoint
if repro_stage weights; then
  repro_fetch "https://openaipublic.azureedge.net/clip/models/$CLIP_SHA/RN50.pt" "$WORK/weights/RN50.pt" "$CLIP_SHA"
  mkdir -p "$(dirname "$A")"
  [ -f "$A" ] || "$(dirname "$PY")/gdown" 14OyUHE9YvMRYJT-xm5mPq_bf_LmgE3k8 -O "$A"
  repro_sha256 "$A" "$AUTHOR_SHA"
fi

# 4. data: OCID-VLG.zip (5.35 GB), verified and extracted, archive deleted
if repro_stage data && [ ! -f "$DATA/refer/multiple/test_expressions.json" ]; then
  mkdir -p "$DATA"
  [ -f "$DATA/OCID-VLG.zip" ] || "$(dirname "$PY")/gdown" 1VwcjgyzpKTaczovjPNAHjh-1YvWz9Vmt -O "$DATA/"
  repro_sha256 "$DATA/OCID-VLG.zip" "$VLG_SHA"
  (cd "$DATA" && unzip -q -o OCID-VLG.zip && rm OCID-VLG.zip)
fi

# 5. train and test. train_crog.py and test_crog.py are DDP scripts. On one GPU the per-GPU batch
#    equals the batch of the config.
export WANDB_MODE=disabled
CFG=config/OCID-VLG/crog_multiple_r50.yaml
test_one() { # test_one <checkpoint> <log>
  mkdir -p "$(dirname "$2")"
  "$PY" -u test_crog.py --config "$CFG" --opts root_path "$DATA" clip_pretrain "$WORK/weights/RN50.pt" \
    output_folder "$WORK/out/test" resume "$1" 2>&1 | tee "$2"
  rmdir results/CROG_multiple_R50 results 2>/dev/null || true # test_crog.py creates an empty ./results/<exp>
}

if repro_stage test-author; then
  cd "$WORK/code"
  test_one "$A" "$WORK/out/test_author_issue2.log"
fi

if repro_stage train; then
  cd "$WORK/code"
  mkdir -p "$WORK/out/train" "$WORK/weights/trained"
  CROG_ACCUM_STEPS=$ACCUM "$PY" -u train_crog.py --config "$CFG" \
    --opts root_path "$DATA" clip_pretrain "$WORK/weights/RN50.pt" resume "$RESUME" output_folder "$WORK/weights/trained" \
    batch_size "$MICRO" batch_size_val "$MICRO" workers 4 2>&1 | tee -a "$WORK/out/train/train.log"
fi

if repro_stage test; then
  cd "$WORK/code"
  test_one "${CKPT:-$WORK/weights/trained/CROG_multiple_R50/best_jindex_model.pth}" "$WORK/out/${TAG:-test}.log"
fi

if repro_stage dump; then
  cd "$WORK/code"
  mkdir -p "$WORK/out/analysis"
  for m in best_jindex_model last_model; do
    export CROG_DUMP=$WORK/out/analysis/test_dump_$m.pkl
    test_one "$WORK/weights/trained/CROG_multiple_R50/$m.pth" "$WORK/out/analysis/test_$m.log"
    unset CROG_DUMP
    OMP_NUM_THREADS=1 "$PY" "$HERE/jindex_variants.py" "$WORK/out/analysis/test_dump_$m.pkl" \
      "$WORK/code" "$PROCS" | tee "$WORK/out/analysis/variants_$m.txt"
  done
fi
