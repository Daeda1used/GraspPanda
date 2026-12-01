#!/usr/bin/env bash
# LGD (CVPR 2024) on Grasp-Anything++.
#
# Runs the evaluation command of the README (evaluate_diffusion) of the official implementation
# with the released weights on the Grasp-Anything++ test split of the repository
# (split/grasp-anything++/test/{seen,unseen}.obj). A top-1 grasp is correct if its IoU exceeds
# 0.25 and the angle difference is below 30 degrees. H is the harmonic mean of seen and unseen.
#
# Stages:
#   code     Clone LGD at the pinned commit.
#   env      Create the conda environment repro-lgd (Python 3.9, PyTorch 1.12.1+cu113, numpy
#            1.23.5 and requirements.txt of the repository without its GUI, camera and system
#            packages).
#   weights  Download CVPR_2024_weights.zip (2.0 GB) from the Google Drive link of the README,
#            verify its SHA-256 and extract model_lgd_grasp_anything++.
#   data     Extract the files of the test objects from the two Grasp-Anything++ archives to
#            grasp-anything-pp-test/ in the work folder and link them with the Grasp-Anything
#            images, masks and scene descriptions into the layout of the data loader. The stage
#            requires 1977 extracted files per archive and repeats an incomplete extraction.
#   eval     Run evaluate_diffusion for seen and unseen. Logs: out/eval_seen1.log and
#            out/eval_seen0.log.
#
# Data:
#   $GRASPPANDA_DATA/grasp-anything/ with image/, mask/ and scene_description/
#   (download form: https://airvlab.github.io/grasp-anything/docs/download/).
#   $GRASPPANDA_DATA/grasp-anything-pp/ with grasp_label_positive.zip (3.9 GB) and
#   grasp_instructions.zip (1.5 GB) from
#   https://huggingface.co/datasets/airvlab/Grasp-Anything-pp.
#
# Time and GPU memory (one RTX 3090):
#   eval  35 h for the 1958 test samples (1000 diffusion steps, 45 to 72 s per image), 4.6 GB
#
# Options:
#   The common variables of reproductions/common.sh.
#
# Usage: bash run.sh [help|check|code|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init lgd "$@"
GA=$DATA_ROOT/grasp-anything
GAPP=$DATA_ROOT/grasp-anything-pp
GA_FORM="download form: https://airvlab.github.io/grasp-anything/docs/download/"
GAPP_HUB="https://huggingface.co/datasets/airvlab/Grasp-Anything-pp"
NEEDS=("$GA/image|$GA_FORM" "$GA/mask|$GA_FORM" "$GA/scene_description|$GA_FORM"
  "$GAPP/grasp_label_positive.zip|$GAPP_HUB" "$GAPP/grasp_instructions.zip|$GAPP_HUB")
STAGES=(code env weights data eval)
repro_common_stages

ENV=$(repro_env lgd)
PY=$(repro_env_prefix lgd)/bin/python
PIP=$(repro_env_prefix lgd)/bin/pip
ENV_DONE=$(repro_env_prefix lgd)/.repro-env-complete
COMMIT=501904dc5c30c8fad58d90f7e4f49b4095f11eb0
TEST=$WORK/grasp-anything-pp-test
W=$WORK/weights/model_lgd_grasp_anything++
ZIP_SHA=d589a9e24a8c23525c99c422cac611edaeca05c6f2153724c1ce88bc731927f4
W_SHA=cc7eefa5925fa5108c53992aa0b993bb26aac0eeca39adf2afc68c5809a37730

# 1. code
if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/Fsoft-AIC/LGD.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
fi

# 2. env: requirements.txt without the GUI, camera and system packages, which the evaluation does not
#    import. An interrupted env stage is repeated on the next run (ENV_DONE is written last).
if repro_stage env && [ ! -f "$ENV_DONE" ]; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.9 pip
  "$PIP" install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
  grep -vE "^(inplace-abn|PyQt5-sip|sip|brotlipy|pyrealsense2|torch|torchvision|cffi|cryptography|pyOpenSSL|PySocks)" \
    "$WORK/code/requirements.txt" > "$WORK/requirements_eval.txt"
  "$PIP" install -r "$WORK/requirements_eval.txt"
  rm "$WORK/requirements_eval.txt"
  # numpy 1.23.5: the code uses np.float and np.int, which numpy 1.24 removed
  "$PIP" install numpy==1.23.5 gdown
  touch "$ENV_DONE"
fi

# 3. weights (README: "Pretrained weights are available at this link")
if repro_stage weights; then
  if [ ! -f "$W" ]; then
    mkdir -p "$WORK/weights"
    "$(dirname "$PY")/gdown" --continue 1_Xu4biqQMq-3eCvCurZwNdKirMSgH-Nu -O "$WORK/weights/"
    repro_sha256 "$WORK/weights/CVPR_2024_weights.zip" "$ZIP_SHA"
    unzip -j "$WORK/weights/CVPR_2024_weights.zip" "CVPR_2024_weights/model_lgd_grasp_anything++" -d "$WORK/weights"
  fi
  repro_sha256 "$W" "$W_SHA"
fi

# 4. data: the files of the test split of Grasp-Anything++ (each archive holds 4.4 M files)
if repro_stage data; then
  # .extracted marks a complete extraction. An incomplete one is repeated (-o rewrites partial files).
  if [ ! -f "$TEST/.extracted" ]; then
    for z in grasp_label_positive grasp_instructions; do
      [ -f "$GAPP/$z.zip" ] || { echo "missing $GAPP/$z.zip (download it from $GAPP_HUB)" >&2; exit 1; }
    done
    mkdir -p "$TEST"
    (cd "$WORK/code" && "$PY" - "$TEST/.ids" <<'EOF'
import pickle
import sys

ids = []
for part in ("seen", "unseen"):
    with open(f"split/grasp-anything++/test/{part}.obj", "rb") as f:
        ids += pickle.load(f)
with open(sys.argv[1], "w") as f:
    f.write("\n".join(sorted(set(ids))) + "\n")
EOF
    )
    for z in grasp_label_positive grasp_instructions; do
      # unzip exits 11 for patterns without a member (split ids absent from the archive). Its report
      # is kept, and the file count below verifies the extraction.
      sed "s|^|$z/|; s|\$|_*|" "$TEST/.ids" | xargs -d '\n' unzip -q -o "$GAPP/$z.zip" -d "$TEST" 2>&1 |
        tee "$TEST/.unzip_$z.log" || true
    done
    rm -f "$TEST/.ids"
    # a complete extraction has 1977 test files per archive
    for z in grasp_label_positive grasp_instructions; do
      n=$( (find "$TEST/$z" -type f 2>/dev/null || true) | wc -l)
      [ "$n" -eq 1977 ] || {
        echo "$z: $n of 1977 test files extracted; see $TEST/.unzip_$z.log" >&2
        exit 1
      }
    done
    touch "$TEST/.extracted"
  fi
  ln -sfn grasp_label_positive "$TEST/positive_grasp"
  mkdir -p "$TEST/ga"
  ln -sfn "$GA/image" "$TEST/ga/image"
  ln -sfn "$GA/scene_description" "$TEST/ga/prompt"
  ln -sfn "$GA/mask" "$TEST/ga/mask"
fi

# 5. eval: the command of the README with --num-workers 4 (default: 8)
if repro_stage eval; then
  OUT=$WORK/out
  mkdir -p "$OUT"
  cd "$WORK/code"
  for SEEN in 1 0; do
    "$PY" -m torch.distributed.launch --nproc_per_node=1 --use_env \
      --master_port=$((29620 + SEEN)) -m evaluate_diffusion --dataset grasp-anywhere --dataset-path "$TEST/ga" \
      --add-file-path "$TEST" --iou-eval --seen "$SEEN" --use-depth 0 --num-workers 4 --network "$W" \
      2>&1 | tee "$OUT/eval_seen$SEEN.log"
  done
  grep -H "IOU Results" "$OUT"/eval_seen*.log
fi
