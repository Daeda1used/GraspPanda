#!/usr/bin/env bash
# CDM (ICLR 2026): Camera Depth Models on HAMMER.
#
# Runs the released CDM-D435 and CDM-L515 weights zero-shot on the HAMMER dataset, with the
# official implementation at 757b2ea (cdm/infer.py) and eval_hammer.py of this folder. Each
# checkpoint is evaluated on the depth of the three HAMMER sensors (d435, l515, tof).
#
# Protocol of eval_hammer.py:
#   input    polarization/rgb/<frame>.png and polarization/depth_<d435|l515|tof>/<frame>.png
#            (uint16, mm, warped into the RGB camera by HAMMER). As in infer.py: holed input,
#            depth above 25 m set to 0, model input 1/depth, prediction 1/output, input size
#            518, ViT-L.
#   target   polarization/_gt/<frame>.png (uint16, mm).
#   frames   Sequences with objects (sceneXX_trajY_Z, without *_naked_*) that match SCENES. The
#            three sensor depths of a frame run as one batch.
#   metrics  L1 (m), RMSE (m), AbsRel, delta0.5 and delta1 per image over ground truth > 0 and
#            prediction > 0, then the mean over images. delta0.5 and delta1 are the shares of
#            pixels with max(d/d*, d*/d) below 1.25^0.5 and 1.25. L1, RMSE, AbsRel and delta0.5
#            follow PromptDA (arXiv 2412.14015, Table 6). The raw sensor depth is evaluated with
#            the same metrics over ground truth > 0 and raw depth > 0.
#
# Stages:
#   env      Creates the conda environment repro-cdm (Python 3.10, PyTorch 2.4.1+cu121, without
#            xformers) and clones the official implementation at 757b2ea.
#   weights  Downloads cdm_d435.ckpt and cdm_l515.ckpt (5.5 GB each) from Hugging Face and
#            verifies their SHA-256.
#   data     Downloads the HAMMER files that eval_hammer.py reads and intrinsics.txt of each
#            sequence (16.3 GB compressed) with HTTP range requests on the 170 GB archive
#            (../dfnet/remotezip.py, system python3, 4 streams, up to 3 attempts each). Verifies
#            the CRC-32 of each member and the number of files (36,067).
#   eval     Runs eval_hammer.py with each checkpoint of CAMS on the sequences selected by
#            SCENES.
#
# Data:
#   $GRASPPANDA_DATA/hammer/scene*_traj*_*/polarization/   written by the data stage (18.5 GB)
#   Source: https://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/_dataset_processed.zip
#
# Time (one RTX 3090): data about 70 min. eval 78-83 min per checkpoint with the default SCENES
#   (1,414 frames, 3 sensors).
# GPU memory: 5.7 GiB peak.
#
# Options:
#   CAMS     Checkpoints of the eval stage. Default: "d435 l515".
#   SCENES   Regular expression on the sequence name. Default: 'scene1[234]_' (HAMMER test
#            scenes 12 to 14). 'scene\d+_' selects all 32 sequences with objects.
#   Common variables: ../../common.sh.
#
# Usage: bash run.sh [help|check|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init cdm "$@"
STAGES=(env weights data eval)
NEEDS=("$DATA_ROOT/hammer/scene12_traj1_1/polarization|bash run.sh data")
repro_common_stages

DATA=$DATA_ROOT/hammer
E=$(repro_env_prefix cdm)
PY=$E/bin/python
COMMIT=757b2ea26bcf7992c92ac80485d82b905e961850
need_env() {
  [ -f "$E/.repro-ready" ] || { echo "run 'bash run.sh env' first (it creates the conda environment)" >&2; exit 1; }
}

if repro_stage env; then
  # .repro-ready marks a complete environment. Without it, conda create -y replaces the environment.
  # The environment is created by prefix, the path that the other stages resolve.
  if [ ! -f "$E/.repro-ready" ]; then
    conda create -y -p "$E" -c conda-forge --override-channels python=3.10
    export PYTHONNOUSERSITE=1   # keeps the per-user site-packages (~/.local) out of pip's resolution
    "$E/bin/pip" install torch==2.4.1+cu121 torchvision==0.19.1+cu121 \
      --extra-index-url https://download.pytorch.org/whl/cu121
    # package versions of the recorded environment
    "$E/bin/pip" install opencv-python==4.10.0.84 numpy==2.2.6 matplotlib==3.9.2 pillow==10.4.0 tqdm==4.70.1
    touch "$E/.repro-ready"
  fi
  [ -d "$WORK/code/.git" ] || git clone https://github.com/ByteDance-Seed/manip-as-in-sim-suite "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
fi

if repro_stage weights; then
  mkdir -p "$WORK/weights"
  for cam in d435 l515; do
    f=$WORK/weights/cdm_$cam.ckpt
    # downloads to <file>.part and renames it when complete, so an interrupted download resumes
    [ -f "$f" ] || { curl -fL --retry 3 -C - -o "$f.part" \
      "https://huggingface.co/depth-anything/camera-depth-model-$cam/resolve/main/cdm_$cam.ckpt" && mv "$f.part" "$f"; }
  done
  sha256sum -c <<EOF
2e8586e6cf7cd59ddfd33e55276998f63f1d70efedd95309d225e5c75b00bd80  $WORK/weights/cdm_d435.ckpt
5a909784efe093d7b52c8a71d062a5cf1c1c5956485c090028effe11ccc029ed  $WORK/weights/cdm_l515.ckpt
EOF
fi

if repro_stage data; then
  # ../dfnet/remotezip.py extracts the members that match a regular expression with HTTP range
  # requests: 4 streams by scene group, up to 3 attempts each. A member that is on disk with the
  # recorded size is skipped.
  U=https://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/_dataset_processed.zip
  mkdir -p "$DATA"
  pids=()
  for g in "12|13|14" "2|3|4|5" "6|7|8" "9|10|11"; do
    RX="^scene($g)_traj[0-9]_[0-9]+/polarization/((rgb|depth_d435|depth_l515|depth_tof|_gt)/[0-9]+\.png|intrinsics\.txt)$"
    (
      for t in 1 2 3; do
        python3 -I "$HERE/../dfnet/remotezip.py" extract "$U" "$DATA" "$RX" && exit 0
        echo "HAMMER scenes $g: attempt $t failed" >&2
        [ "$t" = 3 ] || sleep 120
      done
      exit 1
    ) &
    pids+=("$!")
  done
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  n=$(find "$DATA" -path '*/polarization/*' -type f ! -name '*.part' | wc -l)
  echo "HAMMER: $n of 36067 files"
  [ "$fail" = 0 ] && [ "$n" = 36067 ] || { echo "HAMMER data incomplete: run the data stage again" >&2; exit 1; }
fi

if repro_stage eval; then
  need_env
  # SCENES: regular expression on the sequence name. The default selects the HAMMER test scenes
  # 12 to 14 (1,414 frames). 'scene\d+_' selects all 32 sequences with objects.
  SCENES=${SCENES:-'scene1[234]_'}
  mkdir -p "$WORK/out"
  for cam in ${CAMS:-d435 l515}; do
    start=$(date +%s)
    PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 \
      "$PY" "$HERE/eval_hammer.py" --code "$WORK/code" --ckpt "$WORK/weights/cdm_$cam.ckpt" --data "$DATA" \
      --out "$WORK/out/hammer_cdm_$cam.json" --scenes "$SCENES" > "$WORK/out/eval_cdm_$cam.log" 2>&1 &
    p=$!; max=0
    while kill -0 "$p" 2>/dev/null; do
      # a failed nvidia-smi call skips the sample and the script continues
      m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
          awk -F', ' -v p="$p" '$1==p {print $2}') || m=
      [ -n "$m" ] && (( m > max )) && max=$m && echo "$max" > "$WORK/out/peak_mem_mib_$cam.txt"; sleep 5
    done
    wait "$p"
    echo "wall_s $(( $(date +%s) - start ))" >> "$WORK/out/eval_cdm_$cam.log"
  done
fi
