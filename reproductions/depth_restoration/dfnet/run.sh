#!/usr/bin/env bash
# DFNet (RA-L 2022): depth completion on the TransCG test split.
#
# Runs test.py of the official implementation with the two released checkpoints, each with the
# code of its commit:
#   paper   checkpoint of the RA-L paper, code at f80708a
#   new     2022-10-14 checkpoint, code at 135f9e0, reported values in assets/docs/DFNet.md
# Each run uses configs/default.yaml of its commit with data_dir, stats_dir, stats_exper and
# num_workers changed (num_workers 6, repository: 48). The metrics of the paper are the Masked*
# lines of the output.
#
# Stages:
#   env      Creates the conda environment repro-depth-restoration (Python 3.8, PyTorch
#            1.13.1+cu117) and clones the official implementation. ClearGrasp and SwinDRNet use
#            the same environment.
#   weights  Downloads the two checkpoints from Google Drive with gdown and verifies their
#            SHA-256.
#   data     Writes the TransCG test split: for each view of the 52 test scenes the files that
#            test.py reads (rgb, depth, depth-gt and depth-gt-mask of the D435 and the L515),
#            metadata.json of every scene, and transcg-info.zip. The scene files are read from
#            the 13 scene archives (13-16 GB each) of the Hugging Face copy fusinjay/transcg
#            with HTTP range requests of at most 40 MB (remotezip.py). An archive is extracted
#            only if its central directory equals the central directory of the Google Drive
#            original. Each member is CRC-checked. Verifies that every test sample has its
#            files. Requires unzip and the system python3.
#   eval     Runs test.py with each checkpoint, one run after the other.
#
# Data:
#   $GRASPPANDA_DATA/transcg/transcg/   metadata.json, camera_intrinsics/, models/ and the test
#                                       scenes, written by the data stage (about 79 GB)
#   Dataset page: https://graspnet.net/transcg
#
# Time (one RTX 3090): data about 3.5 h. eval 55 min (paper) and 60 min (new) for 23,524
#   samples at batch size 1.
# GPU memory: 0.9 GiB peak.
#
# Options:
#   Common variables only: ../../common.sh.
#
# Usage: bash run.sh [help|check|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init dfnet "$@"
STAGES=(env weights data eval)
NEEDS=("$DATA_ROOT/transcg/transcg/metadata.json|bash run.sh data")
repro_common_stages

DATA=$DATA_ROOT/transcg
E=$(repro_env_prefix depth-restoration)
PY=$E/bin/python
REPO=https://github.com/Galaxies99/TransCG
C_PAPER=f80708ac4243e9f9d3f5a7b11afd863b21506f76
C_NEW=135f9e0ad20592cb40b288c152aff5eda033a765
need_env() {
  [ -f "$E/.repro-ready" ] || { echo "run 'bash run.sh env' first (it creates the conda environment)" >&2; exit 1; }
}

if repro_stage env; then
  # .repro-ready marks a complete environment. Without it, conda create -y replaces the environment.
  # The environment is created by prefix, the path that this script and the ClearGrasp and SwinDRNet
  # scripts resolve.
  if [ ! -f "$E/.repro-ready" ]; then
    conda create -y -p "$E" -c conda-forge --override-channels python=3.8 \
      hdf5=2.2.0 openexr cmake make "gxx_linux-64=11" aria2
    "$E/bin/pip" install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
      --extra-index-url https://download.pytorch.org/whl/cu117
    "$E/bin/pip" install gdown h5py einops pyyaml opencv-python==4.8.1.78 \
      opencv-contrib-python==4.8.1.78 scipy tqdm pillow imath OpenEXR timm==0.5.4 yacs termcolor imgaug \
      scikit-image matplotlib tensorboard huggingface_hub "numpy<1.24" open3d==0.17.0 attrdict imageio oyaml
    touch "$E/.repro-ready"
  fi
  [ -d "$WORK/code/.git" ] || git clone "$REPO" "$WORK/code"
fi

if repro_stage weights; then
  need_env   # gdown comes from the environment
  G=$E/bin/gdown
  mkdir -p "$WORK/weights/paper" "$WORK/weights/new"
  [ -f "$WORK/weights/paper/checkpoint.tar" ] ||
    "$G" 1APIuzIQmFucDP4RcmiNV-NEsQKqN9J57 -O "$WORK/weights/paper/checkpoint.tar"
  [ -f "$WORK/weights/new/checkpoint.tar" ] ||
    "$G" 1oZi9zdOg0WYuTHM10xlyq5FRlfoKDKzU -O "$WORK/weights/new/checkpoint.tar"
  sha256sum -c <<EOF
36647fd348534a257818f90fd8bbf4b3f5d2290696abe697a32e361d1c5e7bc5  $WORK/weights/paper/checkpoint.tar
7d706a0b3ecf94e086e46abc9e640858790bb680f8994ad6c564f7e9c4ad83fe  $WORK/weights/new/checkpoint.tar
EOF
fi

if repro_stage data; then
  mkdir -p "$DATA"
  TMP=$(mktemp -d "$WORK/tmp.XXXXXX")
  trap 'rm -rf "$TMP"' EXIT
  # transcg-info.zip (156.5 MB): metadata, intrinsics and object models. An existing
  # $DATA/transcg-info.zip is used in place of the download and verified with the same SHA-256.
  if [ ! -f "$DATA/transcg/metadata.json" ]; then
    if [ ! -f "$DATA/transcg-info.zip" ]; then
      need_env   # gdown comes from the environment
      "$E/bin/gdown" 18LkbelKNTURF-8f8N-ykzs79FJ013knH -O "$DATA/transcg-info.zip"
    fi
    echo "168edc435e297da64677d75b225d50ccc08f0ee4521ee2f1bbbce46f535cfa22  $DATA/transcg-info.zip" | sha256sum -c
    (cd "$DATA" && unzip -q -o transcg-info.zip && rm transcg-info.zip)
  fi
  IDS=(1rDgbMrzyO8GvTwEyPDbyx6pS9TVVDJLI 10etZWFV5r_wJRCR3Q38eq9WaRY8qWBFp 19tXZ9lzpW2gUk1ibkij76I_-oknCbqyP
       13JFpSXd8d7vkVJvAUT1E6JOL6ZGC9B5f 1sMt8pbiVTU4J2YCdN31ZV3BY6m4ywX9O 1Uc2UDALZRG2NDZJt9CXMRLw1y6gpa_sT
       1NXCGDzC2MrWktR9HcUddtRpajeg2JMEf 11MK-7_eX5oRNTdJPcOUXmvMaL3_cmFVh 1oSMxQ0O9UD38Tu8w16BOhi8sPKMp6UQf
       1usAWlEJ0PE9gdgQb7CKo9CgkWOFr-Ms0 1M-QQcEGFcTw2SJrr-Z_Gg1-fyA0PZrcb 1KxpeNNOEOlv0t6PSNYWg0PoQ37OizDhR
       1FaZX6eWGYuMKu6riX-su3es3_XzoTawC)
  TEST=$(python3 -I -c "import json,sys; print('|'.join(map(str, json.load(open(sys.argv[1]))['test'])))" \
    "$DATA/transcg/metadata.json")
  # Test scenes: the 4 files that test.py reads per view. All 130 scenes: metadata.json, which the loader opens.
  RX="^transcg/scene([0-9]+/metadata\.json|($TEST)/[0-9]+/(rgb[12]|depth[12]|depth[12]-gt|depth[12]-gt-mask)\.png)$"
  # The members are read from the Hugging Face copy fusinjay/transcg. Before extraction, the central
  # directory of each archive (name, size, offset and CRC-32 of every member) is compared with the
  # central directory of the Google Drive original. Each extracted member is CRC-checked.
  pull() {  # pull <k>: transcg-data-<k>.zip holds scenes 10k-9 .. 10k
    local k=$1 D H
    D="https://drive.usercontent.google.com/download?id=${IDS[$((k - 1))]}&export=download&confirm=t"
    H="https://huggingface.co/datasets/fusinjay/transcg/resolve/main/transcg-data-$k.zip"
    # a listing that fails leaves an empty file, which the comparison rejects
    python3 -I "$HERE/remotezip.py" list "$D" > "$TMP/cd_drive_$k.tsv" || true
    python3 -I "$HERE/remotezip.py" list "$H" > "$TMP/cd_hf_$k.tsv" || true
    if [ -s "$TMP/cd_drive_$k.tsv" ] && cmp -s "$TMP/cd_drive_$k.tsv" "$TMP/cd_hf_$k.tsv"; then
      echo "transcg-data-$k.zip: central directory equal to the Google Drive original ($(wc -l < "$TMP/cd_hf_$k.tsv") members)"
    else
      echo "transcg-data-$k.zip: central directory differs from the Google Drive original or is unavailable, not extracted"
      return 1
    fi
    python3 -I "$HERE/remotezip.py" extract "$H" "$DATA" "$RX"
  }
  pids=()
  failed=()
  for k in $(seq 1 13); do   # three archives at a time
    pull "$k" &
    pids[k]=$!
    if (( k % 3 == 0 || k == 13 )); then
      for j in "${!pids[@]}"; do wait "${pids[j]}" || failed+=("$j"); done
      pids=()
    fi
  done
  if [ "${#failed[@]}" != 0 ]; then
    echo "incomplete archives: ${failed[*]} (transcg-data-<k>.zip). Run the data stage again." >&2
  fi
  # Verify: every test sample listed in the scene metadata has its 4 files.
  python3 -I - "$DATA/transcg" <<'PY'
import json, os, sys
root = sys.argv[1]; meta = json.load(open(os.path.join(root, "metadata.json"))); n = 0
miss = [f"scene{s}/metadata.json" for s in range(1, meta["total_scenes"] + 1)
        if not os.path.exists(os.path.join(root, f"scene{s}", "metadata.json"))]
for s in meta["test"]:
    sm = json.load(open(os.path.join(root, f"scene{s}", "metadata.json")))
    for cam, key in ((1, "D435_valid_perspective_list"), (2, "L515_valid_perspective_list")):
        for p in sm[key]:
            n += 1
            for f in (f"rgb{cam}.png", f"depth{cam}.png", f"depth{cam}-gt.png", f"depth{cam}-gt-mask.png"):
                if not os.path.exists(os.path.join(root, f"scene{s}", str(p), f)): miss.append(f"scene{s}/{p}/{f}")
print(f"test samples {n} (metadata.json: {meta['test_samples']}), missing files {len(miss)}")
sys.exit(1 if miss or n != meta["test_samples"] else 0)
PY
fi

if repro_stage eval; then
  need_env
  mkdir -p "$WORK/out/configs"
  peak() {  # peak GPU memory (MiB) of a pid tree, sampled every 2 s
    local pid=$1 out=$2 max=0 m
    while kill -0 "$pid" 2>/dev/null; do
      m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
          awk -F', ' -v p="$(pgrep -d'|' -P "$pid" 2>/dev/null)|$pid" '$1 ~ "^("p")$" {s+=$2} END {print s+0}')
      (( m > max )) && max=$m && echo "$max" > "$out"
      sleep 2
    done
  }
  for v in paper new; do
    c=$C_PAPER; [ "$v" = new ] && c=$C_NEW
    git -C "$WORK/code" checkout -q "$c"
    sed -e "s#\"data_dir\": \"data\"#\"data_dir\": \"$DATA/transcg\"#" \
        -e "s#\"num_workers\": 48#\"num_workers\": 6#" \
        -e "s#\"stats_dir\": \"stats\"#\"stats_dir\": \"$WORK/weights\"#" \
        -e "s#\"stats_exper\": \"train-tg-val-tg-comb\"#\"stats_exper\": \"$v\"#" \
        "$WORK/code/configs/default.yaml" > "$WORK/out/configs/test_$v.yaml"
    start=$(date +%s)
    (cd "$WORK/code" && PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 \
      "$PY" test.py --cfg "$WORK/out/configs/test_$v.yaml") > "$WORK/out/eval_$v.log" 2>&1 &
    p=$!; peak "$p" "$WORK/out/peak_mem_$v.txt" & wait "$p"
    echo "wall_s $(( $(date +%s) - start ))" >> "$WORK/out/eval_$v.log"
  done
  git -C "$WORK/code" checkout -q "$C_NEW"
  grep -h -E "Masked|wall_s" "$WORK/out/eval_paper.log" "$WORK/out/eval_new.log" || true
fi
