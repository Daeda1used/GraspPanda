#!/usr/bin/env bash
# GraspMolmo (CoRL 2025) on PRISM-Test.
#
# Evaluates the released weights (allenai/GraspMolmo) on PRISM-Test with prism_test_eval.py,
# inference only. prism_test_eval.py computes top-1 accuracy with the rule stated in
# https://github.com/abhaybd/GraspMolmo/issues/4: the predicted point selects the candidate
# grasp with the nearest grasp point. It runs the released GraspMolmo inference class in
# bfloat16 on one GPU. Rows are scored in a fixed random order, and a run resumes where it
# stopped.
#
# Stages:
#   code     Clone GraspMolmo at the pinned commit.
#   weights  Download allenai/GraspMolmo at a pinned revision (32.1 GB). The size of every file
#            and the SHA-256 of the LFS files are verified against the file listing of the Hub.
#   data     Download PRISM-Test from allenai/PRISM at a pinned revision (PRISM-test/*.tar,
#            test.csv, README.md, 26.2 GB), verified in the same way.
#   env      Create the conda environment repro-molmo (Python 3.11, PyTorch 2.7.0+cu126,
#            transformers 4.52.4, accelerate 1.7.0 and the pins of the base requirements and
#            the infer extra of setup.py: tensorflow~=2.0, numpy~=1.26.4, pillow~=10.2.0).
#   eval     Run prism_test_eval.py. Output: out/prism_test/predictions.jsonl and
#            out/prism_test/result.json.
#
# Data:
#   $GRASPPANDA_DATA/prism/. The data stage downloads it.
#
# Time and GPU memory (one RTX 3090):
#   eval  6.0 s per row, about 56 h for the 33,456 rows, 15.2 GB
#
# Options:
#   PRISM_MAX_ROWS=<n>  Score the next n rows and stop (default: 0, all rows).
#
# Usage: bash run.sh [help|check|code|weights|data|env|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init graspmolmo "$@"
DATA=$DATA_ROOT/prism
STAGES=(code weights data env eval)
NEEDS=("$DATA/test.csv|bash run.sh data downloads PRISM-Test, 26.2 GB")
repro_common_stages

ENV=$(repro_env molmo)
PY=$(repro_env_prefix molmo)/bin/python
PIP=$(repro_env_prefix molmo)/bin/pip
ENV_DONE=$(repro_env_prefix molmo)/.repro-env-complete
COMMIT=73990b5c5121ac5ab5fd402453bfeeefd270d153
W_REV=9aa184d698ffc41382524875f0c585e7499c62f5
D_REV=34cfb7f6d98e019a2251cdc40c8079fbf0cccba1

if repro_stage code; then
  if [ ! -d "$WORK/code/.git" ]; then git clone https://github.com/abhaybd/GraspMolmo.git "$WORK/code"; fi
  git -C "$WORK/code" checkout -q "$COMMIT"
fi

# fetch <hub-api-tree-url> <resolve-base> <dest> <path-filter-regex>: download every listed file and verify
# its size and, for LFS files, its SHA-256 against the file listing of the Hub (up to three downloads per file)
fetch() {
  local list path size sha f t
  list=$(
    python3 - "$1" "$4" <<'EOF'
import json, re, sys, urllib.request
for x in json.load(urllib.request.urlopen(sys.argv[1])):
    if x["type"] == "file" and re.match(sys.argv[2], x["path"]):
        print(x["path"], x.get("lfs", {}).get("size", x.get("size")), x.get("lfs", {}).get("oid", ""))
EOF
  )
  while read -r path size sha; do
    f="$3/$path"
    mkdir -p "$(dirname "$f")"
    for t in 1 2 3 4; do
      if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ] &&
        { [ -z "$sha" ] || echo "$sha  $f" | sha256sum -c --status -; }; then
        echo "ok $path"
        break
      fi
      if [ "$t" = 4 ]; then
        echo "$path: size or SHA-256 does not match the file listing of the Hub" >&2
        exit 1
      fi
      curl -fsSL --retry 5 -o "$f" "$2/$path" || true
    done
  done <<<"$list"
}

if repro_stage weights; then
  fetch "https://huggingface.co/api/models/allenai/GraspMolmo/tree/$W_REV?recursive=true" \
    "https://huggingface.co/allenai/GraspMolmo/resolve/$W_REV" "$WORK/weights/GraspMolmo" '.*'
fi

if repro_stage data; then
  fetch "https://huggingface.co/api/datasets/allenai/PRISM/tree/$D_REV?recursive=true" \
    "https://huggingface.co/datasets/allenai/PRISM/resolve/$D_REV" "$DATA" '^(PRISM-test/|test\.csv$|README\.md$)'
fi

# an interrupted env stage is repeated on the next run (ENV_DONE is written last)
if repro_stage env && [ ! -f "$ENV_DONE" ]; then
  [ -x "$PY" ] || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.11 pip
  "$PIP" install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
  # base requirements and infer extra of setup.py. transformers loads the Molmo processor only if
  # tensorflow is importable.
  "$PIP" install transformers==4.52.4 "accelerate~=1.7.0" "tensorflow~=2.0" "numpy~=1.26.4" "pillow~=10.2.0" \
    "tqdm~=4.67.1" h5py "pandas<2.3" einops
  touch "$ENV_DONE"
fi

if repro_stage eval; then
  mkdir -p "$WORK/out"
  HF_HUB_OFFLINE=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=2 "$PY" -u "$HERE/prism_test_eval.py" "$WORK/code" \
    "$WORK/weights/GraspMolmo" "$DATA" "$WORK/out/prism_test" 2>&1 | tee -a "$WORK/out/prism_test.log"
fi
