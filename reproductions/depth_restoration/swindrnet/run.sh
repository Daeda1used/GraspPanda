#!/usr/bin/env bash
# SwinDRNet (ECCV 2022): depth restoration on the STD and DREDS test sets.
#
# Runs SwinDRNet/inference.py of the official implementation (PKU-EPIC/DREDS) at 1b0ac30 with
# code.patch and the released model.pth on the four test sets of Table 2 of the paper:
# STD-CatKnown and STD-CatNovel (real), the DREDS-CatKnown test split and DREDS-CatNovel
# (simulated).
# Settings: the defaults of inference.py (seed 1234, metrics over object pixels at 126x224,
# averaged per frame) with batch size 2 (default: 64). The loader drops the last incomplete
# batch. Batch size 2 evaluates every frame. Batch size 64 omits 20 of the 4,500 frames of
# STD-CatNovel, 36 of the 22,500 of STD-CatKnown, 54 of the 19,318 of the DREDS-CatKnown test
# split and none of the 11,520 of DREDS-CatNovel.
# --train_data_path is set to the test path. The trainer builds a training loader, which the
# evaluation does not read. inference.py restores the AdamW optimizer state (about 1.2 GB) on
# the GPU together with the weights (about 0.6 GB).
# code.patch: inference.py keeps a CUDA_VISIBLE_DEVICES value that is already set (official
# implementation: sets "0"). trainer.py loads model.pth with map_location="cpu" (official
# implementation: onto the GPU).
#
# Stages:
#   env      Creates the conda environment repro-depth-restoration (Python 3.8, PyTorch
#            1.13.1+cu117, timm 0.5.4) with ../dfnet/run.sh env if it does not exist. Clones the
#            official implementation at 1b0ac30 and applies code.patch. DFNet and ClearGrasp use
#            the same environment. The repository requirements pin PyTorch 1.7.1.
#   weights  Downloads model.pth (1.87 GB) and the Swin-T ImageNet weights (114 MB) from the
#            DREDS mirror with 4 connections, verifies their SHA-256 and links them into the
#            clone.
#   data     Downloads STD-CatNovel.tar.gz, STD-CatKnown.tar.gz, DREDS-CatKnown/test/test.gz and
#            DREDS-CatNovel.tar.gz from the DREDS mirror, one at a time. Tests each archive with
#            pigz -t, verifies its SHA-256, extracts it into its folder, verifies that every
#            member is on disk and deletes the archive. Requires pigz.
#   eval     Runs inference.py --val_data_type real|sim on each test set of EVALS.
#
# Data:
#   $GRASPPANDA_DATA/std/STD-CatNovel/                8.2 GB archive, 8.8 GB extracted
#   $GRASPPANDA_DATA/std/STD-CatKnown/                44.5 GB archive, 47.2 GB extracted
#   $GRASPPANDA_DATA/dreds-catknown/test/             78.9 GB archive, 137.9 GB extracted
#   $GRASPPANDA_DATA/dreds-catnovel/DREDS-CatNovel/   48.9 GB archive, 75.8 GB extracted
#   Written by the data stage. Peak disk use about 319 GB, during the extraction of the last
#   archive. Source: https://mirrors.pku.edu.cn/dl-release/DREDS_ECCV2022/data/
#
# Time (one RTX 3090): eval 11 min (STD-CatNovel), 56 min (STD-CatKnown), 43 min
#   (DREDS-CatKnown test split) and 18 min (DREDS-CatNovel). data at a download rate of
#   2-4 MB/s: download about 5.5 h (STD-CatKnown) and 6 h (DREDS-CatKnown test split),
#   extraction about 2.5 h and 6 h.
# GPU memory: 2.8 GiB peak at batch size 2, with the PyTorch allocator limited to 2.5 GiB per
#   process. run.sh sets no limit.
#
# Options:
#   EVALS   Test sets of the eval stage, separated by spaces. Default: "std_catnovel
#           std_catknown dreds_catknown_test dreds_catnovel".
#   BS      Batch size of inference.py. Default: 2.
#   Common variables: ../../common.sh.
#
# Usage: bash run.sh [help|check|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init swindrnet "$@"
NEEDS=(
  "$DATA_ROOT/std/STD-CatNovel/real_data_novel|bash run.sh data"
  "$DATA_ROOT/std/STD-CatKnown/real_data|bash run.sh data"
  "$DATA_ROOT/dreds-catknown/test/shapenet_generate_1216_val_novel|bash run.sh data"
  "$DATA_ROOT/dreds-catnovel/DREDS-CatNovel/graspnet_generate_test_catnovel_0202|bash run.sh data"
)
STAGES=(env weights data eval)
repro_common_stages

E=$(repro_env_prefix depth-restoration)
PY=$E/bin/python
A=$E/bin/aria2c
M=https://mirrors.pku.edu.cn/dl-release/DREDS_ECCV2022
COMMIT=1b0ac3091dbf0af91a48ce28d000fb4e2fe31350
SW=$WORK/code/SwinDRNet
get() { "$A" -x4 -s4 -k16M -c --file-allocation=none --max-tries=0 --retry-wait=30 -d "$2" -o "$3" "$1"; }
got() { [ -f "$1" ] && [ ! -f "$1.aria2" ]; }   # aria2c removes its .aria2 control file when a download is complete
need_env() {
  [ -f "$E/.repro-ready" ] || { echo "run 'bash run.sh env' first (it creates the conda environment)" >&2; exit 1; }
}

if repro_stage env; then
  [ -f "$E/.repro-ready" ] || bash "$HERE/../dfnet/run.sh" env
  [ -d "$WORK/code/.git" ] || git clone https://github.com/PKU-EPIC/DREDS "$WORK/code"
  if git -C "$WORK/code" diff --quiet; then
    git -C "$WORK/code" checkout -q "$COMMIT" && git -C "$WORK/code" apply "$HERE/code.patch"
  fi
fi

if repro_stage weights; then
  need_env   # aria2c comes from the environment
  [ -d "$WORK/code/.git" ] || { echo "run 'bash run.sh env' first (it clones the repository)" >&2; exit 1; }
  got "$WORK/weights/model.pth" || get "$M/checkpoint/SwinDRNet/models/model.pth" "$WORK/weights" model.pth
  got "$WORK/weights/swin_tiny_patch4_window7_224.pth" ||
    get "$M/checkpoint/SwinDRNet/pretrain_model/swin_tiny_patch4_window7_224.pth" "$WORK/weights" \
      swin_tiny_patch4_window7_224.pth
  sha256sum -c <<EOF
26559f0e6daa772b178cf1d08a5cb1391ea4521d1c5b9b7f27ac07f4bb18b5b3  $WORK/weights/model.pth
9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3  $WORK/weights/swin_tiny_patch4_window7_224.pth
EOF
  mkdir -p "$SW/trained_model"
  ln -sfn "$WORK/weights/model.pth" "$SW/trained_model/model.pth"   # inference.py: model_path
  ln -sfn "$WORK/weights/swin_tiny_patch4_window7_224.pth" "$SW/pretrained_model/swin_tiny_patch4_window7_224.pth"
fi

# An archive is deleted after its extraction and the check of each member.
fetch() {  # fetch <url> <dir> <file> <expected sha256 or -> <subfolder>
  local url=$1 dir=$2 f=$3 sha=$4 sub=$5
  [ -f "$dir/.extracted-$f" ] && return 0
  mkdir -p "$dir/$sub"; get "$url" "$dir" "$f"
  pigz -t "$dir/$f"
  local s; s=$(sha256sum "$dir/$f" | cut -d' ' -f1); echo "$f sha256 $s"
  [ "$sha" = - ] || [ "$sha" = "$s" ]
  tar -tzf "$dir/$f" | grep -v '/$' > "$dir/.members-all-$f"
  tar -xzf "$dir/$f" -C "$dir/$sub"
  local n m; n=$(wc -l < "$dir/.members-all-$f")
  m=$(cd "$dir/$sub" && while read -r x; do [ -f "$x" ] && echo; done < "../.members-all-$f" | wc -l)
  echo "$f: $n members, $m extracted"; [ "$n" = "$m" ]
  echo "$s" > "$dir/.extracted-$f"; rm "$dir/$f"
}

if repro_stage data; then
  need_env   # aria2c comes from the environment
  command -v pigz > /dev/null || { echo "the data stage requires pigz (Ubuntu: sudo apt install pigz)" >&2; exit 1; }
  fetch "$M/data/STD-CatNovel/STD-CatNovel.tar.gz" "$DATA_ROOT/std" STD-CatNovel.tar.gz \
    6faf6fa1db6ad27c6df2497c54e9fb37c997b4b54dd3bed40e28c11374e9e551 STD-CatNovel
  fetch "$M/data/STD-CatKnown/STD-CatKnown.tar.gz" "$DATA_ROOT/std" STD-CatKnown.tar.gz \
    3fad05be06ae9fc9947c9606a6288a57854a1c965e7844d5745e39f11c909d6e STD-CatKnown
  fetch "$M/data/DREDS-CatKnown/test/test.gz" "$DATA_ROOT/dreds-catknown" test.gz \
    d1b3d8ab5dfe179d4fdad812c5b5a46f097f6d58788fa57897752dfa517941a7 test
  fetch "$M/data/DREDS-CatNovel/DREDS-CatNovel.tar.gz" "$DATA_ROOT/dreds-catnovel" DREDS-CatNovel.tar.gz \
    cb6f140314b8ee909ea26fbb7b775d3dffa0b72cc4c80c3084b6dfb308b256e7 DREDS-CatNovel
fi

if repro_stage eval; then
  need_env
  ALL="std_catnovel std_catknown dreds_catknown_test dreds_catnovel"
  for e in ${EVALS:-$ALL}; do
    case " $ALL " in *" $e "*) ;; *) echo "unknown EVALS name: $e (names: $ALL)" >&2; exit 1 ;; esac
  done
  mkdir -p "$WORK/out"
  ev() {  # ev <name> <path> <real|sim>
    local name=$1 path=$2 typ=$3 start; start=$(date +%s)
    mkdir -p "$WORK/out/$name"
    (cd "$SW" && PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 "$PY" inference.py \
      --train_data_path "$path" --val_data_path "$path" --val_data_type "$typ" --output_dir "$WORK/out/$name" \
      --batch_size "${BS:-2}") \
      > "$WORK/out/$name/log.txt" 2>&1 &
    local p=$! max=0 m
    while kill -0 "$p" 2>/dev/null; do
      # a failed nvidia-smi call counts as 0 MiB and the script continues
      m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
          awk -F', ' -v p="$(pgrep -d'|' -P "$p")|$p" '$1 ~ "^("p")$" {s+=$2} END {print s+0}') || m=0
      (( m > max )) && max=$m && echo "$max" > "$WORK/out/$name/peak_mem_mib.txt"; sleep 3
    done
    wait "$p"
    echo "wall_s $(( $(date +%s) - start ))" >> "$WORK/out/$name/log.txt"
    cat "$WORK/out/$name/result.txt"
  }
  # The loader globs <path>/*/*_color.png. root_of returns the folder that contains the scene folders,
  # searched in the folder that the data stage writes for the test set.
  root_of() { local f; f=$(find "$1" -name "*_color.png" -print -quit 2>/dev/null); [ -n "$f" ] && dirname "$(dirname "$f")"; }
  for spec in "std_catnovel|$DATA_ROOT/std/STD-CatNovel|real" "std_catknown|$DATA_ROOT/std/STD-CatKnown|real" \
              "dreds_catknown_test|$DATA_ROOT/dreds-catknown/test|sim" \
              "dreds_catnovel|$DATA_ROOT/dreds-catnovel/DREDS-CatNovel|sim"; do
    IFS='|' read -r name path typ <<< "$spec"
    [[ " ${EVALS:-$ALL} " == *" $name "* ]] || continue
    r=$(root_of "$path") || { echo "ERROR $name: no data in $path (run the data stage)"; fail=1; continue; }
    ev "$name" "$r" "$typ"
  done
  exit "${fail:-0}"
fi
