#!/usr/bin/env bash
# D3RoMa (CoRL 2024): disparity diffusion on the HISS test set and on STD.
#
# Runs evaluate.py of the official implementation at e120688 with code.patch and the two
# released checkpoints:
#   Left+Right+Raw   ldm_sf-mixed.ep199, trained on SceneFlow, DREDS and HISS
#   RGB+Raw          ldm_sf-mixed.raw+rgb.ep56, trained on DREDS, HISS and ClearPose
# Runs of the eval stage (EVALS):
#   hiss_ep199            Left+Right+Raw on the HISS test set (195 frames), batch size 2
#   hiss_rgbraw           RGB+Raw on the HISS test set (195 frames), batch size 4
#   std_catknown_rgbraw   RGB+Raw on STD-CatKnown (22,500 frames), batch size 2
#   std_catnovel_rgbraw   RGB+Raw on STD-CatNovel (4,500 frames), batch size 2
# Settings: the task configurations shipped with the released weights (eval_ldm_mixed and
# eval_ldm_mixed_rgb+raw: 320x180, 10 DDPM steps), with eval_dataset, eval_split,
# resume_pretrained, eval_output and eval_batch_size overridden. Guidance is off. seed=42 and
# PYTHONHASHSEED=0. Metrics are averaged per batch and the sampling noise is drawn per batch.
# The results depend on the batch size. The STD runs set task.plot_denoised_images=false and
# task.plot_error_map=false.
# code.patch: ActiveStereoDataset takes its length and its index wrap from the RGB image list
# (rgb_list). The official implementation takes both from the IR image list (image_list),
# which is empty for STD.
#
# Stages:
#   env      Creates the conda environment repro-d3roma (Python 3.8, PyTorch 1.12.1+cu113,
#            diffusers 0.30.3), clones the official implementation at e120688 and applies
#            code.patch.
#   weights  Downloads the two checkpoint archives from Hugging Face (songlinwei/d3roma),
#            verifies their SHA-256 and unpacks them (10.3 GB).
#   data     Downloads the HISS test set from Hugging Face (songlinwei/HISS, hiss-val.tar.gz,
#            299 MB) and verifies its SHA-256. Links HISS and STD into the folder layout of the
#            official implementation (datasets/HISS/val, datasets/DREDS/test_std_cat*).
#   eval     Runs evaluate.py once per run of EVALS and prints the final metrics of each run.
#            Exits with status 1 if a run fails or its data are missing.
#
# Data:
#   $GRASPPANDA_DATA/hiss/hssd-isaac-sim-300hq/         written by the data stage
#   $GRASPPANDA_DATA/std/STD-CatKnown/real_data         STD runs only
#   $GRASPPANDA_DATA/std/STD-CatNovel/real_data_novel   STD runs only
#   ../swindrnet/run.sh data writes the STD folders. Alternative: extract STD-CatKnown.tar.gz
#   into std/STD-CatKnown and STD-CatNovel.tar.gz into std/STD-CatNovel. Archives:
#   https://mirrors.pku.edu.cn/dl-release/DREDS_ECCV2022/data/
#
# Time (one RTX 3090): hiss_ep199 16 min, hiss_rgbraw 10 min, std_catnovel_rgbraw 2.1 h,
#   std_catknown_rgbraw 10.4 h.
# GPU memory: 7.2 GiB peak at batch size 2, 8.2 GiB at batch size 4.
#
# Options:
#   EVALS     Runs of the eval stage, separated by spaces. Default: all four runs.
#   EVAL_BS   Batch size of every run. Default: the batch size listed for each run.
#   Common variables: ../../common.sh.
#
# Usage: bash run.sh [help|check|env|weights|data|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init d3roma "$@"
STD_DATA_CMD="bash $(dirname "$HERE")/swindrnet/run.sh data"   # writes the STD folders
NEEDS=(
  "$DATA_ROOT/hiss/hssd-isaac-sim-300hq|bash run.sh data"
  "$DATA_ROOT/std/STD-CatKnown/real_data|STD runs only; $STD_DATA_CMD"
  "$DATA_ROOT/std/STD-CatNovel/real_data_novel|STD runs only; $STD_DATA_CMD"
)
STAGES=(env weights data eval)
repro_common_stages

ENV_PREFIX=$(repro_env_prefix d3roma)
E=$ENV_PREFIX/bin
COMMIT=e120688851c929dafbd57e39595b892e3f3d1650
W=$WORK/weights/experiments
CK_STEREO=$W/ldm_sf-mixed.dep4.lr3e-05.v_prediction.nossi.scaled_linear.randn.nossi.my_ddpm1000.SceneFlow_Dreds_HssdIsaacStd.180x320.cond7-raw+left+right.w0.0/epoch_0199
CK_RGB=$W/ldm_sf-241212.2.dep4.lr3e-05.v_prediction.nossi.scaled_linear.randn.ddpm1000.Dreds_HssdIsaacStd_ClearPose.180x320.rgb+raw.w0.0/epoch_0056
need_clone() { [ -d "$WORK/code/.git" ] || { echo "run 'bash run.sh env' first (it clones the repository)" >&2; exit 1; }; }
need_env() {
  [ -f "$ENV_PREFIX/.repro-ready" ] ||
    { echo "run 'bash run.sh env' first (it creates the conda environment)" >&2; exit 1; }
}
link_std() {  # links the STD folders into the layout of the repository README
  mkdir -p "$WORK/code/datasets/DREDS"
  [ ! -d "$DATA_ROOT/std/STD-CatKnown" ] || ln -sfn "$DATA_ROOT/std/STD-CatKnown" "$WORK/code/datasets/DREDS/test_std_catknown"
  [ ! -d "$DATA_ROOT/std/STD-CatNovel" ] || ln -sfn "$DATA_ROOT/std/STD-CatNovel" "$WORK/code/datasets/DREDS/test_std_catnovel"
}

if repro_stage env; then
  # .repro-ready marks a complete environment. Without it, conda create -y replaces the environment.
  # The environment is created by prefix, the path that the other stages resolve.
  if [ ! -f "$ENV_PREFIX/.repro-ready" ]; then
    conda create -y -p "$ENV_PREFIX" -c conda-forge --override-channels python=3.8
    "$E/pip" install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
    # The repository README pins huggingface_hub==0.24.5 and no version of diffusers, transformers
    # and accelerate. The pinned versions are compatible with that hub version and PyTorch 1.12.
    "$E/pip" install huggingface_hub==0.24.5 diffusers==0.30.3 transformers==4.44.2 accelerate==0.34.2 "numpy<1.24" \
      opencv-python==4.8.1.78 scikit-image matplotlib datasets==2.21.0 tensorboard imageio open3d==0.17.0 \
      kornia==0.7.3 hydra-core==1.3.2 h5py==3.11.0   # h5py: imported by data/mono_datasets.py
    touch "$ENV_PREFIX/.repro-ready"
  fi
  [ -d "$WORK/code/.git" ] || git clone https://github.com/songlin/d3roma "$WORK/code"
  if git -C "$WORK/code" diff --quiet; then
    git -C "$WORK/code" checkout -q "$COMMIT" && git -C "$WORK/code" apply "$HERE/code.patch"
  fi
fi

if repro_stage weights; then
  mkdir -p "$WORK/weights"
  cd "$WORK/weights"
  for f in ldm_sf-mixed.ep199.tar.gz ldm_sf-mixed.raw+rgb.ep56.tar.gz; do
    d=$CK_STEREO; [ "$f" = ldm_sf-mixed.raw+rgb.ep56.tar.gz ] && d=$CK_RGB
    [ -f "$d/unet/diffusion_pytorch_model.safetensors" ] && continue
    curl -fL --retry 3 -C - -o "$f" "https://huggingface.co/songlinwei/d3roma/resolve/main/${f//+/%2B}"
    grep " $f\$" <<EOF | sha256sum -c
5f071c635036fb066c6104c53bc734b4e14779f0b7ec9861826620a05aa7433b  ldm_sf-mixed.ep199.tar.gz
5307bdfae9b40bd364d88553e14df73bde46e81039e03aa1769473a30d15ce83  ldm_sf-mixed.raw+rgb.ep56.tar.gz
EOF
    tar xzf "$f" && rm "$f"
  done
fi

if repro_stage data; then
  need_clone
  # HISS test set (Hugging Face songlinwei/HISS, hiss-val.tar.gz, 299 MB)
  if [ ! -d "$DATA_ROOT/hiss/hssd-isaac-sim-300hq" ]; then
    mkdir -p "$DATA_ROOT/hiss" && cd "$DATA_ROOT/hiss"
    curl -fL --retry 3 -C - -o hiss-val.tar.gz https://huggingface.co/datasets/songlinwei/HISS/resolve/main/hiss-val.tar.gz
    echo "34d8ca86bbb8584cc28f248ab7ea59534eaf96b23d4c90e7096682693163e6af  hiss-val.tar.gz" | sha256sum -c
    tar xzf hiss-val.tar.gz && rm hiss-val.tar.gz
  fi
  # Links in the layout of the repository README (datasets/HISS/val, datasets/DREDS/test_std_cat*).
  # ../swindrnet/run.sh data writes STD to $GRASPPANDA_DATA/std. The eval stage links it again.
  mkdir -p "$WORK/code/datasets/HISS"
  ln -sfn "$DATA_ROOT/hiss/hssd-isaac-sim-300hq" "$WORK/code/datasets/HISS/val"
  link_std
fi

if repro_stage eval; then
  need_env
  need_clone
  # EVALS: space-separated run names (default: all four)
  ALL="hiss_ep199 hiss_rgbraw std_catknown_rgbraw std_catnovel_rgbraw"
  EVALS=${EVALS:-$ALL}
  for e in $EVALS; do
    case " $ALL " in *" $e "*) ;; *) echo "unknown EVALS name: $e (names: $ALL)" >&2; exit 1 ;; esac
  done
  mkdir -p "$WORK/out"
  link_std   # covers STD data written after the data stage
  # Guidance is off in every run (configuration defaults guide_source=None, flow_guidance_weights=[0.0]).
  # It is enabled with task.sampler=my_ddim task.guide_source=raw-depth task.flow_guidance_mode=gradient
  # task.flow_guidance_weights=[1.0] (inference.py lines 273-279).
  run() {  # run <name> <task> <ckpt> <dataset> <split> <batch> [extra overrides...]. EVAL_BS overrides <batch>.
    local name=$1 task=$2 ck=$3 ds=$4 split=$5 bs=$6; shift 6
    if [ ! -d "$ck" ]; then
      echo "ERROR $name: checkpoint not found ($ck); run 'bash run.sh weights' first" >&2
      fail=1
      return 0
    fi
    local log=$WORK/out/$name/stdout.log
    # evaluate.py resolves task.eval_output relative to the checkpoint folder
    local rel; rel=$(realpath --relative-to="$ck" "$WORK/out/$name")
    rm -rf "$WORK/out/$name"; mkdir -p "$WORK/out/$name"
    local start; start=$(date +%s)
    # PYTHONHASHSEED=0: DiffusionPipeline.device of diffusers returns the device of the first nn.Module
    # in a set of component names. If that module is the parameter-free guidance module, the call
    # raises StopIteration. With hash seed 0 the first module is the UNet.
    (cd "$WORK/code" && PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 "$E/python" -u evaluate.py \
      task="$task" seed=42 task.resume_pretrained="$ck" "task.eval_dataset=[$ds]" task.eval_split="$split" \
      task.eval_output="$rel" task.eval_batch_size="${EVAL_BS:-$bs}" "$@") > "$log" 2>&1 &
    local p=$! max=0 m rc=0
    while kill -0 "$p" 2>/dev/null; do
      # a failed nvidia-smi call counts as 0 MiB and the script continues
      m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
          awk -F', ' -v p="$(pgrep -d'|' -P "$p")|$p" '$1 ~ "^("p")$" {s+=$2} END {print s+0}') || m=0
      (( m > max )) && max=$m && echo "$max" > "$WORK/out/$name/peak_mem_mib.txt"; sleep 3
    done
    wait "$p" || rc=$?
    echo "wall_s $(( $(date +%s) - start ))" >> "$log"
    # evaluate.py ends with the final "default" metrics block, followed by the "abnormal indexes" line
    if [ "$rc" = 0 ] && grep -q "abnormal indexes" "$log"; then
      awk '/abnormal indexes/ {printf "%s", b; exit} /\] - [{]$/ {b = ""} {b = b $0 ORS}' "$log"
    else
      echo "ERROR $name: evaluate.py did not finish (exit status $rc), see $log" >&2
      fail=1
    fi
  }
  for e in $EVALS; do
    case $e in
      hiss_ep199)          run hiss_ep199  eval_ldm_mixed         "$CK_STEREO" HISS val 2 ;;
      hiss_rgbraw)         run hiss_rgbraw eval_ldm_mixed_rgb+raw "$CK_RGB"    HISS val 4 ;;
      # STD: the denoising figures are off, as in eval_clearpose.yaml of the repository. evaluate.py
      # writes one error-map PNG per batch for any value of task.plot_error_map.
      std_catknown_rgbraw | std_catnovel_rgbraw)
        sp=test_${e%_rgbraw}
        if [ -e "$WORK/code/datasets/DREDS/$sp" ]; then
          run "$e" eval_ldm_mixed_rgb+raw "$CK_RGB" Dreds "$sp" 2 task.plot_error_map=false task.plot_denoised_images=false
        else
          echo "skipped $e: no STD data in $DATA_ROOT/std ($STD_DATA_CMD)" >&2
          fail=1
        fi ;;
    esac
  done
  exit "${fail:-0}"
fi
