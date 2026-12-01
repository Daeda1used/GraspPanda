#!/usr/bin/env bash
# CGDF, Constrained Grasp Diffusion Fields (IROS 2024): unconstrained demo with the released weights.
#
# Runs the unconstrained demo of the official implementation
# (constrained-grasp-diffusion/constrained-grasp-diffusion at 57d0a3c) with the released weights
# cgdf_v1 on the two demo meshes of the repository. The benchmark of the paper (Table I: force
# closure, grasp success and target grasps on DA2) requires evaluation code, a DA2 test split and
# constraint sets, which are not released.
#
# Stages (a stage first runs the stages above it; completed steps are skipped):
#   env      Runs ../se3dif/run.sh env for the conda environment repro-grasp-generation (torch
#            2.0.1+cu117, theseus-ai 0.1.3) and installs torch-scatter (pt20cu117 wheel) and
#            pykdtree.
#   code     Clones the repository at 57d0a3c.
#   weights  Downloads the checkpoint cgdf_v1 from Google Drive to weights/cgdf_v1, verifies its
#            SHA-256 and links it to demo/data/models/cgdf_v1 of the clone.
#   demo     Runs the functions of scripts/sample/generate_6d_grasp_poses.py on the two demo
#            meshes: mesh centered and normalized, 1000 points, random rotation, scale 8,
#            Grasp_AnnealedLD with T=70 and T_fit=50, N_GRASPS grasps, energy below -78 kept. numpy
#            and torch are seeded with 0. Writes out/<mesh>.npz and out/demo.jsonl.
#   all      Runs every stage in order (default).
#
# Data: none. The demo meshes are part of the repository.
#
# Requirements:
#   A CUDA 11.8 toolkit (CUDA_HOME) and g++ 11 or older for the env stage.
#
# Time (one RTX 3090):
#   demo     2.4 min for both meshes
# GPU memory:
#   demo     1.1 GB allocated by PyTorch
#
# Options:
#   N_GRASPS=300        Grasps sampled per mesh.
#   CUDA_HOME=<dir>     CUDA 11.8 toolkit (default /usr/local/cuda-11.8).
#
# Usage: bash run.sh [help|check|env|code|weights|demo|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init cgdf "$@"
NEEDS=("${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc|env stage (../se3dif/run.sh env): a CUDA 11.8 toolkit, set CUDA_HOME to it")
case "$STAGE" in
  help | -h | --help | check | env | code | weights | demo | all) ;;
  *)
    echo "unknown stage: $STAGE (see: bash run.sh help)" >&2
    exit 2
    ;;
esac
repro_common_stages

E=$(repro_env_prefix grasp-generation)
PY=$E/bin/python
COMMIT=57d0a3c60d95cf271c538c4cec49350e2fbbc48d
N_GRASPS=${N_GRASPS:-300}
bash "$HERE/../se3dif/run.sh" env
"$PY" -c "import torch_scatter, pykdtree" 2>/dev/null || "$E/bin/pip" install torch-scatter pykdtree -f https://data.pyg.org/whl/torch-2.0.1+cu117.html
if [ "$STAGE" = env ]; then exit 0; fi
[ -d "$WORK/code/.git" ] || git clone https://github.com/constrained-grasp-diffusion/constrained-grasp-diffusion.git "$WORK/code"
git -C "$WORK/code" checkout -q "$COMMIT"
if [ "$STAGE" = code ]; then exit 0; fi
W=$WORK/weights/cgdf_v1
if [ ! -s "$W/model.pth" ]; then
  mkdir -p "$W"
  "$E/bin/gdown" -q 1JFQCGPex_36fslssHaKDhsTF2vsy51rZ -O "$W/model.pth"
  cp "$WORK/code/demo/data/models/cgdf_v1/params.json" "$W/"
fi
echo "49175f5d289bb68f371b674dc7120f13e28b34f749590226e6c1e45d8a31f994  $W/model.pth" | sha256sum -c --quiet
ln -sfn "$W/model.pth" "$WORK/code/demo/data/models/cgdf_v1/model.pth"
if [ "$STAGE" = weights ]; then exit 0; fi
OUT=$WORK/out
mkdir -p "$OUT"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cat >"$T/demo_save.py" <<'PY'
import json, os, sys, time, numpy as np, torch
out = sys.argv[3]; sys.argv = [sys.argv[0], '--n_grasps', sys.argv[2], '--model', 'cgdf_v1', '--input', sys.argv[1]]
import importlib.util
spec = importlib.util.spec_from_file_location('demo', 'scripts/sample/generate_6d_grasp_poses.py'); demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)                                  # functions of the demo script, __main__ block not run
args = demo.parse_args(); np.random.seed(0); torch.manual_seed(0)
P, mesh = demo.sample_pointcloud(args.input)
gen, model = demo.get_approximated_grasp_diffusion_field(P, args, args.device)
t0 = time.time(); H_, t = gen.sample(); H = H_.reshape(-1, 4, 4); e = model(H, t).squeeze()
mask = e < -78; H = H[mask].reshape(-1, 4, 4); H[..., :3, -1] *= 1 / 8.      # exactly as the demo
np.savez(out, H=H.detach().cpu().numpy(), energy=e.detach().cpu().numpy(), P=P / 8, seconds=time.time() - t0,
         peak_mib=torch.cuda.max_memory_allocated() / 2**20)
print(json.dumps({'mesh': os.path.basename(args.input), 'generated': int(mask.numel()), 'kept': int(mask.sum()), 's': round(time.time() - t0, 1)}))
PY
cd "$WORK/code"
for m in demo/data/meshes/*.obj; do
  f=$OUT/$(basename "$m" .obj).npz
  [ -s "$f" ] && continue
  PYTHONPATH=$WORK/code "$PY" "$T/demo_save.py" "$m" "$N_GRASPS" "$f" 2>&1 | grep '^{' | tee -a "$OUT/demo.jsonl"
done
