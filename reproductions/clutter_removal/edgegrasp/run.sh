#!/usr/bin/env bash
# EdgeGraspNet (ICRA 2023): released weights on the EdgeGrasp clutter-removal protocol.
#
# Runs the test script test_clutter_grasp.py of the official implementation at commit 4a38e4a:
# packed and pile scenes in PyBullet, one random view per grasp attempt, Gaussian noise on the
# points, 100 rounds for each of 5 runs. ../vn-edgegrasp/run.sh calls this script with EDGE_VN=1
# for VN-EdgeGraspNet. Finished steps are skipped when the script runs again.
#
# Stages (work folder: $GRASPPANDA_REPRO/edgegrasp):
#   env   Runs ../giga/run.sh env, which creates the conda environment repro-clutter-removal:
#         Python 3.8, PyTorch 1.13.1 with CUDA 11.7, PyG 2.2.0, torch-cluster 1.6.1, pybullet
#         2.7.9, Open3D 0.12.0.
#   code  Clones Edge-Grasp-Network at 4a38e4a into code/ and applies ./code.patch. The patch
#         sets RUN_TIMES to 5 (test script: 4) and the default of --sim-gui to off. Run i uses
#         seed i + 1. The repository contains the weights of epoch 180 in
#         edge_grasp_net_pretrained_para/, the weights of epoch 105 in vn_edge_pretrained_para/
#         and the object models in data_robot/urdfs.
#   eval  Verifies the SHA-256 of the weights and runs test_clutter_grasp.py --scene
#         {packed,pile} --object-set {packed,pile}/test --sample_number $SAMPLES [--vn], one
#         process per scene type. Defaults of the test script: --rand (random poses), --add_noise
#         (Gaussian noise on the points), a random camera on a sphere with r in [2, 2.5] x
#         workspace size and theta in [pi/4, pi/3], at most 3 skips with a new view per round, 5
#         objects, at most 1500 classified edges per observation. The paper classifies 4000
#         edges with 64 approach points and 2000 with 32. Writes out/summary_s$SAMPLES.json with
#         the mean and population standard deviation over the 5 runs.
#
# Data: none. The repository contains the weights and the object models.
# Time: 1.7 h with SAMPLES=64 and 2.4 h with SAMPLES=32 (packed then pile, JOBS=1) on one RTX
#   3090.
# GPU memory: 2.6 GB per process with SAMPLES=32. With SAMPLES=64, PyTorch allocates up to 3.4 GiB
#   in addition to the CUDA context.
#
# Options:
#   SAMPLES=64   approach points: 64 (Table I of the paper) or 32 (Table III). The test script
#                defaults to 32.
#   JOBS=1       scene types in parallel
#   EDGE_VN=1    selects VN-EdgeGraspNet. The work folder is then $GRASPPANDA_REPRO/vn-edgegrasp.
#
# Usage: bash run.sh [help|check|env|code|eval|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init "${EDGE_ID:-$([ "${EDGE_VN:-0}" = 1 ] && echo vn-edgegrasp || echo edgegrasp)}" "$@"
case "$STAGE" in
  help | -h | --help | check | env | code | eval | all) ;;
  *) echo "unknown stage: $STAGE (bash run.sh help)" >&2; exit 2 ;;
esac
repro_common_stages

VN=${EDGE_VN:-0}
SAMPLES=${SAMPLES:-64}   # 64: Table I of the paper. 32: default of the test script
COMMIT=4a38e4a08a00fc61bc4d51098eb0e01c4a28cd47
PATCH=${EDGE_PATCH:-$HERE/code.patch}
PY=$(repro_env_prefix clutter-removal)/bin/python
if [ "$VN" = 1 ]; then
  FLAG=--vn
  TAG=vn
  declare -A WSHA=(
    [vn_edge_pretrained_para/checkpoints/classifier_model-ckpt-105.pt]=b227c34ebada3151b3735e8837d7975e3cf2b4015336aae33c3212c57e712a56
    [vn_edge_pretrained_para/checkpoints/global_emd_model-ckpt-105.pt]=b01d13962d224d1c63a5b6f7ae2a79f78902c27c246ff3a0234873ffe9d75806
    [vn_edge_pretrained_para/checkpoints/local_emd_model-ckpt-105.pt]=4666e76ade5bc13113b7fe75b4220f2739ad53b1d1917ebe619549c24b75b1fb
    [vn_edge_pretrained_para/checkpoints/std-ckpt-105.pt]=4f19fe8f7f0988446bc013e1cedfb8cfc1f415b099e99666ae066b16080400d1
  )
else
  FLAG=
  TAG=edge
  declare -A WSHA=(
    [edge_grasp_net_pretrained_para/checkpoints/classifier_model-ckpt-180.pt]=7efd7f8bc5387aed91de3d68bf1b8376a9350f4eaae0ff4cdb22d3dfd07b4809
    [edge_grasp_net_pretrained_para/checkpoints/global_emd_model-ckpt-180.pt]=debfac75185bc531097f54123a45bca738a317da760ec76aad2cacd7db61b324
    [edge_grasp_net_pretrained_para/checkpoints/local_emd_model-ckpt-180.pt]=94f05bd600db2b34c18ce1944c3bbf78df93d053b77ef803bed511db92a3daf9
  )
fi

if repro_stage env; then bash "$HERE/../giga/run.sh" env; fi

if repro_stage code; then
  [ -d "$WORK/code/.git" ] || git clone https://github.com/HaojHuang/Edge-Grasp-Network.git "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  if git -C "$WORK/code" diff --quiet -- test_clutter_grasp.py; then git -C "$WORK/code" apply "$PATCH"; fi
fi

if repro_stage eval; then
  for f in "${!WSHA[@]}"; do repro_sha256 "$WORK/code/$f" "${WSHA[$f]}"; done
  mkdir -p "$WORK/out"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
  one() {  # scene
    set -euo pipefail   # bash -c does not inherit -e: a failed run must not be marked done
    local scene=$1 rec=$WORK/out/clutter_record_${1}_$SAMPLES.npy
    [ -f "$WORK/out/${scene}_s$SAMPLES.done" ] && return 0
    cd "$WORK/code"
    # shellcheck disable=SC2086  # $FLAG is empty or --vn
    "$PY" test_clutter_grasp.py --scene "$scene" --object-set "$scene/test" \
      --sample_number "$SAMPLES" $FLAG >"$WORK/out/${scene}_s$SAMPLES.log" 2>&1
    mv "clutter_record_${scene}_$SAMPLES.npy" "$rec"
    touch "$WORK/out/${scene}_s$SAMPLES.done"
  }
  export -f one
  export WORK PY SAMPLES FLAG
  start=$(date +%s)
  printf "packed\npile\n" | xargs -P "${JOBS:-1}" -L 1 bash -c 'one $0'

  "$PY" - "$WORK/out" "$SAMPLES" "$TAG" "$(($(date +%s) - start))" <<'PY'
import json, sys, numpy as np, pathlib
out, s, tag, secs = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
res = {"model": tag, "sample_number": int(s), "wall_seconds_this_call": secs,
       "protocol": "EdgeGrasp protocol (test_clutter_grasp.py): random view, point noise, 100 rounds for each of 5 runs (seeds 1-5)"}
for scene in ["packed", "pile"]:
    r = np.load(out / f"clutter_record_{scene}_{s}.npy")      # rows: [GSR, DR] per run
    assert r.shape == (5, 2), r.shape
    res[scene] = {"gsr_mean": r[:, 0].mean(), "gsr_std": r[:, 0].std(), "dr_mean": r[:, 1].mean(),
                  "dr_std": r[:, 1].std(), "gsr_per_run": r[:, 0].tolist(), "dr_per_run": r[:, 1].tolist()}
p, q = res["packed"], res["pile"]
res["line"] = f"{p['gsr_mean']:.1f}/{p['dr_mean']:.1f} · {q['gsr_mean']:.1f}/{q['dr_mean']:.1f}"
res["line_std"] = (f"{p['gsr_mean']:.1f}±{p['gsr_std']:.1f}/{p['dr_mean']:.1f}±{p['dr_std']:.1f} · "
                   f"{q['gsr_mean']:.1f}±{q['gsr_std']:.1f}/{q['dr_mean']:.1f}±{q['dr_std']:.1f}")
json.dump(res, open(out / f"summary_s{s}.json", "w"), indent=1)
print(res["line"]); print(res["line_std"])
PY
fi
