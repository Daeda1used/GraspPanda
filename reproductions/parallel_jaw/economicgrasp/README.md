# EconomicGrasp

[An Economic Framework for 6-DoF Grasp Detection](https://arxiv.org/abs/2407.08366)
(ECCV 2024) · [official implementation](https://github.com/iSEE-Laboratory/EconomicGrasp) at `7361bb6` · MIT

EconomicGrasp predicts 6-DoF parallel-jaw grasps from a single-view point cloud with a sparse 3D
U-Net. Each seed point is supervised with one grasp per approach view, selected from the labels
over 12 in-plane angles and 4 depths, and the head classifies angle, depth and quality and
regresses the width. This folder runs the official implementation with the released RealSense
weights on the RealSense test split of GraspNet-1Billion, without the collision filter.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 68.21 | 69.23 |
| test seen, collision filter off | AP0.8 (%) | — | 80.46 |
| test seen, collision filter off | AP0.4 (%) | — | 64.73 |
| test similar, collision filter off | AP (%) | 61.19 | 61.47 |
| test similar, collision filter off | AP0.8 (%) | — | 73.99 |
| test similar, collision filter off | AP0.4 (%) | — | 54.24 |
| test novel, collision filter off | AP (%) | 25.48 | 25.18 |
| test novel, collision filter off | AP0.8 (%) | — | 31.08 |
| test novel, collision filter off | AP0.4 (%) | — | 13.69 |

<!-- results:end -->

Reported values: results table in the README of the official implementation (RealSense).

## Usage

```bash
bash run.sh check          # resolved paths and missing requirements, writes nothing
bash run.sh all            # code, env, weights, infer, score
bash run.sh infer seen     # inference on one split: seen, similar or novel
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `7361bb6` and applies [`code.patch`](code.patch). | — |
| `env` | Creates the conda environment `repro-economicgrasp` as a clone of `repro-cgnet` and builds MinkowskiEngine, `pointnet2` and `knn` from `libs/` of the cloned repository. | 5 min with `repro-cgnet` present |
| `weights` | Downloads `economicgrasp_realsense.tar` (189 MB) from release `v1` and verifies its SHA-256. | — |
| `infer [SPLIT]` | Runs `test.py --inference` on `seen`, `similar` and `novel`, or on `SPLIT` only, and writes the predictions to `out/dump/`. | 3.1 h for the three splits |
| `score` | Scores test seen, test similar and test novel with `python -m tools.compare_with_official` on the CPU. Writes AP, AP0.8 and AP0.4 of each split to `out/score_<split>.json`. | 3 to 4 min per split |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`,
  in the layout of the official download ([dataset guide](../../../docs/user_guides/datasets.md)).
  `infer` reads the RealSense images of scenes 100-189. `score` reads `models/` and `dex_models/`.
- Environment: conda environment `repro-economicgrasp` with Python 3.10, PyTorch 2.5.1 (CUDA
  12.1) and MinkowskiEngine 0.5.4, cloned from `repro-cgnet`. If `repro-cgnet` does not exist,
  `env` first runs the `env` stage of the
  [Contact-GraspNet reproduction](../contact-graspnet-gc6d/). `env` installs `openblas-devel`
  from the `anaconda` channel, `setuptools==59.8.0` and `ninja`.
- CUDA toolkit: CUDA 12.x in `CUDA_HOME` for the build of MinkowskiEngine, `pointnet2` and `knn`.
  `env` exits before it creates anything if `$CUDA_HOME/bin/nvcc` is not a CUDA 12.x compiler.
- GraspPanda: installed in the active environment for `score` and `all`. Run `pip install -e .`
  from the repository root ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 1.6 GB (`infer`).
- Disk: `code/` 16 MB, `weights/` 189 MB, `out/dump/` about 1.7 GB and `out/score_<split>.npy`
  18 MB per split in `$GRASPPANDA_REPRO/economicgrasp/`. The conda environment takes about 7 GB.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion folder. |
| `EG_SKIP_EVAL` | `1` | Skips the graspnetAPI evaluation at the end of `test.py`. Empty: `test.py` runs it after inference. |
| `CUDA_HOME` | `/usr/local/cuda-12.1` | CUDA 12.x toolkit of the `env` stage. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | Compute capability the extensions are built for. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `16` | Parallel compile jobs of the `env` stage. A lower value reduces the memory use of the MinkowskiEngine build. |
| `SCORE_WORKERS` | `8` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the evaluator. |

Variables common to all scripts:
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- MinkowskiEngine 0.5.4 built from `libs/MinkowskiEngine` of the repository with the CUDA 12
  step of its README. The README installs a clone of
  [NVIDIA/MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine).
- graspnetAPI from the fork [SeungBack/graspnetAPI](https://github.com/SeungBack/graspnetAPI) at
  `d71df90`, which `repro-cgnet` provides. `test.py` writes the predictions with this package.
  The README installs [graspnet/graspnetAPI](https://github.com/graspnet/graspnetAPI).
- Evaluation with the GraspPanda evaluator. `code.patch` adds `EG_SKIP_EVAL`, which skips the
  graspnetAPI evaluation at the end of `test.py`. The evaluator returns the same result as graspnetAPI on 1,592
  recorded frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- License: MIT. `libs/pointnet2` of the repository contains the cylinder-query operator of
  GraspNet-baseline (`_ext_src/src/cylinder_query_gpu.cu`), whose license permits non-commercial
  research use only.
- `EG_SKIP_EVAL= bash run.sh infer seen` also runs the graspnetAPI evaluation of `test.py`
  (about 1.4 h on the CPU). With the graspnetAPI fork of the environment, the evaluation prints
  AP, AP0.8 and AP0.4, saves `out/dump/ap_realsense_seen.npy` and exits with an `IndexError` at
  line 113 of `test.py`.
- Library method: [EconomicGrasp](../../../configs/economicgrasp/README.md). The
  [model zoo](https://daeda1used.github.io/GraspPanda/model_zoo/) lists its results with the
  same weights.

## Citation

```bibtex
@inproceedings{wu2024economic,
  title     = {An Economic Framework for 6-DoF Grasp Detection},
  author    = {Wu, Xiao-Ming and Cai, Jia-Feng and Jiang, Jian-Jian and Zheng, Dian and
               Wei, Yi-Lin and Zheng, Wei-Shi},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024}
}
```
