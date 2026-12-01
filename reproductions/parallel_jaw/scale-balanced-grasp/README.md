# Scale-Balanced-Grasp

[Towards Scale Balanced 6-DoF Grasp Detection in Cluttered Scenes](https://openreview.net/pdf?id=tiPHpS4eA4)
(CoRL 2022) · [official implementation](https://github.com/mahaoxiang822/Scale-Balanced-Grasp) at `995d6f8` · MIT

Scale-Balanced-Grasp predicts 6-DoF parallel-jaw grasps from a single-view point cloud. It
extends GraspNet-baseline with multi-scale cylinder grouping, a loss weighted by grasp width and
object-balanced sampling of the seed points. This folder runs the official implementation with
the released RealSense weights on the RealSense test split of GraspNet-1Billion, without the
collision filter and without object-balanced sampling (`command_test.sh`).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 58.95 | 57.84 |
| test seen, collision filter off | AP0.8 (%) | — | 67.00 |
| test seen, collision filter off | AP0.4 (%) | — | 53.58 |
| test similar, collision filter off | AP (%) | 52.97 | 51.58 |
| test similar, collision filter off | AP0.8 (%) | — | 61.76 |
| test similar, collision filter off | AP0.4 (%) | — | 45.48 |
| test novel, collision filter off | AP (%) | 22.63 | 21.99 |
| test novel, collision filter off | AP0.8 (%) | — | 27.77 |
| test novel, collision filter off | AP0.4 (%) | — | 11.64 |

<!-- results:end -->

Reported values: Table 2 of the paper ([arXiv 2212.05275](https://arxiv.org/abs/2212.05275)),
row "Ours" (RealSense, without the collision filter).

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # code, env, weights, infer, score
bash run.sh infer     # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `995d6f8` and applies [`code.patch`](code.patch). | — |
| `env` | Creates the conda environment `repro-sbg` as a clone of `repro-pcr` and builds the `pointnet2` and `knn` operators of the cloned repository. | 2 min with `repro-pcr` present |
| `weights` | Downloads the Google Drive folder of the released weights with `gdown` (33 MB) and verifies the SHA-256 of `log_full_model/checkpoint.tar`. The folder includes `log_insseg/checkpoint.tar` (14 MB), the segmentation weights of object-balanced sampling. | — |
| `infer` | Runs `test.py --collision_thresh 0 --camera realsense` on scenes 100-189 (23,040 frames) and writes the predictions to `out/dump_rs/`. | 2.4 h |
| `score` | Scores test seen, test similar and test novel with `python -m tools.compare_with_official` on the CPU. Writes AP, AP0.8 and AP0.4 of each split to `out/score_rs_<split>.json`. | 3 to 5 min per split |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`,
  in the layout of the official download ([dataset guide](../../../docs/user_guides/datasets.md)).
  `infer` reads the RealSense images of scenes 100-189. `score` reads `models/` and `dex_models/`.
- Environment: conda environment `repro-sbg` with Python 3.8 and PyTorch 1.13.1 (CUDA 11.7),
  cloned from `repro-pcr`. If `repro-pcr` does not exist, `env` first runs the `code` and `env`
  stages of the [PCR reproduction](../pcr/). `weights` installs `gdown` into `repro-sbg`.
- CUDA toolkit: CUDA 11.x in `CUDA_HOME` for the operator build. `env` exits before it creates
  anything if `$CUDA_HOME/bin/nvcc` is not a CUDA 11.x compiler.
- GraspPanda: installed in the active environment for `score` and `all`. Run `pip install -e .`
  from the repository root ([installation](../../../docs/get_started/installation.md)).
- Disk: `code/` 2 MB, `weights/` 33 MB, `out/dump_rs/` about 400 MB and
  `out/score_rs_<split>.npy` 18 MB per split in `$GRASPPANDA_REPRO/scale-balanced-grasp/`. The
  conda environment takes about 6 GB.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion folder. |
| `SBG_CKPT` | `$GRASPPANDA_REPRO/scale-balanced-grasp/weights/log_full_model/checkpoint.tar` | RealSense checkpoint. `weights` skips the download if the file exists and verifies its SHA-256. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.x toolkit of the `env` stage. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | Compute capability the operators are built for. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `16` | Parallel compile jobs of the `env` stage. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the evaluator. |

Variables common to all scripts:
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Inference with `command_test.sh`, which does not apply object-balanced sampling. The
  repository provides object-balanced sampling as `command_test_obs.sh`, with the segmentation
  weights `log_insseg/checkpoint.tar`.
- PyTorch 1.13.1 with CUDA 11.7 (repository: PyTorch 1.6).
- `knn` operator on the CUDA caching allocator of PyTorch (`code.patch`). The repository uses
  the THC API, which PyTorch 1.11 removed.
- `collections.abc` for `torch._six.container_abcs` in `dataset/graspnet_dataset.py` and
  `dataset/instanceseg_dataset.py` (`code.patch`). PyTorch 1.13 removed `torch._six`.
- Evaluation with the GraspPanda evaluator (repository: `evaluate.py`). The evaluator returns the same result as graspnetAPI on 1,592 recorded frames
  ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- License: MIT. The README of the official implementation states that the code is based on
  GraspNet-baseline, whose license permits non-commercial research use only.
- Library method: [Scale-Balanced-Grasp](../../../configs/scale_balanced_grasp/README.md). The
  [model zoo](https://daeda1used.github.io/GraspPanda/model_zoo/) lists its results with the
  same weights.

## Citation

```bibtex
@inproceedings{ma2022scalebalanced,
  title     = {Towards Scale Balanced 6-DoF Grasp Detection in Cluttered Scenes},
  author    = {Ma, Haoxiang and Huang, Di},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2022}
}
```
