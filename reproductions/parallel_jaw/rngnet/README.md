# RNGNet

[Region-aware Grasp Framework with Normalized Grasp Space for Efficient 6-DoF Grasping](https://arxiv.org/abs/2406.01767)
(CoRL 2024) · [official implementation](https://github.com/THU-VCLab/RegionNormalizedGrasp) at `25a60d0` · no license file

RNGNet predicts a heatmap of grasp-region centers from an RGB-D image and, for each region,
predicts grasps in a normalized grasp space from a local patch. This folder runs the official
implementation with the released RealSense and Kinect weights on the GraspNet-1Billion test
split, with collision filter off, and evaluates the predictions with the GraspPanda evaluator.

## Results

<!-- results:start -->

**RNGNet, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 75.20 | 75.19 |
| test seen, collision filter off | AP0.8 (%) | — | 85.01 |
| test seen, collision filter off | AP0.4 (%) | — | 71.71 |
| test similar, collision filter off | AP (%) | 66.62 | 66.62 |
| test similar, collision filter off | AP0.8 (%) | — | 78.51 |
| test similar, collision filter off | AP0.4 (%) | — | 59.22 |
| test novel, collision filter off | AP (%) | 32.38 | 32.38 |
| test novel, collision filter off | AP0.8 (%) | — | 40.44 |
| test novel, collision filter off | AP0.4 (%) | — | 19.85 |

**RNGNet, Kinect**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 72.23 | 73.29 |
| test seen, collision filter off | AP0.8 (%) | — | 83.28 |
| test seen, collision filter off | AP0.4 (%) | — | 69.06 |
| test similar, collision filter off | AP (%) | 58.43 | 58.96 |
| test similar, collision filter off | AP0.8 (%) | — | 69.40 |
| test similar, collision filter off | AP0.4 (%) | — | 52.31 |
| test novel, collision filter off | AP (%) | 26.05 | 26.41 |
| test novel, collision filter off | AP0.8 (%) | — | 32.66 |
| test novel, collision filter off | AP0.4 (%) | — | 16.43 |

<!-- results:end -->

Reported values: Table 1 of the paper, without collision filter.

## Usage

```bash
bash run.sh check              # resolved paths and missing requirements, writes nothing
bash run.sh all                # all stages, both cameras
bash run.sh infer realsense    # one stage for one camera: realsense or kinect
bash run.sh score realsense
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-rngnet` with Python 3.8, PyTorch 1.11.0 (CUDA 11.3), pytorch3d 0.7.2 and the packages of the repository README. | about 10 min |
| `code` | Clones the repository at `25a60d0`, applies [`code.patch`](code.patch) and verifies the SHA-256 of the two weights in `checkpoints/`. | — |
| `infer CAM` | Runs `test_graspnet.py` on scenes 100 to 189 with the arguments of `test_graspnet.sh`. `CAM` is `realsense` or `kinect`. | 1 h 26 min per camera |
| `score CAM` | Runs `python -m tools.compare_with_official` on the three test splits. CPU only. | 36 to 40 min per camera |

The environment `repro-rngnet` is shared with [HGGD](../hggd/).

Outputs are written to `$GRASPPANDA_REPRO/rngnet/`.

| Path | Content |
|---|---|
| `code/` | Patched clone with the two weights, 41 MB each. |
| `out/<camera>/dump/` | Predictions, about 1.4 GB per camera. |
| `out/<camera>/logs/` | Logs of `test_graspnet.py`. |
| `out/<camera>/score_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). Inference reads
  `scenes/`. The `score` stage reads `models/` and `dex_models/`.
- Preprocessed labels of HGGD: `dataset_realsense.7z` (1.2 GB) and `dataset_kinect.7z` (1.3 GB)
  from the [Tsinghua Cloud folder](https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/) of the
  repository README. Extract them to `$GRASPPANDA_DATA/hggd-preprocessed` with `7z` (7-Zip or
  p7zip), for example `7z x dataset_realsense.7z -o"$GRASPPANDA_DATA/hggd-preprocessed"`. The
  folder then contains `6dto2drefine_<camera>/6d_dataset`.
- Environment: `conda`. The `score` stage runs in the active environment, which requires
  GraspPanda ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 2342 MiB (RealSense) and 2312 MiB (Kinect) during inference (`nvidia-smi`).

SHA-256 of the label archives:

| File | SHA-256 |
|---|---|
| `dataset_realsense.7z` | `c311dde51510d448041af06e92a82ae6f5cade873287a95fbd23bd7d1d5c90ae` |
| `dataset_kinect.7z` | `8f82b44367c14f9e6a7a4d011745ba5842dd537008861a3fd8ca3876c0614772` |

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `HGGD_DATA` | `$GRASPPANDA_DATA/hggd-preprocessed` | Folder of the extracted label archives. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)). The official implementation
  calls its `customgraspnetAPI` in `test_graspnet.py`. `code.patch` adds the variable
  `RNGNET_SKIP_EVAL`, which skips that call.
- `dataset/config.py` reads the camera from the variable `RNGNET_CAMERA` with default `kinect`
  (repository: a constant in the file).

## Notes

- The test loader opens the preprocessed label file of each frame. The model input consists of
  the images only.
- Each frame has at most 480 grasps: 48 centers with 10 grasps per region. The predictions are
  saved as float64 arrays.
- The weights in the repository have the same SHA-256 as `realsense.pth` and `kinect.pth` of
  [THU-VCLab/RNGNet](https://github.com/THU-VCLab/RNGNet).
- The repository has no top-level license file. `customgraspnetAPI/utils/dexnet` carries a
  license of the Regents of the University of California for educational, research and
  not-for-profit use. `customgraspnetAPI/utils/dexnet/grasping/meshpy` carries the Apache-2.0
  license.

## Citation

```bibtex
@inproceedings{chen2024regionaware,
  title     = {Region-aware Grasp Framework with Normalized Grasp Space for Efficient 6-DoF Grasping},
  author    = {Chen, Siang and Xie, Pengwei and Tang, Wei and Hu, Dingchang and Dai, Yixiang and Wang, Guijin},
  booktitle = {8th Annual Conference on Robot Learning (CoRL)},
  year      = {2024},
  url       = {https://openreview.net/forum?id=jPkOFAiOzf}
}
```
