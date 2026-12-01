# GraNet

[GraNet: A Multi-Level Graph Network for 6-DoF Grasp Pose Generation in Cluttered Scenes](https://arxiv.org/abs/2312.03345)
(IROS 2023) · [official implementation](https://github.com/wang-h-w/GraNet) at `d9992e1` · MIT

GraNet builds graphs over a point cloud at the scene, object and grasp-point levels and
generates 6-DoF parallel-jaw grasps with graph neural networks. This folder runs the code of
`GraNet-unsort.zip`, the archive that the repository README links for the released weights, with
its RealSense and Kinect weights on the GraspNet-1Billion test split. The predictions are
evaluated with the GraspPanda evaluator.

## Results

<!-- results:start -->

**GraNet, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 43.33 | 43.15 |
| test seen, collision filter on | AP0.8 (%) | 52.56 | 52.33 |
| test seen, collision filter on | AP0.4 (%) | 34.03 | 33.88 |
| test similar, collision filter on | AP (%) | 39.98 | 39.90 |
| test similar, collision filter on | AP0.8 (%) | 48.66 | 48.47 |
| test similar, collision filter on | AP0.4 (%) | 32.00 | 31.92 |
| test novel, collision filter on | AP (%) | 14.90 | 14.84 |
| test novel, collision filter on | AP0.8 (%) | 18.66 | 18.60 |
| test novel, collision filter on | AP0.4 (%) | 7.76 | 6.66 |

**GraNet, Kinect**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 41.48 | 41.35 |
| test seen, collision filter on | AP0.8 (%) | 49.84 | 49.52 |
| test seen, collision filter on | AP0.4 (%) | 33.86 | 33.73 |
| test similar, collision filter on | AP (%) | 35.29 | 35.08 |
| test similar, collision filter on | AP0.8 (%) | 43.15 | 42.87 |
| test similar, collision filter on | AP0.4 (%) | 26.89 | 26.69 |
| test novel, collision filter on | AP (%) | 11.57 | 11.43 |
| test novel, collision filter on | AP0.8 (%) | 14.31 | 14.18 |
| test novel, collision filter on | AP0.4 (%) | 5.24 | 5.24 |

<!-- results:end -->

Reported values: Table I of the paper.

## Usage

```bash
bash run.sh check              # resolved paths and missing requirements, writes nothing
bash run.sh all                # all stages, both cameras
bash run.sh infer realsense    # one stage for one camera: realsense or kinect
bash run.sh score realsense
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Verifies the SHA-256 of `GraNet-unsort.zip`, extracts it to `raw/`, converts `dataset/graspnet_dataset_objectness.py` from CRLF to LF line endings and applies [`code.patch`](code.patch) with GNU `patch`. Clones the repository at `d9992e1`. | — |
| `env` | Creates the conda environment `repro-granet` with Python 3.9, DGL 1.1.3 (CUDA 11.8) and PyTorch 2.1.2 from conda-forge and builds the `pointnet2` and `knn` operators of the archive. | — |
| `weights` | Verifies the SHA-256 of the RealSense and Kinect weights in the archive. | seconds |
| `infer CAM` | Runs `test_granet.py` on the three test splits with the arguments of `command_test.sh`. `CAM` is `realsense` or `kinect`. | about 8 h per camera |
| `score CAM` | Runs `python -m tools.compare_with_official` on the three test splits. CPU only. | about 10 min per split |

Outputs are written to `$GRASPPANDA_REPRO/granet/`.

| Path | Content |
|---|---|
| `weights/` | `GraNet-unsort.zip`. |
| `raw/` | Extracted code and weights of the archive. |
| `code/` | Clone of the repository. |
| `out/<camera>/dump/` | Predictions, about 0.5 GB per camera. |
| `out/<camera>/score_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Code and weights: `GraNet-unsort.zip` (755 MB), linked at the end of the
  [Usage section](https://github.com/wang-h-w/GraNet#usage) of the repository README on
  [OneDrive](https://1drv.ms/u/s!An9egoqCQNjfkitDc51eUs_iFENG?e=yu2NvH) and
  [Baidu Pan](https://pan.baidu.com/s/1XWChDokAZRi48VHWWkJsUw?pwd=pxs4). Both links require a
  browser. Place the file at `$GRASPPANDA_REPRO/granet/weights/GraNet-unsort.zip` or set
  `GRANET_ZIP`. SHA-256: `b4cefbea75da25470d48d12a2511cf4ae3cf8690f3620f5284c92e1f16a20cd8`.
- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). Inference reads
  `scenes/`. The `score` stage reads `models/` and `dex_models/`.
- Environment: `conda` and a CUDA 11 toolkit (`CUDA_HOME`) for the `env` stage. The `score`
  stage runs in the active environment, which requires GraspPanda
  ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 1.45 GB during RealSense inference (`nvidia-smi`).

### Options

| Variable | Default | Description |
|---|---|---|
| `GRANET_ZIP` | `$GRASPPANDA_REPRO/granet/weights/GraNet-unsort.zip` | Path of the archive. |
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit that builds the operators. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architecture of the operators. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `16` | Parallel compile jobs of the `env` stage. |
| `SCORE_WORKERS` | `12` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Python 3.9, PyTorch 2.1.2 and DGL 1.1.3 (repository README: Python 3.7, PyTorch 1.7.1,
  DGL 0.7.2). `code.patch` renames `DGLHeteroGraph` to `DGLGraph`, replaces
  `torch._six.container_abcs` with `collections.abc` and ports the `knn` operator from the THC
  API to the CUDA caching allocator of PyTorch.
- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)). The official implementation
  calls graspnetAPI at the end of `test_granet.py`. `code.patch` adds the variable
  `GRANET_SKIP_EVAL`, which skips that call.

## Notes

- The collision filter runs with threshold 0.01, the default of `test_granet.py`.
  `command_test.sh` passes no threshold.
- `code.patch` applies to the code of the archive. The clone of the repository is not executed.
- For each camera, `logs/granet_<camera>/checkpoint.tar` is identical to
  `checkpoints/checkpoint9.tar` of the archive, the weights of epoch 10. The `weights` stage
  verifies both files.
- The repository and the code of the archive each carry an MIT `LICENSE`. The README of the
  archive is a copy of the [graspnet-baseline](https://github.com/graspnet/graspnet-baseline)
  README and keeps its statement that the code is free for non-commercial use.
- `dataset/graspnet_dataset_objectness.py` derives from the dataset code of graspnet-baseline,
  which is licensed for non-commercial research use. The header of `code.patch` carries this
  notice and the MIT notice of the archive.

## Citation

```bibtex
@inproceedings{wang2023granet,
  title={GraNet: A Multi-Level Graph Network for 6-DoF Grasp Pose Generation in Cluttered Scenes},
  author={Wang, Haowen and Niu, Wanhao and Zhuang, Chungang},
  booktitle={2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={937--943},
  year={2023},
  organization={IEEE}
}
```
