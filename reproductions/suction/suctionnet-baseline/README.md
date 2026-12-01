# SuctionNet-1Billion baseline

[SuctionNet-1Billion: A Large-Scale Benchmark for Suction Grasping](https://arxiv.org/abs/2103.12311)
(RA-L 2021) · [official implementation](https://github.com/graspnet/suctionnet-baseline) at
`93d604d` · no license file

The SuctionNet-1Billion baseline predicts a seal score map and an object center map from one
RGB-D or depth image. Up to 1024 suction points per view are sampled on a 10-pixel grid from the
smoothed product of the two maps, and each point takes the Open3D normal of the depth point cloud
(radius 1.5 cm) as its direction.

This folder runs the official implementation with the three released RealSense models on the
RealSense test split of SuctionNet-1Billion and evaluates the predictions with
[suctionnetAPI](https://github.com/graspnet/suctionnetAPI).

| Model | Network | Input |
|---|---|---|
| `rgbd` | DeepLabV3+ ResNet-101 | RGB-D |
| `depth` | DeepLabV3+ ResNet-101 | Depth |
| `fcn` | FCN of Zeng et al., ResNet-101 | RGB-D |

## Results

<!-- results:start -->

**SuctionNet-1Billion baseline, DeepLabV3+, RGB-D**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Top-50 AP (%) | 28.31 | 28.25 |
| test seen | Top-50 AP0.8 (%) | 3.41 | 3.45 |
| test seen | Top-50 AP0.4 (%) | 38.56 | 38.43 |
| test seen | Top-1 AP (%) | 43.98 | 46.28 |
| test seen | Top-1 AP0.8 (%) | 7.79 | 9.39 |
| test seen | Top-1 AP0.4 (%) | 60.81 | 62.99 |
| test similar | Top-50 AP (%) | 26.64 | 25.90 |
| test similar | Top-50 AP0.8 (%) | 3.42 | 3.49 |
| test similar | Top-50 AP0.4 (%) | 35.34 | 34.31 |
| test similar | Top-1 AP (%) | 36.59 | 37.43 |
| test similar | Top-1 AP0.8 (%) | 6.54 | 7.36 |
| test similar | Top-1 AP0.4 (%) | 49.30 | 49.87 |
| test novel | Top-50 AP (%) | 8.23 | 7.79 |
| test novel | Top-50 AP0.8 (%) | 0.35 | 0.35 |
| test novel | Top-50 AP0.4 (%) | 10.29 | 9.63 |
| test novel | Top-1 AP (%) | 14.32 | 12.73 |
| test novel | Top-1 AP0.8 (%) | 0.38 | 0.25 |
| test novel | Top-1 AP0.4 (%) | 19.95 | 17.64 |

**SuctionNet-1Billion baseline, DeepLabV3+, depth**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Top-50 AP (%) | 22.89 | 22.96 |
| test seen | Top-50 AP0.8 (%) | — | 1.70 |
| test seen | Top-50 AP0.4 (%) | — | 29.74 |
| test seen | Top-1 AP (%) | 30.54 | 30.61 |
| test seen | Top-1 AP0.8 (%) | — | 1.99 |
| test seen | Top-1 AP0.4 (%) | — | 39.32 |
| test similar | Top-50 AP (%) | 28.83 | 28.91 |
| test similar | Top-50 AP0.8 (%) | — | 2.83 |
| test similar | Top-50 AP0.4 (%) | — | 39.01 |
| test similar | Top-1 AP (%) | 39.39 | 39.57 |
| test similar | Top-1 AP0.8 (%) | — | 3.39 |
| test similar | Top-1 AP0.4 (%) | — | 55.94 |
| test novel | Top-50 AP (%) | 7.31 | 7.35 |
| test novel | Top-50 AP0.8 (%) | — | 0.30 |
| test novel | Top-50 AP0.4 (%) | — | 8.87 |
| test novel | Top-1 AP (%) | 10.47 | 10.59 |
| test novel | Top-1 AP0.8 (%) | — | 0.36 |
| test novel | Top-1 AP0.4 (%) | — | 13.41 |

**SuctionNet-1Billion baseline, FCN, RGB-D**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Top-50 AP (%) | 28.31 | 28.26 |
| test seen | Top-50 AP0.8 (%) | 3.37 | 3.45 |
| test seen | Top-50 AP0.4 (%) | 38.58 | 38.48 |
| test seen | Top-1 AP (%) | 42.59 | 48.39 |
| test seen | Top-1 AP0.8 (%) | 6.78 | 10.39 |
| test seen | Top-1 AP0.4 (%) | 60.70 | 66.58 |
| test similar | Top-50 AP (%) | 26.15 | 25.99 |
| test similar | Top-50 AP0.8 (%) | 3.35 | 3.27 |
| test similar | Top-50 AP0.4 (%) | 34.83 | 34.58 |
| test similar | Top-1 AP (%) | 35.56 | 34.44 |
| test similar | Top-1 AP0.8 (%) | 4.52 | 3.95 |
| test similar | Top-1 AP0.4 (%) | 48.95 | 48.11 |
| test novel | Top-50 AP (%) | 7.79 | 7.95 |
| test novel | Top-50 AP0.8 (%) | 0.38 | 0.38 |
| test novel | Top-50 AP0.4 (%) | 9.78 | 9.96 |
| test novel | Top-1 AP (%) | 13.15 | 14.38 |
| test novel | Top-1 AP0.8 (%) | 0.12 | 0.13 |
| test novel | Top-1 AP0.4 (%) | 19.80 | 21.28 |

<!-- results:end -->

Reported values: Table IV of the paper for `rgbd` (row "Ours") and `fcn` (row "Zeng et al."),
Table VII for `depth` (row "Only Depth"), RealSense. Table VII reports AP only. Metric and
evaluation protocol: [Notes](#notes).

## Usage

```bash
bash run.sh check                     # resolved paths and missing requirements, writes nothing
bash run.sh all                       # all stages in order
bash run.sh infer rgbd seen           # predictions of one model on one split
bash run.sh eval rgbd seen similar    # evaluation of selected splits
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-suction`. All suction reproductions use this environment. | — |
| `code` | Clones the official implementation at `93d604d` and applies [`code.patch`](code.patch). | — |
| `weights` | Downloads the three released checkpoints from Google Drive, verifies their SHA-256 and extracts them with `unzip`. | — |
| `data` | Downloads `dense_point_clouds.zip` from Google Drive, verifies its SHA-256, extracts it and verifies each file against the archive with [`unzip_checked.py`](unzip_checked.py). | — |
| `infer <model> [split]` | Writes the predictions of `rgbd`, `depth` or `fcn` on one split. Default: all three splits. | 4.8-7.4 h per split (`rgbd`, `depth`), 12.9 h for three splits (`fcn`) |
| `eval <model> [splits]` | Evaluates the splits with [`evaluate.py`](evaluate.py), which calls `SuctionNetEval.eval_seen`, `eval_similar` and `eval_novel` of suctionnetAPI, on `EVAL_PROC` CPU processes. `<model>` is a model name or a prediction folder. Default: all three splits. | 0.21-0.45 h per split with 15 processes |

`all` runs `env`, `code`, `weights` and `data`, then `infer` and `eval` for each model. Splits are
named `seen`, `similar` and `novel`, or `test_seen`, `test_similar` and `test_novel`.

A split has 7680 views. Inference takes at least 1.7 s per view and is dominated by CPU work
(normal estimation and grid sampling).

Outputs under `$GRASPPANDA_REPRO/suctionnet-baseline/`:

| Path | Content |
|---|---|
| `code/` | Clone of the official implementation |
| `weights/<model>_realsense/` | Released checkpoint of a model |
| `out/<model>/test_<split>/` | Predictions in the layout of suctionnetAPI |
| `out/<model>/eval/res_<split>.npy` | Evaluation result of a split |
| `out/<model>/eval/res_<split>.json` | Predictions and dense point clouds that the result was computed from |
| `out/<model>/eval/eval.log` | Evaluation log of `all` |

`eval` reuses a saved result while its predictions and the dense point clouds are unchanged.
Otherwise it renames the result to `res_<split>.stale-<time>.npy` and evaluates the split again.
`infer` recomputes every view.

### Requirements

Dataset folder `$GRASPPANDA_DATA/suctionnet1b/`:

| Path | Content | Source |
|---|---|---|
| `scenes/scene_0100` to `scenes/scene_0189` | Test scenes of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `models/` | Object models of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `dense_point_clouds/` | Dense object point clouds of the evaluator, 88 files | `data` stage |
| `archives/dense_point_clouds.zip` | Downloaded archive, 1.26 GB | `data` stage |

`scenes/` and `models/` can be symbolic links to an existing copy of GraspNet-1Billion.

- Tools: `unzip`, in addition to the [common requirements](../../README.md#requirements).
- Environment: the `env` stage installs Python 3.8, PyTorch 1.13.1 with CUDA 11.7, torchvision
  0.14.1, Open3D 0.17.0, suctionnetAPI at `0dac9f7` and suctionnms at `06e62ed`.
- Disk: weights 0.7 GB (`rgbd`), 0.7 GB (`depth`) and 2.4 GB (`fcn`). Dense point clouds 1.3 GB
  and their archive 1.3 GB. Predictions about 1.3 GB per model.
- GPU memory: 2.0 GB per inference process for `rgbd` and `depth`, 4.9 GB for `fcn`. The
  evaluation runs on the CPU.

If Google Drive rejects a download, download the file in a browser, save it in the folder below
and run the stage again. The stage verifies the SHA-256 of the file.

| File | Link | Folder |
|---|---|---|
| `dense_point_clouds.zip` | "dense point clouds (for evaluation)" on the [SuctionNet-1Billion page](https://graspnet.net/suction) | `$GRASPPANDA_DATA/suctionnet1b/archives/` |
| `realsense-deeplabplus-RGBD.zip` | [Pre-trained models](https://github.com/graspnet/suctionnet-baseline#pre-trained-models) | `$GRASPPANDA_REPRO/suctionnet-baseline/weights/rgbd_realsense/` |
| `realsense-deeplabplus-depth.zip` | [Pre-trained models](https://github.com/graspnet/suctionnet-baseline#pre-trained-models) | `$GRASPPANDA_REPRO/suctionnet-baseline/weights/depth_realsense/` |
| `realsense-convnet-RGBD.zip` | [Pre-trained models](https://github.com/graspnet/suctionnet-baseline#pre-trained-models) | `$GRASPPANDA_REPRO/suctionnet-baseline/weights/fcn_realsense/` |

### Options

| Variable | Default | Description |
|---|---|---|
| `EVAL_PROC` | `6` | CPU processes of the evaluation. The scores do not depend on it. |
| `EVAL_NAME` | `eval` | Name of the result folder inside the prediction folder. |
| `FORCE_EVAL` | `0` | `1` evaluates a split again when a current result exists. |
| `OMP_NUM_THREADS` | `1` | CPU threads of an inference process. |

Variables common to all reproductions, including `GRASPPANDA_DATA`, `GRASPPANDA_REPRO` and
`CUDA_VISIBLE_DEVICES`: [Environment variables](../../README.md#environment-variables).

## Differences from the paper

- Software: Python 3.8, PyTorch 1.13.1 with CUDA 11.7, torchvision 0.14.1, Open3D 0.17.0 and
  NumPy 1.23.5. Repository README: PyTorch 1.4.0 with CUDA 10.1. `requirements.txt` of the
  repository pins no versions.
- `code.patch` imports `load_state_dict_from_url` from `torch.hub` in six backbone files.
  Repository: from `torchvision.models.utils`, which torchvision 0.14.1 does not provide.

## Notes

- A suction grasp counts as a success when the product of its seal score and its wrench score
  reaches a threshold. AP is the precision of the top-k suction grasps of a view, averaged over
  k = 1 to 50 (top-50) or taken at k = 1 (top-1), over the thresholds 0.2, 0.4, 0.6 and 0.8, and
  over the views of a split. AP0.8 and AP0.4 use one threshold.
- suctionnetAPI applies non-maximum suppression (2 cm, 181 degrees) to the suction grasps of a view
  and keeps the 10 highest-scoring grasps of each object. A grasp that collides with the object
  models or the table counts as a failure.
- The evaluation uses the dense object point clouds released for suctionnetAPI
  (`dense_point_clouds.zip` on the SuctionNet-1Billion page).
- `inference.py` names the test similar split `test_similiar` and saves its predictions under that
  name. `run.sh` passes this name and creates the link `test_similar` for the evaluator.
- The model constructors download the ImageNet ResNet-101 weights of torchvision on first use,
  which requires network access. torchvision stores the file under `$TORCH_HOME` (default
  `~/.cache/torch`).

## Citation

```bibtex
@article{suctionnet,
  author={Cao, Hanwen and Fang, Hao-Shu and Liu, Wenhai and Lu, Cewu},
  journal={IEEE Robotics and Automation Letters},
  title={SuctionNet-1Billion: A Large-Scale Benchmark for Suction Grasping},
  year={2021},
  volume={6},
  number={4},
  pages={8718-8725},
  doi={10.1109/LRA.2021.3115406}
}
```
