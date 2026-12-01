# Diffusion-Suction

[Diffusion Suction Grasping with Large-Scale Parcel Dataset](https://arxiv.org/abs/2502.07238)
(IROS 2025) · [official implementation](https://github.com/TAO-TAO-TAO-TAO-TAO/Diffusion_Suction)
at `c91f0c7` · no license file

Diffusion-Suction predicts per-point suction scores for a point cloud with a diffusion model. A
denoising network conditioned on PointNet++ features generates four per-point maps in 20 DDIM
steps (seal, wrench, feasibility and visibility in the paper), and their product ranks the suction
points.

This folder trains the model with the official implementation on the RealSense training scenes of
SuctionNet-1Billion and evaluates it on the RealSense test split with
[suctionnetAPI](https://github.com/graspnet/suctionnetAPI). The repository provides no weights.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Top-50 AP (%) | 31.90 | 37.49 |
| test seen | Top-50 AP0.8 (%) | 4.79 | 7.06 |
| test seen | Top-50 AP0.4 (%) | 42.78 | 50.59 |
| test seen | Top-1 AP (%) | 54.79 | 57.30 |
| test seen | Top-1 AP0.8 (%) | 21.03 | 23.54 |
| test seen | Top-1 AP0.4 (%) | 68.59 | 72.36 |
| test similar | Top-50 AP (%) | 31.59 | 39.95 |
| test similar | Top-50 AP0.8 (%) | 4.27 | 7.28 |
| test similar | Top-50 AP0.4 (%) | 41.38 | 52.70 |
| test similar | Top-1 AP (%) | 47.00 | 49.81 |
| test similar | Top-1 AP0.8 (%) | 16.08 | 16.85 |
| test similar | Top-1 AP0.4 (%) | 59.36 | 62.55 |
| test novel | Top-50 AP (%) | 10.00 | 11.07 |
| test novel | Top-50 AP0.8 (%) | 0.76 | 0.94 |
| test novel | Top-50 AP0.4 (%) | 12.32 | 13.45 |
| test novel | Top-1 AP (%) | 14.14 | 16.40 |
| test novel | Top-1 AP0.8 (%) | 2.42 | 2.19 |
| test novel | Top-1 AP0.4 (%) | 17.67 | 19.99 |

<!-- results:end -->

Reported values: Table I of the paper, RealSense. Metric and evaluation protocol:
[Notes](#notes).

## Usage

```bash
bash run.sh check                # resolved paths and missing requirements, writes nothing
bash run.sh all                  # all stages in order
bash run.sh eval seen similar    # evaluation of selected splits
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-suction` with `../suctionnet-baseline/run.sh env` and builds `pointnet2_ops` from [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) at `b5ceb6d`. | — |
| `code` | Clones the official implementation at `c91f0c7` and applies [`code.patch`](code.patch) with `git apply --unidiff-zero`. | — |
| `data` | Downloads the dense point clouds of the evaluator with `../suctionnet-baseline/run.sh data` and writes one h5 file per view of scenes 0-189 with `CONV_PROC` CPU processes. | 5.0 h for the 25600 training views with 5 processes |
| `train` | Trains 500 epochs with `train.py` at batch size `BATCH_SIZE`. | 30.8 h |
| `infer` | Writes the predictions of the checkpoint with the lowest validation loss on scenes 100-189. | 5.0 h |
| `eval [splits]` | Evaluates the splits with `../suctionnet-baseline/run.sh eval` on `EVAL_PROC` CPU processes. Default: all three splits. | 0.33-0.37 h per split with 15 processes |

Splits are named `seen`, `similar` and `novel`, or `test_seen`, `test_similar` and `test_novel`.
The h5 conversion takes about 3.6 s per view per CPU process, training about 3.7 min per epoch of
256 iterations, and inference 0.78 s per view.

Behavior of a repeated run:

| Stage | Behavior |
|---|---|
| `train` | Does nothing after a complete run of 500 epochs. An interrupted run resumes from the latest periodic checkpoint. The optimizer state is not restored. |
| `infer` | Keeps the views predicted with the same checkpoint. Stops if `out/dump/` holds predictions of another checkpoint. `out/dump/CHECKPOINT.sha256` names the checkpoint of the predictions. |
| `eval` | Stops if `out/dump/` holds predictions of another checkpoint. Reuses a result while its predictions and the dense point clouds are unchanged. |

Outputs under `$GRASPPANDA_REPRO/diffusion-suction/`:

| Path | Content |
|---|---|
| `code/` | Clone of the official implementation with `code.patch` |
| `h5/` | Converted views, 48640 files |
| `weights/trained/` | Training log, `checkpoint.tar` (lowest validation loss) and one checkpoint every 50 epochs |
| `out/dump/` | Predictions in the layout of suctionnetAPI |
| `out/dump/eval/res_<split>.npy` | Evaluation result of a split |
| `out/dump/eval/eval.log` | Evaluation log |

### Requirements

Dataset folder `$GRASPPANDA_DATA/suctionnet1b/`:

| Path | Content | Source |
|---|---|---|
| `scenes/scene_0000` to `scenes/scene_0189` | Training scenes 0-99 (archives `train_1` to `train_4`) and test scenes 100-189 of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `models/` | Object models of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `seal_label/`, `wrench_label/`, `suction_collision_label/` | Labels of SuctionNet-1Billion, about 18 MB | [SuctionNet-1Billion](https://graspnet.net/suction) |
| `dense_point_clouds/` | Dense object point clouds of the evaluator | `data` stage |

`scenes/`, `models/` and the label folders can be symbolic links to existing copies. Manual
download of `dense_point_clouds.zip`:
[SuctionNet-1Billion baseline](../suctionnet-baseline/README.md#requirements).

- Environment: the conda environment `repro-suction`, shared with the SuctionNet-1Billion
  baseline, and `pointnet2_ops`, which the `env` stage builds from source. The build requires a
  CUDA 11 toolkit in `CUDA_HOME` and GCC 11 or older.
- Disk: h5 files 14 GB. Checkpoints 45 MB each, about 0.4 GB in total. Predictions about 0.6 GB.
- GPU memory: 5.1 GB for training at batch size 4, about 10.2 GB at batch size 8.

Build of `pointnet2_ops`:

| Case | Command |
|---|---|
| `CUDA_HOME` of the shell names another CUDA version | `CUDA_HOME=/usr/local/cuda-11.8 bash run.sh env` |
| Default compiler newer than GCC 11 | Install `gcc-11` and `g++-11`, then `CC=gcc-11 CXX=g++-11 bash run.sh env` |
| Build runs out of memory | Lower `MAX_JOBS`, for example `MAX_JOBS=4 bash run.sh env` |
| Rebuild for another GPU | `conda run -n repro-suction pip uninstall -y pointnet2_ops`, then `bash run.sh env` |

### Options

| Variable | Default | Description |
|---|---|---|
| `BATCH_SIZE` | `4` | Training batch size. The recorded results use 4. |
| `CONV_PROC` | `5` | CPU processes of the h5 conversion. |
| `CKPT` | `weights/trained/checkpoint.tar` | Path of the checkpoint for `infer` and `eval`. The default is relative to `$GRASPPANDA_REPRO/diffusion-suction/`. |
| `FORCE` | `0` | `1` makes `train` start from scratch and keep the finished run as `weights/trained.<time>`, and makes `infer` replace predictions of another checkpoint and keep them as `out/dump.<time>`. |
| `EVAL_PROC` | `6` | CPU processes of the evaluation. The scores do not depend on it. |
| `EVAL_NAME` | `eval` | Name of the result folder in `out/dump/`. |
| `FORCE_EVAL` | `0` | `1` evaluates a split again when a current result exists. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit for the build of `pointnet2_ops`. The recorded results use CUDA 11.8. |
| `CC`, `CXX` | system compiler | C and C++ compiler for the build. |
| `MAX_JOBS` | `8` | Parallel compile jobs. |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the visible GPU | Target architecture of the build, 8.6 for an RTX 3090. |

Variables common to all reproductions, including `GRASPPANDA_DATA`, `GRASPPANDA_REPRO` and
`CUDA_VISIBLE_DEVICES`: [Environment variables](../../README.md#environment-variables).

## Differences from the paper

- Weights: retrained with `train.py` of the official implementation on RealSense scenes 0-95 of
  SuctionNet-1Billion. The repository provides no weights.
- Batch size: 4. `train.py` of the repository: 8. The learning rate is unchanged.
- `code.patch` adds gradient checkpointing over the 20 DDIM steps during training.
- Training data: `sn1b_to_h5.py`, added by `code.patch`, converts each SuctionNet-1Billion view to
  one h5 file with the keys of the repository's loader. The repository reads Parcel-Suction h5
  files. A file holds 16384 points, their Open3D normals (radius 1.5 cm, oriented to the camera)
  and three label values per point from the nearest SuctionNet-1Billion label point: seal score,
  wrench score and one minus the collision label. The label values are 0 outside the objects.
- Fourth label map: objectness, 1 on object points and 0 elsewhere. Paper: visibility.
- Training set: scenes 0-95 in 24 chunks of 4 scenes x 256 views. Validation set: views 0-127 of
  scenes 96-99. Repository script: 24 chunks of 20 x 50 samples and cycles 480-489 of
  Parcel-Suction for validation.
- Input points: each view, test views included, is cropped to the workspace box of the ground-truth
  segmentation (object bounding box in the table frame plus 2 cm), then reduced with a 3 mm voxel
  grid and farthest point sampling to 16384 points.
- Inference: `infer_suctionnet.py`, added by `code.patch`, follows `tools/aaaa/test_ap_l.py` of the
  repository with 2 mm input noise, 20 DDIM steps, a score equal to the product of the four maps
  and `nms_suction` with threshold 0.02. Coordinates are in meters, and the NMS threshold is
  0.02 m. Repository script: millimeters. Random seeds are fixed to 0.
- Software: Python 3.8, PyTorch 1.13.1 with CUDA 11.7, NumPy 1.23.5, Open3D 0.17.0, h5py 3.11.0 and
  `pointnet2_ops` 3.0.0 from Pointnet2_PyTorch at `b5ceb6d` built with CUDA 11.8. Repository
  README: Python 3.6, CUDA 10.0, cuDNN 7.4, torch 1.1.0 and torchvision 0.3.0.
- Evaluator: suctionnetAPI, unmodified. The repository README names suctionnetAPI as the evaluation
  code.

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
- Training follows the schedule of `train.py`: 500 epochs, Adam, learning rate 1e-3 multiplied by
  0.7 every 80 epochs, a new data chunk every 3 epochs, 2 mm noise on the input points and
  validation every 10 epochs after epoch 50.
- The recorded results use the checkpoint with the lowest validation loss, epoch 460 of 500. The
  checkpoint is not distributed.
- At test time the network reads the point coordinates and their Open3D normals. The label maps of
  the h5 files are not network inputs. The ground-truth segmentation enters through the workspace
  crop.

## Citation

```bibtex
@inproceedings{huang2025diffusion,
  title={Diffusion Suction Grasping with Large-Scale Parcel Dataset},
  author={Huang, Dingtao and Hua, Debei and Yu, Dongfang and He, Xinyi and Lin, Ente and Wang, Lianghong and Hou, Jinliang and Zeng, Long},
  booktitle={2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2025},
  organization={IEEE}
}
```
