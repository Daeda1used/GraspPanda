# PointNetGPD (GraspNet-1Billion authors' revision)

[PointNetGPD: Detecting Grasp Configurations from Point Sets](https://arxiv.org/abs/1809.06267)
(ICRA 2019) · [revision by the GraspNet-1Billion authors](https://github.com/graspnet/PointNetGPD_revised) at `d9d47f6` · no license file

PointNetGPD samples grasp candidates on a point cloud and classifies each candidate with a
PointNet on the points inside the gripper. This folder runs the revision of the GraspNet-1Billion
authors with its classifier `main_lr_5.model` on the RealSense and Kinect test splits of
GraspNet-1Billion and evaluates the predictions with the GraspPanda evaluator.

## Results

<!-- results:start -->

**PointNetGPD, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 25.96 | 6.38 |
| test seen, collision filter on | AP0.8 (%) | 33.01 | 8.68 |
| test seen, collision filter on | AP0.4 (%) | 15.37 | 2.10 |
| test similar, collision filter on | AP (%) | 22.68 | 8.40 |
| test similar, collision filter on | AP0.8 (%) | 29.15 | 11.98 |
| test similar, collision filter on | AP0.4 (%) | 10.76 | 1.68 |
| test novel, collision filter on | AP (%) | 9.23 | 2.88 |
| test novel, collision filter on | AP0.8 (%) | 9.89 | 3.56 |
| test novel, collision filter on | AP0.4 (%) | 2.74 | 0.65 |

**PointNetGPD, Kinect**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 27.59 | 7.93 |
| test seen, collision filter on | AP0.8 (%) | 34.21 | 10.31 |
| test seen, collision filter on | AP0.4 (%) | 17.83 | 3.79 |
| test similar, collision filter on | AP (%) | 24.38 | 9.15 |
| test similar, collision filter on | AP0.8 (%) | 30.84 | 12.70 |
| test similar, collision filter on | AP0.4 (%) | 12.83 | 2.74 |
| test novel, collision filter on | AP (%) | 10.66 | 3.14 |
| test novel, collision filter on | AP0.8 (%) | 11.24 | 3.82 |
| test novel, collision filter on | AP0.4 (%) | 3.21 | 1.14 |

<!-- results:end -->

Reported values: Table 3 of the GraspNet-1Billion paper (Fang et al., CVPR 2020), row
"Liang et al.".

## Usage

```bash
bash run.sh check                # resolved paths and missing requirements, writes nothing
bash run.sh all                  # all stages, RealSense
CAMERA=kinect bash run.sh all    # all stages, Kinect
bash run.sh infer                # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `d9d47f6`, applies [`code.patch`](code.patch) and verifies the SHA-256 of `assets/learned_models/main_lr_5.model`. | — |
| `env` | Creates the conda environment `repro-pn2` with Python 3.8 and PyTorch 1.13.1 (CUDA 11.7). | — |
| `infer` | Runs `inference.py` in `SHARDS` parallel processes on the 23,040 frames of the test split. | 6.7 h (RealSense), about 9 h (Kinect) |
| `filter` | Runs [`unit_axes.py`](unit_axes.py), which copies the predictions without the grasps whose rotation matrix is not orthonormal and writes the counts to `unit_axes.json`. | about 15 min together with `score` |
| `score` | Runs `python -m tools.compare_with_official` on the filtered predictions for the three test splits. CPU only. | see `filter` |

The environment `repro-pn2` is shared with [FGC-GraspNet](../fgc-graspnet/) and
[RGB Matters](../rgb-matters/).

Outputs are written to `$GRASPPANDA_REPRO/pointnetgpd/`.

| Path | Content |
|---|---|
| `code/` | Patched clone with the classifiers. |
| `out/dump_<camera>_main_lr_5/` | Predictions of `inference.py`, about 0.6 GB for RealSense. |
| `out/dump_<camera>_main_lr_5_unit/` | Filtered predictions and `unit_axes.json`. |
| `out/dump_<camera>_main_lr_5_shard<n>.log` | Log of each inference process. |
| `out/eval/dump_<camera>_main_lr_5_unit_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). Inference reads
  `scenes/`. The `score` stage reads `models/` and `dex_models/`.
- Environment: `conda`. The `score` stage runs in the active environment, which requires
  GraspPanda ([installation](../../../docs/get_started/installation.md)).
- GPU memory: about 0.8 GB per inference process, of which PyTorch allocates 0.21 GiB.

### Options

| Variable | Default | Description |
|---|---|---|
| `CAMERA` | `realsense` | Camera of all stages: `realsense` or `kinect`. |
| `MODEL` | `main_lr_5` | Classifier in `assets/learned_models/`. |
| `SHARDS` | `5` | Parallel processes of the `infer` stage. |
| `SCORE_WORKERS` | `8` | Processes of the `score` stage. |
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- `code.patch` turns the dataset root, the camera, the dump folder, the model, the GPU and the
  scene range of `inference.py` into arguments with the original values as defaults. It adds
  frame shards and skips frames that exist.
- The network runs under `no_grad` in chunks of 32 crops. The grasps are saved as float32 arrays
  of shape (G, 17).
- `code.patch` removes the unused import `from model.dataset import *`, which requires
  python-pcl.
- Grasps whose rotation columns deviate from unit length by more than 1e-5 are removed before
  the evaluation: 3.1e-4 of the RealSense grasps and 4.8e-5 of the Kinect grasps. graspnetAPI
  1.2.11 and the GraspPanda evaluator reject such grasps.
- PyTorch 1.13.1, NumPy 1.23.5 and Open3D 0.17.0 (repository: versions not pinned).
- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- `main_lr_5.model` is the classifier that `inference.py` loads. The repository contains nine
  trained classifiers.
- `inference.py` samples 2,000 grasp candidates per frame in Darboux frames.
- The collision filter is the model-free filter of `inference.py` with voxel size 0.005,
  approach distance 0.03 and threshold 0.01.
- `inference.py` writes the width 0.08 m for every grasp. The grasp score is `softmax[:, 1]` of
  the three-class output of the classifier.
- Point sampling in `inference.py` is unseeded. Results vary between runs.
- The repository has no license file. The original PointNetGPD repository
  ([lianghongzhuo/PointNetGPD](https://github.com/lianghongzhuo/PointNetGPD)) is under the MIT
  license.

## Citation

```bibtex
@inproceedings{liang2019pointnetgpd,
  title     = {{PointNetGPD}: Detecting Grasp Configurations from Point Sets},
  author    = {Liang, Hongzhuo and Ma, Xiaojian and Li, Shuang and G{\"o}rner, Michael and Tang, Song and Fang, Bin and Sun, Fuchun and Zhang, Jianwei},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2019}
}

@inproceedings{fang2020graspnet,
  title={GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping},
  author={Fang, Hao-Shu and Wang, Chenxi and Gou, Minghao and Lu, Cewu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={11444--11453},
  year={2020}
}
```
