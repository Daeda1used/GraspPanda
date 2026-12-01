# FGC-GraspNet

[Hybrid Physical Metric For 6-DoF Grasp Pose Detection](https://arxiv.org/abs/2206.11141)
(ICRA 2022) · [official implementation](https://github.com/luyh20/FGC-GraspNet) at `dedc17c` · no license file

FGC-GraspNet predicts 6-DoF parallel-jaw grasps from a single-view point cloud and is trained on
grasp scores of the hybrid physical metric (HPM). This folder runs the official implementation
with the released RealSense weights on the GraspNet-1Billion test split. `test.py` evaluates the
grasps with HPM, and the GraspPanda evaluator evaluates the same grasps with the
GraspNet-1Billion AP.

## Results

<!-- results:start -->

**FGC-GraspNet, RealSense, HPM**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | HPM mAP (%) | 49.68 | 47.74 |
| test seen, collision filter on | HPM AP0.3 (%) | 53.06 | 50.08 |
| test seen, collision filter on | HPM AP0.7 (%) | 33.73 | 31.71 |
| test similar, collision filter on | HPM mAP (%) | 40.09 | 39.93 |
| test similar, collision filter on | HPM AP0.3 (%) | 38.40 | 38.17 |
| test similar, collision filter on | HPM AP0.7 (%) | 23.31 | 23.22 |
| test novel, collision filter on | HPM mAP (%) | 26.01 | 26.01 |
| test novel, collision filter on | HPM AP0.3 (%) | 17.37 | 17.30 |
| test novel, collision filter on | HPM AP0.7 (%) | 5.03 | 5.04 |

**FGC-GraspNet, RealSense, AP**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | — | 56.33 |
| test seen, collision filter on | AP0.8 (%) | — | 68.46 |
| test seen, collision filter on | AP0.4 (%) | — | 45.58 |
| test similar, collision filter on | AP (%) | — | 50.69 |
| test similar, collision filter on | AP0.8 (%) | — | 62.62 |
| test similar, collision filter on | AP0.4 (%) | — | 39.36 |
| test novel, collision filter on | AP (%) | — | 21.60 |
| test novel, collision filter on | AP0.8 (%) | — | 27.01 |
| test novel, collision filter on | AP0.4 (%) | — | 10.00 |

<!-- results:end -->

Reported values: results table of the paper, RealSense, HPM.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, weights, test, score
bash run.sh test     # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `dedc17c` and applies [`code.patch`](code.patch). | seconds |
| `env` | Creates the conda environment `repro-pn2` with Python 3.8 and PyTorch 1.13.1 (CUDA 11.7) and builds the `pointnet2` and `knn` operators of the repository. | — |
| `weights` | Downloads `realsense_checkpoint.tar` (13.6 MB) from Google Drive with `gdown` and verifies its SHA-256. | seconds |
| `test` | Runs `test.py` twice, without and with `--hpm_match_view`. Each run writes its HPM values to a log and its grasps to a folder. | about 5 h per run |
| `score` | Runs `python -m tools.compare_with_official` on the grasps of both runs for the three test splits. CPU only. | about 9 min per run |

Each `test.py` run loads the grasp and collision labels in 8 to 11 min and then takes 0.75 s
per frame. The environment `repro-pn2` is shared with [RGB Matters](../rgb-matters/) and
[PointNetGPD](../pointnetgpd/).

Outputs are written to `$GRASPPANDA_REPRO/fgc-graspnet/`.

| Path | Content |
|---|---|
| `code/`, `weights/` | Patched clone and released weights. |
| `out/test_realsense.log` | Output of `test.py` without `--hpm_match_view`. |
| `out/test_realsense_hpm-matched.log` | Output of `test.py --hpm_match_view` with the HPM values of the table. |
| `out/dump_realsense/`, `out/dump_realsense_hpm-matched/` | Grasps of the two runs, about 130 MB each. |
| `out/eval/realsense<run>_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). `test.py` reads
  `scenes/`, `grasp_label/` and `collision_label/`. The `score` stage reads `models/` and
  `dex_models/`.
- HPM labels: `FGC_label.rar` from the
  [Google Drive link](https://drive.google.com/u/0/uc?id=1wAcGKOAO3EKWV0iih5sSVW5fHsu0X11R&export=download)
  of the repository README, SHA-256
  `0d654a0c583e8a77cb2c6f078a4febcb1a3c44771131f18a5d8f1528ae8741fe`. Extract it to the
  GraspNet-1Billion root with `unrar` or `7z`, for example
  `unrar x FGC_label.rar "$GRASPPANDA_DATA/graspnet1b/"`. The folder `FGC_label/` takes about
  6 GB.
- Environment: `conda` and a CUDA 11 toolkit (`CUDA_HOME`) for the `env` stage. The `score`
  stage runs in the active environment, which requires GraspPanda
  ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 2.08 GiB allocated by PyTorch during `test`.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit that builds the operators. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architecture of the operators. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `8` | Parallel compile jobs of the `env` stage. |
| `SCORE_WORKERS` | `6` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- HPM values from `test.py --hpm_match_view`, an option added by `code.patch`. The option calls
  `match_grasp_view_and_label` before `pred_decode` and leaves the predictions unchanged.
- Batch size 1 (`test.sh`: 3).
- Python 3.8, PyTorch 1.13.1, Open3D 0.17 and NumPy 1.23 (repository README: Python 3.6.13,
  PyTorch 1.8.1, Open3D 0.8). `code.patch` replaces `torch._six.container_abcs` with
  `collections.abc` and ports the `knn` operator from the THC API to the CUDA caching allocator
  of PyTorch.
- The collision filter reads the workspace point cloud that the DataLoader worker returns. The
  official implementation reads the frame a second time in the main loop.

## Notes

- The AP entry is evaluated with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592
  recorded frames ([test](../../../tests/integration/test_eval_parity.py)).
- Without `--hpm_match_view`, `pred_decode` keeps four HPM labels per grasp. With the option,
  each grasp has one label.
- Both entries use the grasps that `test.py` keeps after NMS (3 cm, 30°) and the collision
  filter (voxel size 0.01, approach distance 0.05, threshold 0.01).
- `code.patch` adds the option `--dump_dir` to `test.py`, which saves the grasps of each frame as
  a float32 array of shape (G, 17).
- `test.py` sets no seed.
- The repository has no license file. Its `pointnet2` operators carry the MIT notice of
  [votenet](https://github.com/facebookresearch/votenet).

## Citation

```bibtex
@inproceedings{lu2022hybrid,
  title={Hybrid Physical Metric For 6-DoF Grasp Pose Detection},
  author={Lu, Yuhao and Deng, Beixing and Wang, Zhenyu and Zhi, Peiyuan and Li, Yali and Wang, Shengjin},
  booktitle={2022 International Conference on Robotics and Automation (ICRA)},
  pages={8238--8244},
  year={2022},
  organization={IEEE}
}
```
