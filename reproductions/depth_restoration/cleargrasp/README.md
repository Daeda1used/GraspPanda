# ClearGrasp

[ClearGrasp: 3D Shape Estimation of Transparent Objects for Manipulation](https://arxiv.org/abs/1910.02550)
(ICRA 2020) · [official implementation](https://github.com/Shreeyak/cleargrasp) at `0688647` · Apache-2.0

ClearGrasp estimates the depth of transparent objects from one RGB-D image. Three DeepLabv3+
networks predict surface normals, occlusion boundaries and transparent-object masks from the RGB
image, and a global optimization (`depth2depth`) fills in the depth under the masks. This folder
runs the official implementation with the released weights on the four splits of Table I of the
paper.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| real-known | RMSE (m) | 0.039 | 0.039 |
| real-known | REL | 0.053 | 0.051 |
| real-known | MAE (m) | 0.029 | 0.029 |
| real-known | δ1.05 (%) | 70.23 | 72.86 |
| real-known | δ1.10 (%) | 86.98 | 86.99 |
| real-known | δ1.25 (%) | 97.25 | 95.62 |
| real-novel | RMSE (m) | 0.028 | 0.035 |
| real-novel | REL | 0.040 | 0.046 |
| real-novel | MAE (m) | 0.022 | 0.026 |
| real-novel | δ1.05 (%) | 79.18 | 76.74 |
| real-novel | δ1.10 (%) | 92.46 | 90.82 |
| real-novel | δ1.25 (%) | 98.19 | 97.30 |
| syn-known | RMSE (m) | 0.044 | 0.040 |
| syn-known | REL | 0.047 | 0.053 |
| syn-known | MAE (m) | 0.033 | 0.030 |
| syn-known | δ1.05 (%) | 71.23 | 70.79 |
| syn-known | δ1.10 (%) | 92.60 | 89.78 |
| syn-known | δ1.25 (%) | 98.24 | 96.93 |
| syn-novel | RMSE (m) | 0.040 | 0.041 |
| syn-novel | REL | 0.071 | 0.067 |
| syn-novel | MAE (m) | 0.035 | 0.035 |
| syn-novel | δ1.05 (%) | 42.95 | 46.80 |
| syn-novel | δ1.10 (%) | 80.04 | 82.61 |
| syn-novel | δ1.25 (%) | 98.10 | 97.75 |

<!-- results:end -->

Reported values: Table I of the paper.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements
bash run.sh all       # env, code, weights, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-depth-restoration` with `../dfnet/run.sh env` if it does not exist. DFNet and SwinDRNet use the same environment. | — |
| `code` | Clones the official implementation at `0688647`, applies `code.patch`, builds `depth2depth` and prints the difference between its output on the sample files of the repository and the expected output. | — |
| `weights` | Downloads `cleargrasp-checkpoints.zip`, verifies its SHA-256 and unpacks it. | — |
| `data` | Downloads `cleargrasp-dataset-test-val.tar`, verifies its SHA-256 and extracts it to `$GRASPPANDA_DATA/cleargrasp/cleargrasp-dataset-test-val/`. | — |
| `eval` | Runs `eval_depth_completion.py` once per split. | 1.9 h |

Time of the `eval` stage per split: real-known 12 min, real-novel 9 min, syn-known 45 min,
syn-novel 45 min. `depth2depth` runs on the CPU.

Outputs of the `eval` stage in `$GRASPPANDA_REPRO/cleargrasp/out/<split>/`:

| File | Content |
|---|---|
| `config.yaml` | Configuration of the run. |
| `log.txt` | Log of the run. The mean metrics are at its end. |
| `exp-000/computed_errors.csv` | One row of metrics per image. The columns `Delta 1.25`, `Delta 1.25^2` and `Delta 1.25^3` contain δ1.05, δ1.10 and δ1.25 (thresholds in `api/depth_completion_api.py`). |
| `peak_mem_mib.txt` | Peak GPU memory of the run in MiB. |

### Requirements

| Item | Requirement |
|---|---|
| Data | [`cleargrasp-dataset-test-val.tar`](https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar), 1.8 GB. Folder: `$GRASPPANDA_DATA/cleargrasp/cleargrasp-dataset-test-val/`. |
| Weights | [`cleargrasp-checkpoints.zip`](https://storage.googleapis.com/cleargrasp/cleargrasp-checkpoints.zip), 0.9 GB. |
| Environment | conda environment `repro-depth-restoration` with Python 3.8, PyTorch 1.13.1+cu117 and conda-forge hdf5 2.2.0. |
| System packages | `make`, `g++` and the OpenGL, GLU and X11 development files for the `code` stage, `unzip` for the `weights` stage. Ubuntu: `sudo apt install build-essential libgl1-mesa-dev libglu1-mesa-dev libx11-dev unzip`. The recorded results use g++ 11.4.0. |
| Disk | 1.8 GB for the data (3.6 GB during extraction), 1.0 GB for the weights. |
| GPU memory | 1.3 GiB peak. |

### Options

The script reads the common variables only (`GRASPPANDA_DATA`, `GRASPPANDA_REPRO`,
`REPRO_ENV_PREFIX`, `REPRO_CONDA_ENVS`, `CUDA_VISIBLE_DEVICES`):
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Python 3.8, PyTorch 1.13.1 with CUDA 11.7, numpy 1.23.5 and Open3D 0.17. The repository README
  lists Python 3.6, PyTorch 1.3 and CUDA 9.0.
- `depth2depth` is linked against conda-forge hdf5 2.2.0, with the Makefile variables passed on
  the `make` command line. The repository README installs the system HDF5 (`libhdf5-dev`) and
  edits the Makefile.
- On the sample files of the repository, the `depth2depth` output differs from
  `expected-output-depth.png` by at most 1.25 mm (mean 0.09 mm).
- `CG_SKIP_VIS=1` in the `eval` stage. With this variable set, `code.patch` skips
  `store_depth_completion_outputs()`, which writes the per-image output depth, mask, normals,
  outlines and point-cloud visualizations. The metrics are computed before this call.

## Notes

Splits of Table I of the paper:

| Split | Folders | Images |
|---|---|---|
| real-known | `real-val/d435` | 173 images of the 5 training objects |
| real-novel | `real-test/d415`, `real-test/d435` | 90 + 23 images of 5 novel objects |
| syn-known | `synthetic-val` | 532 images |
| syn-novel | `synthetic-test` | 408 images of 4 novel objects |

- Metrics are computed over transparent-object pixels at 256x144 with the released
  `config.yaml.sample`. `depth2depth` runs at the same resolution with inertia weight 1000,
  smoothness weight 0.001, tangent weight 1 and no output filter. The script changes only the
  paths and the file lists.
- The released configuration uses one set of intrinsics for all images: fx = fy = 185, cx = 128,
  cy = 72 at 256x144.
- `eval_depth_completion.py` divides the metric sums by the number of listed images, including
  images for which depth completion fails. No image failed in the recorded run.
- The weights of ClearGrasp retrained on TransCG
  ([TransCG paper](https://arxiv.org/abs/2202.08471), Table II) are not released.

## Citation

```bibtex
@inproceedings{sajjan2020cleargrasp,
  title     = {{ClearGrasp}: {3D} Shape Estimation of Transparent Objects for Manipulation},
  author    = {Sajjan, Shreeyak and Moore, Matthew and Pan, Mike and Nagaraja, Ganesh and Lee, Johnny
               and Zeng, Andy and Song, Shuran},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2020},
  doi       = {10.1109/ICRA40945.2020.9197518}
}
```
