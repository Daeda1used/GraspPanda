# DFNet

[TransCG: A Large-Scale Real-World Dataset for Transparent Object Depth Completion and a Grasping Baseline](https://arxiv.org/abs/2202.08471)
(RA-L 2022) · [official implementation](https://github.com/Galaxies99/TransCG) at `f80708a` and `135f9e0` · CC BY-NC-SA 4.0

DFNet (Depth Filler Net) completes the depth of scenes with transparent objects. A U-Net of dense
blocks takes an RGB image and the raw depth and returns a refined depth map. This folder runs
`test.py` of the official implementation with the two released checkpoints on the TransCG test
split: 52 scenes with 23,524 images from a RealSense D435 and a RealSense L515.

## Results

<!-- results:start -->

**DFNet, paper checkpoint**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| TransCG test | RMSE (m) | 0.018 | 0.018 |
| TransCG test | REL | 0.027 | 0.027 |
| TransCG test | MAE (m) | 0.012 | 0.012 |
| TransCG test | δ1.05 (%) | 83.76 | 83.77 |
| TransCG test | δ1.10 (%) | 95.67 | 95.67 |
| TransCG test | δ1.25 (%) | 99.71 | 99.71 |

**DFNet, 2022-10-14 checkpoint**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| TransCG test | RMSE (m) | 0.018 | 0.018 |
| TransCG test | REL | 0.026 | 0.026 |
| TransCG test | MAE (m) | 0.013 | 0.013 |
| TransCG test | δ1.05 (%) | 84.94 | 84.93 |
| TransCG test | δ1.10 (%) | 96.57 | 96.57 |
| TransCG test | δ1.25 (%) | 99.85 | 99.85 |

<!-- results:end -->

Reported values: Table II of the paper (paper checkpoint) and `assets/docs/DFNet.md` of the
repository (2022-10-14 checkpoint).

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements
bash run.sh all       # env, weights, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-depth-restoration` and clones the official implementation. ClearGrasp and SwinDRNet use the same environment. | — |
| `weights` | Downloads the two checkpoints from Google Drive with `gdown` and verifies their SHA-256. | — |
| `data` | Writes the TransCG test split to `$GRASPPANDA_DATA/transcg/transcg/` and verifies that every test sample has its files. | about 3.5 h |
| `eval` | Runs `test.py` with each checkpoint at the commit of the checkpoint. | 55 min and 60 min |

Runs of the `eval` stage:

| Checkpoint | Description | Commit | Log | Time (one RTX 3090) |
|---|---|---|---|---:|
| Paper checkpoint | Checkpoint of the paper | `f80708a` | `eval_paper.log` | 55 min |
| 2022-10-14 checkpoint | Checkpoint that the repository released on 2022-10-14 | `135f9e0` | `eval_new.log` | 60 min |

Outputs of the `eval` stage in `$GRASPPANDA_REPRO/dfnet/out/`:

| File | Content |
|---|---|
| `eval_paper.log`, `eval_new.log` | Output of `test.py`. The metrics of the table are the `Masked*` lines. |
| `configs/test_paper.yaml`, `configs/test_new.yaml` | Test configuration of each run. |
| `peak_mem_paper.txt`, `peak_mem_new.txt` | Peak GPU memory of each run in MiB. |

### Requirements

| Item | Requirement |
|---|---|
| Data | [TransCG](https://graspnet.net/transcg) test split, about 79 GB downloaded by the `data` stage. Folder: `$GRASPPANDA_DATA/transcg/transcg/` with `metadata.json`, `camera_intrinsics/`, `models/` and the scene folders. |
| Weights | [Paper checkpoint](https://drive.google.com/file/d/1APIuzIQmFucDP4RcmiNV-NEsQKqN9J57) and [2022-10-14 checkpoint](https://drive.google.com/file/d/1oZi9zdOg0WYuTHM10xlyq5FRlfoKDKzU), 11 MB in total. |
| Environment | conda environment `repro-depth-restoration` with Python 3.8 and PyTorch 1.13.1+cu117. The `data` stage uses `unzip` and the system `python3`. |
| Disk | About 79 GB for the data. |
| GPU memory | 0.9 GiB peak. |

The `data` stage downloads the files that `test.py` reads:

- `rgb{1,2}.png`, `depth{1,2}.png`, `depth{1,2}-gt.png` and `depth{1,2}-gt-mask.png` of each view of
  the 52 test scenes
- `metadata.json` of all 130 scenes
- `transcg-info.zip` with the dataset metadata, the camera intrinsics and the object models

The scene archives are read from the copy
[fusinjay/transcg](https://huggingface.co/datasets/fusinjay/transcg) on Hugging Face with HTTP
range requests (`remotezip.py`). An archive is extracted only if its central directory equals
the central directory of the Google Drive original in name, size, offset and CRC-32 of every
member. Each extracted member is CRC-checked.

If `gdown` reports a quota error for `transcg-info.zip`, download the file from
[fusinjay/transcg](https://huggingface.co/datasets/fusinjay/transcg) to
`$GRASPPANDA_DATA/transcg/transcg-info.zip` and run the stage again. The stage verifies its
SHA-256.

The complete dataset on the [dataset page](https://graspnet.net/transcg) has 13 scene archives
with 192 GB in total. With a complete download, unpacked so that
`$GRASPPANDA_DATA/transcg/transcg/metadata.json` exists, the `data` stage is not required.

### Options

The script reads the common variables only (`GRASPPANDA_DATA`, `GRASPPANDA_REPRO`,
`REPRO_ENV_PREFIX`, `REPRO_CONDA_ENVS`, `CUDA_VISIBLE_DEVICES`):
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- PyTorch 1.13.1 with CUDA 11.7 (repository README: PyTorch 1.9.0, CUDA 11.1).
- `num_workers` 6 in the test configuration (repository: 48). The batch size is 1, as in the
  repository.
- Scene archives from the Hugging Face copy `fusinjay/transcg` (dataset page: Google Drive).

## Notes

- Each checkpoint runs with the code and `configs/default.yaml` of its commit. The configuration
  at `135f9e0` sets `depth_max` to 1.0 (`f80708a`: 1.5) and adds `with_original: True`.
- `test.py` prints metrics over transparent-object pixels (`Masked*` lines) and over the whole
  image. The table gives the `Masked*` values, computed at 320x240.
- The official implementation is licensed under CC BY-NC-SA 4.0, which excludes commercial use.

## Citation

```bibtex
@article{fang2022transcg,
  author  = {Fang, Hongjie and Fang, Hao-Shu and Xu, Sheng and Lu, Cewu},
  journal = {IEEE Robotics and Automation Letters},
  title   = {TransCG: A Large-Scale Real-World Dataset for Transparent Object Depth Completion and a Grasping Baseline},
  year    = {2022},
  volume  = {7},
  number  = {3},
  pages   = {7383-7390},
  doi     = {10.1109/LRA.2022.3183256}
}
```
