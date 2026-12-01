# SwinDRNet

[Domain Randomization-Enhanced Depth Simulation and Restoration for Perceiving and Grasping Specular and Transparent Objects](https://arxiv.org/abs/2208.03792)
(ECCV 2022) · [official implementation](https://github.com/PKU-EPIC/DREDS) at `1b0ac30` · no license file (README: CC BY-NC 4.0)

SwinDRNet restores the depth of scenes with specular and transparent objects. An RGB-D fusion
network with a Swin Transformer backbone takes an RGB image and the aligned raw depth and predicts
a depth map. This folder runs `inference.py` of the official implementation with the released
weights on the four test sets of Table 2 of the paper: STD-CatKnown and STD-CatNovel (real), the
DREDS-CatKnown test split and DREDS-CatNovel (simulated).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| STD-CatKnown | RMSE (m) | 0.015 | 0.015 |
| STD-CatKnown | REL | 0.013 | 0.013 |
| STD-CatKnown | MAE (m) | 0.008 | 0.008 |
| STD-CatKnown | δ1.05 (%) | 96.66 | 96.66 |
| STD-CatKnown | δ1.10 (%) | 99.03 | 99.03 |
| STD-CatKnown | δ1.25 (%) | 99.92 | 99.92 |
| STD-CatNovel | RMSE (m) | 0.025 | 0.024 |
| STD-CatNovel | REL | 0.033 | 0.033 |
| STD-CatNovel | MAE (m) | 0.017 | 0.017 |
| STD-CatNovel | δ1.05 (%) | 81.55 | 81.56 |
| STD-CatNovel | δ1.10 (%) | 93.10 | 93.11 |
| STD-CatNovel | δ1.25 (%) | 99.84 | 99.84 |
| DREDS-CatKnown test | RMSE (m) | 0.010 | 0.010 |
| DREDS-CatKnown test | REL | 0.008 | 0.008 |
| DREDS-CatKnown test | MAE (m) | 0.005 | 0.005 |
| DREDS-CatKnown test | δ1.05 (%) | 98.04 | 98.04 |
| DREDS-CatKnown test | δ1.10 (%) | 99.62 | 99.62 |
| DREDS-CatKnown test | δ1.25 (%) | 99.98 | 99.98 |
| DREDS-CatNovel | RMSE (m) | 0.022 | 0.022 |
| DREDS-CatNovel | REL | 0.034 | 0.034 |
| DREDS-CatNovel | MAE (m) | 0.013 | 0.013 |
| DREDS-CatNovel | δ1.05 (%) | 81.90 | 81.89 |
| DREDS-CatNovel | δ1.10 (%) | 92.18 | 92.18 |
| DREDS-CatNovel | δ1.25 (%) | 98.39 | 98.39 |

<!-- results:end -->

Reported values: Table 2 of the paper, all objects.

## Usage

```bash
bash run.sh check                                      # resolved paths and missing requirements
bash run.sh all                                        # env, weights, data, eval
EVALS="std_catnovel std_catknown" bash run.sh eval     # selected test sets
BS=64 bash run.sh eval                                 # batch size 64
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-depth-restoration` with `../dfnet/run.sh env` if it does not exist, clones the official implementation at `1b0ac30` and applies `code.patch`. DFNet and ClearGrasp use the same environment. | — |
| `weights` | Downloads `model.pth` and the Swin-T ImageNet weights, verifies their SHA-256 and links them into the clone. | — |
| `data` | Downloads the four test sets one at a time. Tests each archive with `pigz -t`, verifies its SHA-256, extracts it, verifies that every member is on disk and deletes the archive. | — |
| `eval` | Runs `inference.py` on each test set of `EVALS`. | 2.1 h |

Test sets:

| Test set | `EVALS` name | Archive | Folder under `$GRASPPANDA_DATA` | Frames | Time of `eval` |
|---|---|---|---|---:|---:|
| STD-CatNovel | `std_catnovel` | `STD-CatNovel.tar.gz`, 8.2 GB | `std/STD-CatNovel/`, 8.8 GB | 4,500 | 11 min |
| STD-CatKnown | `std_catknown` | `STD-CatKnown.tar.gz`, 44.5 GB | `std/STD-CatKnown/`, 47.2 GB | 22,500 | 56 min |
| DREDS-CatKnown test split | `dreds_catknown_test` | `DREDS-CatKnown/test/test.gz`, 78.9 GB | `dreds-catknown/test/`, 137.9 GB | 19,318 | 43 min |
| DREDS-CatNovel | `dreds_catnovel` | `DREDS-CatNovel.tar.gz`, 48.9 GB | `dreds-catnovel/DREDS-CatNovel/`, 75.8 GB | 11,520 | 18 min |

Outputs of the `eval` stage in `$GRASPPANDA_REPRO/swindrnet/out/<EVALS name>/`:

| File | Content |
|---|---|
| `result.txt` | Metrics of the test set. |
| `log.txt` | Output of `inference.py` with its wall time. |
| `peak_mem_mib.txt` | Peak GPU memory of the run in MiB. |

### Requirements

| Item | Requirement |
|---|---|
| Data | The four test sets from the [DREDS mirror](https://mirrors.pku.edu.cn/dl-release/DREDS_ECCV2022/data/), downloaded by the `data` stage to the folders listed under Test sets. |
| Weights | [`model.pth`](https://mirrors.pku.edu.cn/dl-release/DREDS_ECCV2022/checkpoint/SwinDRNet/), 1.87 GB, and `swin_tiny_patch4_window7_224.pth`, 114 MB. |
| Environment | conda environment `repro-depth-restoration` with Python 3.8, PyTorch 1.13.1+cu117 and timm 0.5.4. The `data` stage uses `pigz` (Ubuntu: `sudo apt install pigz`). |
| Disk | 180.5 GB for the four archives, 269.7 GB for the extracted test sets. The peak is about 319 GB, during the extraction of the last archive. Set `GRASPPANDA_DATA` to a disk with this much free space. |
| GPU memory | 2.8 GiB peak at batch size 2, with the PyTorch allocator limited to 2.5 GiB per process. `run.sh` sets no limit. |

Time of the `data` stage at a download rate of 2-4 MB/s: about 5.5 h (STD-CatKnown) and 6 h
(DREDS-CatKnown test split) for the download, about 2.5 h and 6 h for the extraction.

D3RoMa (`../d3roma`) reads the two STD test sets from the same folders.

### Options

| Variable | Default | Description |
|---|---|---|
| `EVALS` | `std_catnovel std_catknown dreds_catknown_test dreds_catnovel` | Test sets of the `eval` stage, separated by spaces. |
| `BS` | `2` | Batch size of `inference.py`. |

Common variables (`GRASPPANDA_DATA`, `GRASPPANDA_REPRO`, `REPRO_ENV_PREFIX`, `REPRO_CONDA_ENVS`,
`CUDA_VISIBLE_DEVICES`): [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Batch size 2 (`inference.py` default: 64).
- `--train_data_path` set to the test path. The trainer builds a training loader, which the
  evaluation does not read.
- PyTorch 1.13.1 with CUDA 11.7 (repository requirements: PyTorch 1.7.1).
- `code.patch`: `inference.py` keeps a `CUDA_VISIBLE_DEVICES` value that is already set. The
  official implementation sets it to `0`.
- `code.patch`: `trainer.py` loads the checkpoint with `map_location="cpu"`. The official
  implementation loads it onto the GPU.

## Notes

- The DREDS-CatKnown test archive contains 19,318 frames (paper and repository README: 19,380).
- The loader drops the last incomplete batch. Batch size 2 evaluates every frame. Batch size 64
  omits 20 frames of STD-CatNovel, 36 of STD-CatKnown and 54 of the DREDS-CatKnown test split.
- The values are those of the `instance` block of `result.txt`: metrics over object pixels at
  126x224, averaged per frame. At batch size 2 they do not depend on the frame order.
- `inference.py` prints the δ values as fractions. The table gives them in percent, as in the
  paper.
- `inference.py` restores the AdamW optimizer state (about 1.2 GB) on the GPU together with the
  weights (about 0.6 GB).
- The repository contains no ClearGrasp loader or evaluation script for Table 4 of the paper
  (ClearGrasp real-known and real-novel).
- The repository has no license file at the pinned commit. Its README licenses the work and the
  dataset under CC BY-NC 4.0, which excludes commercial use.

## Citation

```bibtex
@inproceedings{dai2022dreds,
  title     = {Domain Randomization-Enhanced Depth Simulation and Restoration for Perceiving and Grasping
               Specular and Transparent Objects},
  author    = {Dai, Qiyu and Zhang, Jiyao and Li, Qiwei and Wu, Tianhao and Dong, Hao and Liu, Ziyuan
               and Tan, Ping and Wang, He},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2022}
}
```
