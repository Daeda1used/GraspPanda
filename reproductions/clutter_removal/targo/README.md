# TARGO-Net

[TARGO and TARGO-Net: Benchmarking Target-Driven Object Grasping Under Occlusions](https://arxiv.org/abs/2407.06168)
(IJCV 2026) · [official implementation](https://github.com/targo-benchmark/targo) at `52374aa` · MIT

TARGO-Net predicts grasps for a given target object in a cluttered scene. It completes the shape
of the target with AdaPoinTr and predicts the grasps with a transformer.

This folder runs the official implementation with the released weights on the TARGO synthetic test
set. The test set has 9,000 PyBullet scenes, 1,000 for each occlusion bin of width 0.1 in [0, 0.9).
One grasp at the target is executed per scene, and it succeeds if the target is lifted.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| occlusion \[0, 0.3) | Target grasp success rate (%) | 83.93 | 83.37 |
| occlusion \[0.3, 0.6) | Target grasp success rate (%) | 81.04 | 80.77 |
| occlusion \[0.6, 0.9) | Target grasp success rate (%) | 80.07 | 80.10 |
| average of the three ranges | Target grasp success rate (%) | 81.68 | 81.41 |

<!-- results:end -->

Reported values: Table III of the paper, TARGO-Net trained on the full data. Measured values cover
all 9,000 scenes.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh smoke   # quick check of the TARGO README on one bundled scene
bash run.sh all     # env, code, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-targo` as in the TARGO README: Python 3.10, PyTorch 1.13.0 (CUDA 11.7), torch-scatter 2.1.0, the packages of `requirements.txt` at fixed versions. Builds MinkowskiEngine 0.5.4 at `02fc608` in `src/` with OpenBLAS from conda-forge. | — |
| `code` | Clones TARGO at `52374aa` and builds its extensions in place (`convonet_setup.py`, `chamfer_dist`, `pointnet2_ops`), as in step 3 of the TARGO README. | — |
| `data` | Downloads the checkpoints `targonet.pt` and `adapointr.pth` from [Hugging Face](https://huggingface.co/randing2000/TARGO-Net) at revision `7367e75` and verifies their SHA-256. Downloads the test set `test_set_gaussian_0.005` from the [TARGO dataset](https://huggingface.co/datasets/randing2000/TARGO) at revision `45ae479` (9.5 GB, 18,004 files) and verifies the size of each file. Downloads GIGA's `data.zip` (object models) with `gdown` and verifies its SHA-256. | — |
| `smoke` | Runs `env` and `code`, downloads the checkpoints and GIGA's object models, and runs the quick check of the TARGO README on the bundled one-scene test set. The expected last line is `Success rate: 1.0000`. Not part of `all`. | — |
| `eval` | Runs `./run_inference.sh --test_root data/test_set_gaussian_0.005` with the defaults of the launcher: shape completion on, `--best --force`, `qual_th` 0.9, `out_th` 0.2. Writes `out/summary.json` with the success rate of each occlusion range of the paper. | 6.3 h |

Outputs are written to `$GRASPPANDA_REPRO/targo/`. Finished steps are skipped when the script runs
again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The `data` stage downloads the test set to `$GRASPPANDA_DATA/targo/test_set_gaussian_0.005`. |
| CUDA toolkit | CUDA 11.8 in `CUDA_HOME` for the `env` and `code` stages, which check the release of `nvcc` |
| Compiler | gcc and g++ up to version 11 |
| Conda environment | `repro-targo`, 5.8 GB |
| Disk | 9.5 GB for the test set and 2.5 GB for the cache of the evaluator |
| GPU memory | 1.1 GB |

The evaluator writes its per-scene inputs to `processed_scene_targo/` in the test set folder on the
first run and reuses them on later runs.

With a newer default compiler, install gcc-11 and g++-11 and run the `env` and `code` stages with
`CC=gcc-11 CXX=g++-11`. The recorded results were measured on Ubuntu 22.04 with gcc and g++ 11.4.

If `gdown` fails with a Google Drive quota error, download
[`data.zip`](https://drive.google.com/file/d/13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD) in a browser and
save it as `$GRASPPANDA_REPRO/_assets/giga-vgn/giga_drive_data.zip`.

### Options

| Variable | Default | Description |
|---|---|---|
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.8 toolkit for the compiled extensions |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the GPU in use | GPU architectures of the compiled extensions, for example `8.6` for an RTX 3090 |
| `CC`, `CXX` | system compilers | Compilers for the `env` and `code` stages |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Fixed package versions for the unpinned `requirements.txt`, listed in `run.sh`, among them timm
  0.9.16 and setuptools 69.5.1.
- `opencv-python-headless` (`requirements.txt`: `opencv-python`).
- Object models from the Google Drive copy of GIGA's `data.zip` (TARGO README: UT Box copy).
- `OMP_NUM_THREADS=1` (launcher default: 12).

## Notes

- The three occlusion ranges are computed from the per-bin counts in `sr_rate.txt` of the
  evaluation script, three bins of width 0.1 per range. Each range holds 3,000 scenes.

## Citation

```bibtex
@article{xia2026targo,
  title={TARGO and TARGO-Net: Benchmarking Target-Driven Object Grasping Under Occlusions},
  author={Xia, Yan and Ding, Ran and Qin, Ziyuan and Zhan, Guanqi and Zhou, Kaichen and Yang, Long and Dong, Hao and Cremers, Daniel},
  journal={International Journal of Computer Vision},
  year={2026},
  doi={10.1007/s11263-025-02716-9}
}
```
