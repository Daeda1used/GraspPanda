# ICGNet

[ICGNet: A Unified Approach for Instance-Centric Grasping](https://arxiv.org/abs/2401.09939)
(ICRA 2024) · [official benchmark](https://github.com/renezurbruegg/icg_benchmark) at `b0f0bcc` ·
[official implementation](https://github.com/renezurbruegg/icg_net) at `22bc2e1` · MIT

ICGNet encodes a single-view point cloud into one latent representation per object instance and
predicts grasps, instance masks and shapes from it.

This folder runs the released weights with the official benchmark repository, which implements the
EdgeGrasp clutter-removal protocol. The protocol uses packed and pile scenes in PyBullet, one
random view per grasp attempt, Gaussian noise on the points, and 100 rounds for each of 4 runs
(seeds 1-4).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 97.7 | 98.4 |
| packed | Declutter rate (%) | 97.5 | 98.3 |
| pile | Grasp success rate (%) | 92.0 | 90.4 |
| pile | Declutter rate (%) | 94.1 | 93.0 |

<!-- results:end -->

Reported values: Table II of the paper. Measured values are means over the 4 runs.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh all     # env, code, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-icg` as in the section "Pytorch 2.2, Cuda 12.1" of the icg_net README: Python 3.10, PyTorch 2.2.2, PyG 2.5.2, pybullet 3.2.6, Open3D 0.18.0, hydra-core 1.0.5. Builds the MinkowskiEngine fork `renezurbruegg/MinkowskiEngine` at `aa5758b` and the pointnet2 extension of `icg_net` at `22bc2e1` in `src/`. | — |
| `code` | Clones `icg_benchmark` at `b0f0bcc`. | — |
| `data` | Downloads the archives `dataset` (object models, about 40 MB extracted) and `icg_net` (checkpoint) of `scripts/download_data.py` from Google Drive with `gdown`, verifies their SHA-256 and writes `config_local.yaml`. | — |
| `eval` | Runs `scripts/test_icgnet.py --scene {packed,pile} --object-set {packed,pile}/test --config config_local.yaml`, one process per scene type. Writes `out/summary.json` with the mean and the standard deviation over the runs. | 37 min (`JOBS=2`) |

Outputs are written to `$GRASPPANDA_REPRO/icgnet/`. The object models are extracted to
`$GRASPPANDA_DATA/icg-benchmark/data`. Finished steps are skipped when the script runs again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The `data` stage downloads all files. |
| CUDA toolkit | CUDA 12.1 in `CUDA_HOME` for the `env` stage, which checks the release of `nvcc` |
| Compiler | gcc and g++ up to version 12 |
| Conda environment | `repro-icg`, 7.2 GB, and the build tree of MinkowskiEngine |
| GPU memory | 0.5 GB per evaluation process |

With a newer default compiler, install gcc-11 and g++-11 and run the `env` stage with
`CC=gcc-11 CXX=g++-11`. The recorded results were measured on Ubuntu 22.04 with gcc and g++ 11.4.

If `gdown` fails with a Google Drive quota error, download the archives in a browser. Save
[`dataset`](https://drive.google.com/file/d/1w5TkzRt-aQwLud1CKozbw6TBuwExVf50) as
`$GRASPPANDA_DATA/icg-benchmark/icg_dataset.zip` and
[`icg_net`](https://drive.google.com/file/d/1RzdhOBX5GV42qbvmjuL31Nf1N90gT-ra) as
`$GRASPPANDA_REPRO/icgnet/weights/icgnet_ckpt.zip`.

### Options

| Variable | Default | Description |
|---|---|---|
| `JOBS` | `1` | Scene types in parallel |
| `CUDA_HOME` | `/usr/local/cuda-12.1` | CUDA 12.1 toolkit for the compiled extensions |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the GPU in use | GPU architectures of the compiled extensions, for example `8.6` for an RTX 3090 |
| `CC`, `CXX` | system compilers | Compilers for the `env` stage |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- The `data` stage writes `config_local.yaml`, a copy of the released `config.yaml` with the path
  of the checkpoint replaced, and the `eval` stage passes it with `--config`.
- OpenBLAS from conda-forge (icg_net README: system package `libopenblas-dev`).
- MinkowskiEngine is built for the architectures in `TORCH_CUDA_ARCH_LIST`.

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the runs.
- Population standard deviation over the 4 runs, as grasp success rate / declutter rate: measured
  0.5 / 0.7 on packed and 1.4 / 1.4 on pile, reported 0.9 / 0.3 and 2.6 / 1.4.
- Defaults of `scripts/test_icgnet.py`: grasp threshold 0.4, full gripper width, 6 orientations,
  collision checks on, one random view per attempt with r in [2, 2.5] × 0.3 m and θ in
  [π/4, π/3], point noise σ = 0.0008, at most 3 skips per round.
- The `LICENSE` files of `icg_benchmark` and `icg_net` contain the MIT license text. Their READMEs
  name the BSD-2 license.

## Citation

```bibtex
@article{zurbrugg2024icgnet,
  title={ICGNet: A Unified Approach for Instance-Centric Grasping},
  author={Zurbr{\"u}gg, Ren{\'e} and Liu, Yifan and Engelmann, Francis and Kumar, Suryansh and Hutter, Marco and Patil, Vaishakh and Yu, Fisher},
  journal={arXiv preprint arXiv:2401.09939},
  year={2024}
}
```
