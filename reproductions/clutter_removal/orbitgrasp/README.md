# OrbitGrasp

[OrbitGrasp: SE(3)-Equivariant Grasp Learning](https://arxiv.org/abs/2407.03531) (CoRL 2024) ·
[official implementation](https://github.com/BoceHu/orbitgrasp) at `42ddb02` · MIT

OrbitGrasp predicts, for each point of the observed point cloud, the grasp quality as a continuous
function on the sphere of approach directions. The network is an SE(3)-equivariant EquiformerV2.

This folder runs the official implementation with the released single-view weights and the
single-view test script of OrbitGrasp. The test uses packed and pile scenes in PyBullet, one random
view per grasp attempt, Gaussian noise on the points, and 100 rounds for each of 5 runs (seeds
12345-12349).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 98.4 | 98.0 |
| packed | Declutter rate (%) | 98.8 | 99.1 |
| pile | Grasp success rate (%) | 96.3 | 97.5 |
| pile | Declutter rate (%) | 97.7 | 98.3 |

<!-- results:end -->

Reported values: Table 1 of the paper, single view, 3M training grasps. Measured values are means
over the 5 runs.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh all     # env, code, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-orbit` with the packages of `conda_environment.yaml`: Python 3.10, numpy 2.1.3, Open3D 0.18.0, PyTorch 2.5.0 (CUDA 12.4), torch-scatter 2.1.2, torch-cluster 1.6.3, PyG 2.6.1, e3nn 0.5.5, pybullet 2.7.9 built with NumPy support, segment-anything 1.0. | — |
| `code` | Clones OrbitGrasp at `42ddb02` and applies [`code.patch`](code.patch). Downloads `models/equiformer_v2/Jd.pt` from [EquiformerV2](https://github.com/atomicarchitects/equiformer_v2) at `8fe8cba` (MIT). Verifies the SHA-256 of this file and of the released weights. | — |
| `eval` | Runs `scripts/test_grasp_single.py` once per scene type and run with `ORBIT_CHUNK=1`. Writes `out/summary.json` with the mean and the standard deviation over the runs. | 4.8 h for the 5 packed runs (`JOBS=2`), 1.3 h per pile run |

Outputs are written to `$GRASPPANDA_REPRO/orbitgrasp/`. Finished steps are skipped when the script
runs again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The repository contains the weights and the object models. |
| Conda environment | `repro-orbit`, 7.5 GB |
| Disk | 170 MB for the repository |
| GPU memory | 5.1 GB per evaluation process |

### Options

| Variable | Default | Description |
|---|---|---|
| `JOBS` | `2` | Runs in parallel |
| `SCENES` | `packed pile` | Scene types |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Inference on one local point cloud per forward pass (`code.patch`, `ORBIT_CHUNK=1`). The test
  script passes all local point clouds of a grasp attempt, up to 10, in one forward pass. Each
  point cloud is a separate graph in that pass.
- `code.patch` counts a pile observation as a skip if none of its grasp candidates passes the
  finger-height check, as the test script does for packed scenes.
- One process per run (`code.patch`, `ORBIT_RUN_IDS`), with the seeds of the test script.
- e3nn 0.5.5 (`conda_environment.yaml`: 0.5.4).
- `models/equiformer_v2/Jd.pt` from EquiformerV2 at `8fe8cba`. The OrbitGrasp repository does not
  contain the file.

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the runs.
- Population standard deviation over the 5 runs, as grasp success rate / declutter rate: measured
  0.6 / 0.3 on packed and 0.9 / 0.5 on pile.
- Farthest point sampling draws its start points at random on the GPU. Results vary between runs.
- Camera and noise of the test script: r in [1.5, 2] × 0.3 m, θ in [π/4, π/2.4], focal length
  450 px, point noise σ = 0.0005.
- The recorded pile runs contain one observation that `code.patch` counts as a skip.

## Citation

```bibtex
@inproceedings{hu2024orbitgrasp,
  title     = {OrbitGrasp: SE(3)-Equivariant Grasp Learning},
  author    = {Hu, Boce and Zhu, Xupeng and Wang, Dian and Dong, Zihao and Huang, Haojie and Wang, Chenghao and Walters, Robin and Platt, Robert},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2024}
}
```
