# EdgeGraspNet

[Edge Grasp Network: A Graph-Based SE(3)-invariant Approach to Grasp Detection](https://arxiv.org/abs/2211.00191)
(ICRA 2023) · [official implementation](https://github.com/HaojHuang/Edge-Grasp-Network) at `4a38e4a` · MIT

EdgeGraspNet represents a grasp as an edge between an approach point and a contact point of the
observed point cloud and classifies the edges with PointNet++ features.

This folder runs the official implementation with the released weights on the EdgeGrasp
clutter-removal protocol, with 64 and with 32 approach points. The protocol uses packed and pile
scenes in PyBullet, one random view per grasp attempt, Gaussian noise on the points, and 100 rounds
for each of 5 runs (seeds 1-5).

## Results

<!-- results:start -->

**EdgeGraspNet, 64 approach points**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 92.0 | 92.0 |
| packed | Declutter rate (%) | 94.8 | 94.4 |
| pile | Grasp success rate (%) | 89.9 | 92.0 |
| pile | Declutter rate (%) | 92.8 | 94.5 |

**EdgeGraspNet, 32 approach points**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 91.4 | 91.2 |
| packed | Declutter rate (%) | 94.0 | 93.8 |
| pile | Grasp success rate (%) | 89.4 | 90.6 |
| pile | Declutter rate (%) | 91.2 | 93.7 |

<!-- results:end -->

Reported values: Table I of the paper for 64 approach points, and Table III, setting 32-2k, for 32
approach points. Measured values are means over the 5 runs.

## Usage

```bash
bash run.sh check              # resolved paths and missing requirements
bash run.sh all                # env, code, eval with 64 approach points
SAMPLES=32 bash run.sh eval    # 32 approach points
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Runs `../giga/run.sh env`, which creates the conda environment `repro-clutter-removal`. | — |
| `code` | Clones Edge-Grasp-Network at `4a38e4a` and applies [`code.patch`](code.patch). The repository contains the weights and the object models. | — |
| `eval` | Verifies the SHA-256 of the weights and runs `test_clutter_grasp.py --scene {packed,pile} --object-set {packed,pile}/test --sample_number $SAMPLES`, one process per scene type. Writes `out/summary_s<SAMPLES>.json` with the mean and the standard deviation over the runs. | 1.7 h (`SAMPLES=64`), 2.4 h (`SAMPLES=32`) |

Outputs are written to `$GRASPPANDA_REPRO/edgegrasp/`. Finished steps are skipped when the script
runs again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The repository contains the weights and the object models. |
| Conda environment | `repro-clutter-removal`, 8.5 GB, shared with [GIGA](../giga/) |
| Disk | 130 MB for the repository |
| GPU memory | 2.6 GB per process with 32 approach points. With 64 approach points, PyTorch allocates up to 3.4 GiB in addition to the CUDA context. |

### Options

| Variable | Default | Description |
|---|---|---|
| `SAMPLES` | `64` | Approach points: `64` (Table I of the paper) or `32` (Table III). The test script defaults to `32`. |
| `JOBS` | `1` | Scene types in parallel |
| `EDGE_VN` | `0` | `1` selects VN-EdgeGraspNet. [`../vn-edgegrasp/run.sh`](../vn-edgegrasp/) sets it. |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- `code.patch` sets 5 runs per scene type (test script: 4). Run i uses seed i + 1.
- `code.patch` disables the PyBullet GUI by default (`--sim-gui`). The test script enables it.
- At most 1500 edges are classified per observation, the limit of the test script. The paper
  classifies 4000 edges with 64 approach points and 2000 with 32.
- The test script renders one random view per attempt with r in [2, 2.5] × 0.3 m, θ in [π/4, π/3]
  and φ in [0, π], and adds Gaussian noise with σ = 0.0008 to the points. The paper (Sec. V-B)
  specifies the fixed viewpoint of the GIGA training data and pixel-wise N(0, 0.001) noise on the
  depth image.
- Released weights of epoch 180, `*-ckpt-180.pt` (paper: 150 epochs).
- PyTorch 1.13.1 and PyG 2.2.0 (repository: versions not pinned).

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the runs.
- Population standard deviation over the 5 runs, as grasp success rate / declutter rate. With 64
  approach points: measured 0.9 / 0.4 on packed and 0.9 / 0.9 on pile, reported 1.4 / 0.8 and
  1.8 / 1.6. With 32 approach points: measured 1.4 / 1.2 and 1.7 / 1.2, reported 1.5 / 2.0 and
  1.3 / 2.5.

## Citation

```bibtex
@inproceedings{huang2023edge,
  title     = {Edge Grasp Network: A Graph-Based SE(3)-invariant Approach to Grasp Detection},
  author    = {Huang, Haojie and Wang, Dian and Zhu, Xupeng and Walters, Robin and Platt, Robert},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2023}
}
```
