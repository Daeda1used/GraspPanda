# CGDF

[Constrained 6-DoF Grasp Generation on Complex Shapes for Improved Dual-Arm Manipulation](https://arxiv.org/abs/2404.04643)
(IROS 2024) · [official implementation](https://github.com/constrained-grasp-diffusion/constrained-grasp-diffusion) at `57d0a3c` · MIT

CGDF (Constrained Grasp Diffusion Fields) generates 6-DoF grasps on large objects with a diffusion
model conditioned on the point cloud of the object, optionally constrained to a target part, for
dual-arm manipulation. This folder runs the unconstrained demo of the official implementation with
the released weights `cgdf_v1` on the two demo meshes of the repository.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| unconstrained | Force closure | 43.51 | unavailable |
| unconstrained | Grasp success rate | 60.30 | unavailable |
| unconstrained | Target grasps | 100.00 | unavailable |
| part-constrained | Force closure | 44.80 | unavailable |
| part-constrained | Grasp success rate | 60.88 | unavailable |
| part-constrained | Target grasps | 91.86 | unavailable |

Requires the evaluation code, the DA2 test split and the constraint sets, which are not released.

<!-- results:end -->

Reported values: Table I of the paper, measured on the DA2 dataset.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Runs [`../se3dif/run.sh env`](../se3dif) for the conda environment `repro-grasp-generation` and installs torch-scatter and pykdtree. | — |
| `code` | Clones the repository at `57d0a3c`. | — |
| `weights` | Downloads the checkpoint `cgdf_v1` from Google Drive, verifies its SHA-256 and links it to `demo/data/models/cgdf_v1/` of the clone. | — |
| `demo` | Runs the sampling of `scripts/sample/generate_6d_grasp_poses.py` with 300 grasps on each demo mesh and saves the grasps with an energy below -78. | 2.4 min for both meshes |
| `all` | Runs every stage in order. | — |

A stage first runs the stages above it and skips completed steps. `demo` writes `<mesh>.npz` and
`demo.jsonl` to `$GRASPPANDA_REPRO/cgdf/out/`.

### Requirements

- Data: none. The demo meshes are part of the repository.
- A CUDA 11.8 toolkit and g++ 11 or older to build the conda environment
  ([details](../se3dif#requirements)). `CUDA_HOME` selects the toolkit (default
  `/usr/local/cuda-11.8`).
- GPU memory: `demo` allocates 1.1 GB in PyTorch.
- Disk: about 0.1 GB for code, weights and outputs, and about 6 GB for the conda environment, which
  is shared with [SE(3)-DiffusionFields](../se3dif).

### Options

| Variable | Default | Description |
|---|---|---|
| `N_GRASPS` | `300` | Grasps sampled per mesh. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.8 toolkit for the `env` stage. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- The script runs the unconstrained demo on the two demo meshes of the repository (paper:
  evaluation on DA2).
- numpy and torch are seeded with 0 (repository: unseeded).
- The grasps below the energy threshold are saved to `.npz` files (repository: an `.obj`
  visualization).
- torch 2.0.1+cu117 from the shared conda environment. Repository: torch 2.0.1 with CUDA 11.8
  wheels in `build_env.sh`.

## Citation

```bibtex
@article{singh2024constrained,
  title={Constrained 6-DoF Grasp Generation on Complex Shapes for Improved Dual-Arm Manipulation},
  author={Singh, Gaurav and Kalwar, Sanket and Karim, Md Faizal and Sen, Bipasha and Govindan, Nagamanikandan and Sridhar, Srinath and Krishna, K Madhava},
  journal={IROS 2024},
  year={2024}
}
```
