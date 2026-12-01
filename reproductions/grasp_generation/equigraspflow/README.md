# EquiGraspFlow

[EquiGraspFlow: SE(3)-Equivariant 6-DoF Grasp Pose Generative Flows](https://proceedings.mlr.press/v270/lim25a.html)
(CoRL 2024) · [official implementation](https://github.com/bdlim99/EquiGraspFlow) at `514035e` · MIT

EquiGraspFlow generates 6-DoF grasp poses for an object with an SE(3)-equivariant generative flow
conditioned on its point cloud. This folder runs the official implementation with the two released
models (full and partial point clouds) on the ACRONYM Laptop, Mug, Bowl and Pencil test split. The
EMD is computed by the test scripts of the repository, and grasp success is measured with the Isaac
Gym evaluator of [SE(3)-DiffusionFields](../se3dif).

## Results

<!-- results:start -->

**EquiGraspFlow, full point clouds**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Laptop | Success rate (%) | 99.90 | 80.71 |
| Mug | Success rate (%) | 92.26 | 91.77 |
| Bowl | Success rate (%) | 100.00 | 95.73 |
| Pencil | Success rate (%) | 99.71 | 79.33 |
| Laptop | EMD | 0.3417 | 0.3422 |
| Mug | EMD | 0.4828 | 0.5000 |
| Bowl | EMD | 0.3126 | 0.3146 |
| Pencil | EMD | 0.2872 | 0.2876 |

**EquiGraspFlow, partial point clouds**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Laptop | Success rate (%) | 96.11 | 74.17 |
| Mug | Success rate (%) | 84.10 | 85.07 |
| Bowl | Success rate (%) | 99.87 | 93.81 |
| Pencil | Success rate (%) | 99.53 | 81.69 |
| Laptop | EMD | 0.3032 | 0.3028 |
| Mug | EMD | 0.4086 | 0.4081 |
| Bowl | EMD | 0.2675 | 0.2682 |
| Pencil | EMD | 0.2648 | 0.2634 |

<!-- results:end -->

Reported values: SO(3)-aug rows of Tables 1 and 5 of the paper.

## Usage

```bash
bash run.sh check                              # resolved paths and missing requirements, writes nothing
bash run.sh all                                # both models, all stages in order
MODEL=equigraspflow_partial bash run.sh all    # one model
bash run.sh <stage>                            # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Runs [`../se3dif/run.sh env`](../se3dif) for the conda environment `repro-grasp-generation`. | — |
| `code` | Clones the repository at `514035e` and applies [`code.patch`](code.patch). With the patch, the test scripts save the generated grasps, the rotated test meshes and the partial point clouds to `EGF_SAVE_DIR`. The metrics are unchanged. Comments that start with `GP:` mark the added code. | — |
| `weights` | Downloads the two released models from Google Drive and verifies their SHA-256. | — |
| `data` | Downloads the dataset of the repository (797 files, 0.75 GB) from Google Drive to `$GRASPPANDA_DATA/equigraspflow` and verifies its content. | — |
| `emd` | Runs `test_full.py` or `test_partial.py`. For each object and rotation, the script generates as many grasps as the object has ground-truth grasps and computes the EMD. | 16 min (full), 41 min (partial) |
| `isaac` | Runs the Isaac Gym success test on the first 100 generated grasps of every object, rotation and viewpoint. | 6.6 h with 6 parallel shards (full, 39.2 h summed), 7.2 h with 8 parallel shards (partial, 57.4 h summed) |
| `all` | Runs `emd` and `isaac`. Without `MODEL`, runs both models. | — |

`env`, `code`, `weights` and `data` run before `emd` and `isaac`, and completed steps are skipped.
Outputs are written to `$GRASPPANDA_REPRO/equigraspflow/out/<model>/`: `grasps/`,
`emd_summary.txt` and `isaac_summary.txt`.

`SHARD=k/n` runs shard `k` of `n` of the `isaac` stage. Six shards on one GPU, after `emd`:

```bash
for k in 0 1 2 3 4 5; do MODEL=equigraspflow_full SHARD=$k/6 bash run.sh isaac & done; wait
```

The shard that finishes last merges the results. A shard that stops with an error resumes from the
missing objects when it is run again.

`EGF_ISAAC_OUT=<dir>` runs the `isaac` stage on the grasps of another method. The files
`<dir>/grasps/<Category>_<index>.npz` hold the arrays `grasps_pred`, `vertices` and `triangles`.

### Requirements

- Data: downloaded by the `data` stage.
- Isaac Gym Preview 4 for the `isaac` stage. Download `IsaacGym_Preview_4_Package.tar.gz` from
  [NVIDIA](https://developer.nvidia.com/isaac-gym) (registration required) and set `ISAACGYM_TAR`
  to its path ([details](../se3dif#requirements)). The NVIDIA license does not permit
  redistribution.
- `xvfb-run` and Mesa for the partial model. open3d renders the partial point clouds on a virtual
  X display with the Mesa CPU renderer. On Debian and Ubuntu:
  `apt install xvfb libgl1-mesa-dri libglx-mesa0`.
- A CUDA 11.8 toolkit and g++ 11 or older to build the conda environment
  ([details](../se3dif#requirements)). `CUDA_HOME` selects the toolkit (default
  `/usr/local/cuda-11.8`).
- `GRASPPANDA_REPRO` must be a path without dots. Isaac Gym derives the format of an asset from the
  first dot of its path.
- Disk: about 0.8 GB for weights and outputs, 0.75 GB for the dataset and about 6 GB for the conda
  environment, which is shared with [SE(3)-DiffusionFields](../se3dif).
- Tested on Ubuntu 22.04.

### Options

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `equigraspflow_full` | `equigraspflow_full` or `equigraspflow_partial`. `all` without `MODEL` runs both. |
| `SHARD` | `0/1` | Shard `k/n` of the `isaac` stage. |
| `EGF_ISAAC_OUT` | unset | Folder with the grasps of another method for the `isaac` stage. |
| `ISAACGYM_TAR` | unset | Path of `IsaacGym_Preview_4_Package.tar.gz`. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.8 toolkit for the `env` stage. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Success test: Isaac Gym evaluator of SE(3)-DiffusionFields. A free-floating Franka hand closes,
  squeezes, holds and lifts, and a grasp succeeds if the object origin stays within 0.3 m of the
  hand. Paper, App. B.3: the gripper is also shaken after grasping.
- Object mass: density 1000 kg/m³ times the volume of the V-HACD hulls at resolution 200000.
- Rotations: the test rotation is applied to the mesh, the object actor stays at identity, and
  V-HACD decomposes each rotated mesh separately. SE(3)-DiffusionFields rotates the actor.
- Each pair of object and rotation runs in its own process.
- Python 3.8 and numpy below 1.24 (repository: Python 3.10, numpy 1.26). Isaac Gym Preview 4
  supports Python up to 3.8.
- Partial point clouds: success is measured on the first 100 generated grasps per input (paper,
  Table 5: 25).
- Partial point clouds are rendered by the OpenGL visualizer of open3d on a virtual X display with
  the Mesa CPU renderer (llvmpipe).
- Each call of `get_partial_point_clouds` runs in a forked child process.

## Notes

- A success rate is the mean over the rotations and viewpoints of an object, then over the objects
  of a category.
- Both released models were trained with SO(3) augmentation, as stated in their config files.
- `test_full.py` samples the full point clouds with `sample_points_uniformly` of open3d without a
  seed. Results vary between runs.
- `run.sh` returns the numpy random state from each forked child, so the partial point clouds are
  those of the seeded `test_partial.py`. The measured partial values come from other random draws
  of these point clouds.
- [6-DoF GraspNet](../6dof-graspnet) is evaluated on the same inputs with the `isaac` stage through
  `EGF_ISAAC_OUT`.

## Citation

```bibtex
@inproceedings{lim2024equigraspflow,
  title={EquiGraspFlow: SE (3)-Equivariant 6-DoF Grasp Pose Generative Flows},
  author={Lim, Byeongdo and Kim, Jongmin and Kim, Jihwan and Lee, Yonghyeon and Park, Frank C},
  booktitle={8th Annual Conference on Robot Learning},
  year={2024}
}
```
