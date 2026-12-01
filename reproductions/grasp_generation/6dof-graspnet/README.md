# 6-DoF GraspNet

[6-DOF GraspNet: Variational Grasp Generation for Object Manipulation](https://arxiv.org/abs/1905.10520)
(ICCV 2019) · [official implementation](https://github.com/NVlabs/6dof-graspnet) at `cd08b6c` · MIT, weights CC BY-NC-SA 2.0

6-DoF GraspNet samples 6-DoF grasps for an object from a variational autoencoder or a GAN
conditioned on its point cloud, and scores and refines them with a learned grasp evaluator. This
folder runs the GAN sampler of the official implementation with the released ACRONYM weights on
the benchmark of [EquiGraspFlow](../equigraspflow): full and partial point clouds of the ACRONYM
Laptop, Mug, Bowl and Pencil test objects. Grasp success is measured with the Isaac Gym evaluator
of [SE(3)-DiffusionFields](../se3dif).

## Results

<!-- results:start -->

**6-DoF GraspNet, full point clouds**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Laptop | Success rate (%) | 59.11 | 28.03 |
| Mug | Success rate (%) | 43.64 | 46.53 |
| Bowl | Success rate (%) | 59.67 | 44.17 |
| Pencil | Success rate (%) | 88.71 | 61.67 |

**6-DoF GraspNet, partial point clouds**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Laptop | Success rate (%) | 17.18 | 28.10 |
| Mug | Success rate (%) | 24.99 | 37.93 |
| Bowl | Success rate (%) | 18.89 | 40.23 |
| Pencil | Success rate (%) | 60.97 | 63.74 |

<!-- results:end -->

Reported values: Tables 1b and 5b of the EquiGraspFlow paper (CoRL 2024), rows of 6-DoF GraspNet
trained with SO(3) augmentation.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-6dgn`: Python 3.8, `nvidia-tensorflow` 1.15.5 with CUDA 11.5, pyrender 0.1.45. | — |
| `code` | Clones the repository at `cd08b6c` and PointNet++ ([`charlesq34/pointnet2`](https://github.com/charlesq34/pointnet2) at `4292663`), and compiles the PointNet++ operators with CUDA 11.8. | — |
| `weights` | Downloads the released checkpoints from Google Drive and verifies their SHA-256. | — |
| `egf-inputs-full` | Writes the full point clouds and the rotated meshes with the test loader of EquiGraspFlow. | under 1 min (CPU) |
| `infer-egf-full` | Generates 100 grasps per full point cloud with the GAN sampler. | 1 min |
| `infer-egf-partial` | Generates 100 grasps per partial point cloud of the partial model of EquiGraspFlow. | 3.4 min |
| `isaac-egf-full` | Runs the Isaac Gym success test on the grasps of the full point clouds. | 5.3 h with 8 parallel shards (41.5 h summed) |
| `isaac-egf-partial` | Runs the Isaac Gym success test on the grasps of the partial point clouds. | 9.1 h with 8 parallel shards (65.1 h summed) |
| `all` | Runs the five stages after `weights` in order. | — |

`env`, `code` and `weights` run before every other stage, and completed steps are skipped.
`egf-inputs-full` and `infer-egf-partial` first run the `emd` stage of
[`../equigraspflow/run.sh`](../equigraspflow) if its outputs are missing. The `isaac-egf-*` stages
call its `isaac` stage with `EGF_ISAAC_OUT`. Outputs are written to
`$GRASPPANDA_REPRO/6dof-graspnet/out/egf_full/` and `out/egf_partial/`: `grasps/`, `infer.log` and
`isaac_summary.txt`.

`SHARD=k/n` runs shard `k` of `n` of an `isaac-egf-*` stage. Eight shards on one GPU, after
`infer-egf-full`:

```bash
for k in 0 1 2 3 4 5 6 7; do SHARD=$k/8 bash run.sh isaac-egf-full & done; wait
```

The shard that finishes last merges the results. With `SHARD` set, run the stages one by one.

### Requirements

- Data: the EquiGraspFlow dataset in `$GRASPPANDA_DATA/equigraspflow/`, downloaded by
  `bash ../equigraspflow/run.sh data`.
- Isaac Gym Preview 4 for the `isaac-egf-*` stages. Download
  `IsaacGym_Preview_4_Package.tar.gz` from [NVIDIA](https://developer.nvidia.com/isaac-gym)
  (registration required) and set `ISAACGYM_TAR` to its path ([details](../se3dif#requirements)).
  The NVIDIA license does not permit redistribution.
- A CUDA 11.8 toolkit and g++ 11 or older, for the PointNet++ operators and for the environment of
  the EquiGraspFlow stages. `CUDA_HOME` selects the toolkit (default `/usr/local/cuda-11.8`).
- `xvfb-run` and Mesa for the partial point clouds. On Debian and Ubuntu:
  `apt install xvfb libgl1-mesa-dri libglx-mesa0`.
- `GRASPPANDA_REPRO` must be a path without dots. Isaac Gym derives the format of an asset from the
  first dot of its path.
- GPU memory: the `infer-egf-*` stages use 2.3 GB in `nvidia-smi` with `TF_MEM_GB=1`.
- Disk: about 0.2 GB for code, weights and outputs, and about 6 GB for the conda environment
  `repro-6dgn`. The EquiGraspFlow stages use the environment `repro-grasp-generation`.
- Tested on Ubuntu 22.04 with g++ 11.4 and RTX 3090 GPUs (compute capability 8.6).

### Options

| Variable | Default | Description |
|---|---|---|
| `SHARD` | `0/1` | Shard `k/n` of an `isaac-egf-*` stage. |
| `TF_MEM_GB` | unset | Cap of the TensorFlow GPU memory in GB. Without it, TensorFlow allocates memory as needed. |
| `ISAACGYM_TAR` | unset | Path of `IsaacGym_Preview_4_Package.tar.gz`. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.8 toolkit for the PointNet++ operators. |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the visible GPU | Its last entry sets the `-arch` flag of the operators. `8.6` gives `-arch=sm_86`. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Benchmark: ACRONYM Laptop, Mug, Bowl and Pencil test objects of EquiGraspFlow, 3 rotations per
  object. Paper: success-coverage curves in NVIDIA FleX.
- Success test: Isaac Gym evaluator of SE(3)-DiffusionFields. A free-floating Franka hand closes,
  squeezes, holds and lifts, and a grasp succeeds if the object origin stays within 0.3 m of the
  hand. EquiGraspFlow, App. B.3: the gripper is also shaken after grasping.
- Object mass: density 1000 kg/m³ times the volume of the V-HACD hulls.
- Weights: released `ACRONYM_GAN` checkpoint, trained on the train split of all ACRONYM
  categories. EquiGraspFlow: a PyTorch port retrained on its four categories with SO(3)
  augmentation.
- Sampler: GAN (EquiGraspFlow: VAE).
- No grasp evaluator and no refinement, as in EquiGraspFlow Sec. 5.1. Each point cloud receives
  4 batches of 25 latents.
- Input frame: rotated object frame of the EquiGraspFlow point clouds (training: camera frame of
  rendered views).
- Partial point clouds: 100 grasps per input (EquiGraspFlow Table 5b: 25).
- TensorFlow 1.15.5, NVIDIA build with CUDA 11.5 (repository: TensorFlow 1.12 with CUDA 10).
- Python 3.8 (repository: Python 2.7). The print statements of the three PointNet++ `tf_ops`
  wrappers are converted with `lib2to3 -f print`.
- `horovod.tensorflow` is replaced by an import stub. Inference does not call it.
- `yaml.load` reads the `args.yaml` files of the checkpoints with the unsafe loader, the default of
  PyYAML before 5.1.

## Notes

- `egf-inputs-full` samples the full point clouds without a seed. Results vary between runs.
- `infer-egf-partial` reads the partial point clouds that the `emd` stage of EquiGraspFlow saves.
  A new run of that stage draws new partial point clouds, which differ from those of the
  measured values.
- Generation is seeded per object and point cloud.
- The released checkpoints are licensed under CC BY-NC-SA 2.0 (`TRAINED_MODEL_LICENSE` in the
  repository).

## Citation

```bibtex
@inproceedings{mousavian2019graspnet,
  title={6-DOF GraspNet: Variational Grasp Generation for Object Manipulation},
  author={Mousavian, Arsalan and Eppner, Clemens and Fox, Dieter},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2019}
}
```
