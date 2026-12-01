# DexGraspNet 2.0

[DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes](https://arxiv.org/abs/2410.23004)
(CoRL 2024) · [official implementation](https://github.com/PKU-EPIC/DexGraspNet2) at `26ecd76` · no license file (README: CC BY-NC 4.0)

DexGraspNet 2.0 predicts dexterous grasps for a LEAP hand from a single-view depth point cloud of a
cluttered scene. It proposes grasp points by graspness, samples the wrist pose with a diffusion
model and predicts the joint angles. This folder runs the official implementation with the released
weights (checkpoint `OURS`) on the DexGraspNet 2.0 benchmark, where the top-scored grasp of each of
the 256 views of a test scene goes through the Isaac Gym lift test.

## Results

<!-- results:start -->

**DexGraspNet 2.0, GraspNet-1Billion objects**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| GraspNet-1Billion objects, Dense | Success rate (%) | 90.6 | 87.7 |
| GraspNet-1Billion objects, Random | Success rate (%) | 83.7 | 77.2 |
| GraspNet-1Billion objects, Loose | Success rate (%) | 73.2 | 65.1 |

**DexGraspNet 2.0, ShapeNet objects**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| ShapeNet objects, Dense | Success rate (%) | 81.0 | unavailable |
| ShapeNet objects, Random | Success rate (%) | 85.4 | unavailable |
| ShapeNet objects, Loose | Success rate (%) | 74.2 | unavailable |

Requires the surface_points_1000.npy files of the ACRONYM objects, which the DexGraspNet 2.0 dataset does not include.

<!-- results:end -->

Reported values: Table 1 of the paper.

## Usage

```bash
bash run.sh check                           # resolved paths and missing requirements, writes nothing
bash run.sh all                             # all stages in order
bash run.sh <stage>                         # one stage
SMOKE=1 bash run.sh predict                 # one scene per split
SPLITS="graspnet:dense" bash run.sh isaac   # one split
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-dexgn2` (Python 3.8, torch 2.0.1+cu117, MinkowskiEngine 0.5.4 built with CUDA 11.8). [CADGrasp](../cadgrasp) and the [DexGraspNet 2.0 gripper model](../../parallel_jaw/dexgraspnet2-gripper) share it. | — |
| `isaac-install` | Installs Isaac Gym Preview 4 into the environment from the archive in `ISAACGYM_TAR`. | — |
| `setup` | Clones the code at `26ecd76` and applies `code.patch`. Copies the checkpoints from the dataset and verifies their SHA-256. Creates a data folder of links into the dataset under the work folder. | — |
| `prep` | Computes the network input of every test scene (README "collect network input"). | — |
| `predict` | Runs `src/eval/predict_dexterous.py` per scene with 1024 grasps per view and keeps the top-scored grasp of each view. | 4.6 min per scene on average (3.0 to 6.5 min) |
| `isaac` | Runs `src/eval/evaluate_dexterous_all.py` per split, then `print_dexterous_results.py`. Writes `out/isaac_results.txt`. | About 50 s per scene with two evaluator processes |

Each stage runs `env` and `setup` first and skips completed steps. `all` runs `env`, `setup`,
`prep`, `predict` and `isaac`. The `isaac` stage installs Isaac Gym if it is not installed.

### Requirements

| Requirement | Details |
|---|---|
| Data | The [DexGraspNet 2.0 dataset](https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0) (18 archives, 221.8 GB) extracted into `$GRASPPANDA_DATA/dexgraspnet2` with the layout below. The dataset folder is not modified. `setup` links it into `data/` under the work folder, and `prep` writes the network inputs there. |
| Isaac Gym | Isaac Gym Preview 4 is distributed by NVIDIA under its own license and is not redistributed. Download `IsaacGym_Preview_4_Package.tar.gz` from <https://developer.nvidia.com/isaac-gym> and set `ISAACGYM_TAR` to its path. The archive is extracted once to `$GRASPPANDA_REPRO/_isaacgym`. |
| Environment | A CUDA 11 toolkit in `CUDA_HOME` (default `/usr/local/cuda-11.8`) for MinkowskiEngine, TorchSDF and torchprimitivesdf. CUDA 11.8 requires a host gcc and g++ of version 11 or older. With a newer default compiler, install gcc-11 and g++-11 and set `CC=gcc-11 CXX=g++-11`. `env` exits with status 3 before the build if the toolkit or the compiler does not match. |
| Disk | About 205 MB of network input per scene, about 90 GB for the 439 GraspNet-1Billion test scenes with a network input. |
| GPU memory | `predict` allocates 2.44 GiB per step of 32 views, in addition to about 2.9 GiB reserved. |

Layout of `$GRASPPANDA_DATA/dexgraspnet2`:

```text
dexgraspnet2/
  DexGraspNet2.0-ckpts/     DexGraspNet2.0-ckpts.tar (OURS, BASELINE_ISAGrasp, BASELINE_GraspTTA, ...)
  scenes/scene_XXXX/        test scenes 0100-0189, 0200-0379 and every 5th of 9000-9895
                            (scenes_0.tar.gz ... scenes_9.tar.gz)
  meshdata/                 meshdata.tar.gz (isaac stage)
  acronym_test_scenes/      acronym_test_scenes.tar.gz (with acronym in SPLITS)
  acronym/                  acronym.tar.gz (with acronym in SPLITS)
```

### Options

| Variable | Default | Description |
|---|---|---|
| `SPLITS` | `graspnet:dense graspnet:loose graspnet:random` | Splits of `predict` and `isaac`. With `acronym` added, `prep`, `predict` and `isaac` include the ShapeNet scenes, whose evaluation requires files that the dataset does not include (see [Notes](#notes)). `prep` always prepares the three GraspNet-1Billion ranges. |
| `SCENES` | all test scenes | GraspNet-1Billion scenes that `setup` links and `prep` checks, for example `"0100 0101"`. |
| `SMOKE` | `0` | `1` runs `predict` and `isaac` on one scene per split. |
| `NCPU` | `16` | Preprocessing processes of `prep`. |
| `ISAAC_WORKERS` | `2` | Evaluator processes of `isaac` on the GPU. |
| `ISAACGYM_TAR` | unset | Path of `IsaacGym_Preview_4_Package.tar.gz`. |
| `ISAACGYM_GRAPHICS_DEVICE` | `-1` | Graphics device of the headless Isaac Gym simulation. `-1` creates none. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit of the `env` stage. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA compute capability of the extensions. `8.6` is the RTX 3090, `8.0` the A100. |
| `MAX_JOBS` | `4` | Build processes of the `env` stage. |
| `CC`, `CXX` | system compiler | Host compiler that nvcc uses. |

## Differences from the paper

- Headless Isaac Gym simulation without a graphics device (released: the index of the compute
  device). `code.patch` changes `src/utils/simulator/isaacgym_simulator.py`.
- pytorch3d 0.7.4 (README: 0.7.5).
- MinkowskiEngine 0.5.4 built with CUDA 11.8 against torch 2.0.1+cu117 (README: CUDA 11.7).
- numpy 1.23.5 (README: 1.23.0).
- diffusers 0.27.2 (README: default branch of the diffusers repository).
- TorchSDF at `3f3f83d` and torchprimitivesdf at `c65aae4` (README: default branches).
- The README step "compute edges" (`src/preprocess/compute_edges.py --dataset graspnet`) is not run
  for the GraspNet-1Billion test scenes. The network input is computed from the `realsense/edge_gt`
  maps of the released scenes (256 per scene).
- `predict` calls `src/eval/predict_dexterous.py` once per scene (`--scene_num 1`) on the GPU in
  `CUDA_VISIBLE_DEVICES`, with the other arguments of `predict_dexterous_all.py`. That launcher
  gives each process 6 (Dense) or 12 (Random, Loose) scenes, by default two processes on each of
  eight GPUs. `predict_dexterous.py` seeds once per process, and the random draws differ from those
  of the launcher.
- The Dense, Random and Loose success rates average over 90, 177 and 172 scenes (paper, App. C.4,
  Table 10: 90, 180 and 180). 11 test scenes have no network input (see [Notes](#notes)).
- The ACRONYM test scenes of the dataset contain 89 of the 90 Random scenes of the paper.

## Notes

- 11 of the 450 GraspNet-1Billion test scenes have no network input: 8 Loose scenes (0235, 0240,
  0246, 0309, 0346, 0347, 0362, 0364) and 3 Random scenes (9540, 9745, 9760). Their object masks
  (`realsense/label_gt`) are empty in some views, and `src/preprocess/compute_network_input.py`
  stops at the first such view with
  `ValueError: zero-size array to reduction operation minimum which has no identity`.
  `predict_dexterous.py` skips these scenes, and `print_dexterous_results.py` averages over the
  scenes with results.
- The evaluation of ShapeNet objects reads
  `data/acronym/meshes/pc/<object>/surface_points_1000.npy` for its collision check. `acronym.tar.gz`
  contains the object meshes under `acronym/meshes/models` and no such file
  ([issue #9](https://github.com/PKU-EPIC/DexGraspNet2/issues/9)).
- `scene_random_42` of the ACRONYM test scenes is not part of the dataset
  ([issue #12](https://github.com/PKU-EPIC/DexGraspNet2/issues/12)).
- The repository has no license file. Its README states: "This work and the dataset are licensed
  under CC BY-NC 4.0."

## Citation

```bibtex
@inproceedings{zhang2024dexgraspnet,
  title={DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes},
  author={Zhang, Jialiang and Liu, Haoran and Li, Danshi and Yu, XinQiang and Geng, Haoran and Ding, Yufei and Chen, Jiayi and Wang, He},
  booktitle={8th Annual Conference on Robot Learning},
  year={2024}
}
```
