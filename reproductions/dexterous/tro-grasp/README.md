# T(R,O) Grasp++

[T(R,O) Grasp++: Cross-Embodiment Dexterous Grasping in Cluttered Environments at Scale](https://arxiv.org/abs/2610.25410)
(CoRL 2026) · [official implementation](https://github.com/Barrybarry-Smith/TROGraspV2) at `449db5a` · no license file

T(R,O) Grasp++ is a diffusion model that generates dexterous grasps in cluttered scenes for several
hands with one network, from a graph of the transforms between the environment, the robot hand and
the object. This folder runs the official implementation with the released eight-hand weights
(`eight_hand.pth`) on the released validation scenes, for the eight hands of paper Table 2. A grasp
counts as a success if it passes the Isaac Gym lift test and does not collide with the scene point
cloud.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Allegro | Success rate (%) | 88.79 | 87.53 |
| Ability | Success rate (%) | 88.28 | 81.92 |
| Barrett | Success rate (%) | 87.24 | 81.69 |
| DClaw | Success rate (%) | 89.11 | 86.47 |
| LEAP | Success rate (%) | 85.93 | 84.63 |
| Schunk | Success rate (%) | 90.39 | 91.35 |
| Shadow | Success rate (%) | 87.87 | 87.71 |
| XHand | Success rate (%) | 86.03 | 85.32 |
| mean of the eight hands | Success rate (%) | 87.96 | 85.83 |

<!-- results:end -->

Reported values: Table 2 of the paper.

## Usage

```bash
bash run.sh check                        # resolved paths and missing requirements, writes nothing
bash run.sh all                          # all stages in order
bash run.sh <stage>                      # one stage
HANDS="xhand leaphand" bash run.sh all   # two of the eight hands
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environments `repro-tro` (Python 3.10, torch 2.4.1+cu121, pytorch3d 0.7.8, jax 0.6.2, the vendored pyroki) and `repro-tro-isaac` (Python 3.8 for Isaac Gym, torch 2.4.1+cu121, pytorch3d 0.7.8 built from source). | — |
| `infer` | Clones the code at `449db5a` and applies `code.patch`. Downloads the weights and the data (SHA-256 verified). Runs `python test.py --config config/val.yaml` per hand and writes `out/val/<hand>/step_820000.pth`. | About 15 s per object file. 2.5 to 5.1 h per hand (Ability: 35 min), about 31 h for the eight hands. |
| `convert` | Runs `validation/convert_before_eval.py`, which writes simplified object URDFs and the simulation inputs of each scene (CPU). | 46 min |
| `isaac` | Runs `validation/val_lift.py` (Isaac Gym lift test), then `validation/collision_check.py` (success rate and diversity per hand). Skips hands that have `out/sim/step_820000/<hand>/sr_lift.json`. | 3.5 h for the eight hands |

Each stage runs `env` first and skips completed steps. Outputs are written to
`$GRASPPANDA_REPRO/tro-grasp/out/`.

`collision_check.py` prints the success rate of each hand as a fraction (`avg_sr` in the `[DONE]`
lines of `out/collision_check.log`) and writes it to
`out/sim/step_820000/<hand>/sr_final_surface_pc.json`. The row "mean of the eight hands" is the
unweighted average of these values. `run.sh` does not print it.

### Requirements

| Requirement | Details |
|---|---|
| Data | Downloaded by the script from [Barrybarry-Smith/TROV2Dataset](https://huggingface.co/datasets/Barrybarry-Smith/TROV2Dataset) into `$GRASPPANDA_DATA/trov2`: `TRO-val-dataset` and `object_pc` by `infer`, `object_urdf` by `convert` and `isaac`. The `tar.zst` archives (17.2 GB) are verified against the SHA-256 values in `run.sh` and deleted after extraction. `zstd` is required. |
| Weights | Downloaded by `infer` from the [Google Drive link](https://drive.google.com/file/d/1mLTmTMilaS5hLyWo5OskxEn9P96CAVko) of the README of the official implementation, SHA-256 verified. |
| Isaac Gym | Isaac Gym Preview 4 is distributed by NVIDIA under its own license and is not redistributed. Download `IsaacGym_Preview_4_Package.tar.gz` from <https://developer.nvidia.com/isaac-gym> and set `ISAACGYM_TAR` to its path. The archive is extracted once to `$GRASPPANDA_REPRO/_isaacgym`. |
| Environment | A CUDA 12 toolkit in `CUDA_HOME` (default `/usr/local/cuda-12.1`) for the CUDA extensions (chamferdist, and pytorch3d for Python 3.8). CUDA 12.1 requires a host gcc and g++ of version 12 or older. With a newer default compiler, install gcc-12 and g++-12 and set `CC=gcc-12 CXX=g++-12`. `env` exits with status 3 before the build if the toolkit or the compiler does not match. |
| Disk | Extracted data about 44 GB (`TRO-val-dataset` 17.3 GB, `object_pc` 2.7 GB, `object_urdf` 24.0 GB), weights 4.9 GB, outputs under `out/` 5.9 GB. |
| GPU memory | About 4.7 GB for inference with `TRO_BS=1`. |

### Options

| Variable | Default | Description |
|---|---|---|
| `HANDS` | all eight hands | Hands of the stages, separated by spaces: `ability_hand`, `allegro_hand`, `barrett_hand`, `dclaw_gripper`, `leaphand`, `shadow_hand`, `schunk_hand`, `xhand`. |
| `TRO_BS` | `1` | Object files per inference batch. |
| `ISAACGYM_TAR` | unset | Path of `IsaacGym_Preview_4_Package.tar.gz`. |
| `ISAACGYM_GRAPHICS_DEVICE` | `-1` | Graphics device of the headless Isaac Gym simulation. `-1` creates none. |
| `CUDA_HOME` | `/usr/local/cuda-12.1` | CUDA 12 toolkit of the `env` stage. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA compute capability of the extensions. `8.6` is the RTX 3090, `8.0` the A100. |
| `MAX_JOBS` | `4` | Build processes of the `env` stage. The pytorch3d build of `repro-tro-isaac` defaults to 8. |
| `CC`, `CXX` | system compiler | Host compiler that nvcc uses. |

## Differences from the paper

- Headless Isaac Gym simulation without a graphics device (released: the index of the compute
  device). `code.patch` changes both `create_sim` calls of
  `validation/validation/isaac_validator_lift.py`.
- `val_lift.py` runs its eight tasks in sequence on the GPU in `CUDA_VISIBLE_DEVICES` (`code.patch`;
  released: eight tasks on eight GPUs).
- Inference batch of 1 object file (config: 10) and 4 data-loader workers (config: 16).
- Data paths, experiment paths, steps and hand lists are read from environment variables
  (`code.patch`; released: set in the script code).
- jax 0.6.2, jaxlib 0.6.2, jaxlie 1.5.0 and jaxls at `50a58be` (pyroki: jax 0.4.0 or newer, jaxls at
  its default branch).
- Ability is evaluated on the 4,000 released scenes of 200 object files (paper, Sec. 5.2: 20,000
  test scenes per hand). The mean weights the eight hands equally, as in Table 2.
- The 740 scenes of the 37 object files that `validation/convert_before_eval.py` skips are excluded
  from the success rates, as in `collision_check.py`. With these scenes counted as failures, the
  mean of the eight hands is 85.43%.

## Notes

- The evaluated scenes are the validation set of the dataset (`TRO-val-dataset`). Each hand except
  Ability has 1,000 object files of 20 scenes (20,000 scenes). The eight hands have 5,938 objects in
  total, the number of unseen test objects in the paper (Sec. 3.1).
- `validation/convert_before_eval.py` skips 37 object files (740 scenes) whose mesh simplification
  fails: 2 Allegro, 7 Barrett, 3 DClaw, 7 LEAP, 3 Schunk, 2 Shadow and 13 XHand files.
- The Isaac Gym lift test is not deterministic. On 480 scenes (24 object files, 3
  per hand), the mean lift success rate of two runs is 89.58% and 89.17%.
- The repository has no license file, and its README states no license.

## Citation

```bibtex
@inproceedings{fei2026trograsp,
  title     = {T(R,O) Grasp++: Cross-Embodiment Dexterous Grasping in Cluttered Environments at Scale},
  author    = {Fei, Xin and Xu, Zhixuan and Fang, Huaicong and Chen, Fangjun and Mu, Zhaoyu and Yang, Rui and Luo, Zhexi and Shao, Lin},
  booktitle = {Proceedings of the Conference on Robot Learning (CoRL)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2610.25410}
}
```
