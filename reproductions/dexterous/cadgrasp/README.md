# CADGrasp

[CADGrasp: Learning Contact and Collision Aware General Dexterous Grasping in Cluttered Scenes](https://arxiv.org/abs/2601.15039)
(NeurIPS 2025) · [official implementation](https://github.com/matthewmzy/CADGrasp) at `ce234ac` · no license file (README: MIT)

CADGrasp predicts an interaction bisector surface (IBS) between a LEAP hand and the scene with a
diffusion model conditioned on a single-view point cloud, and optimizes the hand pose against it.
In the 1/1000 setting of the [DexGraspNet 2.0](../dexgraspnet2) benchmark, a DexGraspNet 2.0
network trained on 1/1000 of the grasps proposes the grasp points, and the grasps go through the
Isaac Gym lift test. This folder generates the training data of the IBS diffusion model
(LASDiffusion) and trains the model with the official implementation. It does not run the
prediction and the Isaac Gym lift test of the benchmark.

## Results

<!-- results:start -->

**CADGrasp, GraspNet-1Billion objects**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| GraspNet-1Billion objects, Dense | Success rate (%) | 86.5 | pending |
| GraspNet-1Billion objects, Random | Success rate (%) | 85.5 | pending |
| GraspNet-1Billion objects, Loose | Success rate (%) | 80.1 | pending |

**CADGrasp, ShapeNet objects**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| ShapeNet objects, Dense | Success rate (%) | 79.3 | unavailable |
| ShapeNet objects, Random | Success rate (%) | 77.7 | unavailable |
| ShapeNet objects, Loose | Success rate (%) | 75.7 | unavailable |

Requires the surface_points_1000.npy files of the ACRONYM objects, which the DexGraspNet 2.0 dataset does not include.

<!-- results:end -->

Reported values: Table 1 of the paper, 1/1000 setting.

## Usage

```bash
bash run.sh check                                  # resolved paths and missing requirements, writes nothing
bash run.sh all                                    # setup to train
bash run.sh <stage>                                # one stage
SHARD=1/4 CUDA_VISIBLE_DEVICES=1 bash run.sh ibs   # every 4th scene, starting at scene 1
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run.sh train     # training on 4 GPUs
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `setup` | Runs the `setup` stage of [DexGraspNet 2.0](../dexgraspnet2), which creates the shared environment `repro-dexgn2` and the shared data folder. Clones the code at `ce234ac` with its submodules, applies `code.patch`, adds `graspness_sample.py` and copies the released 1/1000 network (SHA-256 verified). | — |
| `fps` | Farthest-point sampling (FPS) of the training grasps of scenes 0-99 (README Step 3.2 (2)) on the CPU. | — |
| `ibs` | IBS voxels of scenes 0-99 on the GPU (README Step 3.2 (3)). Exits with status 3 if a scene has no IBS file. | About 0.27 s per grasp for 413,435 grasps (scene 0: 479 grasps in 127 s) |
| `netin` | Network input of the training scenes 0-99 with the script of README Step 3.1, on the CPU. | — |
| `annotate` | IBS visible from each camera view (Stage 4 of `src/cadgrasp/ibs/scripts/README.md`), read by the view filter of the training. | About 31 s per scene with one process |
| `train` | Trains LASDiffusion for 130 epochs with the settings of `train.sh`. Resumes from the last checkpoint. | 1.70 s per 64-sample step on one GPU. Estimated 4, 8 or 16 days on 4, 2 or 1 GPUs. |
| `predict`, `isaac` | Exit with status 2 and print the reason (see [Notes](#notes)). | — |

`all` runs `setup` to `train`, and the stages `fps` to `train` run `setup` first. Run
`bash run.sh setup` once before starting several `ibs` shards in parallel.

`train` uses the GPUs in `CUDA_VISIBLE_DEVICES`. With c GPUs it accumulates k = 8 / c batches of 64
samples per optimizer step, and c is 1, 2, 4 or 8. 130 epochs are 101,530 optimizer steps of 512
samples with the view filter.

`train` writes its checkpoints to `weights/LASDiffusion/LEAP_dif/` in the work folder
`$GRASPPANDA_REPRO/cadgrasp`. A file named `STOP` in that folder ends the run after the checkpoint
of the current epoch. A relaunch resumes from that checkpoint, also with another number of GPUs.
A checkpoint stores the model, EMA and optimizer state without the random states. A resumed run is
not bit-identical to an uninterrupted run.

### Requirements

| Requirement | Details |
|---|---|
| Data | The [DexGraspNet 2.0 dataset](https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0) extracted into `$GRASPPANDA_DATA/dexgraspnet2`: `DexGraspNet2.0-ckpts/` (`DexGraspNet2.0-ckpts.tar`), the training scenes `scenes/scene_0000` to `scene_0099` (`scenes_0.tar.gz`), `dex_grasps_new/` (`dex_grasps_new.tar.gz`) and `meshdata/` (`meshdata.tar.gz`, read by `ibs`). The dataset folder is not modified. |
| Generated data | `fps_sampled_indices/`, `ibsdata/` and the network inputs are written to `$GRASPPANDA_REPRO/dexgraspnet2/data`, the data folder of DexGraspNet 2.0. |
| Environment | `repro-dexgn2`, built by the `env` stage of DexGraspNet 2.0 with a CUDA 11 toolkit (`CUDA_HOME`, `TORCH_CUDA_ARCH_LIST`). See its [requirements](../dexgraspnet2#requirements). |
| Disk | IBS voxels 79.38 GB. Network inputs of the training scenes 16.39 GB. Checkpoints about 0.3 GB each: one per epoch in `history/`, the 10 most recent and `last.ckpt` in `recent/` (about 141 files and 42 GB for 130 epochs). |
| GPU memory | `ibs`: 3.45 GB on scene 0, 8-11 GB on the scenes with the most grasps. `annotate`: 3.6 GB per process. `train`: 19.4 GB per GPU (15.69 GiB allocated, 18.10 GiB reserved). |

### Options

| Variable | Default | Stage | Description |
|---|---|---|---|
| `NCPU` | `16` | `fps`, `netin` | CPU processes. |
| `SHARD` | `0/1` | `ibs` | `k/N` computes every N-th scene, starting at scene k. One shard per GPU. |
| `ANN_WORKERS` | `1` | `annotate` | Processes on the GPU. |
| `ANN_START`, `ANN_END` | `0`, `100` | `annotate` | First scene and end of the scene range (exclusive). |
| `CUDA_VISIBLE_DEVICES` | `0` | `train` | GPUs of the training. Their number is 1, 2, 4 or 8. |
| `LAS_VIEW_FILTER` | `1` | `train` | `1` trains with the view filter, `0` without. A resumed run requires the value it started with. |
| `LAS_EXPECT_ITEMS` | `24972` with the view filter, `25088` without | `train` | Expected number of training items. The run stops if the training set has another size. An empty value skips the check. |
| `NW` | unset | `train` | Data-loader workers. Unset, the rule of the official trainer applies, which gives 1. |

## Differences from the paper

- `cadgrasp/baseline/network/graspness_sample.py` comes from the `dev` branch of the official
  repository at `c556d46`, with its imports renamed from `src.` to `cadgrasp.baseline.`. The file
  is identical to `src/network/graspness_sample.py` of DexGraspNet 2.0 at `26ecd76`. The `main`
  branch at `ce234ac` does not contain it.
- `train.py` resumes from `recent/last.ckpt`, the file that its checkpoint callback writes
  (`code.patch`; released: `last.ckpt` in the results folder).
- Optimizer step of 512 samples from c GPUs × k accumulated batches of 64 samples, c × k = 8
  (`code.patch`; `train.sh`: 8 GPUs × 64 samples). The loss of a batch is divided by the number of
  batches in its group, which is smaller than k for the last group of an epoch. Random draws differ
  from an 8-GPU run.
- View filter on (`use_view_filter=True`). Each item uses 16 of the IBS visible from its camera
  view. Trainer default: off. `train.sh`: not set. The training set has 24,972 items with the
  filter and 25,088 without.
- The optional Isaac Gym success filter of the training grasps (README Step 3.2 (1)) is not
  applied. All grasps count as successful.
- FPS of the training grasps runs in `NCPU` CPU processes (`--num_workers`; README command: one
  process on the GPU).
- 130 epochs (paper, App. A.1), 4 items × 16 IBS = 64 samples per GPU and learning rate 6e-5
  (`train.sh`). README command: `--batch_size 64 --training_epoch 200000`.
- Environment of DexGraspNet 2.0 with torch 2.0.1+cu117, pytorch3d 0.7.4 and NVIDIA MinkowskiEngine
  `02fc608` built with CUDA 11.8. README: torch for CUDA 12.1, pytorch3d from conda or its `stable`
  branch, and the MinkowskiEngine fork at `6255974`.
- Headless Isaac Gym simulation without a graphics device (`code.patch`; released: the index of the
  compute device). `ISAACGYM_GRAPHICS_DEVICE=<id>` sets a graphics device.
- `code.patch` also adds an mmap read of the sampled rows of each IBS file, a `--num_workers`
  option, a checkpoint at optimizer step 300 (`sanity_step300.ckpt`), the `STOP` file and the check
  of the training-set size.

## Notes

- The IBS diffusion model has no released weights. The grasp-point network of the 1/1000 setting
  (`SCALING_GRASP_OURS_1000`) is part of the released DexGraspNet 2.0 weights.
- `setup` copies `SCALING_GRASP_OURS_1000` (trained on 1/1000 of the grasps), the checkpoint that
  `experiment_bashes/main_result.sh` loads. README Step 2 copies the checkpoint `OURS` (trained on
  all grasps).
- Scenes 0-99 hold 5,982,372 training grasps, 413,435 after FPS.
- At `ce234ac` the launchers of README Steps 5 and 6 (`predict_dexterous_all_cates.py`,
  `evaluate_dexterous_all_cates.py`) call `src/eval/predict_dexterous_all.py` and
  `src/eval/evaluate_dexterous_all.py`. The repository holds these scripts under
  `src/cadgrasp/baseline/eval/`. The `predict` and `isaac` stages of `run.sh` exit with status 2.
- `predict_dexterous.py` reads the IBS model from
  `thirdparty/LASDiffusion/results/LEAP_dif/recent/last.ckpt` unless `--las_ckpt` is set.
- The evaluation of ShapeNet objects reads
  `data/acronym/meshes/pc/<object>/surface_points_1000.npy`
  (`src/cadgrasp/baseline/eval/evaluate_dexterous.py`). The DexGraspNet 2.0 dataset contains no such
  file ([issue #9](https://github.com/PKU-EPIC/DexGraspNet2/issues/9)) and does not contain
  `scene_random_42` ([issue #12](https://github.com/PKU-EPIC/DexGraspNet2/issues/12)).
- The repository has no license file. Its README and `pyproject.toml` state MIT. The LASDiffusion
  submodule (`matthewmzy/LASDiffusion` at `8d1c278`), which `code.patch` also modifies, has no
  license file.

## Citation

```bibtex
@inproceedings{zhang2025cadgrasp,
  title={CADGrasp: Learning Contact and Collision Aware General Dexterous Grasping in Cluttered Scenes},
  author={Zhang, Jiyao and Ma, Zhiyuan and Wu, Tianhao and Chen, Zeyuan and Dong, Hao},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025}
}
```
