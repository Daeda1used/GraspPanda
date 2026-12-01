# GraspGen

[GraspGen: A Diffusion-based Framework for 6-DOF Grasping with On-Generator Training](https://arxiv.org/abs/2507.13097)
(ICRA 2026) · [official implementation](https://github.com/NVlabs/GraspGen) at `2dd8852` · NVIDIA License (non-commercial), code and weights

GraspGen generates 6-DoF grasps with a diffusion model conditioned on the point cloud of an object
and ranks them with a discriminator trained on samples of the generator. This folder runs the
official implementation with the released Franka weights on the ACRONYM test objects and computes
the coverage of the ACRONYM ground-truth grasps.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Franka, ACRONYM test objects | Precision-coverage AUC | 0.94668 | unavailable |

Requires the Isaac Sim evaluation script and the list of the 815 test objects, which are not released.

<!-- results:end -->

Reported values: legend of Fig. 3 of the paper, model trained on ACRONYM.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `2dd8852`. | — |
| `env` | Creates the conda environment `repro-graspgen`: Python 3.10, torch 2.1.0+cu121, the repository in editable mode and its PointNet++ operators. | — |
| `weights` | Downloads the checkpoints from [Hugging Face](https://huggingface.co/adithyamurali/GraspGenModels) and verifies their SHA-256. | — |
| `meshes` | Builds watertight meshes of the ACRONYM test objects with [`../se3dif/run.sh meshes`](../se3dif). Manifold runs on 957 meshes, 6 in parallel on the CPU. | — |
| `infer` | Samples 2,000 surface points per mesh, generates 2,000 grasps per object ranked by the discriminator and computes their coverage of the successful ACRONYM grasps within 1 cm. | 59 min for 857 objects |
| `all` | Runs the stages above in order. | — |
| `coverage-radius` | Computes the coverage at the radius `RADIUS` from the saved grasps. | — |

`code`, `env`, `weights` and `meshes` run before `infer` and `coverage-radius`, and completed steps
are skipped. Outputs are written to `$GRASPPANDA_REPRO/graspgen/out/<gripper>/`: `grasps/`,
`coverage_summary.json` and `coverage_summary_r<RADIUS>.json`.

### Requirements

Data under `$GRASPPANDA_DATA`:

| Folder | Content | Source |
|---|---|---|
| `acronym/grasps/` | ACRONYM grasp files | `acronym.tar.gz` (1.7 GB) on [Google Drive](https://drive.google.com/file/d/1OjykLD9YmnFdfYpH2qO8yBo-I-22vKwu), linked from the [ACRONYM repository](https://github.com/NVlabs/acronym) |
| `acronym/splits/` | ACRONYM split files `<Category>.json` (100 files) | [`splits/`](https://huggingface.co/kuldeepbarad/GraspLDM/tree/main/splits) of the GraspLDM model repository on Hugging Face |
| `shapenetsem/ShapeNetSem-backup/models-OBJ/models/` | ShapeNetSem meshes | `ShapeNetSem.zip` (12.2 GB) on [Hugging Face](https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive), gated access |

Access to ShapeNetSem is granted on request on its Hugging Face page. With `acronym.tar.gz`
downloaded and `huggingface_hub` installed (`pip install -U huggingface_hub`):

```bash
export GRASPPANDA_DATA=/path/to/data
mkdir -p "$GRASPPANDA_DATA/acronym"
tar -xzf acronym.tar.gz -C "$GRASPPANDA_DATA/acronym"     # creates grasps/
hf download kuldeepbarad/GraspLDM --include "splits/*" --local-dir "$GRASPPANDA_DATA/acronym"   # creates splits/
hf auth login                                             # account with access to ShapeNetSem
hf download ShapeNet/ShapeNetSem-archive ShapeNetSem.zip --repo-type dataset --local-dir .
echo "c50e68b818102f5a4cf076e2ded3537df786f9f3dfa7e6e05cf1c444ce2a27e0  ShapeNetSem.zip" | sha256sum -c
unzip ShapeNetSem.zip 'ShapeNetSem-backup/models-OBJ/*' -d "$GRASPPANDA_DATA/shapenetsem"   # about 63 GB
```

Software and hardware:

- `cmake`, `make` and `unzip` for the `meshes` stage.
- A CUDA 12.1 toolkit for the PointNet++ operators. `CUDA_HOME` selects the toolkit (default
  `/usr/local/cuda-12.1`). If the shell exports `CUDA_HOME` for another toolkit, set it on the
  command line: `CUDA_HOME=/usr/local/cuda-12.1 bash run.sh env`.
- g++ 12 or older for the operators. The default is `/usr/bin/g++`, as in `install_pointnet.sh` of
  the repository. `CXX` selects another compiler, for example `CXX=g++-12`.
- GPU memory: `infer` allocates 0.6 GB in PyTorch.
- Disk: about 3 GB for weights and outputs, about 8 GB for the conda environment `repro-graspgen`
  and about 63 GB for the extracted ShapeNetSem meshes.
- Tested on Ubuntu 22.04 with g++ 11.4, cmake 3.22 and an RTX 3090 (compute capability 8.6).

### Options

| Variable | Default | Description |
|---|---|---|
| `GRIPPER` | `franka_panda` | Gripper of the checkpoint `graspgen_<GRIPPER>`. |
| `SHARDS` | `1` | Parallel processes of `infer`. |
| `RADIUS` | `0.02` | Matching radius of `coverage-radius` in meters. |
| `CUDA_HOME` | `/usr/local/cuda-12.1` | CUDA 12.1 toolkit. |
| `CXX` | `/usr/bin/g++` | Compiler of the PointNet++ operators. |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the visible GPU | Target architecture of the compiled operators. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Test objects: the 857 test objects of the ACRONYM split files with a watertight mesh, of which
  830 have successful ground-truth grasps (paper: 815 objects).
- `remove_outliers=False`, as in the mesh demo of GraspGen-X (repository default: kNN outlier
  filter).
- The generation loop of `run.sh` calls `GraspGenSampler` and `compute_recall` of the repository
  (repository: `scripts/inference_graspgen.py`).
- Coverage radius: 1 cm in `infer`, as in the paper. `compute_recall` defaults to 2 cm, the default
  of `coverage-radius`.
- Ground truth: the successful ACRONYM grasps (`flex/object_in_gripper` = 1) read from the h5
  files. The loader of the repository also requires at least 5 successful grasps per object.

## Notes

- The coverage is the horizontal axis of the precision-coverage curve of Fig. 3. It is not part of
  `results.json`.
- Code and weights are released under the NVIDIA License, which limits use to research and
  evaluation. The license text is the file `LICENSE` of the repository and of the Hugging Face
  model repository.
- The conda environment `repro-graspgen` is shared with [DGS-Net](../../dexterous/dgs-net).

## Citation

```bibtex
@inproceedings{murali2025graspgen,
  title     = {GraspGen: A Diffusion-based Framework for 6-DOF Grasping with On-Generator Training},
  author    = {Murali, Adithyavairavan and Sundaralingam, Balakumar and Chao, Yu-Wei and Yamada, Jun and Yuan, Wentao and Carlson, Mark and Ramos, Fabio and Birchfield, Stan and Fox, Dieter and Eppner, Clemens},
  booktitle = {Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026},
  publisher = {IEEE},
  url       = {https://arxiv.org/abs/2507.13097}
}
```
