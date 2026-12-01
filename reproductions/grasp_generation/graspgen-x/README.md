# GraspGen-X

[GraspGen-X: Cross-Embodiment 6-DOF Diffusion-based Grasping](https://arxiv.org/abs/2606.00998)
(CVPR 2026) · [official implementation](https://github.com/NVlabs/GraspGenX) at `16349a5` · Apache-2.0, weights NVIDIA Open Model License

GraspGen-X extends GraspGen to multiple embodiments. One diffusion model, conditioned on the point
cloud of an object and on a description of the gripper, generates 6-DoF grasps for grippers that
are absent from the training set. This folder runs the official implementation with the released
weights for the Franka gripper on the ACRONYM test objects and computes the coverage of the ACRONYM
ground-truth grasps.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| all 10 test grippers | mAUC | 0.506 | unavailable |
| parallel two-finger grippers | mAUC | 0.502 | unavailable |
| revolute two-finger grippers | mAUC | 0.413 | unavailable |
| high-DoF three-finger grippers | mAUC | 0.699 | unavailable |

Requires the ground-truth grasps of the test grippers and the evaluation code, which are not released.

<!-- results:end -->

Reported values: Table 1 of the paper (zero-shot).

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `16349a5`. | — |
| `env` | Creates the conda environment `repro-graspgenx`: Python 3.11, torch 2.6.0+cu124, the repository with `pip install -e ".[training]"` and diffusers 0.43.0. The optional TensorRT path is not built. | — |
| `weights` | Downloads the checkpoints `release/gen/epoch_736.pth` and `release/dis/epoch_1056.pth` from [Hugging Face](https://huggingface.co/adithyamurali/GraspGenXModel) and the [gripper descriptions](https://huggingface.co/datasets/adithyamurali/gripper_descriptions), and verifies the SHA-256 of the checkpoints. | — |
| `meshes` | Builds watertight meshes of the ACRONYM test objects with [`../se3dif/run.sh meshes`](../se3dif). Manifold runs on 957 meshes, 6 in parallel on the CPU. | — |
| `infer` | Samples 2,000 surface points per mesh, generates 2,000 grasps per object for `franka_panda` with `GraspGenXSampler.run_inference` and computes their coverage of the successful ACRONYM grasps within 1 cm. | 22 min for 857 objects |
| `all` | Runs the stages above in order. | — |
| `coverage-radius` | Computes the coverage at the radius `RADIUS` from the saved grasps. | — |

`code`, `env`, `weights` and `meshes` run before `infer` and `coverage-radius`, and completed steps
are skipped. Outputs are written to `$GRASPPANDA_REPRO/graspgen-x/out/<gripper>/`: `grasps/`,
`coverage_summary.json` and `coverage_summary_r<RADIUS>.json`.

### Requirements

Data under `$GRASPPANDA_DATA`, the same as for [GraspGen](../graspgen):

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
- GPU memory: `infer` allocates 0.9 GB in PyTorch.
- Disk: about 2.1 GB for weights and outputs, about 6 GB for the conda environment
  `repro-graspgenx` and about 63 GB for the extracted ShapeNetSem meshes.
- Tested on Ubuntu 22.04 with g++ 11.4, cmake 3.22 and an RTX 3090.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRIPPER` | `franka_panda` | Name of the gripper description. |
| `SHARDS` | `1` | Parallel processes of `infer`. |
| `RADIUS` | `0.02` | Matching radius of `coverage-radius` in meters. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Gripper and objects: `franka_panda` on the ACRONYM test objects with the ACRONYM ground truth
  (paper: 10 unseen test grippers).
- 2,000 surface points per mesh. `scripts/demo_object_mesh.py` and the config of the released model
  use 3,500.
- Weights: the released model, the "Latest" model of App. F.1 with 32 training grippers. Paper,
  Table 1: a model with 25 training grippers.
- Coverage radius: 1 cm in `infer`. `compute_recall` defaults to 2 cm, the default of
  `coverage-radius`.

## Notes

- The coverage is computed for the Franka gripper against the ACRONYM ground truth. It is not part
  of `results.json`.
- The code is licensed under Apache-2.0 and the weights under the NVIDIA Open Model License.

## Citation

```bibtex
@inproceedings{graspgenx2026,
  title     = {GraspGen-X: Cross-Embodiment 6-DOF Diffusion-based Grasping},
  author    = {Han, Beining and Chao, Yu-Wei and Coumans, Erwin and Eppner, Clemens and Sundaralingam, Balakumar and Deng, Jia and Birchfield, Stan and Murali, Adithyavairavan},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
}
```
