# SE(3)-DiffusionFields

[SE(3)-DiffusionFields: Learning smooth cost functions for joint grasp and motion optimization through diffusion](https://arxiv.org/abs/2209.03855)
(ICRA 2023) · [official implementation](https://github.com/robotgradient/grasp_diffusion) at `59b633c` · MIT

SE(3)-DiffusionFields learns a cost function over 6-DoF grasp poses as a diffusion model conditioned
on the point cloud of an object, and samples grasps from it with annealed Langevin dynamics. This
folder runs the official implementation with the released weights `grasp_dif_mugs` on the ACRONYM
mugs and measures grasp success in Isaac Gym and the earth mover's distance (EMD) to the ACRONYM
grasps.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| ACRONYM mugs | Success rate, median over mugs | 0.84 | 0.93 |
| ACRONYM mugs | EMD, median over mugs | 0.35 | 0.3754 |

<!-- results:end -->

Reported values: medians of PoiNt-SE(3)-DiF in Fig. 12 of the paper (arXiv v4, App. III-D), read
from the figure. The arXiv HTML version numbers this figure 11.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-grasp-generation`: Python 3.8, torch 2.0.1+cu117, pytorch3d 0.7.4, theseus-ai 0.1.3. | — |
| `code` | Clones the repository at `59b633c` and applies [`code.patch`](code.patch), which reads the data and weight folders from `SE3DIF_DATA` and `SE3DIF_MODELS`. Comments that start with `GP:` mark the added code. | — |
| `weights` | Downloads `grasp_dif_mugs`, `grasp_dif_multi` and `partial_grasp_dif` from [Hugging Face](https://huggingface.co/camusean/grasp_diffusion) and verifies their SHA-256. | — |
| `meshes` | Builds watertight meshes of the ACRONYM mugs from ShapeNetSem with [Manifold](https://github.com/hjwdzh/Manifold) at `81fd342`. Manifold runs on 51 meshes, 6 in parallel on the CPU. | — |
| `infer` | Generates 200 grasps per mug with the sampler `Grasp_AnnealedLD` and computes the EMD. | 1.6 h with `SHARDS=2` |
| `isaac` | Runs the Isaac Gym success test on the generated grasps, one process per mug. | 7.8 h with 4 parallel shards (30.5 h summed) |
| `all` | Runs the stages above in order. | — |

A stage first runs the stages above it and skips completed steps. `isaac` does not run `infer`.
Outputs are written to `$GRASPPANDA_REPRO/se3dif/out/<model>/`: `grasps/`, `emd_summary.json` and
`isaac_summary.txt`.

`SHARD=k/n` runs shard `k` of `n` of the `isaac` stage. Four shards on one GPU, after `infer`:

```bash
for k in 0 1 2 3; do SHARD=$k/4 bash run.sh isaac & done; wait
```

The shard that finishes last merges the results. A shard that stops with an error resumes from the
missing mugs when it is run again.

Stages for the other methods of the family:

| Stage | Action |
|---|---|
| `meshes <list>` | Builds the watertight meshes of the objects in `<list>`, one `<Category> <id>` per line. Requires no conda environment. |
| `isaac-install` | Installs Isaac Gym Preview 4 into the environment and clones the evaluator. |
| `isaac-npz <dir> <key> <n>` | Runs the success test on the first `<n>` grasps of the array `<key>` in every `<dir>/*.npz`. Grasps are in the object frame, in meters. Each file also holds the path of the watertight mesh (`mesh`) and its scale (`scale`). |

### Requirements

Data under `$GRASPPANDA_DATA`:

| Folder | Content | Source |
|---|---|---|
| `acronym/grasps/` | ACRONYM grasp files | `acronym.tar.gz` (1.7 GB) on [Google Drive](https://drive.google.com/file/d/1OjykLD9YmnFdfYpH2qO8yBo-I-22vKwu), linked from the [ACRONYM repository](https://github.com/NVlabs/acronym) |
| `shapenetsem/ShapeNetSem-backup/models-OBJ/models/` | ShapeNetSem meshes | `ShapeNetSem.zip` (12.2 GB) on [Hugging Face](https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive), gated access |

Access to ShapeNetSem is granted on request on its Hugging Face page. With `acronym.tar.gz`
downloaded and `huggingface_hub` installed (`pip install -U huggingface_hub`):

```bash
export GRASPPANDA_DATA=/path/to/data
mkdir -p "$GRASPPANDA_DATA/acronym"
tar -xzf acronym.tar.gz -C "$GRASPPANDA_DATA/acronym"     # creates grasps/
hf auth login                                             # account with access to ShapeNetSem
hf download ShapeNet/ShapeNetSem-archive ShapeNetSem.zip --repo-type dataset --local-dir .
echo "c50e68b818102f5a4cf076e2ded3537df786f9f3dfa7e6e05cf1c444ce2a27e0  ShapeNetSem.zip" | sha256sum -c
unzip ShapeNetSem.zip 'ShapeNetSem-backup/models-OBJ/*' -d "$GRASPPANDA_DATA/shapenetsem"   # about 63 GB
```

Software and hardware:

- Isaac Gym Preview 4 for the `isaac` stages. Download `IsaacGym_Preview_4_Package.tar.gz` from
  [NVIDIA](https://developer.nvidia.com/isaac-gym) (registration required) and set `ISAACGYM_TAR`
  to its path. The NVIDIA license does not permit redistribution. The archive is extracted once to
  `$GRASPPANDA_REPRO/_isaacgym` for all methods that use it. The script prints a warning if its
  SHA-256 differs from `c51d77ac1144b91b356f439c7313d8d59468147e37187ebffe7cdbc3154fdb8f`.
- `cmake`, `make` and `unzip`.
- A CUDA 11.8 toolkit and g++ 11 or older for the compiled extensions. `CUDA_HOME` selects the
  toolkit (default `/usr/local/cuda-11.8`). If the shell exports `CUDA_HOME` for another toolkit,
  set it on the command line: `CUDA_HOME=/usr/local/cuda-11.8 bash run.sh env`. CUDA 11.8 supports
  compute capabilities up to 9.0.
- `GRASPPANDA_REPRO` must be a path without dots. Isaac Gym derives the format of an asset from the
  first dot of its path.
- GPU memory: `infer` allocates 0.6 GB in PyTorch per process. Two processes use 2.8 GB in
  `nvidia-smi`.
- Disk: about 0.1 GB for code, weights and outputs, about 6 GB for the conda environment and about
  63 GB for the extracted ShapeNetSem meshes.
- Tested on Ubuntu 22.04 with g++ 11.4, cmake 3.22 and an RTX 3090 (compute capability 8.6).

Meshes are written to `$GRASPPANDA_REPRO/_acronym-watertight`, which the other methods of the
family read. A mesh that Manifold cannot build is listed in `failed_manifold.txt` in that folder and
skipped by later runs. Delete the file to build these meshes again.

### Options

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `grasp_dif_mugs` | Name of the released model. |
| `CLASS` | `Mug` | ACRONYM category. |
| `N_GEN` | `200` | Grasps generated per object. |
| `N_SIM` | `200` | Grasps simulated per object. |
| `SHARDS` | `2` | Parallel processes of `infer`. |
| `SHARD` | `0/1` | Shard `k/n` of the `isaac` and `isaac-npz` stages. |
| `REQUIRE_FULL` | `0` | With `1`, `isaac-npz` requires exactly `<n>` grasps per object, a multiple of 20. |
| `ISAACGYM_TAR` | unset | Path of `IsaacGym_Preview_4_Package.tar.gz`. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.8 toolkit. |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the visible GPU | Target architecture of the compiled extensions. |
| `TORCH_EXTENSIONS_DIR` | `$GRASPPANDA_REPRO/_torch_extensions/<environment>` | Build folder of the extensions that torch compiles on first use. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Meshes: built from ShapeNetSem with the mesh recipe of the repository (`manifold -s`, then
  `simplify -m -r 0.02`). The same mesh provides the input point cloud and the simulated object.
  Repository: preprocessed meshes from a download link.
- A mesh for which `manifold -s` or `simplify` fails, or whose extent leaves the range 0.8 to 1.25
  of the input extent, is built without `-s` and listed in `fallback_no_sharp.txt`.
- Objects: all 101 ACRONYM Mug grasp files, 51 meshes at several scales (paper: 90 mugs).
- EMD: computed on the 200 generated grasps per mug (paper: N = 1000).
- Seeds: numpy and torch are seeded with the mug index (repository: unseeded).
- Isaac Gym Preview 4 with the viewer off (paper: Preview 3).
- Python 3.8 and torch 2.0.1. Repository: Python 3.7 in `environment.yml`, torchvision 0.14.1 in
  `requirements.txt`.

## Notes

- The conda environment `repro-grasp-generation` is shared with [CGDF](../cgdf),
  [EquiGraspFlow](../equigraspflow) and [GraspLDM](../graspldm).
- [GraspLDM](../graspldm) scores its grasps with the `isaac-npz` stage. [EquiGraspFlow](../equigraspflow) and
  [6-DoF GraspNet](../6dof-graspnet) use the same evaluator through the `isaac` stage of
  EquiGraspFlow.

## Citation

```bibtex
@article{urain2022se3dif,
  title={SE(3)-DiffusionFields: Learning smooth cost functions for joint grasp and motion optimization through diffusion},
  author={Urain, Julen and Funk, Niklas and Peters, Jan and Chalvatzaki, Georgia},
  journal={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2023}
}
```
