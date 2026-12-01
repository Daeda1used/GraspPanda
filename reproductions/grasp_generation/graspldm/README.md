# GraspLDM

[GraspLDM: Generative 6-DoF Grasp Synthesis using Latent Diffusion Models](https://arxiv.org/abs/2312.11243)
(IEEE Access 2024) · [official implementation](https://github.com/kuldeepbrd1/graspLDM) at `7476874` · Apache-2.0, weights CC BY-NC 4.0

GraspLDM generates 6-DoF grasps with a latent diffusion model. A variational autoencoder encodes
grasps into a latent space conditioned on the point cloud of the object, and a diffusion model
learns the prior in that space. This folder runs the official implementation with the released
full-point-cloud weights `fpc_1a_latentc3_z4_pc64` (DDPM, 1000 steps) on the ACRONYM test objects
and measures grasp success with the Isaac Gym evaluator of [SE(3)-DiffusionFields](../se3dif).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| 230 test objects | Success rate, median over objects | — | 0.265 |
| test objects kept by the ground-truth filter | Success rate, median over objects | 0.792 | 0.480 |

<!-- results:end -->

Reported values: Table 1 of the paper (63 categories, DDPM). The paper reports the median of the
per-object success rates over the objects whose ground-truth grasps succeed at least 25% of the
time.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Runs [`../se3dif/run.sh env`](../se3dif) for the conda environment `repro-grasp-generation`. | — |
| `code` | Clones the repository at `7476874`. | — |
| `weights` | Downloads checkpoints, configs and split files from [Hugging Face](https://huggingface.co/kuldeepbarad/GraspLDM) and verifies the SHA-256 of the checkpoints. | — |
| `meshes` | Builds watertight meshes of the test objects with [`../se3dif/run.sh meshes`](../se3dif). Manifold runs on 957 meshes, 6 in parallel on the CPU. | — |
| `infer` | Generates 100 grasps for each of 3 rotated point clouds per test object. | 1.2 h with `SHARDS=2` |
| `isaac` | Runs the Isaac Gym success test of `../se3dif/run.sh isaac-npz` on the 300 grasps of every object. | 11.3 h with 6 parallel shards (67.2 h summed) |
| `gtfilter-inputs` | Draws 100 successful ACRONYM grasps per object in the order of [`gt_selection.json`](gt_selection.json). | — |
| `gtfilter-isaac` | Runs the same success test on these grasps, a third of the grasps of `isaac`. | — |
| `gtfilter-merge` | Computes the median success rate over the objects whose ground-truth grasps succeed at least 25% of the time. | — |
| `all` | Runs the stages above in order. | — |

`env`, `code`, `weights` and `meshes` run before the other stages, and completed steps are skipped.
Outputs are written to `$GRASPPANDA_REPRO/graspldm/out/<model>/`: `grasps/`, `emd_summary.json`,
`isaac_summary.txt` and `gt_filter.json`.

`SHARD=k/n` runs shard `k` of `n` of the `isaac` and `gtfilter-isaac` stages. Six shards on one GPU,
after `infer` and after `gtfilter-inputs`:

```bash
for k in 0 1 2 3 4 5; do SHARD=$k/6 bash run.sh isaac & done; wait
for k in 0 1 2 3 4 5; do SHARD=$k/6 bash run.sh gtfilter-isaac & done; wait
```

The shard that finishes last merges the results. With `SHARD` set, run the stages one by one.

### Requirements

Data under `$GRASPPANDA_DATA`, the same as for [SE(3)-DiffusionFields](../se3dif):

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

- Isaac Gym Preview 4 for the `isaac` and `gtfilter-isaac` stages. Download
  `IsaacGym_Preview_4_Package.tar.gz` from [NVIDIA](https://developer.nvidia.com/isaac-gym)
  (registration required) and set `ISAACGYM_TAR` to its path
  ([details](../se3dif#requirements)). The NVIDIA license does not permit redistribution.
- `cmake`, `make` and `unzip` for the `meshes` stage.
- A CUDA 11.8 toolkit and g++ 11 or older, for the conda environment and for the PVCNN operators,
  which are compiled on first use. `CUDA_HOME` selects the toolkit (default
  `/usr/local/cuda-11.8`).
- `GRASPPANDA_REPRO` must be a path without dots. Isaac Gym derives the format of an asset from the
  first dot of its path.
- GPU memory: `infer` allocates 0.2 GB in PyTorch per process.
- Disk: about 0.2 GB for code, weights and outputs, and about 6 GB for the conda environment, which
  is shared with [SE(3)-DiffusionFields](../se3dif).

### Options

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `fpc_1a_latentc3_z4_pc64` | Name of the released model. |
| `SHARDS` | `2` | Parallel processes of `infer`. |
| `SHARD` | `0/1` | Shard `k/n` of the `isaac` and `gtfilter-isaac` stages. |
| `ISAACGYM_TAR` | unset | Path of `IsaacGym_Preview_4_Package.tar.gz`. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.8 toolkit. |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the visible GPU | Target architecture of the compiled operators. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Success test: Isaac Gym evaluator of SE(3)-DiffusionFields with gravity off, as in the paper. A
  free-floating Franka hand closes, squeezes, holds and lifts, and a grasp succeeds if the object
  origin stays within 0.3 m of the hand. Paper: the object is shaken in x and y before a lift of
  1 m, and a penetration in the first step or an adverse contact in the second counts as a failure.
- Object mass: density 1000 kg/m³ times the volume of the V-HACD hulls at resolution 200000.
- Test objects: 230 objects of 21 categories (paper: 400 objects of 63 categories). The released
  split files cover 23 of the 63 categories of the config, 2 of them without test objects, and the
  dataset keeps objects with more than 100 successful grasps.
- Ground-truth filter: computed with this evaluator on 100 successful ACRONYM grasps per object.
  The kept objects can differ from those of the paper.
- Point clouds: 1024 points sampled on the mesh, a random SO(3) rotation and the `PointcloudJitter`
  of the config, without dropout.
- Generation: `generate_grasps()` after the preprocessing of the dataset class, as in
  `InferenceLDM.infer()`. `infer_on_pointcloud()` is not called.
- A mesh for which `manifold -s` fails is built without `-s` and listed in
  `fallback_no_sharp.txt`, as for [SE(3)-DiffusionFields](../se3dif#differences-from-the-paper).
- torch 2.0.1+cu117 from the shared conda environment (repository: torch 1.13.1).

## Notes

- `fpc_1a_latentc3_z4_pc64` is the model with 63 categories, a point-cloud latent of size 64 and a
  grasp latent of size 4. The script samples with DDPM, 1000 steps and EMA weights.
- Rotations and jitter are seeded per object. `mesh.sample()` draws from the unseeded global state
  of numpy, so the sampled points vary between runs.
- The 100 ground-truth grasps per object of the filter are drawn in the fixed order stored in
  `gt_selection.json`. `gtfilter-inputs` prints a warning if the object set differs from the set of
  that file.
- `infer` writes an EMD to `emd_summary.json`: 100 generated against 100 ground-truth grasps,
  averaged over 500 draws, with the distance of SE(3)-DiffusionFields. It is not part of
  `results.json`.
- `gt_filter.json` also holds the success rates per category and per mesh recipe.
- The weights are licensed under CC BY-NC 4.0 on Hugging Face.

## Citation

```bibtex
@article{barad2023graspldm,
  title={GraspLDM: Generative 6-DoF Grasp Synthesis using Latent Diffusion Models},
  author={Barad, Kuldeep R and Orsula, Andrej and Richard, Antoine and Dentler, Jan and Olivares-Mendez, Miguel and Martinez, Carol},
  journal={arXiv preprint arXiv:2312.11243},
  year={2023}
}
```
