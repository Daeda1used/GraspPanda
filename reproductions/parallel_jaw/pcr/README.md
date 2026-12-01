# PCR (Generalizing-Grasp)

[Generalizing 6-DoF Grasp Detection via Domain Prior Knowledge](https://arxiv.org/abs/2404.01727)
(CVPR 2024) · [official implementation](https://github.com/mahaoxiang822/Generalizing-Grasp) at `45fdb5f` · no license file

The method adds a physical-constrained regularization (PCR) to the training of a 6-DoF grasp
detector and refines the predicted grasps at test time with a contact-score joint optimization
(C-SJO). This folder runs the official implementation with the released weights trained with PCR
and the released C-SJO with ground-truth masks on the GraspNet-1Billion test split, RealSense.
`evaluate.py` of the official implementation evaluates one TSDF-fused point cloud per scene
with the top 5 grasps per object.

## Results

<!-- results:start -->

**PCR, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | AP (%) | 66.67 | 65.68 |
| test seen | AP0.8 (%) | 75.67 | 74.84 |
| test seen | AP0.4 (%) | 61.84 | 59.81 |
| test similar | AP (%) | 65.55 | 64.99 |
| test similar | AP0.8 (%) | 74.42 | 74.03 |
| test similar | AP0.4 (%) | 61.47 | 61.86 |
| test novel, 29 scenes (scene 187 excluded) | AP (%) | 35.58 | 35.77 |
| test novel, 29 scenes (scene 187 excluded) | AP0.8 (%) | 43.49 | 41.58 |
| test novel, 29 scenes (scene 187 excluded) | AP0.4 (%) | 19.70 | 21.83 |
| test novel, 30 scenes | AP (%) | — | 34.58 |

**PCR + C-SJO, ground-truth masks, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | AP (%) | 66.69 | 65.16 |
| test seen | AP0.8 (%) | — | 74.23 |
| test seen | AP0.4 (%) | — | 58.92 |
| test similar | AP (%) | 65.50 | 64.49 |
| test similar | AP0.8 (%) | — | 73.52 |
| test similar | AP0.4 (%) | — | 61.18 |
| test novel, 29 scenes (scene 187 excluded) | AP (%) | 36.61 | 35.61 |
| test novel, 29 scenes (scene 187 excluded) | AP0.8 (%) | — | 41.58 |
| test novel, 29 scenes (scene 187 excluded) | AP0.4 (%) | — | 21.72 |
| test novel, 30 scenes | AP (%) | — | 34.42 |

**PCR + C-SJO, SAM3D masks, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | AP (%) | 66.61 | unavailable |
| test similar | AP (%) | 65.37 | unavailable |
| test novel | AP (%) | 36.67 | unavailable |

Requires C-SJO with predicted SAM3D masks, which is not released.

<!-- results:end -->

Reported values: Table 1 of the paper, row "+PCR", Table 2, row "+ C-S (GT Mask)", and
Tables 2 and 3 for C-SJO with SAM3D masks.

## Usage

```bash
bash run.sh check             # resolved paths and missing requirements, writes nothing
bash run.sh all               # code, env, weights, infer, eval, csjo, eval dump_csjo
bash run.sh eval dump_csjo    # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `45fdb5f` and applies [`code.patch`](code.patch). | — |
| `env` | Creates the conda environment `repro-pcr` with Python 3.8, PyTorch 1.13.1 (CUDA 11.7) and MinkowskiEngine 0.5.4 at `02fc608`, and builds the `pointnet2` and `knn` operators of the repository. Requires the `code` stage. | — |
| `weights` | Downloads `log_phy.zip` from Google Drive with `gdown` and verifies the SHA-256 of the archive and of the weights. | — |
| `infer` | Runs `test.py` with the arguments of `command_test.sh` on the 90 fused test scenes. | about 0.3 s per scene |
| `eval [D]` | Runs `evaluate.py` on `out/D`. `D` is `dump_phy` (default) or `dump_csjo`. CPU only. | about 5 min |
| `csjo` | Downloads the contactnet and scorenet weights and runs `optimization.py` with the arguments of `csjo.sh` on `out/dump_phy`. Writes `out/dump_csjo`. | 9.4 h, about 6 min per scene |

Outputs are written to `$GRASPPANDA_REPRO/pcr/`.

| Path | Content |
|---|---|
| `code/`, `weights/` | Patched clone and released weights. |
| `out/dump_phy/` | Predictions of `test.py`, one `result.npy` per scene, about 11 MB. |
| `out/dump_csjo/` | Predictions after C-SJO, one `result.npy` per scene. |
| `out/eval_<dump>.log` | Output of `evaluate.py`: accuracy of each scene and AP, AP0.4 and AP0.8 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). `evaluate.py`
  reads `scenes/`, `models/` and `dex_models/`.
- Fused scenes: `fusion_scenes.zip` (869 MB) from the
  [Google Drive link](https://drive.google.com/file/d/12YODD0ZUu6XTudU1fZBhVtAmIpMZk8xQ/view?usp=sharing)
  of the repository README, SHA-256
  `cedcb719b1223525debbd880abe0d56015c9c9c3938803ceaea47e38c6fcfee1`. Unzip it in the
  GraspNet-1Billion root, which then contains `fusion_scenes/`. The stages read scenes 100 to
  189.
- Environment: `conda` and a CUDA 11 toolkit (`CUDA_HOME`) for the `env` stage. The
  environments of [GraspNet-baseline](../graspnet-baseline/) and
  [Scale-Balanced-Grasp](../scale-balanced-grasp/) are built from `repro-pcr`.
- GPU memory: 1.21 GB during `csjo`.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit that builds MinkowskiEngine and the operators. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architecture of the build. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `3` | Parallel compile jobs of the `env` stage. |
| `EVAL_PROC` | `6` | Processes of the `eval` stage. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Python 3.8, PyTorch 1.13.1 and MinkowskiEngine 0.5.4 (repository README: Python 3.7.9,
  PyTorch 1.8.0 or later). `code.patch` ports the `knn` operator from the THC API to the CUDA
  caching allocator of PyTorch and replaces `torch._six.container_abcs` with `collections.abc`.
- `code.patch` turns the dataset root, the dump folder, the camera and the process count of
  `evaluate.py` into arguments.
- C-SJO runs with ground-truth masks, the released variant.
- C-SJO loss of `optimization.py`: score term with weight 0.1 (paper, Sec. 4.1: 0.01) and a
  distance term with weight 1 (paper, Eq. 15: no distance term).

## Notes

- Protocol of `evaluate.py` (`GraspNetEvalComplete`): one fused point cloud per scene, NMS, top
  5 grasps per object, friction coefficients 0.2 to 1.2, table collision check. The values are
  not comparable with the top-50 AP of graspnetAPI.
- `test.py` runs with `--collision_thresh 0`, as in `command_test.sh` (collision filter off).
- `evaluate.py` averages test novel over 29 scenes and excludes scene 187. The setting with 30
  scenes includes scene 187.
- The repository has no license file.

## Citation

```bibtex
@inproceedings{ma2024generalizing,
  title     = {Generalizing 6-DoF Grasp Detection via Domain Prior Knowledge},
  author    = {Ma, Haoxiang and Shi, Modi and Gao, Boyang and Huang, Di},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}
```
