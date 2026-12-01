# UISN

[Uncertainty-Aware Suction Grasping for Cluttered Scenes](https://doi.org/10.1109/LRA.2024.3385609)
(RA-L 2024) · [official implementation](https://github.com/rcao-hk/UISN) at `4ad50bf` · Apache-2.0

UISN predicts a suction score for each point of an object instance with a sparse 3D U-Net
(MinkowskiEngine) and estimates the uncertainty of the score from 20 Monte Carlo dropout passes
and a predicted variance. For each instance it keeps the 200 points with the highest
score x (1 - uncertainty). The instance masks come from an unseen-object instance segmentation
network.

This folder runs the official implementation with the released RealSense weights and the released
UOIS-Net masks on the RealSense test split of SuctionNet-1Billion. The predictions are evaluated
with `eval.py` of the implementation, which calls
[suctionnetAPI](https://github.com/graspnet/suctionnetAPI).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Top-50 AP (%) | 37.98 | 37.03 |
| test seen | Top-50 AP0.8 (%) | 9.99 | 9.21 |
| test seen | Top-50 AP0.4 (%) | 49.83 | 49.08 |
| test seen | Top-1 AP (%) | 63.88 | 57.11 |
| test seen | Top-1 AP0.8 (%) | 31.72 | 26.65 |
| test seen | Top-1 AP0.4 (%) | 76.64 | 69.62 |
| test similar | Top-50 AP (%) | 37.83 | 35.32 |
| test similar | Top-50 AP0.8 (%) | 8.89 | 7.29 |
| test similar | Top-50 AP0.4 (%) | 49.35 | 46.72 |
| test similar | Top-1 AP (%) | 48.68 | 46.47 |
| test similar | Top-1 AP0.8 (%) | 16.72 | 16.86 |
| test similar | Top-1 AP0.4 (%) | 60.01 | 57.64 |
| test novel | Top-50 AP (%) | 9.47 | 8.98 |
| test novel | Top-50 AP0.8 (%) | 1.17 | 0.98 |
| test novel | Top-50 AP0.4 (%) | 12.63 | 11.94 |
| test novel | Top-1 AP (%) | 11.83 | 13.24 |
| test novel | Top-1 AP0.8 (%) | 2.76 | 2.08 |
| test novel | Top-1 AP0.4 (%) | 15.47 | 17.88 |

<!-- results:end -->

Reported values: Table I of the paper, row "UOIS-Net+UISN (Ours)", RealSense. Metric and
evaluation protocol: [Notes](#notes).

## Usage

```bash
bash run.sh check          # resolved paths and missing requirements, writes nothing
bash run.sh all            # all stages in order
bash run.sh infer seen     # predictions on one split
bash run.sh eval seen      # evaluation of one split
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-suction` with `../suctionnet-baseline/run.sh env` and builds [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) at `02fc608`. | — |
| `code` | Clones the official implementation at `4ad50bf` and applies [`code.patch`](code.patch). | — |
| `data` | Downloads the dense point clouds of the evaluator with `../suctionnet-baseline/run.sh data` and the instance masks of the test scenes from OneDrive. Verifies the SHA-256 of the mask archive and each extracted file. | — |
| `weights` | Verifies the SHA-256 and the stored epoch of `realsense.tar` and links it as `checkpoint_40.tar`, the name that `inference.py` loads. | — |
| `infer [split]` | Writes the predictions of one split. Default: all three splits in sequence. Scenes with 256 prediction files are skipped. | 15.6-22.8 h per split |
| `eval [split]` | Runs `eval.py` on one split with `EVAL_PROC` CPU processes. Default: all three splits. | 0.23-0.26 h per split with 15 processes |

Splits are named `seen`, `similar` and `novel`, or `test_seen`, `test_similar` and `test_novel`.
A split has 7680 views. Inference takes 7.2-11.6 s per view.

Outputs under `$GRASPPANDA_REPRO/uisn/`:

| Path | Content |
|---|---|
| `code/` | Clone of the official implementation |
| `weights/log/v1.0/realsense/` | `realsense.tar` and the link `checkpoint_40.tar` |
| `out/experiment/v1.0_<SEG>/test_<split>/` | Predictions in the layout of suctionnetAPI |
| `out/experiment/v1.0_<SEG>/ap_test_<split>_realsense.npy` | Evaluation result of a split, written by `eval.py` |
| `out/eval_v1.0_<SEG>.log` | Evaluation log of `all` |

suctionnetAPI prints AP as a fraction of 1. The tables list AP in percent.

### Requirements

Dataset folder `$GRASPPANDA_DATA/suctionnet1b/`:

| Path | Content | Source |
|---|---|---|
| `scenes/scene_0100` to `scenes/scene_0189` | Test scenes of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `models/` | Object models of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `dense_point_clouds/` | Dense object point clouds of the evaluator | `data` stage |
| `uois_mask/` | UOIS-Net instance masks, 46080 images of both cameras, from a 327 MB archive | `data` stage |
| `uoais_mask/` | UOAIS instance masks, from a 341 MB archive. With `SEG=uoais` only. | `data` stage |
| `archives/` | Downloaded archives | `data` stage |

`scenes/` and `models/` can be symbolic links to an existing copy of GraspNet-1Billion.

- Environment: the conda environment `repro-suction`, shared with the SuctionNet-1Billion
  baseline, and MinkowskiEngine, which the `env` stage builds from source. The build requires a
  CUDA 11 toolkit in `CUDA_HOME` and GCC 11 or older.
- Disk: weights 0.18 GB. Masks 0.33 GB and their archive 0.33 GB. Predictions about 1.1 GB.
- GPU memory: about 1.2 GB.

The script does not download the released weights. Manual steps for `realsense.tar` (176 MB):

1. Download `realsense.tar` in a browser from the
   [OneDrive folder](https://mycuhk-my.sharepoint.com/:f:/g/personal/1155187973_link_cuhk_edu_hk/Eitk9iMOUABMqEonSZ4hvlUBhJCnLrYup9ScMobDjo2ggA?e=l79XYJ)
   that the repository README links as "Pre-trained Models".
2. Save it as `$GRASPPANDA_REPRO/uisn/weights/log/v1.0/realsense/realsense.tar`.
   `bash run.sh check` prints the resolved path, and `bash run.sh weights` creates the folder.
3. Run `bash run.sh weights`.

If a download of the `data` stage fails, download the file in a browser, save it in the folder
below and run `bash run.sh data` again. If the SHA-256 check of a saved file fails, delete the
file and run the stage again.

| File | Link | Folder |
|---|---|---|
| `uois_mask.zip`, `uoais_mask.zip` | Mask links of the [repository README](https://github.com/rcao-hk/UISN) | `$GRASPPANDA_DATA/suctionnet1b/archives/` |
| `dense_point_clouds.zip` | "dense point clouds (for evaluation)" on the [SuctionNet-1Billion page](https://graspnet.net/suction) | `$GRASPPANDA_DATA/suctionnet1b/archives/` |

Build of MinkowskiEngine:

| Case | Command |
|---|---|
| `CUDA_HOME` of the shell names another CUDA version | `CUDA_HOME=/usr/local/cuda-11.8 bash run.sh env` |
| Default compiler newer than GCC 11 | Install `gcc-11` and `g++-11`, then `CC=gcc-11 CXX=g++-11 bash run.sh env` |
| Build runs out of memory | Lower `MAX_JOBS`, for example `MAX_JOBS=4 bash run.sh env` |
| Rebuild for another GPU | `conda run -n repro-suction pip uninstall -y MinkowskiEngine`, then `bash run.sh env` |

### Options

| Variable | Default | Description |
|---|---|---|
| `SEG` | `uois` | Instance masks: `uois` (UOIS-Net) or `uoais` (UOAIS). The recorded results use `uois`. |
| `EPOCH` | `40` | Epoch in the name of the checkpoint `checkpoint_<EPOCH>.tar` that `inference.py` loads. |
| `EVAL_PROC` | `6` | CPU processes of the evaluation. |
| `OMP_NUM_THREADS` | `2` | CPU threads of an inference process. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit for the build of MinkowskiEngine. The recorded results use CUDA 11.8. |
| `CC`, `CXX` | system compiler | C and C++ compiler for the build. |
| `MAX_JOBS` | `8` | Parallel compile jobs. |
| `TORCH_CUDA_ARCH_LIST` | compute capability of the visible GPU | Target architecture of the build, 8.6 for an RTX 3090. |

Variables common to all reproductions, including `GRASPPANDA_DATA`, `GRASPPANDA_REPRO` and
`CUDA_VISIBLE_DEVICES`: [Environment variables](../../README.md#environment-variables).

## Differences from the paper

- Normals: `code.patch` computes the normals of the sampled points during inference with the
  parameters of `dataset/generate_normal_data.py` (radius 1.5 cm, float16). Repository: normal maps
  precomputed by that script, about 40 GB for the test split.
- Checkpoint: the released `realsense.tar`, linked as `checkpoint_40.tar`. The file stores
  `'epoch': 41`, the value that `train.py` writes into `checkpoint_40.tar`. `scripts/eval_*.sh` of
  the repository pass `--epoch 50`. Paper: 40 training epochs for the RealSense model.
- Software: PyTorch 1.13.1 with CUDA 11.7, MinkowskiEngine at `02fc608` built with CUDA 11.8,
  Open3D 0.17.0. Repository README: PyTorch 1.13.0 with CUDA 11.6 as tested versions,
  PyTorch 1.13.1 with CUDA 11.6 in the install command.
- `code.patch` moves the features to the GPU before `ME.utils.sparse_quantize`. Repository:
  features on the CPU. The quantized values are identical.
- `code.patch` makes `inference.py` skip a scene whose 256 prediction files exist.

## Notes

- A suction grasp counts as a success when the product of its seal score and its wrench score
  reaches a threshold. AP is the precision of the top-k suction grasps of a view, averaged over
  k = 1 to 50 (top-50) or taken at k = 1 (top-1), over the thresholds 0.2, 0.4, 0.6 and 0.8, and
  over the views of a split. AP0.8 and AP0.4 use one threshold.
- suctionnetAPI applies non-maximum suppression (2 cm, 181 degrees) to the suction grasps of a view
  and keeps the 10 highest-scoring grasps of each object. A grasp that collides with the object
  models or the table counts as a failure.
- The evaluation uses the dense object point clouds released for suctionnetAPI
  (`dense_point_clouds.zip` on the SuctionNet-1Billion page).
- Inference uses 20 Monte Carlo dropout passes and random point sampling. `inference.py` sets
  seed 0, and results vary between runs with the same seed.
- `inference.py` takes the object instances from the UOIS-Net masks and crops each view with the
  ground-truth label image (object bounding box plus 2 cm).
- Table I of the paper lists two values per cell. The Reported column holds the second value, the
  RealSense result.

## Citation

```bibtex
@article{USIN_grasp,
  author={Cao, Rui and Yang, Biqi and Li, Yichuan and Fu, Chi-Wing and Heng, Pheng-Ann and Liu, Yun-Hui},
  journal={IEEE Robotics and Automation Letters},
  title={Uncertainty-Aware Suction Grasping for Cluttered Scenes},
  year={2024},
  volume={9},
  number={6},
  pages={4934-4941},
  doi={10.1109/LRA.2024.3385609}
}
```
