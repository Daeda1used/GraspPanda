# FineGrasp

[FineGrasp: Towards Robust Grasping for Delicate Objects](https://arxiv.org/abs/2507.05978)
(arXiv 2025) · [official implementation](https://github.com/HorizonRobotics/robo_orchard_lab) at
`221ec0e`, folder `projects/finegrasp_graspnet1b` · Apache-2.0

FineGrasp extends [EconomicGrasp](../economicgrasp/README.md) with three changes. Graspness is
normalized within each object. Each seed is cropped at 4 radii, and the crop features are fused by
attention. The encoder reads the coordinates and the surface normal of each point. The configs use
the EconomicGrasp detector with the grouper `MultiScaleGroup`, the label option
`graspness.normalization: instance` and the transforms `DepthNormals` and `CoordinateFeatures`.

Documentation: [quick start](https://daeda1used.github.io/GraspPanda/methods/finegrasp/#run-in-five-minutes) ·
[component options](https://daeda1used.github.io/GraspPanda/methods/finegrasp/#the-slots)

## Results and models

`off` is the output of the model (variant `raw`). `on` is the output after the collision
filter of the config (variant `cd`). Released weights are converted with
`tools/convert_checkpoint.py`. Retrained weights are trained with `grasppanda train` and the
config of the row.

### GraspNet-1Billion

AP (%) on the complete test split of GraspNet-1Billion, 90 scenes and 23,040 frames per camera.
Protocol `graspnet1b-sv-v1`.

| Config | Collision filter | Result | Weights | Test seen | Test similar | Test novel | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`finegrasp_sunet14_g1b-realsense_10e`](finegrasp_sunet14_g1b-realsense_10e.yaml) | off | Reported | — | 71.67 | 62.83 | 27.40 | paper, Table I, "FineGrasp" |
|  | off | Measured | released | 71.56 | 62.80 | 27.42 | [record](records/finegrasp_sunet14_g1b-realsense_10e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 69.77 | 59.72 | 25.77 | [record](records/finegrasp_sunet14_g1b-realsense_10e_reproduced_test_raw.json) |
|  | on | Reported | — | 73.71 | 64.56 | 28.14 | paper, Table I, "FineGrasp + CD" |
|  | on | Measured | released | 73.69 | 64.62 | 28.18 | [record](records/finegrasp_sunet14_g1b-realsense_10e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 72.43 | 61.87 | 26.94 | [record](records/finegrasp_sunet14_g1b-realsense_10e_reproduced_test_cd.json) |

### GraspClutter6D

AP, AP0.8 and AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435. Protocol `graspclutter6d-sv-v1`. The weights are those of the
GraspNet-1Billion RealSense config.

| Config | Collision filter | Result | Weights | AP | AP0.8 | AP0.4 | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e`](finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e.yaml) | off | Measured | released | 12.56 | 15.47 | 9.01 | [record](records/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 16.12 | 19.78 | 11.53 | [record](records/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test_raw.json) |
|  | on | Measured | released | 13.14 | 16.20 | 9.19 | [record](records/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 17.00 | 20.85 | 11.86 | [record](records/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test_cd.json) |

The GraspClutter6D paper reports no value for FineGrasp.

### GraspClutter6D with a depth offset

The same evaluation with `--opts data.test.dataset.transforms.2.median_depth=0.42`. The option
shifts the depth coordinate of the input features of a frame to a median of 0.42 m. The points and
the predicted grasps keep their coordinates.

| Weights | Collision filter | AP | AP0.8 | AP0.4 | Record |
|---|:---:|---:|---:|---:|---|
| released | off | 24.39 | 29.95 | 17.40 | [record](variants/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_median-depth-0.42_test_raw.json) |
| released | on | 25.02 | 30.75 | 17.60 | [record](variants/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_median-depth-0.42_test_cd.json) |
| retrained | off | 23.90 | 29.13 | 17.62 | [record](variants/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_median-depth-0.42_test_raw.json) |
| retrained | on | 25.18 | 30.73 | 18.17 | [record](variants/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_median-depth-0.42_test_cd.json) |

The median depth of a point cloud is 0.34 to 0.46 m in the training frames of GraspNet-1Billion and
0.51 to 1.61 m in the test frames of GraspClutter6D.

## Weights

The retrained weights are not released. Released weights of the official implementation:

- File: [`finegrasp_pipeline/model.safetensors`](https://huggingface.co/HorizonRobotics/FineGrasp/blob/main/finegrasp_pipeline/model.safetensors) on Hugging Face
- SHA-256: `30c1f335567dcd726c11fb60249da65e26cc92c2f82928a4e4123ac235b38f79`
- License: Apache-2.0 (model card). The weights are trained on GraspNet-1Billion
  (CC BY-NC-SA 4.0).

```bash
python -m tools.convert_checkpoint finegrasp_pipeline/model.safetensors \
    finegrasp_realsense.pth --source-format finegrasp --camera realsense
```

Run the command from the root of the repository. It writes the GraspPanda checkpoint
`finegrasp_realsense.pth`.

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --graspness --camera realsense \
    --config finegrasp/finegrasp_sunet14_g1b-realsense_10e
grasppanda prepare graspnet1b --compact-labels \
    --config finegrasp/finegrasp_sunet14_g1b-realsense_10e
grasppanda train finegrasp/finegrasp_sunet14_g1b-realsense_10e
grasppanda test  finegrasp/finegrasp_sunet14_g1b-realsense_10e --weights finegrasp_realsense.pth
```

`prepare` builds the label assets of the config under `$GRASPPANDA_CACHE`. `test` evaluates the
variants `raw` and `cd` and writes one result record per variant.
`grasppanda compose finegrasp/finegrasp_sunet14_g1b-realsense_10e --list` lists the options of each slot.
[Cross-dataset evaluation](https://daeda1used.github.io/GraspPanda/user_guides/cross_dataset/) lists the commands for GraspClutter6D.

The config trains one process with a batch size of 32, which requires a GPU with 48 GB. A frame
takes about 1.5 GB of GPU memory. The commands below keep 32 frames per optimizer step on GPUs
with 24 GB:

```bash
# 8 GPUs, the setting of the paper
torchrun --nproc_per_node=8 -m grasppanda.cli.main train finegrasp/finegrasp_sunet14_g1b-realsense_10e \
    --opts data.train.batch_size=4
# 4 GPUs
torchrun --nproc_per_node=4 -m grasppanda.cli.main train finegrasp/finegrasp_sunet14_g1b-realsense_10e \
    --opts data.train.batch_size=4 train.accumulate=2
# 1 GPU
grasppanda train finegrasp/finegrasp_sunet14_g1b-realsense_10e \
    --opts data.train.batch_size=4 train.accumulate=8
```

## Notes

- The test pipeline crops the point cloud to the workspace with the segmentation masks of the
  dataset (`gt_assisted: workspace`). On GraspClutter6D the crop is the image rectangle around
  the masks.
- The variant `cd` applies `ModelFreeCollisionFilter` with a voxel size of 0.01 m.
- The normal images of the training set of the paper are not released. `DepthNormals` computes
  the normals from the depth image with equation 5 of the paper, oriented towards the camera and
  encoded as an 8-bit image.
- The graspness labels of the paper are not released. `prepare --graspness` with the config
  generates graspness labels with instance normalization.
- The compact labels are the asset of EconomicGrasp.
- The retrained rows use the command for 4 GPUs: 10 epochs, seed 0, batch norm over 4 frames.
- Training time: 5.1 h on 4 RTX 3090.
- Each retrained row is one training with seed 0. Each measured row is one evaluation with seed 0.
- [`tests/integration/test_finegrasp_parity.py`](../../tests/integration/test_finegrasp_parity.py)
  compares the output of each stage with release 0.4.0 of `robo_orchard_lab`, with the released
  weights loaded into both.

## Citation

```bibtex
@misc{du2025finegrasp,
  title         = {FineGrasp: Towards Robust Grasping for Delicate Objects},
  author        = {Du, Yun and Zhao, Mengao and Lin, Tianwei and Jin, Yiwei and
                   Huang, Chaodong and Su, Zhizhong},
  year          = {2025},
  eprint        = {2507.05978},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
