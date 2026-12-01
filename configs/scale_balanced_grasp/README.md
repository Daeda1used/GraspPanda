# Scale-Balanced-Grasp

[Towards Scale Balanced 6-DoF Grasp Detection in Cluttered Scenes](https://openreview.net/pdf?id=tiPHpS4eA4)
(CoRL 2022) · [official implementation](https://github.com/mahaoxiang822/Scale-Balanced-Grasp) at
`995d6f8` · MIT

Scale-Balanced-Grasp extends [GraspNet-baseline](../graspnet_baseline/README.md) for grasps of
small scale. The backbone adds point-transformer layers to PointNet++. Each seed is cropped at 4
radii, and the crop features are fused with a gated residual of the seed feature. The objectness
target requires more than 10 graspable views, and the loss weights grow for rare grasp widths.

Documentation: [quick start](https://daeda1used.github.io/GraspPanda/methods/scale_balanced_grasp/#run-in-five-minutes) ·
[component options](https://daeda1used.github.io/GraspPanda/methods/scale_balanced_grasp/#the-slots)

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
| [`sbg_pointnet2-transformer_g1b-realsense_18e`](sbg_pointnet2-transformer_g1b-realsense_18e.yaml) | off | Reported | — | 58.95 | 52.97 | 22.63 | paper, Table 2, "Ours" |
|  | off | Measured | released | 57.78 | 51.67 | 22.12 | [record](records/sbg_pointnet2-transformer_g1b-realsense_18e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 57.23 | 51.13 | 21.98 | [record](records/sbg_pointnet2-transformer_g1b-realsense_18e_reproduced_test_raw.json) |
|  | on | Reported | — | 63.83 | 58.46 | 24.63 | paper, Table 2, "Ours + CD" |
|  | on | Measured | released | 62.29 | 56.81 | 23.99 | [record](records/sbg_pointnet2-transformer_g1b-realsense_18e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 62.00 | 56.28 | 23.74 | [record](records/sbg_pointnet2-transformer_g1b-realsense_18e_reproduced_test_cd.json) |

### GraspClutter6D

AP, AP0.8 and AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435. Protocol `graspclutter6d-sv-v1`. The weights are those of the
GraspNet-1Billion RealSense config.

| Config | Collision filter | Result | Weights | AP | AP0.8 | AP0.4 | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e`](sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e.yaml) | off | Measured | released | 21.76 | 26.48 | 16.45 | [record](records/sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 21.90 | 26.54 | 16.30 | [record](records/sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e_reproduced_test_raw.json) |
|  | on | Measured | released | 22.69 | 27.59 | 17.00 | [record](records/sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 22.75 | 27.61 | 16.64 | [record](records/sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e_reproduced_test_cd.json) |
|  | not stated | Reported | — | 22.69 | 27.57 | 16.95 | GraspClutter6D paper, Table IX |

Reported values: Table IX of the GraspClutter6D paper
([arXiv 2504.06866](https://arxiv.org/abs/2504.06866) v3). The table states neither the
collision-filter setting nor the weights.

## Weights

The retrained weights are not released. Released weights of the official implementation:

- File: `log_full_model/checkpoint.tar` in the
  [Google Drive folder](https://drive.google.com/drive/folders/1Y2o0uAbhS6-yZhPkKMAAnL0tCpbiJfk0?usp=share_link) of the official implementation. Save it
  as `checkpoint-rs.tar`.
- SHA-256: `ebf63c146a7dfd8ced4543b9b9e5b9506cff320bb4b8157cab0c78b3e6ce5aef`
- License: MIT (`LICENSE` file of the repository). The official implementation derives from
  graspnet-baseline, which has a non-commercial research license.

```bash
python -m tools.convert_checkpoint checkpoint-rs.tar sbg_realsense.pth \
    --source-format scale-balanced-grasp --camera realsense
```

Run the command from the root of the repository. It writes the GraspPanda checkpoint
`sbg_realsense.pth`.

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --tolerance \
    --config scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e
grasppanda prepare graspnet1b --scale-statistic \
    --config scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e
grasppanda train scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e
grasppanda test scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
    --weights sbg_realsense.pth
```

`prepare` builds the label assets of the config under `$GRASPPANDA_CACHE`. `test` evaluates the
variants `raw` and `cd` and writes one result record per variant.
`grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e --list` lists the options of each slot.
[Cross-dataset evaluation](https://daeda1used.github.io/GraspPanda/user_guides/cross_dataset/) lists the commands for GraspClutter6D.

## Notes

- The configs implement the network `GraspNet_MSCQ` of the official implementation with the
  scale-balanced loss. Noisy-clean mixing, object-balanced sampling and ScaleAP are not
  implemented.
- The test pipeline crops the point cloud to the workspace with the segmentation masks of the
  dataset (`gt_assisted: workspace`). On GraspClutter6D the crop is the image rectangle around
  the masks.
- The variant `cd` applies `ModelFreeCollisionFilter` with a voxel size of 0.01 m.
- `prepare --scale-statistic` builds the width histogram of the loss weights from every 8th
  training frame, 3200 frames and 32 bins. Run time: 19 min on one RTX 3090.
- The official implementation reads the histogram from `statistic/scale_distribution.npy`.
  `prepare --scale-statistic --import-legacy --scale-statistic-file <file>` imports this file
  for a config with `scale_statistic.source: legacy_import`.
- Training recipe of the official implementation: 18 epochs, batch size 2, Adam with a one-cycle
  learning rate and a peak of 1e-3.
- Training time: 24.1 h on one RTX 3090.
- Each retrained row is one training with seed 0. Each measured row is one evaluation with seed 0.
- [`tests/integration/test_sbg_parity.py`](../../tests/integration/test_sbg_parity.py) compares
  the output of each stage with the official implementation, with the released weights loaded
  into both.

## Citation

```bibtex
@inproceedings{ma2022scalebalanced,
  title     = {Towards Scale Balanced 6-DoF Grasp Detection in Cluttered Scenes},
  author    = {Ma, Haoxiang and Huang, Di},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2022}
}
```
