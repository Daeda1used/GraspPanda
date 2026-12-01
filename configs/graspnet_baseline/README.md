# GraspNet-baseline

[GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping](https://openaccess.thecvf.com/content_CVPR_2020/html/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.html)
(CVPR 2020) · [official implementation](https://github.com/graspnet/graspnet-baseline) at `fb2f089` ·
non-commercial research license

GraspNet-baseline predicts 6-DoF parallel-jaw grasps from the point cloud of a depth image. A
PointNet++ encoder keeps 1024 seed points, and one head predicts objectness and the scores of 300
approach views per seed. The scene points are cropped in a cylinder at 4 depths along the selected
view, and two networks predict score, in-plane angle class, width and grasp tolerance per depth.

Documentation: [quick start](https://daeda1used.github.io/GraspPanda/methods/graspnet_baseline/#run-in-five-minutes) ·
[component options](https://daeda1used.github.io/GraspPanda/methods/graspnet_baseline/#the-slots)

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
| [`graspnet-baseline_pointnet2_g1b-realsense_18e`](graspnet-baseline_pointnet2_g1b-realsense_18e.yaml) | off | Measured | released | 32.63 | 27.48 | 10.42 | [record](records/graspnet-baseline_pointnet2_g1b-realsense_18e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 31.76 | 26.18 | 10.19 | [record](records/graspnet-baseline_pointnet2_g1b-realsense_18e_reproduced_test_raw.json) |
|  | on | Reported | — | 47.47 | 42.27 | 16.61 | README of the official implementation, row "In repo" |
|  | on | Measured | released | 47.90 | 42.70 | 16.97 | [record](records/graspnet-baseline_pointnet2_g1b-realsense_18e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 46.81 | 41.90 | 16.74 | [record](records/graspnet-baseline_pointnet2_g1b-realsense_18e_reproduced_test_cd.json) |
|  | not stated | Reported | — | 27.56 | 26.11 | 10.55 | README of the official implementation, row "In paper" |

### GraspClutter6D

AP, AP0.8 and AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435. Protocol `graspclutter6d-sv-v1`. The weights are those of the
GraspNet-1Billion RealSense config.

| Config | Collision filter | Result | Weights | AP | AP0.8 | AP0.4 | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e`](graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e.yaml) | off | Measured | released | 8.70 | 10.35 | 6.97 | [record](records/graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 7.44 | 8.87 | 5.99 | [record](records/graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e_reproduced_test_raw.json) |
|  | on | Measured | released | 17.14 | 20.60 | 12.87 | [record](records/graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 14.09 | 16.90 | 10.73 | [record](records/graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e_reproduced_test_cd.json) |
|  | not stated | Reported | — | 17.95 | 21.54 | 13.53 | GraspClutter6D paper, Table IX |

Reported values: Table IX of the GraspClutter6D paper
([arXiv 2504.06866](https://arxiv.org/abs/2504.06866) v3). The table states neither the
collision-filter setting nor the weights.

## Weights

The retrained weights are not released. Released weights of the official implementation:

- File: [`checkpoint-rs.tar`](https://drive.google.com/file/d/1hd0G8LN6tRpi4742XOTEisbTXNZ-1jmk/view?usp=sharing) on Google Drive
- SHA-256: `60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868`
- License: GraspNet-Baseline Software License Agreement, non-commercial research use only

```bash
python -m tools.convert_checkpoint checkpoint-rs.tar baseline_realsense.pth \
    --source-format graspnet-baseline --camera realsense
```

Run the command from the root of the repository. It writes the GraspPanda checkpoint
`baseline_realsense.pth`.

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --tolerance \
    --config graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e
grasppanda train graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e
grasppanda test graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
    --weights baseline_realsense.pth
```

`prepare` builds the label assets of the config under `$GRASPPANDA_CACHE`. `test` evaluates the
variants `raw` and `cd` and writes one result record per variant.
`grasppanda compose graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e --list` lists the options of each slot.
[Cross-dataset evaluation](https://daeda1used.github.io/GraspPanda/user_guides/cross_dataset/) lists the commands for GraspClutter6D.

## Notes

- The test pipeline samples 20,000 points and crops the point cloud to the workspace with the
  segmentation masks of the dataset (`gt_assisted: workspace`). On GraspClutter6D the crop is the
  image rectangle around the masks.
- The variant `cd` applies `ModelFreeCollisionFilter` with a voxel size of 0.01 m. The test script
  of the official implementation applies this filter by default.
- Training recipe of the official implementation: 18 epochs, batch size 2, Adam with learning rate
  1e-3, multiplied by 0.1 before epochs 8, 12 and 16.
- Training time: 18.8 h on one RTX 3090.
- Each retrained row is one training with seed 0. Each measured row is one evaluation with seed 0.
- A loss is the mean over the supervised entries. The official implementation divides the sum by
  the count plus 1e-6.
- Validation during training uses the `val_dev` scenes (official implementation: `test_seen`).
- [`tests/integration/test_baseline_parity.py`](../../tests/integration/test_baseline_parity.py)
  compares the output of each stage with the official implementation, with the released weights
  loaded into both.

## Citation

```bibtex
@inproceedings{fang2020graspnet,
  title     = {GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping},
  author    = {Fang, Hao-Shu and Wang, Chenxi and Gou, Minghao and Lu, Cewu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020}
}
```
