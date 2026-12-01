# EconomicGrasp

[An Economic Framework for 6-DoF Grasp Detection](https://arxiv.org/abs/2407.08366) (ECCV 2024) ·
[official implementation](https://github.com/iSEE-Laboratory/EconomicGrasp) at `7361bb6` · MIT

EconomicGrasp predicts 6-DoF parallel-jaw grasps from the point cloud of a depth image with a
sparse U-Net encoder, seed points sampled by graspness and 300 template views. The dense grasp
labels are reduced once per scene to one grasp per point and view, and each seed is supervised with
one grasp. The points of a cylinder crop interact through attention. The head classifies angle,
depth and score and regresses the width.

Documentation: [quick start](https://daeda1used.github.io/GraspPanda/methods/economicgrasp/#run-in-five-minutes) ·
[component options](https://daeda1used.github.io/GraspPanda/methods/economicgrasp/#the-slots)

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
| [`economicgrasp_sunet14_g1b-realsense_10e`](economicgrasp_sunet14_g1b-realsense_10e.yaml) | off | Reported | — | 68.21 | 61.19 | 25.48 | README of the official implementation |
|  | off | Measured | released | 69.28 | 61.50 | 25.17 | [record](records/economicgrasp_sunet14_g1b-realsense_10e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 69.34 | 61.41 | 26.21 | [record](records/economicgrasp_sunet14_g1b-realsense_10e_reproduced_test_raw.json) |
|  | on | Measured | released | 70.83 | 62.56 | 25.80 | [record](records/economicgrasp_sunet14_g1b-realsense_10e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 71.05 | 62.54 | 26.81 | [record](records/economicgrasp_sunet14_g1b-realsense_10e_reproduced_test_cd.json) |
| [`economicgrasp_sunet14_g1b-kinect_10e`](economicgrasp_sunet14_g1b-kinect_10e.yaml) | off | Reported | — | 62.59 | 51.73 | 19.54 | README of the official implementation |
|  | off | Measured | released | 63.71 | 52.28 | 19.73 | [record](records/economicgrasp_sunet14_g1b-kinect_10e_author-ckpt_test_raw.json) |
|  | on | Measured | released | 65.47 | 53.64 | 20.36 | [record](records/economicgrasp_sunet14_g1b-kinect_10e_author-ckpt_test_cd.json) |

The README of the official implementation does not state the collision-filter setting of its
results. Its test command runs without the collision filter, and the values are listed under
`off`.

### GraspClutter6D

AP, AP0.8 and AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435. Protocol `graspclutter6d-sv-v1`. The weights are those of the
GraspNet-1Billion RealSense config.

| Config | Collision filter | Result | Weights | AP | AP0.8 | AP0.4 | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e`](economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e.yaml) | off | Measured | released | 21.69 | 26.64 | 15.79 | [record](records/economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 23.24 | 28.58 | 17.04 | [record](records/economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test_raw.json) |
|  | on | Measured | released | 22.25 | 27.30 | 16.06 | [record](records/economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 23.72 | 29.16 | 17.20 | [record](records/economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test_cd.json) |
|  | not stated | Reported | — | 21.67 | 26.62 | 15.90 | GraspClutter6D paper, Table IX |

Reported values: Table IX of the GraspClutter6D paper
([arXiv 2504.06866](https://arxiv.org/abs/2504.06866) v3). The table states neither the
collision-filter setting nor the weights.

### Repeated training

AP (%) on GraspNet-1Billion of 3 trainings of `economicgrasp_sunet14_g1b-realsense_10e` with
seed 0. Training 1 is the retrained row of the first table.

| Training | Collision filter | Test seen | Test similar | Test novel | Record |
|:---:|:---:|---:|---:|---:|---|
| 1 | off | 69.34 | 61.41 | 26.21 | [record](records/economicgrasp_sunet14_g1b-realsense_10e_reproduced_test_raw.json) |
| 1 | on | 71.05 | 62.54 | 26.81 | [record](records/economicgrasp_sunet14_g1b-realsense_10e_reproduced_test_cd.json) |
| 2 | off | 69.01 | 60.02 | 25.09 | [record](repeats/economicgrasp_sunet14_g1b-realsense_10e_run2_test_raw.json) |
| 2 | on | 70.65 | 61.10 | 25.74 | [record](repeats/economicgrasp_sunet14_g1b-realsense_10e_run2_test_cd.json) |
| 3 | off | 68.84 | 61.59 | 25.70 | [record](repeats/economicgrasp_sunet14_g1b-realsense_10e_run3_test_raw.json) |
| 3 | on | 70.53 | 62.85 | 26.38 | [record](repeats/economicgrasp_sunet14_g1b-realsense_10e_run3_test_cd.json) |

Configs without a recorded result:

- [`economicgrasp_sunet14_g1b-kinect-to-gc6d-d435_10e`](economicgrasp_sunet14_g1b-kinect-to-gc6d-d435_10e.yaml):
  the GraspNet-1Billion Kinect weights on GraspClutter6D, RealSense D435.
- [`economicgrasp_sunet14_gc6d-d435_10e`](economicgrasp_sunet14_gc6d-d435_10e.yaml): training and
  evaluation on GraspClutter6D, RealSense D435.

## Weights

The retrained weights are not released. Released weights of the official implementation, release
`v1`:

| Camera | File | SHA-256 |
|---|---|---|
| RealSense | [`economicgrasp_realsense.tar`](https://github.com/iSEE-Laboratory/EconomicGrasp/releases/download/v1/economicgrasp_realsense.tar) | `33c99bf43d599bd259c53c090badd83771ca34b8bebdb4a27a9a45a80df32223` |
| Kinect | [`economicgrasp_kinect.tar`](https://github.com/iSEE-Laboratory/EconomicGrasp/releases/download/v1/economicgrasp_kinect.tar) | `a47b717ad41870e9b34e85b1487de2a3f0f134ddc1a71a98a1b55bca7fc5804a` |

License: MIT (repository). The weights are trained on GraspNet-1Billion (CC BY-NC-SA 4.0).

```bash
python -m tools.convert_checkpoint economicgrasp_realsense.tar economicgrasp_realsense.pth \
    --source-format economicgrasp --camera realsense
python -m tools.convert_checkpoint economicgrasp_kinect.tar economicgrasp_kinect.pth \
    --source-format economicgrasp --camera kinect
```

Run the commands from the root of the repository. They write the GraspPanda checkpoints
`economicgrasp_realsense.pth` and `economicgrasp_kinect.pth`.

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --graspness --camera realsense
grasppanda prepare graspnet1b --compact-labels \
    --config economicgrasp/economicgrasp_sunet14_g1b-realsense_10e
grasppanda train economicgrasp/economicgrasp_sunet14_g1b-realsense_10e
grasppanda test  economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
    --weights economicgrasp_realsense.pth
```

`prepare` builds the label assets of the config under `$GRASPPANDA_CACHE`. `test` evaluates the
variants `raw` and `cd` and writes one result record per variant.
`grasppanda compose economicgrasp/economicgrasp_sunet14_g1b-realsense_10e --list` lists the options of each slot.
[Cross-dataset evaluation](https://daeda1used.github.io/GraspPanda/user_guides/cross_dataset/) lists the commands for GraspClutter6D.

## Notes

- The test pipeline crops the point cloud to the workspace with the segmentation masks of the
  dataset (`gt_assisted: workspace`). On GraspClutter6D the crop is the image rectangle around
  the masks.
- The variant `cd` applies `ModelFreeCollisionFilter` with a voxel size of 0.005 m, the value of
  the test script of the official implementation.
- The compact labels are one asset of 1.2 GB for both cameras.
- Training recipe of the official implementation: 10 epochs, batch size 4, Adam with learning rate
  1e-3 and a cosine schedule per epoch. The default of its `train.py` is 20 epochs
  (`_base_/schedules/economicgrasp_20e.yaml`).
- Training time: 17.0 h on one RTX 3090.
- Each retrained row is one training with seed 0. Each measured row is one evaluation with seed 0.
- A frame with fewer graspable points than seeds returns fewer grasps. The official implementation
  repeats seeds.
- [`tests/integration/test_economicgrasp_parity.py`](../../tests/integration/test_economicgrasp_parity.py)
  compares the output of each stage with the official implementation, with the released Kinect
  weights loaded into both.

## Citation

```bibtex
@inproceedings{wu2024economic,
  title     = {An Economic Framework for 6-DoF Grasp Detection},
  author    = {Wu, Xiao-Ming and Cai, Jia-Feng and Jiang, Jian-Jian and Zheng, Dian and
               Wei, Yi-Lin and Zheng, Wei-Shi},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024}
}
```
