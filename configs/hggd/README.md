# HGGD

[Efficient Heatmap-Guided 6-DoF Grasp Detection in Cluttered Scenes](https://arxiv.org/abs/2403.18546)
(RA-L 2023) · [official implementation](https://github.com/THU-VCLab/HGGD) at `69580ff` · MIT

HGGD predicts 6-DoF parallel-jaw grasps from an RGB-D image. An encoder-decoder predicts a heatmap
of grasp centers with the in-plane angle, the width and the depth offset at each center. Up to 48
peaks of the heatmap are lifted to 3D, and a ball of scene points is cropped around each. A
PointNet classifies 7 × 7 rotation anchors with a center offset per anchor.

Documentation: [quick start](https://daeda1used.github.io/GraspPanda/methods/hggd/#run-in-five-minutes) ·
[component options](https://daeda1used.github.io/GraspPanda/methods/hggd/#the-slots)

## Results and models

`off` is the output of the model (variant `raw`). `on` is the output after the collision filter
and the grasp NMS of the config (variant `cd`). Released weights are converted with
`tools/convert_checkpoint.py`. Retrained weights are trained with `grasppanda train` and the
config of the row.

### GraspNet-1Billion

AP (%) on the complete test split of GraspNet-1Billion, 90 scenes and 23,040 frames per camera.
Protocol `graspnet1b-sv-v1`.

| Config | Collision filter | Result | Weights | Test seen | Test similar | Test novel | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`hggd_r34w8_g1b-realsense_15e`](hggd_r34w8_g1b-realsense_15e.yaml) | off | Measured | released | 58.36 | 47.95 | 22.08 | [record](records/hggd_r34w8_g1b-realsense_15e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 57.83 | 48.53 | 22.71 | [record](records/hggd_r34w8_g1b-realsense_15e_reproduced_test_raw.json) |
|  | on | Measured | released | 63.72 | 52.91 | 24.16 | [record](records/hggd_r34w8_g1b-realsense_15e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 63.61 | 54.31 | 24.95 | [record](records/hggd_r34w8_g1b-realsense_15e_reproduced_test_cd.json) |
|  | not stated | Reported | — | 59.36 | 51.20 | 22.17 | README of the official implementation, row "In paper" |
|  | not stated | Reported | — | 64.45 | 53.59 | 24.59 | README of the official implementation, row "In repo" |
| [`hggd_r34w8_g1b-kinect_15e`](hggd_r34w8_g1b-kinect_15e.yaml) | off | Measured | released | 56.98 | 43.97 | 18.56 | [record](records/hggd_r34w8_g1b-kinect_15e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 59.08 | 46.05 | 17.13 | [record](records/hggd_r34w8_g1b-kinect_15e_reproduced_test_raw.json) |
|  | on | Measured | released | 60.30 | 46.85 | 19.22 | [record](records/hggd_r34w8_g1b-kinect_15e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 62.77 | 49.45 | 18.28 | [record](records/hggd_r34w8_g1b-kinect_15e_reproduced_test_cd.json) |
|  | not stated | Reported | — | 60.26 | 48.59 | 18.43 | README of the official implementation, row "In paper" |
|  | not stated | Reported | — | 61.17 | 47.02 | 19.37 | README of the official implementation, row "In repo" |

The README of the official implementation does not state the collision-filter setting of its
results.

### GraspClutter6D

AP, AP0.8 and AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435. Protocol `graspclutter6d-sv-v1`. The weights are those of the
GraspNet-1Billion RealSense config.

| Config | Collision filter | Result | Weights | AP | AP0.8 | AP0.4 | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`hggd_r34w8_g1b-realsense-to-gc6d-d435_15e`](hggd_r34w8_g1b-realsense-to-gc6d-d435_15e.yaml) | off | Measured | released | 14.24 | 17.40 | 9.24 | [record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_author-ckpt_test_raw.json) |
|  | off | Measured | retrained | 14.19 | 17.57 | 9.56 | [record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_reproduced_test_raw.json) |
|  | on | Measured | released | 14.56 | 17.75 | 9.38 | [record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_author-ckpt_test_cd.json) |
|  | on | Measured | retrained | 14.18 | 17.56 | 9.37 | [record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_reproduced_test_cd.json) |

The GraspClutter6D paper reports no value for HGGD.

## Weights

The retrained weights are not released. Released weights of the official implementation, in its
[download folder](https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/):

| Camera | File | SHA-256 |
|---|---|---|
| RealSense | `HGGD_realsense_checkpoint` | `b95da06d8723298ad28e4c720c3a6a8af73dfe6f2e8126f43de8845bf62ad6df` |
| Kinect | `HGGD_kinect_checkpoint` | `721d0cccad7cf80a9910bfba95d9aaf164a5117f731cd1a0ba5e21a04e4cad49` |

License: MIT (repository). The weights are trained on GraspNet-1Billion (CC BY-NC-SA 4.0).

```bash
python -m tools.convert_checkpoint HGGD_realsense_checkpoint hggd_realsense.pth \
    --source-format hggd --camera realsense
python -m tools.convert_checkpoint HGGD_kinect_checkpoint hggd_kinect.pth \
    --source-format hggd --camera kinect
```

Run the commands from the root of the repository. They write the GraspPanda checkpoints
`hggd_realsense.pth` and `hggd_kinect.pth`.

## Usage

```bash
grasppanda prepare graspnet1b --view-grasps --camera realsense \
    --config _base_/datasets/graspnet1b_realsense_hggd.yaml
grasppanda train hggd/hggd_r34w8_g1b-realsense_15e
grasppanda test  hggd/hggd_r34w8_g1b-realsense_15e --weights hggd_realsense.pth
grasppanda test  hggd/hggd_r34w8_g1b-kinect_15e --weights hggd_kinect.pth
```

`prepare` builds the per-view grasp labels of the config under `$GRASPPANDA_CACHE`. `test`
evaluates the variants `raw` and `cd` and writes one result record per variant.
`grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e --list` lists the options of each slot.
[Cross-dataset evaluation](https://daeda1used.github.io/GraspPanda/user_guides/cross_dataset/) lists the commands for GraspClutter6D.

## Notes

- The model reads the full image. No input is derived from ground truth.
- The variant `cd` applies `ModelFreeCollisionFilter` to the 25,600 sampled points with a voxel
  size of 0.01 m, followed by `GraspNMS`. The test script of the official implementation
  writes this output.
- The per-view labels use a suppression of 1 cm and 30° (`convert_grasp.py` of the official
  implementation: 2 cm and 60°).
- `--opts data.train.dataset.view_grasps.nms_distance=0.02 data.train.dataset.view_grasps.nms_angle=60.0`
  selects the label settings of `convert_grasp.py`.
- [`projects/hggd_labels`](../../projects/hggd_labels/) holds the results with other label
  settings and with the released label files.
- The training recipe follows `train_graspnet.sh` of the official implementation: 15 epochs,
  batch size 4 with 2 batches per optimizer step, AdamW with learning rate 1e-2.
- Gradient accumulation averages the 2 batches with a value clip of 0.5. The official
  implementation sums them with a clip of 1.
- Train on one GPU. Each process of a multi-GPU run updates its own copy of the rotation anchors.
- Training time: 19 h on one RTX 3090 for RealSense and 11.6 h for Kinect.
- Inference draws random numbers for the sampling of scene points and region points. Each
  retrained row is one training with seed 0. Each measured row is one evaluation with seed 0.
- Camera intrinsics are read from each frame (official implementation: constants per camera).
- Validation during training uses the `val_dev` scenes (official implementation: test scene 100).
- [`tests/integration/test_hggd_parity.py`](../../tests/integration/test_hggd_parity.py) compares
  the output of each stage with the official implementation, with the released weights loaded
  into both.

## Citation

```bibtex
@article{chen2023efficient,
  title   = {Efficient Heatmap-Guided 6-Dof Grasp Detection in Cluttered Scenes},
  author  = {Chen, Siang and Tang, Wei and Xie, Pengwei and Yang, Wenming and Wang, Guijin},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2023}
}
```
