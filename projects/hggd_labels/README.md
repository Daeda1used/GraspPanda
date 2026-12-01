# HGGD labels

Support level: `experimental`.

HGGD trains on per-view grasp labels: the annotated grasps of GraspNet-1Billion projected to
each camera view and thinned by a suppression in distance and rotation angle. This project
retrains [`hggd_r34w8_g1b-realsense_15e`](../../configs/hggd/hggd_r34w8_g1b-realsense_15e.yaml)
on each label set below with the model, recipe and evaluator of the config, and evaluates
each training on the complete test split of GraspNet-1Billion.

| Label set | Source | Suppression | Labels a frame |
|---|---|---|---|
| `converter` | Generated with the suppression of `convert_grasp.py` of the official implementation | 2 cm, 60° | 131 |
| config default | Generated with the suppression of the config | 1 cm, 30° | 419 |
| `unsuppressed` | Generated without suppression | none | 4,611 |
| released label files | Label files of the official implementation, imported | — | 482 |

Labels a frame: mean over 160 frames of the `val_dev` scenes, RealSense
([`label_fit.json`](../../configs/hggd/diagnostics/label_fit.json),
[`label_fit_released.json`](../../configs/hggd/diagnostics/label_fit_released.json)).

## Results

**Collision filter off**, **On**: the output of the model (variant `raw`), and the output after
the collision filter and the grasp NMS of the config (variant `cd`). Each training runs the
recipe of the config for 15 epochs. The rows with released weights use the weights of the
official implementation, which does not state their training labels.

### GraspNet-1Billion, RealSense

AP (%) on test seen / test similar / test novel, 23,040 frames.

| Labels | Weights | Training seed | Collision filter off | On |
|---|---|---|---|---|
| `converter` | retrained | 0 | 48.01 / 41.42 / 18.88 | 55.30 / 48.60 / 21.70 |
| config default | retrained | 0 | 57.83 / 48.53 / 22.71 | 63.61 / 54.31 / 24.95 |
| `unsuppressed` | retrained | 0 | 62.40 / 49.54 / 21.55 | 67.14 / 54.01 / 23.72 |
| released label files | retrained | 123 | 57.54 / 47.84 / 22.00 | 63.03 / 52.21 / 24.14 |
| not stated | released | — | 58.36 / 47.95 / 22.08 | 63.72 / 52.91 / 24.16 |

### GraspNet-1Billion, Kinect

AP (%) on test seen / test similar / test novel, 23,040 frames. Config
[`hggd_r34w8_g1b-kinect_15e`](../../configs/hggd/hggd_r34w8_g1b-kinect_15e.yaml).

| Labels | Weights | Training seed | Collision filter off | On |
|---|---|---|---|---|
| `converter` | retrained | 0 | 49.73 / 40.52 / 17.41 | 54.46 / 44.57 / 18.83 |
| config default | retrained | 0 | 59.08 / 46.05 / 17.13 | 62.77 / 49.45 / 18.28 |
| not stated | released | — | 56.98 / 43.97 / 18.56 | 60.30 / 46.85 / 19.22 |

### GraspClutter6D

AP / AP0.8 / AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435, with the weights of the GraspNet-1Billion RealSense rows.

| Labels | Weights | Training seed | Collision filter off | On |
|---|---|---|---|---|
| `converter` | retrained | 0 | 12.95 / 16.00 / 8.16 | 14.49 / 17.88 / 8.95 |
| config default | retrained | 0 | 14.19 / 17.57 / 9.56 | 14.18 / 17.56 / 9.37 |
| not stated | released | — | 14.24 / 17.40 / 9.24 | 14.56 / 17.75 / 9.38 |

### Label statistics

Per-view labels of 160 frames of the `val_dev` scenes, RealSense, from
`python -m tools.hggd_label_compare`. Records:
[RealSense](../../configs/hggd/diagnostics/released_labels.json),
[Kinect](../../configs/hggd/diagnostics/released_labels_kinect.json). Each label is matched
to the annotated grasp of the same object with the same angles whose closing line passes
through the center of the label. Annotated points are the centers of the annotated grasps,
stored centers those of the labels.

| | Released label files | `converter` | Config default |
|---|---|---|---|
| Labels a frame, training split | 457 | 127 | 410 |
| Width of the annotated grasps | 4.0 to 10.0 cm | 3.0 to 15.0 cm | 3.0 to 15.0 cm |
| Labels whose stored width is the annotated width | 21 % | 100 % | 100 % |
| Distance of the nearest two labels rotated by less than 60°, annotated points | 1.00 cm | 0 | 0 |
| Distance of the nearest two labels rotated by less than 60°, stored centers | 0.05 mm | 2.00 cm | 0.01 mm |
| Distance of the nearest two labels rotated by less than 30°, stored centers | 0.05 mm | 2.00 cm | 1.00 cm |
| Grasps in common with the released label files, a frame | — | 23 | 50 |
| Grasps in common with the same label set generated with another seed, a frame | — | 15 | 62 |

### Training loss on each label set

Loss of `HGGD.loss` on the same 160 frames with the weights frozen and batch normalization on its
running statistics ([record](../../configs/hggd/diagnostics/label_fit_released.json)), from
`python -m tools.hggd_label_fit`. Positives: entries of the angle loss that are positive.

| Labels | Positives a frame | Loss, released weights | Loss, retrained on config default |
|---|---|---|---|
| `converter` | 7 | 4.15 | 3.29 |
| config default | 66 | 1.85 | 1.54 |
| released label files | 96 | 1.46 | 1.67 |

## Usage

Generated label sets, RealSense:

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --view-grasps --camera realsense \
    --config hggd/hggd_r34w8_g1b-realsense_15e \
    --opts data.train.dataset.view_grasps.nms_distance=0.02 \
           data.train.dataset.view_grasps.nms_angle=60.0
grasppanda prepare graspnet1b --view-grasps --camera realsense \
    --config hggd/hggd_r34w8_g1b-realsense_15e \
    --opts data.train.dataset.view_grasps.nms_distance=1.0e-06 \
           data.train.dataset.view_grasps.nms_angle=0.001
grasppanda sweep projects/hggd_labels/labels.yaml --dry-run
grasppanda sweep projects/hggd_labels/labels.yaml --gpus 0,1 --opts evaluation.num_workers=8
```

Each run of [`labels.yaml`](labels.yaml) reads its own label asset. `prepare` builds the asset of
a run from the two overrides of the run. The sweep writes each run to
`work_dirs/labels/<labels>/seed0/`.

`converter` on Kinect and on GraspClutter6D:

```bash
CONVERTER="data.train.dataset.view_grasps.nms_distance=0.02 data.train.dataset.view_grasps.nms_angle=60.0"
grasppanda prepare graspnet1b --view-grasps --camera kinect \
    --config hggd/hggd_r34w8_g1b-kinect_15e --opts $CONVERTER
grasppanda train hggd/hggd_r34w8_g1b-kinect_15e --opts $CONVERTER
grasppanda test hggd/hggd_r34w8_g1b-kinect_15e --weights <checkpoint of epoch 15>
grasppanda test hggd/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e \
    --weights <checkpoint of epoch 15 of the RealSense run converter>
```

Released label files, RealSense:

```bash
LABELS='data.train.dataset.view_grasps={_delete_: true, source: legacy_import, reference_sha256: 03c9e9a1d2b36f49ee1ed96308c70b31b4ff838a6b659ea39f8dd8a7606901c9}'
grasppanda prepare graspnet1b --view-grasps --import-legacy \
    --view-grasps-dir <folder that holds 6d_dataset/, from dataset_realsense.7z> \
    --config hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS"
grasppanda train hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS" runtime.seed=123
grasppanda test hggd/hggd_r34w8_g1b-realsense_15e --weights <checkpoint of epoch 15>
```

The import computes the digest over every scene and stops with an error when it differs from
`reference_sha256`. The released label files are in the
[download folder](https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/) of the official
implementation. The digest is the SHA-256 over the SHA-256 of every label file, scene by scene
and frame by frame (`grasppanda.datasets.view_grasps.released_tree_digest`).

| Archive | Size (bytes) | SHA-256 | Digest of the label files |
|---|---|---|---|
| `dataset_realsense.7z` | 1,208,634,206 | `c311dde51510d448041af06e92a82ae6f5cade873287a95fbd23bd7d1d5c90ae` | `03c9e9a1d2b36f49ee1ed96308c70b31b4ff838a6b659ea39f8dd8a7606901c9` |
| `dataset_kinect.7z` | 1,293,546,275 | `8f82b44367c14f9e6a7a4d011745ba5842dd537008861a3fd8ca3876c0614772` | `568c57e0dcb721cd195700f5dfa9e2e5fd9abca5e9e1e28e431510e685ce8743` |

## Files

| File | Content |
|---|---|
| `labels.yaml` | Sweep: the runs `converter` and `unsuppressed` |
| `records/converter_test_{raw,cd}.json` | Result records of `converter`, RealSense |
| `records/unsuppressed_test_{raw,cd}.json` | Result records of `unsuppressed`, RealSense |
| `records/released_test_{raw,cd}.json` | Result records of the training on the released label files, RealSense |
| `records/kinect_converter_test_{raw,cd}.json` | Result records of `converter`, Kinect |
| `records/gc6d_converter_test_{raw,cd}.json` | Result records of `converter`, RealSense weights on GraspClutter6D |
| `records/validation.json` | AP without the collision filter on the 160 frames of `val_dev` after each epoch, for `converter`, config default and `unsuppressed` |

## Notes

- Each retrained row is one training. Each measured value is one evaluation with seed 0.
- Inference draws random numbers for the sampling of scene points and region points.
- Three trainings of GSNet with the same config and seed differ by up to 1.12 AP. Three
  trainings of EconomicGrasp differ by up to 1.75 AP.
- The rows of the config default and of the released weights are the HGGD rows of the model zoo
  ([records](../../configs/hggd/records/)).
- The model reads the full image. No input is derived from ground truth.
- The retrained weights are not released.
