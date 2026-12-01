---
hide: [toc]
---

# Model zoo

AP (%) of the library methods on GraspNet-1Billion and GraspClutter6D. Each measured value is
computed from a result record of the complete test split in `configs/<method>/records/`.

## Columns

- **Camera**: camera of the training frames and of the test frames.
- **Collision filter**: `off` is the output of the model (variant `raw`). `on` is the output
  after the collision filter of the config (variant `cd`). `not stated` marks a reported
  value whose source does not state the setting.
- **Reported**: value from the paper or from the README of the official implementation. The
  source of each value is listed in `configs/<method>/README.md`.
- **Measured, released weights**: released weights, converted with
  `tools/convert_checkpoint.py` and evaluated with `grasppanda test`. The record files carry
  `author-ckpt` in their names.
- **Measured, retrained**: model trained with `grasppanda train` and the config of the row,
  evaluated with `grasppanda test`. The record files carry `reproduced` in their names.

## GraspNet-1Billion

AP on test seen / test similar / test novel. Protocol `graspnet1b-sv-v1`: the complete test
split, 90 scenes and 23,040 frames per camera.

<div class="gp-figures" markdown>

| Method | Camera | Collision filter | Reported | Measured, released weights | Measured, retrained |
|---|---|:---:|---|---|---|
| GraspNet-baseline | RealSense | off | — | 32.63 / 27.48 / 10.42 | 31.76 / 26.18 / 10.19 |
| GraspNet-baseline | RealSense | on | 47.47 / 42.27 / 16.61 | 47.90 / 42.70 / 16.97 | 46.81 / 41.90 / 16.74 |
| GraspNet-baseline | RealSense | not stated | 27.56 / 26.11 / 10.55 | — | — |
| GSNet | RealSense | off | 65.70 / 53.75 / 23.98 | — | 68.83 / 60.35 / 25.20 |
| GSNet | RealSense | on | 67.12 / 54.81 / 24.31 | — | 71.23 / 62.29 / 26.42 |
| Scale-Balanced-Grasp | RealSense | off | 58.95 / 52.97 / 22.63 | 57.78 / 51.67 / 22.12 | 57.23 / 51.13 / 21.98 |
| Scale-Balanced-Grasp | RealSense | on | 63.83 / 58.46 / 24.63 | 62.29 / 56.81 / 23.99 | 62.00 / 56.28 / 23.74 |
| EconomicGrasp | RealSense | off | 68.21 / 61.19 / 25.48 | 69.28 / 61.50 / 25.17 | 69.34 / 61.41 / 26.21 |
| EconomicGrasp | RealSense | on | — | 70.83 / 62.56 / 25.80 | 71.05 / 62.54 / 26.81 |
| EconomicGrasp | Kinect | off | 62.59 / 51.73 / 19.54 | 63.71 / 52.28 / 19.73 | — |
| EconomicGrasp | Kinect | on | — | 65.47 / 53.64 / 20.36 | — |
| FineGrasp | RealSense | off | 71.67 / 62.83 / 27.40 | 71.56 / 62.80 / 27.42 | 69.77 / 59.72 / 25.77 |
| FineGrasp | RealSense | on | 73.71 / 64.56 / 28.14 | 73.69 / 64.62 / 28.18 | 72.43 / 61.87 / 26.94 |
| HGGD | RealSense | off | — | 58.36 / 47.95 / 22.08 | 57.83 / 48.53 / 22.71 |
| HGGD | RealSense | on | — | 63.72 / 52.91 / 24.16 | 63.61 / 54.31 / 24.95 |
| HGGD | RealSense | not stated | 59.36 / 51.20 / 22.17 | — | — |
| HGGD | RealSense | not stated | 64.45 / 53.59 / 24.59 | — | — |
| HGGD | Kinect | off | — | 56.98 / 43.97 / 18.56 | 59.08 / 46.05 / 17.13 |
| HGGD | Kinect | on | — | 60.30 / 46.85 / 19.22 | 62.77 / 49.45 / 18.28 |
| HGGD | Kinect | not stated | 60.26 / 48.59 / 18.43 | — | — |
| HGGD | Kinect | not stated | 61.17 / 47.02 / 19.37 | — | — |

</div>

- GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp and FineGrasp crop the point
  cloud to the workspace with the segmentation masks of the dataset
  (`gt_assisted: workspace`). HGGD reads the full image.
- The collision filter uses a voxel size of 0.005 m for EconomicGrasp and 0.01 m for the
  other methods. The `on` rows of HGGD apply its collision filter followed by grasp NMS.
- The `not stated` rows of HGGD are the rows "In paper" and "In repo" of the README of its
  official implementation, in this order. The `not stated` row of GraspNet-baseline is the
  row "In paper" of the README of its official implementation.
- The README of the official implementation of EconomicGrasp does not state the
  collision-filter setting of its results. Its test command runs without the collision
  filter, and the values are listed under `off`.
- Each measured value is one evaluation with seed 0. Each retrained row is one training with
  seed 0.
- Three trainings of GSNet with the same config and seed differ by up to 1.12 AP. Three
  trainings of EconomicGrasp differ by up to 1.75 AP.
- The retrained weights are not released.
- AP0.8 and AP0.4 of each split are in the result records.
  [`grasppanda analyze`](user_guides/analysis.md#6-read-a-record-of-this-repository) prints
  them.

## GraspClutter6D {#graspclutter6d-transfers}

AP / AP0.8 / AP0.4 of the models trained on GraspNet-1Billion, RealSense. Protocol
`graspclutter6d-sv-v1`: the complete test split, 235 scenes and 3,055 frames of the
RealSense D435.

<div class="gp-figures" markdown>

| Method | Collision filter | Reported | Measured, released weights | Measured, retrained |
|---|:---:|---|---|---|
| GraspNet-baseline | off | — | 8.70 / 10.35 / 6.97 | 7.44 / 8.87 / 5.99 |
| GraspNet-baseline | on | — | 17.14 / 20.60 / 12.87 | 14.09 / 16.90 / 10.73 |
| GraspNet-baseline | not stated | 17.95 / 21.54 / 13.53 | — | — |
| GSNet | off | — | — | 25.58 / 31.38 / 19.42 |
| GSNet | on | — | — | 26.87 / 33.00 / 20.05 |
| Scale-Balanced-Grasp | off | — | 21.76 / 26.48 / 16.45 | 21.90 / 26.54 / 16.30 |
| Scale-Balanced-Grasp | on | — | 22.69 / 27.59 / 17.00 | 22.75 / 27.61 / 16.64 |
| Scale-Balanced-Grasp | not stated | 22.69 / 27.57 / 16.95 | — | — |
| EconomicGrasp | off | — | 21.69 / 26.64 / 15.79 | 23.24 / 28.58 / 17.04 |
| EconomicGrasp | on | — | 22.25 / 27.30 / 16.06 | 23.72 / 29.16 / 17.20 |
| EconomicGrasp | not stated | 21.67 / 26.62 / 15.90 | — | — |
| FineGrasp | off | — | 12.56 / 15.47 / 9.01 | 16.12 / 19.78 / 11.53 |
| FineGrasp | on | — | 13.14 / 16.20 / 9.19 | 17.00 / 20.85 / 11.86 |
| HGGD | off | — | 14.24 / 17.40 / 9.24 | 14.19 / 17.57 / 9.56 |
| HGGD | on | — | 14.56 / 17.75 / 9.38 | 14.18 / 17.56 / 9.37 |

</div>

- Reported values: Table IX of the GraspClutter6D paper
  ([arXiv 2504.06866](https://arxiv.org/abs/2504.06866) v3). The table states neither the
  collision-filter setting nor the weights.
- GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp and FineGrasp crop the point
  cloud to the image rectangle around the segmentation masks of the dataset
  (`gt_assisted: workspace`). HGGD reads the full image, and its `on` rows apply its
  collision filter followed by grasp NMS.
- The FineGrasp rows use the input features of its config. Results with a depth offset of
  the features are listed in
  [`configs/finegrasp`](https://github.com/Daeda1used/GraspPanda/tree/main/configs/finegrasp#results-and-models).
- Each measured value is one evaluation with seed 0.
- Evaluation commands: [Cross-dataset evaluation](user_guides/cross_dataset.md).

## Reproduction criterion

A retrained result meets the reproduction criterion when
`|Measured − Reported| ≤ 1.0 AP` on each of test seen, test similar and test novel of
GraspNet-1Billion, with the same collision-filter setting. The table lists the differences
for the rows whose reported value states the collision-filter setting.

??? note "Measured minus reported"

    | Method | Camera | Collision filter | Released weights | Retrained |
    |---|---|:---:|---|---|
    | GraspNet-baseline | RealSense | on | +0.43 / +0.43 / +0.36 | −0.66 / −0.37 / +0.13 |
    | GSNet | RealSense | off | — | +3.13 / +6.60 / +1.22 |
    | GSNet | RealSense | on | — | +4.11 / +7.48 / +2.11 |
    | Scale-Balanced-Grasp | RealSense | off | −1.17 / −1.30 / −0.51 | −1.72 / −1.84 / −0.65 |
    | Scale-Balanced-Grasp | RealSense | on | −1.54 / −1.65 / −0.64 | −1.83 / −2.18 / −0.89 |
    | EconomicGrasp | RealSense | off | +1.07 / +0.31 / −0.31 | +1.13 / +0.22 / +0.73 |
    | EconomicGrasp | Kinect | off | +1.12 / +0.55 / +0.19 | — |
    | FineGrasp | RealSense | off | −0.11 / −0.03 / +0.02 | −1.90 / −3.11 / −1.63 |
    | FineGrasp | RealSense | on | −0.02 / +0.06 / +0.04 | −1.28 / −2.69 / −1.20 |

## Recording a result

`tools/record_result.py` copies the result records of a `grasppanda test` run to
`configs/<method>/records/` and prints the rows for `configs/<method>/metafile.yaml`.

```bash
grasppanda test <config> --weights <checkpoint> --opts runtime.work_dir=<work directory>
python -m tools.record_result <work directory> --method <folder under configs/>
```

The tool writes nothing and exits with status 1 unless all of the following hold:

- Each variant evaluated every frame of the complete test split of its protocol.
- The run started from a git commit without uncommitted changes.
- The SHA-256 of the evaluated weights equals the `sha256` of the weights entry in the
  metafile. For released weights, the SHA-256 of the source file that
  `tools/convert_checkpoint.py` stores in the converted file is compared.
- The records hold no absolute path outside the folders named by `GRASPPANDA_*` environment
  variables.

Records are written as `<model>_<provenance>_<split>_<variant>.json`. A path under a folder
named by a `GRASPPANDA_*` variable is written with the name of the variable. A second run
with the same input changes no file and reports whether the metafile holds the rows.

Options:

- `--provenance {author-ckpt,reproduced}`: kind of the weights, `author-ckpt` for released
  weights and `reproduced` for retrained weights. Required when the metafile has no weights
  entry for the model. The tool then prints the entry to complete.
- `--variants <name> ...`: variants to record. Default: all variants of the run.
- `--name <stem>`: stem of the record files. Default: `<model>_<provenance>_<split>`.
- `--allow-unverified-weights`: records a run whose evaluated weights file no longer exists.
- `--force`: replaces record files with different content.
- `--dry-run`: runs the checks and prints the rows without writing files.

After the rows are added to the metafile, add the table rows to this page and to
`configs/<method>/README.md`. `pytest tests/unit/test_zoo_records.py tests/unit/test_zoo_pages.py`
compares the metafiles with the records and the pages with the metafiles.
