# FineGrasp ablation

Support level: `experimental`.

FineGrasp extends EconomicGrasp with three changes. The sweep file `changes.yaml` trains
[`economicgrasp_sunet14_g1b-realsense_10e`](../../configs/economicgrasp/economicgrasp_sunet14_g1b-realsense_10e.yaml)
with each change, with the multi-scale crop and one other change, and with all three, under the
recipe of EconomicGrasp. Each training is evaluated on the complete test split of
GraspNet-1Billion.

| Change | Description | Config entries |
|---|---|---|
| `graspness` | Graspness normalized per object | `data.train.dataset.graspness.normalization: instance` |
| `normals` | Point normals as encoder input, `[x, y, z, normal]` per point | `model.point_features`, `model.backbone.in_channels`, two data transforms |
| `multi-scale` | Crop of each seed at 4 radii, fused by attention | `model.grouper`: `MultiScaleGroup` |
| `graspness+multi-scale` | `graspness` and `multi-scale` | entries of both |
| `normals+multi-scale` | `normals` and `multi-scale` | entries of both |
| `all` | The three changes, the model and data of [`finegrasp_sunet14_g1b-realsense_10e`](../../configs/finegrasp/finegrasp_sunet14_g1b-realsense_10e.yaml) | entries of the three |

## Results

AP (%) on test seen / test similar / test novel of GraspNet-1Billion, RealSense, 23,040 frames.
**Collision filter off**, **On**: without and with the collision filter of the config. Recipe of
EconomicGrasp: one process, batch size 4, Adam, learning rate 1e-3, cosine decay to 0,
10 epochs. A row *trained again* or *trained a third time* repeats the row above it with the
same config and seed.

| Change | Collision filter off | On |
|---|---|---|
| none: EconomicGrasp | 69.34 / 61.41 / 26.21 | 71.05 / 62.54 / 26.81 |
| none, trained again | 69.01 / 60.02 / 25.09 | 70.65 / 61.10 / 25.74 |
| none, trained a third time | 68.84 / 61.59 / 25.70 | 70.53 / 62.85 / 26.38 |
| `graspness` | 70.03 / 61.03 / 26.21 | 71.47 / 62.12 / 26.73 |
| `graspness`, trained again | 69.42 / 60.66 / 26.06 | 70.94 / 61.82 / 26.64 |
| `normals` | 68.05 / 60.78 / 26.23 | 70.11 / 62.00 / 26.77 |
| `normals`, trained again | 68.09 / 60.98 / 26.08 | 69.94 / 62.36 / 26.65 |
| `multi-scale` | 68.10 / 58.63 / 24.05 | 69.84 / 59.77 / 24.71 |
| `multi-scale`, trained again | 67.21 / 56.68 / 23.35 | 69.09 / 57.92 / 24.06 |
| `graspness+multi-scale` | 68.07 / 59.53 / 24.89 | 69.65 / 60.68 / 25.49 |
| `normals+multi-scale` | 68.93 / 59.25 / 25.40 | 70.47 / 60.21 / 25.95 |
| `all` | 70.54 / 61.27 / 25.41 | 71.72 / 62.09 / 25.96 |
| `all`, trained again | 69.25 / 60.34 / 25.66 | 70.67 / 61.36 / 26.24 |

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --graspness --camera realsense
grasppanda prepare graspnet1b --graspness --camera realsense \
    --config finegrasp/finegrasp_sunet14_g1b-realsense_10e
grasppanda prepare graspnet1b --compact-labels \
    --config economicgrasp/economicgrasp_sunet14_g1b-realsense_10e
grasppanda sweep projects/finegrasp_ablation/changes.yaml --dry-run
grasppanda sweep projects/finegrasp_ablation/changes.yaml --gpus 0,1,2,3 \
    --opts evaluation.num_workers=8
```

The second `prepare` builds the graspness labels of EconomicGrasp, the third the graspness
labels normalized per object. `--dry-run` validates the config of each run and prints the plan.
The sweep writes each run to `work_dirs/changes/<change>/seed0/` and the table of the runs to
`work_dirs/changes/summary_test.md`. Finished runs are skipped.

## Files

| File | Content |
|---|---|
| `changes.yaml` | Sweep: the changes of the table above, one run each |
| `records/<change>_test_{raw,cd}.json` | Result records of the first training of each change |
| `records/<change>_run2_test_{raw,cd}.json` | Result records of the second training |
| `records/training_loss.json` | Total training loss of each epoch of the trainings that use the labels and loss terms of EconomicGrasp |
| `records/train_fit.json` | Training loss of the first `multi-scale` training on 160 frames of the `val_dev` scenes, with the layers in training mode and in evaluation mode (`python -m tools.train_fit`) |

## Notes

- Each row is one training with seed 0 and one evaluation with seed 0.
- Three trainings of EconomicGrasp with the same config and seed differ by up to 1.75 AP.
- Two trainings with the same config and seed differ by up to 0.61 AP for `graspness`, 0.36 AP
  for `normals`, 1.95 AP for `multi-scale` and 1.29 AP for `all`.
- The configs crop the point cloud to the workspace with the segmentation masks of the
  dataset (`gt_assisted: workspace`).
- The rows `none` are the retrained EconomicGrasp row of the model zoo
  ([records](../../configs/economicgrasp/records/)) and its two repeats
  ([records](../../configs/economicgrasp/repeats/)).
- `tests/unit/test_sweep.py` compares the config of `all` with `finegrasp_sunet14_g1b-realsense_10e`
  entry by entry.
- The retrained weights are not released.
