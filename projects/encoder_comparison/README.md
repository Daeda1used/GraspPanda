# Encoder comparison

Support level: `experimental`.

Method configs with one replaced scene encoder, trained with the recipe of the method config and
evaluated on the complete test split of GraspNet-1Billion. The project holds two sweep files
for GSNet and the result records of each training. The trainings under EconomicGrasp and
GraspNet-baseline use configs of [`configs/experimental/`](../../configs/experimental/).

## Results

AP (%) on test seen / test similar / test novel of GraspNet-1Billion, RealSense, 23,040 frames.

- **Collision filter off**, **On**: without and with the collision filter of the config.
- **Parameters**: parameters of the model, in millions.
- **Loss**: total training loss over the last epoch, the mean over its iterations. Values
  compare within one table.
- **Encoder**: `sunet14` is the 14-layer sparse U-Net of GSNet, `spunet` SpUNet, `ptv3` Point
  Transformer V3, `litept` LitePT-S, `pointnet2` the PointNet++ of GraspNet-baseline.

### Scene encoders under GSNet

[`gsnet_sunet14_g1b-realsense_10e`](../../configs/gsnet/gsnet_sunet14_g1b-realsense_10e.yaml)
with the scene encoder replaced:
[`gsnet_spunet_g1b-realsense_10e`](../../configs/experimental/gsnet_spunet_g1b-realsense_10e.yaml),
[`gsnet_ptv3_g1b-realsense_10e`](../../configs/experimental/gsnet_ptv3_g1b-realsense_10e.yaml),
[`gsnet_litept_g1b-realsense_10e`](../../configs/experimental/gsnet_litept_g1b-realsense_10e.yaml).
Recipe of GSNet: Adam, learning rate 1e-3, exponential decay by 0.95 per epoch, 10 epochs.

| Encoder | Parameters | Collision filter off | On | Loss |
|---|---|---|---|---|
| `sunet14` | 15.4 M | 69.46 / 60.71 / 25.42 | 71.69 / 62.77 / 26.59 | 0.76 |
| `spunet` | 39.9 M | 68.84 / 60.22 / 25.04 | 70.98 / 62.22 / 26.36 | 0.79 |
| `ptv3` | 46.4 M | 59.07 / 52.55 / 21.91 | 62.28 / 55.62 / 23.48 | 0.96 |
| `litept` | 12.9 M | 55.23 / 50.03 / 21.60 | 59.18 / 53.50 / 23.04 | 1.18 |

### Scene encoders and recipes under GSNet

The encoders `sunet14`, `ptv3` and `litept` under the recipe of GSNet (`GSNet's`) and under the
recipe preset `adamw-onecycle` (`one-cycle`): AdamW, learning rate 1e-3, weight decay 0.05,
warm-up over the first 5 % of the steps, cosine decay, 10 epochs.

| Encoder | Recipe | Collision filter off | On | Loss |
|---|---|---|---|---|
| `sunet14` | GSNet's | 69.46 / 60.71 / 25.42 | 71.69 / 62.77 / 26.59 | 0.76 |
| `sunet14` | one-cycle | 70.41 / 61.48 / 24.83 | 72.63 / 63.54 / 26.19 | 0.74 |
| `ptv3` | GSNet's | 59.07 / 52.55 / 21.91 | 62.28 / 55.62 / 23.48 | 0.96 |
| `ptv3` | one-cycle | 65.85 / 57.95 / 24.58 | 68.50 / 60.40 / 25.92 | 0.84 |
| `litept` | GSNet's | 55.23 / 50.03 / 21.60 | 59.18 / 53.50 / 23.04 | 1.18 |
| `litept` | one-cycle | 60.94 / 54.55 / 23.48 | 64.89 / 57.94 / 24.97 | 1.02 |

### PTv3 under EconomicGrasp

[`economicgrasp_sunet14_g1b-realsense_10e`](../../configs/economicgrasp/economicgrasp_sunet14_g1b-realsense_10e.yaml)
and
[`economicgrasp_ptv3_g1b-realsense_10e`](../../configs/experimental/economicgrasp_ptv3_g1b-realsense_10e.yaml).
Recipe of EconomicGrasp: Adam, learning rate 1e-3, cosine decay to 0, 10 epochs.

| Encoder | Collision filter off | On | Loss |
|---|---|---|---|
| `sunet14` | 69.34 / 61.41 / 26.21 | 71.05 / 62.54 / 26.81 | 2.98 |
| `ptv3` | 65.52 / 57.11 / 23.91 | 67.14 / 58.43 / 24.49 | 3.31 |

### Sparse U-Net under GraspNet-baseline

[`graspnet-baseline_pointnet2_g1b-realsense_18e`](../../configs/graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e.yaml)
and
[`graspnet-baseline_sunet14-fps_g1b-realsense_18e`](../../configs/experimental/graspnet-baseline_sunet14-fps_g1b-realsense_18e.yaml).
Recipe of GraspNet-baseline: Adam, learning rate 1e-3, decay by 0.1 after epochs 8, 12 and 16,
18 epochs. In the second config the adapter `FurthestPointSubsample` keeps 1,024 points of the
sparse U-Net output as seeds.

| Encoder | Collision filter off | On | Loss |
|---|---|---|---|
| `pointnet2` | 31.76 / 26.18 / 10.19 | 46.81 / 41.90 / 16.74 | 0.50 |
| `sunet14` | 32.41 / 27.88 / 10.99 | 47.40 / 43.05 / 17.26 | 0.48 |

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --graspness --camera realsense
grasppanda sweep projects/encoder_comparison/gsnet_encoders.yaml --dry-run
grasppanda sweep projects/encoder_comparison/gsnet_encoders.yaml --gpus 0,1,2,3 \
    --opts evaluation.num_workers=8
grasppanda sweep projects/encoder_comparison/gsnet_recipe.yaml --gpus 0,1,2 \
    --opts evaluation.num_workers=8
```

`--dry-run` validates the config of each run and prints the plan. A sweep writes each run to
`work_dirs/<sweep>/<run>/seed0/` and the table of the runs to `work_dirs/<sweep>/summary_test.md`.
Finished runs are skipped. `evaluation.num_workers=8` evaluates in 8 worker processes.

```bash
grasppanda prepare graspnet1b --compact-labels \
    --config economicgrasp/economicgrasp_sunet14_g1b-realsense_10e
grasppanda train experimental/economicgrasp_ptv3_g1b-realsense_10e
grasppanda test experimental/economicgrasp_ptv3_g1b-realsense_10e \
    --weights <checkpoint of epoch 10> --opts evaluation.num_workers=8

grasppanda prepare graspnet1b --tolerance \
    --config graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e
grasppanda train experimental/graspnet-baseline_sunet14-fps_g1b-realsense_18e
grasppanda test experimental/graspnet-baseline_sunet14-fps_g1b-realsense_18e \
    --weights <checkpoint of epoch 18> --opts evaluation.num_workers=8
```

## Files

| File | Content |
|---|---|
| `gsnet_encoders.yaml` | Sweep: GSNet with the encoders `sunet14`, `ptv3`, `spunet`, `litept` |
| `gsnet_recipe.yaml` | Sweep: GSNet with `sunet14`, `ptv3`, `litept` under the preset `adamw-onecycle` |
| `records/<encoder>_test_{raw,cd}.json` | Result records of the runs of `gsnet_encoders.yaml` |
| `records/<encoder>_adamw-onecycle_test_{raw,cd}.json` | Result records of the runs of `gsnet_recipe.yaml` |
| `records/economicgrasp_ptv3_test_{raw,cd}.json` | Result records of `economicgrasp_ptv3_g1b-realsense_10e` |
| `records/graspnet-baseline_sunet14_test_{raw,cd}.json` | Result records of `graspnet-baseline_sunet14-fps_g1b-realsense_18e` |
| `records/training_loss.json` | Total training loss of each epoch of every training of the tables |

## Notes

- Each row is one training with seed 0 and one evaluation with seed 0.
- Three trainings of GSNet with the same config and seed differ by up to 1.12 AP. Three
  trainings of EconomicGrasp differ by up to 1.75 AP.
- The `sunet14` rows under GSNet are the training `run3` of the method config
  ([`configs/gsnet/repeats/`](../../configs/gsnet/repeats/)).
- The `sunet14` row under EconomicGrasp and the `pointnet2` row under GraspNet-baseline are the
  retrained rows of the model zoo
  ([EconomicGrasp](../../configs/economicgrasp/README.md#results-and-models),
  [GraspNet-baseline](../../configs/graspnet_baseline/README.md#results-and-models)).
- The configs crop the point cloud to the workspace with the segmentation masks of the
  dataset (`gt_assisted: workspace`).
- The training of `graspnet-baseline_sunet14-fps_g1b-realsense_18e` resumed from the checkpoint
  of epoch 3.
- The retrained weights are not released.
