---
title: Trained combinations
---

# Trained combinations

AP of method configs with one replaced component, trained with the recipe of the method config
and evaluated on the complete test split of GraspNet-1Billion.

## Protocol {#protocol}

- **Training**: `grasppanda train` with the recipe of the method config, GraspNet-1Billion
  training split, RealSense, seed 0. GSNet and EconomicGrasp: 10 epochs. GraspNet-baseline:
  18 epochs.
- **Evaluation**: `grasppanda test` on the complete test split, RealSense, 23,040 frames.
- **Records**: `projects/encoder_comparison/records/` and `projects/finegrasp_ablation/records/`.

## Columns {#columns}

- **Collision filter off**, **On**: AP (%) on test seen / test similar / test novel, without
  and with the collision filter of the config.
- **Parameters**: parameters of the model, in millions.
- **Loss**: total training loss over the last epoch. Values compare within one table.
- **Recipe**: `GSNet's` is the recipe of `gsnet_sunet14_g1b-realsense_10e`. `one-cycle` is the
  preset `adamw-onecycle`: AdamW, weight decay 0.05, warm-up over the first 5 % of the steps,
  cosine decay.

## Scene encoders under GSNet {#encoders}

`gsnet_sunet14_g1b-realsense_10e` with the scene encoder replaced. `sunet14` is the scene
encoder of the method config.

<div class="gp-figures" markdown>

--8<-- "docs/includes/trained_encoders.md"

</div>

## Scene encoders and recipes under GSNet {#recipe}

The encoders of the previous table under the recipe of GSNet and under the preset
`adamw-onecycle`.

<div class="gp-figures" markdown>

--8<-- "docs/includes/trained_recipes.md"

</div>

## PTv3 under EconomicGrasp {#economicgrasp}

`economicgrasp_sunet14_g1b-realsense_10e` and
`economicgrasp_ptv3_g1b-realsense_10e`, with the recipe of EconomicGrasp.

<div class="gp-figures" markdown>

--8<-- "docs/includes/trained_economicgrasp.md"

</div>

## Sparse U-Net under GraspNet-baseline {#graspnet-baseline}

`graspnet-baseline_pointnet2_g1b-realsense_18e` and
`graspnet-baseline_sunet14-fps_g1b-realsense_18e`, with the recipe of GraspNet-baseline. In the
second config the adapter `FurthestPointSubsample` keeps 1,024 points of the sparse U-Net output
as seeds, as PointNet++ does.

<div class="gp-figures" markdown>

--8<-- "docs/includes/trained_baseline.md"

</div>

## FineGrasp changes under EconomicGrasp {#finegrasp}

`economicgrasp_sunet14_g1b-realsense_10e` with the changes of FineGrasp, each alone and in
combination, with the recipe of EconomicGrasp. The row `all` has the model and data of
`finegrasp_sunet14_g1b-realsense_10e`.

| Change | Config entries |
|---|---|
| `graspness` | graspness normalized per object: `graspness.normalization: instance` |
| `normals` | point normals as encoder input: `model.point_features`, `backbone.in_channels`, two data transforms |
| `multi-scale` | crop at 4 radii, fused by attention: `MultiScaleGroup` as `model.grouper` |

<div class="gp-figures" markdown>

--8<-- "docs/includes/trained_changes.md"

</div>

## Notes

- Each row is one training with seed 0. A row *trained again* or *trained a third time*
  repeats the row above it with the same config and seed.
- Three trainings of GSNet with the same config and seed differ by up to 1.12 AP. Three
  trainings of EconomicGrasp differ by up to 1.75 AP.
- Two trainings of `multi-scale` differ by up to 1.95 AP. Two trainings of `all` differ by up
  to 1.29 AP.
- The `sunet14` rows under GSNet are the training `run3` of the method config
  (`configs/gsnet/repeats/`). The model zoo lists another training of the same config.
- The `sunet14` row under EconomicGrasp, the row `none: EconomicGrasp` and the `pointnet2` row
  under GraspNet-baseline are the retrained rows of the [model zoo](../model_zoo.md).
- The retrained weights are not released.

## Usage {#run}

Each comparison is a sweep file under
[`projects/`](https://github.com/Daeda1used/GraspPanda/tree/main/projects):

```bash
grasppanda sweep projects/encoder_comparison/gsnet_encoders.yaml --gpus 0,1,2,3 \
    --opts evaluation.num_workers=8
grasppanda sweep projects/encoder_comparison/gsnet_recipe.yaml --gpus 0,1,2 \
    --opts evaluation.num_workers=8
grasppanda sweep projects/finegrasp_ablation/changes.yaml --gpus 0,1,2,3 \
    --opts evaluation.num_workers=8
```
