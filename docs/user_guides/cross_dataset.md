# Cross-dataset evaluation

The configs named `*-to-gc6d-*` evaluate a model trained on GraspNet-1Billion on the test
split of GraspClutter6D. A transfer config inherits the GraspNet-1Billion config of its
method and replaces the test data and the evaluator.

## Prerequisites

<div class="gp-keys" markdown>

| Requirement | Detail |
|---|---|
| Dataset | GraspClutter6D ([Datasets](datasets.md#graspclutter6d)) |
| Weights | Weights of a GraspNet-1Billion config: a checkpoint of a training ([Training and evaluation](train_test.md)) or converted released weights ([Inference with released weights](../get_started/run_a_method.md)) |
| Label assets | None |

</div>

## Evaluation

=== "GraspNet-baseline"

    ```bash
    grasppanda test \
        graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense-to-gc6d-d435_18e \
        --weights <weights of graspnet-baseline_pointnet2_g1b-realsense_18e>
    ```

=== "GSNet"

    ```bash
    grasppanda test \
        gsnet/gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e \
        --weights <weights of gsnet_sunet14_g1b-realsense_10e>
    ```

=== "Scale-Balanced-Grasp"

    ```bash
    grasppanda test \
        scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense-to-gc6d-d435_18e \
        --weights <weights of sbg_pointnet2-transformer_g1b-realsense_18e>
    ```

=== "EconomicGrasp"

    ```bash
    grasppanda test \
        economicgrasp/economicgrasp_sunet14_g1b-realsense-to-gc6d-d435_10e \
        --weights <weights of economicgrasp_sunet14_g1b-realsense_10e>
    grasppanda test \
        economicgrasp/economicgrasp_sunet14_g1b-kinect-to-gc6d-d435_10e \
        --weights <weights of economicgrasp_sunet14_g1b-kinect_10e>
    ```

=== "FineGrasp"

    ```bash
    grasppanda test \
        finegrasp/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e \
        --weights <weights of finegrasp_sunet14_g1b-realsense_10e>
    ```

    The result depends on the depth offset of the input features
    ([Depth offset of FineGrasp](#depth-offset-of-finegrasp)).

=== "HGGD"

    ```bash
    grasppanda test \
        hggd/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e \
        --weights <weights of hggd_r34w8_g1b-realsense_15e>
    ```

    HGGD reads the whole image. Its input uses no ground truth.

Each transfer config evaluates the RealSense D435 frames of the `test` split: 235 scenes ×
13 views = 3,055 frames. The result records carry `protocol: graspclutter6d-sv-v1`, the
camera, the variant and `gt_assisted`.

## Subsets and cameras

```bash
grasppanda test <transfer config> --weights <weights> \
    --opts data.test.dataset.split=test_mini evaluation.num_workers=8
```

<div class="gp-keys" markdown>

| Override | Effect |
|---|---|
| `data.test.dataset.split=test_mini` | Evaluates 24 scenes, 312 frames. The result is a subset result. |
| `data.test.dataset.camera=zivid` | Selects another camera: `realsense-d415`, `azure-kinect` or `zivid` |
| `evaluation.num_workers=8` | Sets the number of evaluator processes |
| `model.gripper.max_width=0.14` | Sets the limit of the decoded widths to the width of the benchmark gripper |

</div>

## Transfer configs

A transfer config replaces the nodes `data.test` and `evaluation.evaluator` and inherits the
other sections.

| Item | Setting |
|---|---|
| Frames | `GraspClutter6D`, camera `realsense-d435`, split `test` |
| Intrinsics, depth scale | Read per image |
| Workspace crop | `SegmentationRectWorkspace` with margin 0.1, the crop of `graspclutter6dAPI`. HGGD applies no crop. |
| Evaluator | `GraspClutter6DEvaluator`: width clip 0.14 m, foreground filter, no table |
| Model | Inherited with its lengths and grids: the ball-query radii of the PointNet++ encoders, the 5 mm voxels of the sparse U-Net (GSNet, EconomicGrasp, FineGrasp), the crop radius of the groupers, 300 views and 4 depth bins, the anchors and the grid of HGGD |
| Gripper of the model | Inherited: 0.10 m. The decoded widths are limited to this value. |
| Points per cloud | Inherited: 20,000 points for GraspNet-baseline, Scale-Balanced-Grasp, EconomicGrasp and FineGrasp, 15,000 for GSNet, 25,600 for HGGD |
| Network image of HGGD | 640 × 360. The 1920 × 1080 image is reduced by a factor of 3. |
| Post-processing | Inherited: the variants `raw` and `cd` |
| Point-sampling seed | 0 |

??? example "Transfer config of GraspNet-baseline"

    ```yaml
    _base_:
      - graspnet-baseline_pointnet2_g1b-realsense_18e.yaml

    data:
      test:
        dataset:
          type: GraspClutter6D
          camera: realsense-d435
          split: test
          load_labels: false
          preprocess:
            - {type: DepthToCloud}
            - {type: SegmentationRectWorkspace, margin: 0.1}
          transforms: ${data.val.dataset.transforms}
          keep_full_points: true
          seed: 0

    evaluation:
      evaluator: {type: GraspClutter6DEvaluator}
      interval: 0
    ```

A transfer config sets `evaluation.interval: 0` and serves evaluation only. Training uses the
config it inherits. [Dataset comparison](datasets.md#dataset-comparison) lists the
differences between the two datasets.

## Results

The [model zoo](../model_zoo.md#graspclutter6d-transfers) lists the measured and the reported
AP of each method on the `test` split. The result records are in
`configs/<method>/records/`.

- The seed-based methods read the cloud inside the ground-truth rectangle
  (`gt_assisted: [workspace]`).
- HGGD reads the whole image (`gt_assisted: none`). Its `cd` variant is its collision filter
  followed by NMS.

## Depth offset of FineGrasp

The scene encoder of FineGrasp reads the coordinates of each point. The median depth of a
training cloud is 0.34 to 0.46 m, and the median depth of a cloud of this split is 0.51 to
1.61 m. `median_depth` of `CoordinateFeatures` shifts the depth coordinate of the input
features of a frame to the given median. The points and the predicted grasps keep their
coordinates.

```bash
grasppanda test finegrasp/finegrasp_sunet14_g1b-realsense-to-gc6d-d435_10e \
    --weights finegrasp_realsense.pth \
    --opts data.test.dataset.transforms.2.median_depth=0.42
```

AP on the `test` split, RealSense D435, without and with the override:

| Weights | `raw` | `raw`, `median_depth=0.42` | `cd` | `cd`, `median_depth=0.42` |
|---|---|---|---|---|
| released | 12.56 | 24.39 | 13.14 | 25.02 |
| retrained | 16.12 | 23.90 | 17.00 | 25.18 |

The override also applies to `demo`, `infer` and `GraspInferencer`. The records are in
[configs/finegrasp/variants](https://github.com/Daeda1used/GraspPanda/tree/main/configs/finegrasp/variants).

## Evaluation with the official tool

`grasppanda test` writes `predictions/<variant>/scene_NNNN/<camera>/<view>.npy`.
`graspclutter6dAPI` names files by image id. `export_official_layout` links the predictions
of a run into the layout of `graspclutter6dAPI`.

```python
from grasppanda.datasets.graspclutter6d import GraspClutter6D
from grasppanda.evaluation.graspclutter6d import export_official_layout
from grasppanda.utils.paths import dataset_root

manifest = GraspClutter6D.load_manifest(dataset_root("graspclutter6d"))
keys = manifest.keys("test", "realsense-d435")
export_official_layout("<run>/predictions/raw", "official_dump", keys)
# then: GraspClutter6DEval(root, "realsense-d435", split="test").eval_all("official_dump")
```

`evaluation.evaluator: {type: GraspClutter6DEvaluator, layout: official}` evaluates
predictions in the layout of `graspclutter6dAPI`. For a frame without a prediction file,
`graspclutter6dAPI` assigns zero, and `GraspClutter6DEvaluator` reports the frame as missing
and writes a partial record.

## Training on GraspClutter6D

`gsnet/gsnet_sunet14_gc6d-d435_10e` and `economicgrasp/economicgrasp_sunet14_gc6d-d435_10e`
apply the GraspNet-1Billion training settings of the method to GraspClutter6D with a gripper
width of 0.14 m. No result is recorded for these configs.

```bash
grasppanda prepare graspclutter6d --labels
grasppanda prepare graspclutter6d --graspness --camera realsense-d435
grasppanda prepare graspclutter6d --compact-labels \
    --config economicgrasp/economicgrasp_sunet14_gc6d-d435_10e
grasppanda train gsnet/gsnet_sunet14_gc6d-d435_10e
grasppanda train economicgrasp/economicgrasp_sunet14_gc6d-d435_10e
```

[Datasets](datasets.md#label-asset-sizes) lists the sizes of the label assets.
