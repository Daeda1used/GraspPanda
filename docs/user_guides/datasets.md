# Datasets

GraspPanda reads GraspNet-1Billion and GraspClutter6D in the folder layout of their downloads.
`grasppanda prepare` verifies a dataset folder and builds the label assets that the training
configs read.

## Prerequisites

<div class="gp-keys" markdown>

| Requirement | Detail |
|---|---|
| GraspNet-1Billion | The [download](https://graspnet.net/): 190 scenes, two cameras |
| GraspClutter6D | Optional. The [download](https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D) |
| Cache folder | Disk space for the label assets |

</div>

Evaluation and inference read no label asset.

## Dataset location

```bash
export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
export GRASPPANDA_CACHE=/path/to/cache
```

<div class="gp-keys" markdown>

| Item | Resolution order |
|---|---|
| GraspNet-1Billion | `root` of the dataset config, `$GRASPPANDA_GRASPNET1B_ROOT`, `$GRASPPANDA_DATA/graspnet1b`, `./data/graspnet1b` |
| GraspClutter6D | `root` of the dataset config, `$GRASPPANDA_GRASPCLUTTER6D_ROOT`, `$GRASPPANDA_DATA/graspclutter6d`, `./data/graspclutter6d` |
| Label assets | `$GRASPPANDA_CACHE`, `~/.cache/grasppanda` |

</div>

The datasets are read in place, and `prepare` writes to the cache folder only. An asset is
stored under a hash of its generator, its parameters and the preprocessing of the dataset
config.

## GraspNet-1Billion

### Folder layout

```text
scenes/scene_XXXX/object_id_list.txt
scenes/scene_XXXX/{realsense,kinect}/{rgb,depth,label}/NNNN.png
scenes/scene_XXXX/{realsense,kinect}/meta/NNNN.mat          intrinsics, depth factor, poses
scenes/scene_XXXX/{realsense,kinect}/annotations/NNNN.xml   poses, 4 decimals
scenes/scene_XXXX/{realsense,kinect}/{camera_poses,cam0_wrt_table}.npy
grasp_label/NNN_labels.npz
collision_label/scene_XXXX/collision_labels.npz
models/NNN/nontextured.ply,  dex_models/NNN.pkl
```

Each scene holds 256 frames per camera.

### Splits

<div class="gp-keys" markdown>

| Split | Scenes |
|---|---|
| `train` | 0 to 99 |
| `test_seen` | 100 to 129 |
| `test_similar` | 130 to 159 |
| `test_novel` | 160 to 189 |
| `test` | 100 to 189 |
| `train_dev`, `val_dev` | 90 and 10 scenes of `train` |
| `sample` | Scene 0, frames 0, 32, …, 224 |

</div>

The splits are defined in `grasppanda/datasets/splits/graspnet1b.yaml`.

### Verification

```bash
grasppanda prepare graspnet1b --check
grasppanda prepare graspnet1b --check --config <method config>
```

`--check` lists the missing files of the dataset folder and the label assets that exist, and
prints the command that builds each missing asset. With `--config`, it reports the camera
and the assets of that config.

### Label assets

`--labels` builds the grasp-label store, which holds the dense grasp labels of each object as
memory-mapped files. The other assets are generated from the store.

| Method | Assets after the label store | Read during training |
|---|---|---|
| GraspNet-baseline | Grasp tolerance | Label store, tolerance |
| GSNet | Point-wise graspness, per camera | Label store, graspness |
| Scale-Balanced-Grasp | Grasp tolerance, scale statistic | Label store, tolerance, scale statistic |
| EconomicGrasp | Point-wise graspness, compact labels | Graspness, compact labels |
| FineGrasp | Graspness normalized per object, compact labels | Graspness, compact labels |
| HGGD | Per-view grasps, per camera | Per-view grasps |

The commands build the assets of the RealSense configs.

=== "GraspNet-baseline"

    ```bash
    grasppanda prepare graspnet1b --labels
    grasppanda prepare graspnet1b --tolerance \
        --config graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e
    ```

=== "GSNet"

    ```bash
    grasppanda prepare graspnet1b --labels
    grasppanda prepare graspnet1b --graspness --camera realsense
    ```

=== "Scale-Balanced-Grasp"

    ```bash
    grasppanda prepare graspnet1b --labels
    grasppanda prepare graspnet1b --tolerance \
        --config scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e
    grasppanda prepare graspnet1b --scale-statistic \
        --config scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e
    ```

    `--scale-statistic` reads 3200 training frames. The
    [config folder](https://github.com/Daeda1used/GraspPanda/tree/main/configs/scale_balanced_grasp)
    describes the import of the statistic file of the official implementation.

=== "EconomicGrasp"

    ```bash
    grasppanda prepare graspnet1b --labels
    grasppanda prepare graspnet1b --graspness --camera realsense
    grasppanda prepare graspnet1b --compact-labels \
        --config economicgrasp/economicgrasp_sunet14_g1b-realsense_10e
    ```

=== "FineGrasp"

    ```bash
    grasppanda prepare graspnet1b --labels
    grasppanda prepare graspnet1b --graspness --camera realsense \
        --config finegrasp/finegrasp_sunet14_g1b-realsense_10e
    grasppanda prepare graspnet1b --compact-labels \
        --config finegrasp/finegrasp_sunet14_g1b-realsense_10e
    ```

    FineGrasp reads the compact labels of EconomicGrasp. If the asset exists, the last
    command generates nothing.

=== "HGGD"

    ```bash
    grasppanda prepare graspnet1b --labels
    grasppanda prepare graspnet1b --view-grasps --camera realsense \
        --config _base_/datasets/graspnet1b_realsense_hggd.yaml
    ```

EconomicGrasp and HGGD also ship a Kinect config, which takes `--camera kinect`.

<div class="gp-keys" markdown>

| Option of `prepare` | Effect |
|---|---|
| `--config CONFIG` | Builds the assets of the dataset section of this config. The default is `_base_/datasets/graspnet1b_<camera>.yaml`, the dataset config of GSNet, EconomicGrasp and FineGrasp. |
| `--camera CAMERA` | Selects the camera of the default dataset config |
| `--opts KEY=VALUE ...` | Applies config overrides. A run with overrides of an asset setting requires an asset built with the same overrides. |
| `--split SPLIT`, `--scenes 5,9,13` | Restrict the scenes |
| `--workers N` | Sets the number of processes for `--graspness`, `--view-grasps` and `--tolerance` |

</div>

Generation resumes after an interruption and skips finished shards.
`--check --config <method config>` marks the dataset folder and each asset of the config
with ✓ when the preparation is complete.

<div class="gp-keys" markdown>

| Reported problem | Action |
|---|---|
| Grasp labels of an object are not in the store | Run `--labels` before the other options |
| The dataset config has no `compact_labels`, `tolerance` or `view_grasps` section | Pass `--config` with the method config that declares the section |

</div>

A probe reads the same assets for the `sample` split
([Probe requirements](combinations.md#what-a-probe-needs)).

## GraspClutter6D

[GraspClutter6D](https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D) (RA-L 2025,
[arXiv 2504.06866](https://arxiv.org/abs/2504.06866)) holds 1,000 scenes in BOP layout, 648 of
them in its grasp splits. The data license is CC BY-SA 4.0. The label generators of `prepare`
run on it with the options of GraspNet-1Billion.

```bash
export GRASPPANDA_GRASPCLUTTER6D_ROOT=/path/to/graspclutter6d
grasppanda prepare graspclutter6d --check
```

[Cross-dataset evaluation](cross_dataset.md) evaluates GraspNet-1Billion weights on this
dataset.

### Folder layout

```text
split_info/grasp_{train,test}_scene_ids.json    the grasp splits
split_info/obj_ids_per_scene.json
scenes/<scene:06d>/{rgb,depth,label}/<image:06d>.png
scenes/<scene:06d>/{mask,mask_visib}/<image:06d>_<instance:06d>.png
scenes/<scene:06d>/scene_camera.json    per image: cam_K, depth_scale, cam_{R,t}_w2c
scenes/<scene:06d>/scene_gt.json        per image and instance: cam_{R,t}_m2c, obj_id
grasp_label/obj_<object:06d>_labels.npz
collision_label/<scene:06d>.npz         one array per instance, in scene_gt order
models_m/obj_<object:06d>.ply           object models in meters
dex_models/obj_<object:06d>.pkl         force-closure data of the evaluator
```

### Cameras

A scene has 13 annotated views, each recorded by 4 cameras. The 52 images of a scene share
the folders, and the image id encodes the camera: `image = 4 * view + c`. A `SampleKey` holds
the camera name and the view, 0 to 12.

| Camera (`camera:`) | `c` | Image | Raw depth unit | Focal length (px) | Base config |
|---|---|---|---|---|---|
| `realsense-d415` | 1 | 1920 × 1080 | 1 mm | 1404 or 1429 | `graspclutter6d_d415.yaml` |
| `realsense-d435` | 2 | 1920 × 1080 | 1 mm | 1394 or 1415 | `graspclutter6d_d435.yaml` |
| `azure-kinect` | 3 | 3840 × 2160 | 0.1 mm | 1996 or 2112 | `graspclutter6d_kinect.yaml` |
| `zivid` | 4 | 1920 × 1200 | 0.1 mm | 2790 | `graspclutter6d_zivid.yaml` |

Intrinsics and depth scale are read per image from `scene_camera.json`. Three cameras have two
calibrations in the grasp splits. The benchmark of the GraspClutter6D paper uses the RealSense
D435.

### Splits

| Split | Scenes | Frames per camera | Object models | Source |
|---|---|---|---|---|
| `train` | 413 | 5,369 | 123 (ids 69 to 198) | `split_info/grasp_train_scene_ids.json` |
| `test` | 235 | 3,055 | 68 (ids 1 to 68) | `split_info/grasp_test_scene_ids.json` |
| `all` | 648 | 8,424 | 191 | Union of `train` and `test` |
| `sample` | 1 (scene 5) | 13 | 6 | First training scene |
| `test_mini` | 24 | 312 | 66 of the 68 | Every tenth test scene by rank |
| `val_dev` | 41 | 533 | 110 of the 123 | Every tenth training scene by rank |
| `train_dev` | 372 | 4,836 | 123 | `train` without `val_dev` |

- No object model occurs in both `train` and `test`.
- `test_mini`, `val_dev` and `train_dev` are fixed scene lists in
  `grasppanda/datasets/splits/graspclutter6d.yaml`. The reader refuses a dataset folder whose
  split files do not contain them.
- A result on `test_mini` is a subset result.
- The objects of `val_dev` also occur in `train_dev`.
- The other 352 scenes of the dataset are in neither grasp split and are not read.
- The split files hold 123 training object models (paper: 132). Object ids 112 to 117, 191,
  199 and 200 occur in no scene of the grasp splits.

### Frame contents

- A scene holds 14.5 object instances on average, 5 to 20. In 84 % of the scenes, an object
  model occurs more than once.
- The `label` image stores object ids. The reader builds the instance map from the
  visibility masks in `mask_visib`.
- Grasp labels, collision labels and compact labels are keyed by instance, which is the
  position in `scene_gt.json`.
- The instance list and its order are equal for the 52 images of a scene. The reader and the
  evaluator refuse a frame that differs.
- Lengths in the JSON files are millimeters. The reader returns poses in meters.
- `cam_R_w2c` and `cam_t_w2c` hold the camera-to-world pose. The world frame is fixed to the
  camera rig, and the bounds of a `TableBoxWorkspace` are world coordinates.
- `scene_camera.json` holds entries `-4` to `0` without an image. The reader ignores them.

### Label asset sizes

Sizes are given for the training scenes 5, 9 and 13, which hold 11 object models and 49
instances, and as an estimate for the `train` split.

| Asset | Options of `grasppanda prepare graspclutter6d` | Scenes 5, 9, 13 | `train` split, estimate |
|---|---|---|---|
| Grasp-label store | `--labels` | 2.8 GB | 55 GB |
| Graspness, one camera | `--graspness --camera realsense-d435` | 2.2 MB | 0.3 GB |
| Compact labels | `--compact-labels --config economicgrasp/economicgrasp_sunet14_gc6d-d435_10e` | 24 MB | 3 GB |
| Tolerance | `--tolerance --config _base_/datasets/graspclutter6d_d435_tolerance.yaml` | 332 MB | 4 GB |
| Per-view grasps, one camera | `--view-grasps --camera realsense-d435 --config _base_/datasets/graspclutter6d_d435_hggd.yaml` | 195 kB | 30 MB |

`--scenes 5,9,13` restricts a command to the three scenes. The label store takes 236 MB per
object model and 62 MB per scene. The evaluator extracts a cache from `dex_models/` and
`models_m/` at first use: about 7 MB per object model, 0.5 GB for the test objects.

### Dataset configs

| Config | Data recipe of | Input | Assets read in training |
|---|---|---|---|
| `_base_/datasets/graspclutter6d_d435_tolerance.yaml` | GraspNet-baseline, Scale-Balanced-Grasp | 20,000 points, workspace crop | Label store, tolerance |
| `_base_/datasets/graspclutter6d_{d415,d435,kinect,zivid}.yaml` | GSNet, EconomicGrasp and FineGrasp | 15,000 points, workspace crop | Label store, graspness |
| `economicgrasp/economicgrasp_sunet14_gc6d-d435_10e.yaml` | EconomicGrasp | 20,000 points, workspace crop | Compact labels, graspness |
| `_base_/datasets/graspclutter6d_d435_hggd.yaml` | HGGD | Color and depth images, 25,600 points, no crop | Per-view grasps |

Each config applies the GraspNet-1Billion data recipe of the method to GraspClutter6D. The
network image of HGGD is 640 × 360, and HGGD accepts a sensor image that is an integer
multiple of it. The images of the D415, the D435 and the Azure Kinect qualify. The Zivid
images of 1920 × 1200 do not.

## Reference

### Dataset comparison

Distances, pixel sizes and cloud sizes are medians over 20 test frames of GraspNet-1Billion
and 104 test frames of GraspClutter6D.

| Property | GraspNet-1Billion | GraspClutter6D |
|---|---|---|
| Scenes, frames | 190 scenes × 256 frames per camera | 648 scenes in the grasp splits × 13 views per camera |
| Cameras | `realsense` (D435), `kinect` (Azure Kinect), one folder each | D415, D435, Azure Kinect, Zivid, interleaved by image id |
| Image | 1280 × 720 | 1920 × 1080, 3840 × 2160 (Kinect), 1920 × 1200 (Zivid) |
| Intrinsics | One calibration per camera | Per image |
| Raw depth unit | 1 mm | 1 mm (RealSense), 0.1 mm (Azure Kinect, Zivid) |
| Camera to objects | 0.44 m (0.31 to 0.52) | 0.70 m (0.36 to 1.04) on the D435 |
| Pixel size on the objects | 0.47 mm (RealSense), 0.74 mm (Kinect) | 0.50 mm (D435), 0.47 (D415), 0.36 (Kinect), 0.26 (Zivid) |
| Object ids | 0 to 87. The segmentation stores id + 1. | 1 to 200. The segmentation stores the id. |
| Instances | An object occurs once per scene | Repeated objects, instances from `mask_visib` |
| Label grid | 300 views × 12 angles × 4 depths | 300 views × 12 angles × 4 depths |
| Label widths | Gripper of 0.10 m | Up to 0.15 m, gripper of 0.14 m |
| Object poses | `meta/*.mat` or `annotations/*.xml` | `scene_gt.json`, millimeters |
| Table frame | `cam0_wrt_table.npy`, z up, origin on the table | World frame of the rig. The table is not at z = 0. |
| Reference workspace crop | 3-D box around the ground-truth segmentation, 2 cm margin (`SegmentationBoxWorkspace`) | Image rectangle around the ground-truth segmentation, 10 % margin (`SegmentationRectWorkspace`) |
| Cloud in the crop | 554,000 points, 0.48 × 0.35 × 0.26 m, 39 % on objects | 908,000 points, 0.91 × 0.57 × 0.81 m, 32 % on objects (D435) |
| Splits | `train`, `test_seen`, `test_similar`, `test_novel` | `train`, `test`, disjoint objects |
| Evaluator | `GraspNet1BEvaluator`, protocol `graspnet1b-sv-v1` | `GraspClutter6DEvaluator`, protocol `graspclutter6d-sv-v1` |
| Ranks and frictions | Top 50, μ = 0.2, 0.4, …, 1.2 | Top 50, μ = 0.2, 0.4, …, 1.2 |
| Width clip | 0.10 m | 0.14 m |
| Foreground filter | None | Grasps 5 cm or more from each object model are removed before NMS |
| Collision scene | Object models and a synthetic table | Object models |

Both reference crops read the ground-truth segmentation, also at test time. Result records of
such a pipeline carry `gt_assisted: [workspace]`. HGGD applies no crop.

### Evaluator verification {#evaluator-parity}

The evaluator constants are those of `graspnetAPI` 1.2.x and of `graspclutter6dAPI` at
`ddb2ee7`.

| Evaluator | Compared with | Frames | Test |
|---|---|---|---|
| `GraspNet1BEvaluator` | `graspnetAPI`, each stage | 1,592 recorded frames: six test scenes of a detector, grasps from the labels of both cameras, edge cases | `tests/integration/test_eval_parity.py` |
| `GraspClutter6DEvaluator` | `graspclutter6dAPI`, each stage | Grasps from the labels of each camera and predictions written by `grasppanda test` | `tests/integration/test_eval_clutter_parity.py` |
