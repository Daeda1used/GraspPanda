# Inference

`grasppanda demo` predicts grasps on a depth image, a point cloud or a dataset frame with the
test pipeline of a config. `GraspInferencer` provides the same pipeline in Python, and
`grasppanda explore` provides it in a browser page.

## Prerequisites

<div class="gp-keys" markdown>

| Requirement | Detail |
|---|---|
| Weights | Converted released weights of a method, or a checkpoint of a training ([Training and evaluation](train_test.md)) |
| Extra | `spconv-*` for GSNet, EconomicGrasp and FineGrasp ([Installation](../get_started/installation.md#sparse-convolution)) |

</div>

GraspPanda downloads no weights. Each method page gives the download URL, the license and the
conversion command of the released weights:
[GraspNet-baseline](../methods/graspnet_baseline.md#run-in-five-minutes),
[GSNet](../methods/gsnet.md#run-in-five-minutes),
[Scale-Balanced-Grasp](../methods/scale_balanced_grasp.md#run-in-five-minutes),
[EconomicGrasp](../methods/economicgrasp.md#run-in-five-minutes),
[FineGrasp](../methods/finegrasp.md#run-in-five-minutes),
[HGGD](../methods/hggd.md#run-in-five-minutes).

## Depth images {#your-own-camera}

<div class="gp-keys" markdown>

| Input | Option | Format |
|---|---|---|
| Depth image | `--depth FILE` | Single-channel 16-bit PNG or TIFF, or `.npy`. An integer image is read as millimeters, a float image as meters. |
| Depth scale | `--depth-scale N` | Depth units per meter, for an image in another unit |
| Intrinsics | `--intrinsics fx,fy,cx,cy` | Pixels, at the resolution of the depth image. A file with the 4 numbers or the 3 × 3 matrix is accepted. |
| Color image | `--rgb FILE` | Required by HGGD. Registered to the depth image pixel for pixel. |
| Workspace | `--workspace`, `--mask`, `--table-from-camera` | [Workspace crop](#workspace-crop) |

</div>

=== "GraspNet-baseline"

    ```bash
    grasppanda demo graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
        --weights baseline_realsense.pth --collision-filter \
        --depth camera/depth.png --intrinsics 925,925,640,360 \
        --workspace -0.25 -0.2 0.35 0.25 0.2 0.8
    ```

=== "GSNet"

    ```bash
    grasppanda demo gsnet/gsnet_sunet14_g1b-realsense_10e \
        --weights gsnet_realsense.pth --collision-filter \
        --depth camera/depth.png --intrinsics 925,925,640,360 \
        --workspace -0.25 -0.2 0.35 0.25 0.2 0.8
    ```

    Requires a `spconv-*` extra.

=== "Scale-Balanced-Grasp"

    ```bash
    grasppanda demo scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
        --weights sbg_realsense.pth --collision-filter \
        --depth camera/depth.png --intrinsics 925,925,640,360 \
        --workspace -0.25 -0.2 0.35 0.25 0.2 0.8
    ```

=== "EconomicGrasp"

    ```bash
    grasppanda demo economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
        --weights economicgrasp_realsense.pth --collision-filter \
        --depth camera/depth.png --intrinsics 925,925,640,360 \
        --workspace -0.25 -0.2 0.35 0.25 0.2 0.8
    ```

    Requires a `spconv-*` extra.

=== "FineGrasp"

    ```bash
    grasppanda demo finegrasp/finegrasp_sunet14_g1b-realsense_10e \
        --weights finegrasp_realsense.pth --collision-filter \
        --depth camera/depth.png --intrinsics 925,925,640,360 \
        --workspace -0.25 -0.2 0.35 0.25 0.2 0.8
    ```

    Requires a `spconv-*` extra. FineGrasp computes the surface normal of each point from
    the depth image.

=== "HGGD"

    ```bash
    grasppanda demo hggd/hggd_r34w8_g1b-realsense_15e \
        --weights hggd_realsense.pth --collision-filter \
        --depth camera/depth.png --rgb camera/rgb.png --intrinsics 925,925,640,360
    ```

    HGGD reads the whole image and applies no crop. The image size is an integer multiple
    of the 640 × 360 network input.

`demo` prints the input, the size of the cloud, the number of predicted grasps, the number
after the collision filter and the ten grasps of highest score. It writes `grasps.npy`, a
picture and an animation to `work_dirs/<config name>/demo/`
([Output](../get_started/run_a_method.md#output)). `--out DIR` selects another folder, and
`--show` opens an interactive window with the `vis` extra.

??? example "Output of GraspNet-baseline on the example scene"

    ```text
      input     camera/depth.png: 1280 x 720 uint16, read as millimetres
      cloud     20,000 points to the model, sampled from 445,990 in the workspace
      grasps    942 predicted in 3.51 s (first call, includes warm-up); 240 left after ModelFreeCollisionFilter
    ```

The released weights are trained on GraspNet-1Billion, which is recorded with a RealSense
D435 and an Azure Kinect camera at 1280 × 720.

### Workspace crop

The test pipelines of GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp and
FineGrasp crop the point cloud to a box around the ground-truth segmentation
(`SegmentationBoxWorkspace`). HGGD applies no crop. For a depth image without a
segmentation, the options select the crop.

| Options | Crop |
|---|---|
| `--workspace XMIN YMIN ZMIN XMAX YMAX ZMAX` | Keeps the points inside this box of the camera frame, in meters: x right, y down, z forward |
| `--mask FILE` and `--table-from-camera FILE` | Applies the crop of the config with the mask as segmentation. Object pixels of the mask are non-zero. |
| `--mask FILE` | Applies the crop of the config with a box aligned to the camera axes |
| None | Uses each pixel with depth. `demo` prints a note. |

### Input errors

`demo` exits with status 1 and a message that names the option to change for these inputs:

- `--depth` without `--intrinsics`
- A depth scale that gives a median range outside the range of a depth camera
- A workspace box that contains no point. The message gives the extent of the cloud.
- HGGD without `--rgb`
- Intrinsics of another resolution, or a color image of another size than the depth image
- A color-mapped picture of a depth image
- A point cloud in millimeters

## Point clouds and dataset frames

| Option | Input |
|---|---|
| `--points FILE` | A `.npy`, `.ply` or `.pcd` cloud in the camera frame, in meters, cropped to the workspace. Sampling and input features apply. The image steps of the pipeline do not. A method that reads images refuses a point cloud. |
| `--frame graspnet1b:scene_0100/realsense/0000` | A frame of the dataset of the config, read by the dataset reader of the config |

For GraspNet-baseline, GSNet, Scale-Balanced-Grasp and EconomicGrasp, the grasps of `--frame`
equal the predictions that `grasppanda test` writes for the frame
(`tests/integration/test_inference_api.py`). HGGD draws random numbers during prediction.
`demo` seeds each call and `test` seeds once per run. The HGGD grasps of `demo` match those
of `test` for the first frame of a run within 1e-5.

## Python API {#from-python}

```python
import numpy as np
from PIL import Image
from grasppanda import GraspInferencer

inferencer = GraspInferencer("<method config>", "<weights>.pth")
depth = np.array(Image.open("camera/depth.png"))  # (720, 1280) uint16, millimeters
grasps = inferencer(
    depth=depth, intrinsics=(925.0, 925.0, 640.0, 360.0), depth_scale=1000.0,
    workspace=(-0.25, -0.2, 0.35, 0.25, 0.2, 0.8), collision_filter=True,
)
best = grasps.sort_by_score()[0]
```

A call takes one kind of input: `depth=` with `intrinsics=` and the optional `rgb=`,
`mask=`, `depth_scale=`, `table_from_camera=` and `workspace=`, or `points=`, or `frame=`.
It returns a [`GraspGroup`](../api/structures.md) in the camera frame, in meters.

<div class="gp-keys" markdown>

| Field | Content |
|---|---|
| `translation` `(G, 3)` | Grasp point between the fingers, in meters |
| `rotation` `(G, 3, 3)` | Column 0: approach direction. Column 1: closing direction. Column 2: finger-height direction. |
| `width` `(G,)` | Jaw opening, in meters |
| `depth` `(G,)` | Reach of the fingers past the grasp point along the approach direction, in meters |
| `score` `(G,)` | Higher values are better. `score_kind` names the quantity. The score is not a calibrated probability. |
| `frame` | `camera`: the optical frame of the depth sensor, x right, y down, z forward |

</div>

<div class="gp-keys" markdown>

| Item | Behavior |
|---|---|
| Order | Grasps are returned in the order of the detector. `sort_by_score()` sorts them. |
| Seeds | Point sampling and the random draws of the detector are seeded per call from `data.<split>.dataset.seed` and `runtime.seed`. `seed=` sets both. |
| Post-processing | `collision_filter=True` applies the variant of the config that holds a collision filter, `cd` in the shipped configs. `variant="name"` applies a chain of `evaluation.variants`. The collision filter tests the gripper against the observed points. |
| Stages | `inferencer.observe(...)` returns the `Observation` of the model. `inferencer.predict(observation)` returns the grasps. |
| Warnings | A difference from the test pipeline, such as a missing mask, raises an `InferenceWarning` once per inferencer. |
| Export | `to_graspnet_array()` returns the 17 columns of `graspnetAPI`: score, width, height, depth, rotation (9, row-major), translation (3), object id |
| Frames | `grasps.transform(base_from_camera, frame="base")` applies a 4 × 4 transform, for example a hand-eye calibration |

</div>

## Browser interface {#run-in-the-browser}

```bash
grasppanda explore --weights-dir ~/grasppanda_weights
```

`grasppanda explore` serves the [explorer](../explorer/index.md) on `127.0.0.1`. With
weights, its **Run** tab runs a method on the example scene or on an uploaded depth image
with its intrinsics. HGGD also requires the color image.

![Run tab of grasppanda explore with GraspNet-baseline and released weights on the example scene: the steps, the picture of the 30 grasps of highest score, the grasp counts and the ten grasps of highest score](../assets/explore-run.webp){ .gp-shot }

The page shows the steps of the run, the picture of `grasppanda demo`, the ten grasps of
highest score, the grasp counts after each post-processing step, downloads of `grasps.npy`
and the picture, and the equivalent commands. On the
[documentation site](../explorer/index.md), the tab is disabled.

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--weights-dir DIR` | Lists each `.pth`, `.pt`, `.tar` and `.ckpt` file under `DIR` in the Run tab |
| `--weights NAME=PATH` | Adds one weights file under a name. The option can be repeated. |
| `--device NAME` | `auto`, `cpu`, `cuda` or `cuda:N` |
| `--port PORT` | Port on `127.0.0.1` |
| `--no-browser` | Starts the server without a browser window |
| `--save-dir DIR` | Folder for composed configs saved from the page |

</div>

<div class="gp-keys" markdown>

| Item | Behavior of the server |
|---|---|
| Address | Listens on `127.0.0.1` and checks the Host and Origin headers of a request |
| Weights | Reads the files named on its command line. The page selects one of them. |
| Uploads | At most 20 MB and 4096 pixels per side, decoded in a temporary folder that is removed after the run |
| Runs | One run at a time, one frame per run, no training |
| Composed selection | With a selection of *Build a combination*, the tab also runs the composed config. The weights must match the composed model. |
| Run time | 7.9 s for the first run of GSNet on the example scene on one RTX A6000, including model construction and the loading of the weights. The model stays in memory for the next run of the method. |

</div>
