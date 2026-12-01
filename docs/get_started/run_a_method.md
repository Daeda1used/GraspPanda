# Inference with released weights

Each library method runs with its released weights. The weights are downloaded from their
source, converted to a GraspPanda checkpoint with `tools/convert_checkpoint.py` and passed to
`grasppanda demo`. No dataset is required.

## Methods

<div class="gp-keys" markdown>

| Method | Input | Extra | Config |
|---|---|---|---|
| [GraspNet-baseline](../methods/graspnet_baseline.md#run-in-five-minutes) | depth | none | `graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e` |
| [GSNet](../methods/gsnet.md#run-in-five-minutes) | depth | `spconv` | `gsnet/gsnet_sunet14_g1b-realsense_10e` |
| [Scale-Balanced-Grasp](../methods/scale_balanced_grasp.md#run-in-five-minutes) | depth | none | `scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e` |
| [EconomicGrasp](../methods/economicgrasp.md#run-in-five-minutes) | depth | `spconv` | `economicgrasp/economicgrasp_sunet14_g1b-realsense_10e` |
| [FineGrasp](../methods/finegrasp.md#run-in-five-minutes) | depth | `spconv` | `finegrasp/finegrasp_sunet14_g1b-realsense_10e` |
| [HGGD](../methods/hggd.md#run-in-five-minutes) | RGB-D | none | `hggd/hggd_r34w8_g1b-realsense_15e` |

</div>

Each method page gives the download URL, the SHA-256, the conversion command and the license
of the released weights. `spconv` stands for the `spconv-*` extra of the PyTorch build
([Installation](installation.md#sparse-convolution)).

## Example

```bash
curl -LO https://github.com/iSEE-Laboratory/EconomicGrasp/releases/download/v1/economicgrasp_realsense.tar
python -m tools.convert_checkpoint economicgrasp_realsense.tar economicgrasp_realsense.pth \
    --source-format economicgrasp --camera realsense
grasppanda demo economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
    --weights economicgrasp_realsense.pth --example --collision-filter
```

<div class="gp-keys" markdown>

| Command | Result |
|---|---|
| `curl` | Released weights of EconomicGrasp for the RealSense camera |
| `tools.convert_checkpoint` | GraspPanda checkpoint `economicgrasp_realsense.pth` with the tensors of the download |
| `grasppanda demo` | Grasps on the example scene after the collision filter of the config |

</div>

`tools/convert_checkpoint.py` is a file of the repository and is not installed with the
package.

## Output

`demo` writes its files to `work_dirs/<config name>/demo/`. `--out DIR` selects another
folder.

<div class="gp-keys" markdown>

| File | Content |
|---|---|
| `grasps.npy` | Grasps as a `(G, 17)` float32 array in the layout of `graspnetAPI`, sorted by score, in the camera frame, in meters |
| `grasps.png` | Point cloud with the 30 grasps of highest score. `--top-k K` sets the number. |
| `grasps.gif` | The same view as an animation |
| `example/` | With `--example`: `depth.png`, `rgb.png`, `mask.png` and `intrinsics.txt` of the scene |

</div>

## Example scene

![Color image and depth image of the example scene with six geometric primitives on a table](../assets/example-scene.png)

`--example` selects a synthetic table-top scene that is part of the package. It holds six
geometric primitives on a table, rendered as a 1280 × 720 depth image in millimeters with a
color image, the camera intrinsics and an object mask. The scene has no sensor noise and no
grasp labels.

## Depth images, point clouds and dataset frames

<div class="gp-keys" markdown>

| Input | Options |
|---|---|
| Depth image | `--depth FILE --intrinsics fx,fy,cx,cy`, optional `--rgb`, `--mask`, `--depth-scale`, `--table-from-camera` |
| Point cloud | `--points FILE` with a `.npy`, `.ply` or `.pcd` file in the camera frame, in meters |
| Dataset frame | `--frame graspnet1b:scene_0100/realsense/0000` |

</div>

```bash
grasppanda demo <method config> --weights <converted file> \
    --depth depth.png --intrinsics fx,fy,cx,cy \
    --workspace -0.25 -0.2 0.35 0.25 0.2 0.8
```

`--workspace` keeps the points inside a box of the camera frame, given in meters. The test
pipelines of GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp and FineGrasp crop
the point cloud to the objects. HGGD reads the whole image and requires the color image
registered to the depth image. For HGGD, add `--rgb rgb.png` and omit `--workspace`.

The released weights are trained on GraspNet-1Billion, which is recorded with a RealSense D435
and an Azure Kinect camera. [Inference](../user_guides/inference.md#your-own-camera) describes
units, depth scale, masks and error messages.

## Python API

```python
from grasppanda import GraspInferencer
from grasppanda.apis import example_scene
scene = example_scene()  # the scene of --example
inferencer = GraspInferencer(
    "economicgrasp/economicgrasp_sunet14_g1b-realsense_10e",
    "economicgrasp_realsense.pth")
grasps = inferencer(
    depth=scene.depth, intrinsics=scene.intrinsics,
    depth_scale=scene.depth_scale, mask=scene.mask,
    table_from_camera=scene.table_from_camera, collision_filter=True,
)
print(len(grasps), grasps.sort_by_score().to_graspnet_array()[:3])
```

`GraspInferencer` runs the test pipeline of the config and returns a `GraspGroup` in the
camera frame, in meters. It accepts a depth image, a point cloud or a dataset frame
([Inference](../user_guides/inference.md#from-python)).

## Browser interface

```bash
grasppanda explore --weights-dir <folder>
```

`explore` serves a page on `127.0.0.1` that runs a method on the example scene or on an
uploaded depth image. The page lists the weights files of the folder
([Inference](../user_guides/inference.md#run-in-the-browser)).
