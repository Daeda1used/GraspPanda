# Data contracts

The dataclasses of `grasppanda.structures` carry data between datasets, the stages of a
detector, post-processors and evaluators. Each structure checks its shapes when it is
built and raises `ContractError` with the name of the field.

| Structures | Used by |
|---|---|
| `Observation`, `Supervision`, `Batch`, `GraspGroup` | All detectors |
| `PointSet`, `PointFeatures`, `SeedSet`, `ApproachSet`, `GroupFeatures` | Seed-based detectors: GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp, FineGrasp |
| `ImagePredictions`, `PartialGraspSet`, `RegionSet` | HGGD, in `grasppanda/models/detectors/hggd/structures.py` |

## Detector interface

```python
losses = model.loss(observation, supervision)  # dict of named scalar tensors
grasps = model.predict(observation)            # list of GraspGroup, one per frame
```

`predict` receives an `Observation` only. Ground truth reaches a model through the
`supervision` argument of `loss`. Entries of the `loss` result whose key starts with
`loss/` are summed by the trainer, and the other entries are logged as metrics.

## Observation

An `Observation` holds a batch of `B` frames. `N` is the number of points of all frames
together.

| Field | Shape and type | Content |
|---|---|---|
| `keys` | list of `B` `SampleKey` | Dataset, scene, camera and frame of each frame |
| `intrinsics` | `(B, 3, 3)` float32 | Camera matrices |
| `depth` | `(B, H, W)` | Depth in meters, zero where invalid |
| `rgb` | `(B, 3, H, W)` float32 | Color in `[0, 1]` |
| `points` | `PointSet`, `(N, 3)` float32 | Scene points the network reads, camera frame, meters |
| `point_feats` | `(N, C)` | Input features aligned with `points` |
| `full_points` | `PointSet` | The cloud before sub-sampling, for post-processors. It is not a network input. |
| `masks` | `dict[str, Mask]` | Per-point boolean masks aligned with `points`, each with a `Provenance` |
| `provenance` | `dict[str, Provenance]` | Origin of inputs that shaped the observation, for example `workspace` |

`Provenance` takes the values `sensor`, `calibration`, `predicted` and `ground_truth`.
`observation.gt_assisted()` lists the inputs with provenance `ground_truth`, and each
result record stores this list. The workspace crop of the seed-based methods on
GraspNet-1Billion is derived from the ground-truth segmentation and is recorded as
`{"workspace": "ground_truth"}`.

## Supervision

| Field | Content |
|---|---|
| `objects` | Per frame, one `ObjectGraspLabels` per object instance |
| `point_labels` | Named `(N,)` labels aligned with `observation.points`: `objectness`, `instance` and, if configured, `graspness` |
| `extras` | Method-specific targets, one list entry per frame. Compact labels are stored under `compact_labels`, per-view grasps under `view_grasps`. |

`ObjectGraspLabels` holds the dense labels of one object instance. `P` is the number of
kept label points, and `(V, A, D)` is the label grid of 300 views, 12 in-plane angles
and 4 depths.

| Field | Shape and type | Content |
|---|---|---|
| `object_id` | int | Dataset id of the object model |
| `pose` | `(4, 4)` | Object-to-camera transform of the frame |
| `points` | `(P, 3)` | Label points in the object frame |
| `scores` | `(P, V, A, D)` float32 | Minimum friction coefficient for force closure. Lower is better, values ≤ 0 are invalid. |
| `widths` | `(P, V, A, D)` float32 | Gripper width in meters |
| `collision` | `(P, V, A, D)` bool | Collision of the grasp in the scene, optional |
| `tolerance` | `(P, V, A, D)` float32 | Grasp tolerance in meters, optional |
| `deferred` | `DeferredGrids` | Reader of the grids in place of the tensors |

Labels hold either the tensors (dense) or the reader (deferred). `gather_grids` and
the `gather_*` methods return the same values for both
([Data loading](data_loading.md)).

## Points and features

| Structure | Content and invariant |
|---|---|
| `PointSet` | `(N, 3)` coordinates, `(B + 1,)` batch offsets, a reference frame and a unique `id`. A subset created with `subset()` records `parent_id` and `parent_index`. |
| `PointFeatures` | `(N, C)` features bound to one `PointSet`. `feats.expect(points, user=...)` raises if the features belong to another set. |

Every scene encoder returns `PointFeatures`. A backbone with `output: "dense"` returns
features on the input point set, and a backbone with `output: "subsampled"` returns
them on a child set.

## Stage outputs

`M` is the number of seeds of all frames together.

| Structure | Produced by | Content |
|---|---|---|
| `SeedSet` | Proposal | `(M, 3)` seeds as a `PointSet`, `(M, C)` features, named `(M,)` scores such as `graspness` or `objectness`, and a `(M,)` validity mask for padding |
| `ApproachSet` | View stage | `(M, 3)` approach directions, `(M, 3, 3)` crop frames, `(M,)` view indices and the view logits |
| `GroupFeatures` | Grouper | Features with named axes, for example `("seed", "channel")` or `("seed", "depth", "channel")` |
| `GraspGroup` | Head bundle | The grasps of one frame |

A head bundle declares the axes it reads in `in_axes`, and `GroupFeatures.expect`
raises on another layout.

## HGGD structures

HGGD reads an RGB-D image. Its image network proposes partial grasps, each with an image
pixel, an in-plane angle, a width, a depth offset and a score (`PartialGraspSet`). Its
region stage lifts them to point regions (`RegionSet`), and its anchor head returns a
`GraspGroup`.

These structures are private to the detector. The image encoder of HGGD is a registered
slot (`grasppanda.models.image_encoders.base.ImageEncoder`). It maps an image to a list
of feature maps.

## GraspGroup

Geometry follows GraspNet-1Billion. `G` is the number of grasps, and lengths are in meters.

| Field | Shape | Content |
|---|---|---|
| `translation` | `(G, 3)` | Grasp point in `frame` |
| `rotation` | `(G, 3, 3)` | Proper rotation. Column 0 is the approach axis, column 1 the closing axis, column 2 the finger-height axis. |
| `width` | `(G,)` | Jaw opening along the closing axis |
| `depth` | `(G,)` | Insertion depth past the grasp point along the approach axis |
| `score` | `(G,)` | Ranking score, higher is better. `score_kind` names its meaning. |
| `height` | `(G,)` | Finger height, by default that of the gripper |
| `object_id` | `(G,)` int64 | Object instance, `-1` when unknown |
| `frame`, `gripper`, `score_kind`, `key` | | Reference frame, gripper geometry, score semantics, `SampleKey` |

```python
grasps.validate()           # finite values, orthonormal rotations with det +1, widths >= 0
grasps.sort_by_score()      # stable sort: equal scores keep their order
grasps.to_graspnet_array()  # (G, 17) float32: score, width, height, depth, R (9), t (3), object id
```

`GraspGroup.empty()` is a valid prediction without grasps. Prediction files store the
`(G, 17)` array of each frame as `scene_XXXX/<camera>/NNNN.npy`.

## Operators

`grasppanda.ops` holds the geometric operators: furthest point sampling, ball,
cylinder and box queries, kNN, grasp NMS, voxelization and view templates. Each has a
pure-PyTorch reference implementation. [Operators and backends](operators.md) lists
their conventions and the compiled backends.
