# Data loading

`SampleGraspLabels` keeps a subset of the label points of each object in a training frame
and provides their dense label grids. Its option `grids` sets where the grids are read:
in the data-loader worker (`dense`) or during label matching (`deferred`).

The training recipes of GraspNet-baseline, GSNet and Scale-Balanced-Grasp contain
`SampleGraspLabels`. EconomicGrasp, FineGrasp and HGGD train on other label assets
([Label assets](../user_guides/datasets.md#label-assets)).

## Label grids

The label grid of GraspNet-1Billion has 300 views, 12 in-plane angles and 4 depths, and
holds 14,400 grasps per label point. One grid of one label point is 57.6 kB.
GraspClutter6D uses the same label grid.

| Grid | Shape | Type | Content |
|---|---|---|---|
| `scores` | `(P, 300, 12, 4)` | float32 | Minimum friction coefficient for force closure. Lower is better, values ≤ 0 are invalid. |
| `widths` | `(P, 300, 12, 4)` | float32 | Gripper width in meters |
| `collision` | `(P, 300, 12, 4)` | bool | Collision in the scene, with `collision: attach` |
| `tolerance` | `(P, 300, 12, 4)` | float32 | Grasp tolerance in meters, for datasets configured with tolerance labels |

The label store holds the grids as uncompressed `.npy` files that are opened as read-only
memory maps. Collision grids are bit-packed, eight grasps per byte. `grasppanda prepare`
builds the store ([Datasets](../user_guides/datasets.md)).

## Options

```yaml
transforms:
  - type: SampleGraspLabels
    point_fraction: 0.25
    min_points: 300
    collision: zero_scores
    grids: deferred
```

| Option | Values | Effect |
|---|---|---|
| `point_fraction` | `(0, 1]` | Fraction of the label points of an object to keep |
| `min_points` | integer | Minimum number of label points to keep, or all of an object with fewer |
| `collision` | `zero_scores`, `attach`, `ignore` | `zero_scores` sets the score and tolerance of a colliding grasp to 0. `attach` returns the mask as `collision`. `ignore` reads no collision grid. |
| `visible_within` | meters or `null` | Draws only label points within this distance of a sampled point of the same object |
| `grids` | `dense` (default), `deferred` | Where the grids of the kept label points are read |

The shipped dataset configs set `grids: deferred`.

## Storage modes

| Step | `grids: dense` | `grids: deferred` |
|---|---|---|
| Data-loader worker | Copies the grids of the kept label points out of the store | Records the files and rows of the kept label points |
| Sample | `ObjectGraspLabels.scores`, `widths`, `collision`, `tolerance` as tensors | `ObjectGraspLabels.deferred`, a `DeferredGraspLabels` reader of a few kilobytes |
| `batch.to(device)` | Moves poses, label points and grids | Moves poses and label points |
| Label matching | Indexes the tensors at the matched label points | Reads the rows of the matched label points from the store |

Both modes keep the same label points, object poses, point labels and random draws, and
the assigners return the same matched labels. `tests/unit/test_data_deferred_labels.py`
and `tests/integration/test_deferred_labels.py` compare the two modes.

`SampleGraspLabels.config()` omits `grids`, and assets derived from a data recipe serve
both modes. `grids` is part of the config hash. Resuming a run in the other mode requires
`runtime.allow_config_mismatch=true`.

### Deferred read

`DeferredGraspLabels.gather` reads one grid for the requests of all objects of a batch:

1. The matched pairs of object and label point move to the host in one transfer.
2. Each distinct row is copied once, in file order, from the memory map into one
   page-locked buffer.
3. The buffer moves to the device in one transfer. Bit-packed collision rows are unpacked
   on the device.
4. On the device, the rows are expanded to the seeds that share them.

Widths and tolerance at the chosen view are read cell by cell, 48 values per seed.

## Python API

```python
from grasppanda.structures.observation import gather_grids

# request k reads label point rows[k] of objects[owner[k]]
scores = gather_grids(objects, "scores", owner, rows)          # (K, V, A, D)
widths = gather_grids(objects, "widths", owner, rows, views)   # (K, A, D) at views[k]
mask = gather_grids(objects, "collision", owner, rows)         # (K, V, A, D) or None
```

`objects` may hold the objects of all frames of a batch, and one call reads them all.
The methods `gather_scores(rows)`, `gather_widths(rows, views)`,
`gather_collision(rows)` and `gather_tolerance(rows, views)` read the grids of one
object. `labels.dense()` returns the labels with every grid as a tensor.

`labels.scores` is `None` for deferred labels. An assigner that indexes the tensors
directly requires `grids: dense`. A label source of another store supports `deferred`
when its `defer(rows, collision=...)` method returns an implementation of
`grasppanda.structures.observation.DeferredGrids`: the properties `shape`,
`has_collision` and `has_tolerance` and the class method
`gather(readers, name, owner, rows, views)`.

## Process resources

| Resource | Behavior |
|---|---|
| Open files | A process keeps one memory map per label file it has read, at most half of the limit on open files (`ulimit -n`) and at most 4096. A training on GraspNet-1Billion reads 220 files. Beyond the limit, maps are closed and opened again. |
| Page-locked memory | The buffer grows to the largest read, about 300 MiB for 4096 seeds, and is kept for the life of the process |
| Page cache | The label files are file-backed pages shared by all processes that map them |
| Read-ahead | When a process opens a label file for the first time, one of two background threads reads the file once from start to end. `GRASPPANDA_LABEL_READ_AHEAD=0` disables it. |
| Data-loader workers | A forked worker starts without the memory maps and the read-ahead threads of its parent |

## Benchmark

```bash
python -m tools.bench_data gsnet/gsnet_sunet14_g1b-realsense_10e \
    --grids dense deferred --scenes 8 --iterations 24 --warmup 16 --repeats 3
```

| Setting | Value |
|---|---|
| GPU | One RTX A6000 |
| Data | First eight scenes of the GraspNet-1Billion training split, RealSense, label store in the page cache |
| Loader | 4 workers, 24 timed batches after 16 warm-up batches |
| Batch size | GraspNet-baseline 2, GSNet 4, Scale-Balanced-Grasp 2 |
| Scale statistic | Scale-Balanced-Grasp: histogram of 64 frames (shipped config: 3200) |
| Cells | Best / median of three repeats. Both modes run in each repeat on the same frames with the same initial weights. |
| Stage times | The device is synchronized around each part of an iteration |

=== "GraspNet-baseline"

    | Measure | `dense` | `deferred` |
    |---|---:|---:|
    | Loader, frames/s | 7.35 / 7.20 | 39.1 / 29.6 |
    | Batch as it leaves a worker, MiB | 805 | 1.17 |
    | Time to the first batch, s | 3.61 / 3.84 | 1.37 / 1.52 |
    | `batch.to(device)`, ms | 155 / 181 | 2.31 / 2.59 |
    | Forward, ms | 77.8 / 79.2 | 103 / 109 |
    | Assigner within the forward pass, ms | 14.4 / 15.3 | 40.9 / 43.6 |
    | Backward, ms | 49.0 / 50.5 | 49.2 / 49.4 |
    | Optimizer step, ms | 2.33 / 2.45 | 2.26 / 3.13 |
    | Iteration, s | 0.51 / 0.52 | 0.16 / 0.17 |
    | Wait for the loader within an iteration, s | 0.26 / 0.27 | 0.02 / 0.02 |

=== "GSNet"

    | Measure | `dense` | `deferred` |
    |---|---:|---:|
    | Loader, frames/s | 7.80 / 7.15 | 35.9 / 34.8 |
    | Batch as it leaves a worker, MiB | 1409 | 2.77 |
    | Time to the first batch, s | 4.92 / 5.75 | 1.22 / 1.27 |
    | `batch.to(device)`, ms | 341 / 353 | 2.94 / 3.00 |
    | Forward, ms | 68.1 / 73.2 | 102 / 108 |
    | Assigner within the forward pass, ms | 18.9 / 20.0 | 50.8 / 51.9 |
    | Backward, ms | 79.5 / 80.6 | 77.2 / 78.1 |
    | Optimizer step, ms | 2.78 / 2.84 | 2.73 / 2.98 |
    | Iteration, s | 0.97 / 0.99 | 0.22 / 0.24 |
    | Wait for the loader within an iteration, s | 0.51 / 0.54 | 0.05 / 0.05 |

=== "Scale-Balanced-Grasp"

    | Measure | `dense` | `deferred` |
    |---|---:|---:|
    | Loader, frames/s | 7.37 / 7.03 | 31.7 / 28.4 |
    | Batch as it leaves a worker, MiB | 805 | 1.18 |
    | Time to the first batch, s | 5.59 / 5.83 | 1.82 / 1.94 |
    | `batch.to(device)`, ms | 149 / 159 | 3.57 / 4.09 |
    | Forward, ms | 134 / 139 | 169 / 173 |
    | Assigner within the forward pass, ms | 18.5 / 18.7 | 53.1 / 55.7 |
    | Backward, ms | 132 / 136 | 130 / 135 |
    | Optimizer step, ms | 2.90 / 3.15 | 2.25 / 2.80 |
    | Iteration, s | 0.48 / 0.53 | 0.31 / 0.31 |
    | Wait for the loader within an iteration, s | 0.20 / 0.22 | 0.02 / 0.03 |

[`tools/bench_data.py`](https://github.com/Daeda1used/GraspPanda/blob/main/tools/bench_data.py)
measures the loader alone (`loader`), an iteration part by part (`stages`) and the
training loop without added synchronization (`iteration`).
