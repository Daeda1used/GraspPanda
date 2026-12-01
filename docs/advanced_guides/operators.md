# Operators and backends

`grasppanda.ops` holds the geometric operators of the models. Each operator has a
pure-PyTorch reference implementation that runs on any device and defines the result.
`furthest_point_sample`, `ball_query`, `cylinder_query` and `knn` also have compiled
C++/OpenMP and CUDA kernels that return the result of the reference.

## Operators

| Operator | Input | Output | Backends |
|---|---|---|---|
| `furthest_point_sample(points, num_samples, *, skip_near_origin, tie_break)` | `(B, N, 3)` or `(N, 3)` | `(B, num_samples)` or `(num_samples,)` indices | reference, compiled |
| `ball_query(query, support, radius, nsample)` | `(B, M, 3)`, `(B, N, 3)` | `(B, M, nsample)` indices, `(B, M)` hit counts | reference, compiled |
| `cylinder_query(query, support, rotation, radius, hmin, hmax, nsample)` | as `ball_query`, and `(B, M, 3, 3)` frames | as `ball_query` | reference, compiled |
| `knn(query, support, k)` | `(B, M, 3)`, `(B, N, 3)` | `(B, M, k)` distances and indices | reference, compiled |
| `box_query`, `gather_points`, `group_points`, `three_interpolate`, `inverse_distance_weights`, `voxelize`, `grasp_nms`, `fibonacci_views`, `healpix_views`, `icosphere_views`, serialization codes | | | reference |

The [API reference](../api/ops.md) documents the arguments of every operator.

## Conventions

| Operator | Rule |
|---|---|
| `furthest_point_sample` | The first sample is index 0. The squared distance is `x² + y² + z²`, added from left to right. `tie_break="lowest_index"` takes the first of equally distant points. `tie_break="pointnet2_cuda"` takes the point the PointNet++ CUDA kernel takes: bit-reversed thread id, then index, with `min(512, 2^⌊log₂N⌋)` threads. `skip_near_origin` never selects a point with squared norm ≤ 1e-3 after the first. |
| `ball_query` | A point is a hit when `d² < radius²`. The first `nsample` hits in index order are returned, and missing slots repeat the first hit. A query without hits returns index 0 in every slot and a count of 0. |
| `cylinder_query` | With `d = Rᵀ(p − q)`, a point is a hit when `hmin < d.x < hmax` and `d.y² + d.z² < radius²`. The axis is column 0 of `rotation`. Ordering and padding follow `ball_query`. |
| `knn` | Neighbors in ascending Euclidean distance. Equidistant neighbors are in index order. Indices start at 0. |

## Backends

| Backend | Implementation | Use |
|---|---|---|
| `reference` | The pure-PyTorch operator | Always available |
| `compiled` | The kernels of `grasppanda._ops` | Requires a built library that passed its self-check on the device. Selecting it without one is an error. |
| `auto` (default) | `compiled` where available, otherwise `reference` | |

The kernels take float32 tensors on a CPU or a CUDA device. The reference runs for other
floating-point types, for `knn` with gradients or with `k > 64`, and for `cylinder_query`
under autocast or with TF32 matrix products.

### Equality with the reference

A kernel returns the indices of the reference and bit-identical distances.

| Check | Scope |
|---|---|
| Self-check | The first time an operator runs on a device, its kernel is compared with the reference on random and lattice clouds with ties, repeated points, empty and oversized neighborhoods and points on the surface of a region. A kernel that differs is not used, and one log line reports it. |
| `tests/unit/test_ops.py` | Every oracle test on both backends |
| `tests/unit/test_ops_equivalence.py`, `tests/integration/test_ops_cuda.py` | Randomized comparisons of the backends on CPU and CUDA |
| `tests/integration/test_<method>_parity.py` | Stage-parity tests of each ported method, with the default backend `auto` |

??? info "Kernel arithmetic"

    | Rule | Implementation |
    |---|---|
    | No fused multiply-add | `-ffp-contract=off` on the host, `__fmul_rn` and `__fadd_rn` on CUDA |
    | Order of three-term sums | The order of the reference. Where the reference calls `sum(-1)`, the order of PyTorch on that device. |
    | Thresholds | Rounded to float32 as PyTorch rounds a Python number compared with a float32 tensor |
    | Root of a kNN distance | Computed by PyTorch from the squared distance of the kernel |
    | NaN and infinite coordinates | As in `torch.minimum`, `argmax` and `sort` |

The reference of `cylinder_query` rotates the offsets with a batched matrix product
through BLAS. The cylinder kernel computes the rotated offset with a bound on the
rounding error and decides only for points outside that band. A query that meets a point
inside the band is computed by the reference.

## Selecting a backend

```yaml
runtime:
  ops: {fps: reference, knn: compiled}
```

`runtime.ops` takes one entry per operator: `fps`, `ball_query`, `cylinder_query`,
`knn`. An operator without an entry uses `auto`. `grasppanda train`, `test` and
`infer` apply the selection at the start of a run.

```python
from grasppanda.ops import backends

backends.configure({"fps": "reference"})   # for this process
with backends.override(knn="reference"):    # within the block
    ...
print(backends.report())
```

```bash
GRASPPANDA_OPS=reference grasppanda test ...
GRASPPANDA_OPS=fps=reference,knn=compiled python my_script.py
```

`GRASPPANDA_OPS` takes precedence over `runtime.ops` and `backends.override`. It takes
one backend for all operators or a list. An operator selects its backend on its first
call on a device and keeps it for the life of the process.

`grasppanda env --json` and the `env.json` of each run record the backend of each
operator on the CPU and on the current CUDA device, with the reason where it differs
from the preference of `auto`:

```json
"ops": {
  "fps": {"requested": "auto", "cpu": "compiled", "cuda": "compiled"},
  "knn": {"requested": "auto", "cpu": "compiled", "cuda": "reference",
          "note": {"cuda": "the compiled library has no kernels for 'cuda' tensors: ..."}},
  "library": {"path": ".../grasppanda_ops_3a33d4588d6dade9.so", "cuda": false,
              "detail": "CPU kernels only (no CUDA 11.x toolkit ...)"}
}
```

## Building the kernels

The kernels are compiled on first use with `torch.utils.cpp_extension` and cached. They
include no PyTorch headers and are called through `ctypes`.

| Requirement | Builds | Without it |
|---|---|---|
| A C++ compiler (`$CXX` or `c++`) and `ninja` | CPU kernels | One log line per process. Every operator runs on the reference. `GRASPPANDA_OPS=reference` suppresses the line. |
| A CUDA toolkit of the major version of the PyTorch build | CUDA kernels | Operators on CUDA tensors run on the reference |

```bash
python -m grasppanda._ops.build            # build if needed, then report
python -m grasppanda._ops.build --force    # rebuild, also after a recorded failure
python -m grasppanda._ops.build --cpu-only
```

| Variable | Effect |
|---|---|
| `GRASPPANDA_OPS_CACHE` | Directory of the compiled libraries. Default: `<cache root>/ops`, with the cache root `$GRASPPANDA_CACHE` or `~/.cache/grasppanda`. |
| `GRASPPANDA_OPS_BUILD=0` | Uses a library only if it is built, and compiles nothing |
| `CUDA_HOME`, `CUDA_PATH` | Location of the CUDA toolkit. `nvcc` on the path and `/usr/local/cuda*` are also searched. A toolkit of the CUDA version of PyTorch is preferred, then one of the same major version. |
| `TORCH_CUDA_ARCH_LIST` | GPU architectures, as for any PyTorch extension |

| Item | Behavior |
|---|---|
| Cache | One directory per PyTorch version, variant (CPU or CUDA), platform and source revision. The package contains no compiled code. |
| CUDA code | Compiled to PTX for the oldest GPU architecture that PyTorch supports and compiled by the driver on first use |
| Failed build | Recorded with its log next to the library and reported in one log line. It is retried after a change of the compiler or with `--force`. A failed CUDA build still yields the CPU kernels. |
| Forked processes | Data-loader workers run the CPU kernels on one thread. The parent process uses `torch.get_num_threads()` threads. |

## Sparse convolution

GSNet, EconomicGrasp and FineGrasp use the sparse-convolution layers of
`grasppanda.ops.sparse`. The backend is spconv, installed with the extra `spconv-*`
([Installation](../get_started/installation.md#sparse-convolution)).

| Item | Definition |
|---|---|
| Sparse tensor | Occupied voxels `[batch, x, y, z]` with one feature row each |
| Kernel weight | `(out_channels, kx, ky, kz, in_channels)`. The kernel axes follow the voxel axes. |
| Layers | `SubMConv3d`, `SparseConv3d`, `SparseInverseConv3d`, `BatchNorm`, `ReLU`, and `Linear` as the 1×1 convolution |

spconv is imported on first use. A layer without spconv raises an error that names the extra.

## Benchmark

```bash
python tools/bench_ops.py                     # operators on CUDA
python tools/bench_ops.py --device cpu --repeats 3
python tools/bench_ops.py --models            # PointNet++ encoder and GSNet
```

| Setting | Value |
|---|---|
| GPU | One RTX A6000, PyTorch 2.7.1+cu118 |
| CPU | 4 threads |
| Inputs | Synthetic table-top clouds. GSNet: recorded GraspNet-1Billion test frames with the released weights. |
| Repeats | 7 on CUDA, 3 on the CPU. Both backends run back to back in each repeat. |
| Cells | Minimum / median in milliseconds. The device is synchronized around each call. |
| Ratio | Median of the ratios of each pair of runs |

| Case | Batch | `reference` (ms) | `compiled` (ms) | Ratio |
|---|---:|---:|---:|---:|
| PointNet2 backbone forward, 20000 points | 1 | 138.76 / 151.57 | 28.30 / 33.90 | 4.3x |
| PointNet2 backbone forward, 20000 points | 4 | 178.48 / 202.99 | 40.94 / 46.77 | 4.2x |
| GSNet.predict, 15000 points per frame | 1 | 122.85 / 130.97 | 21.72 / 41.19 | 3.3x |
| GSNet.predict, 15000 points per frame | 4 | 137.18 / 171.34 | 39.04 / 59.69 | 2.6x |

??? info "Operators on CUDA"

    | Case | Batch | `reference` (ms) | `compiled` (ms) | Ratio |
    |---|---:|---:|---:|---:|
    | fps: 1024 of 3000, ties: first | 1 | 55.87 / 57.80 | 2.02 / 2.54 | 25.7x |
    | fps: 1024 of 3000, ties: PointNet++ kernel | 1 | 88.67 / 91.55 | 3.03 / 3.31 | 29.1x |
    | fps: 1024 of 8000, ties: first | 1 | 55.56 / 56.09 | 4.49 / 6.44 | 8.6x |
    | fps: 1024 of 8000, ties: PointNet++ kernel | 1 | 88.41 / 89.02 | 4.86 / 6.24 | 14.2x |
    | fps: 1024 of 15000, ties: first | 1 | 55.60 / 55.99 | 9.67 / 10.40 | 5.4x |
    | fps: 1024 of 15000, ties: PointNet++ kernel | 1 | 88.42 / 88.69 | 9.08 / 10.98 | 8.1x |
    | cylinder_query: 1024 x 1024 seeds, 16 neighbors | 1 | 1.57 / 1.66 | 0.30 / 0.31 | 5.1x |
    | ball_query: 1024 x 15000, 16 neighbors | 1 | 3.54 / 3.95 | 0.30 / 0.40 | 11.6x |
    | cylinder_query: 1024 x 15000, 16 neighbors | 1 | 8.36 / 9.50 | 0.32 / 0.87 | 11.2x |
    | ball_query: 1024 x 15000, 64 neighbors | 1 | 2.50 / 4.17 | 0.23 / 0.58 | 8.0x |
    | cylinder_query: 1024 x 15000, 64 neighbors | 1 | 8.81 / 9.53 | 0.95 / 1.20 | 8.2x |
    | knn: 15000 x 1024, k=3 | 1 | 4.15 / 4.39 | 0.26 / 0.41 | 12.4x |
    | knn: 1024 x 15000, k=1 | 1 | 6.85 / 7.95 | 0.30 / 0.42 | 16.6x |
    | ball_query: 1024 x 20000, 16 neighbors | 1 | 3.86 / 5.12 | 0.74 / 1.17 | 4.2x |
    | cylinder_query: 1024 x 20000, 16 neighbors | 1 | 17.37 / 22.52 | 1.64 / 2.17 | 10.4x |
    | ball_query: 1024 x 20000, 64 neighbors | 1 | 4.74 / 5.22 | 0.49 / 1.26 | 4.1x |
    | cylinder_query: 1024 x 20000, 64 neighbors | 1 | 13.92 / 17.35 | 1.27 / 1.62 | 8.6x |
    | knn: 20000 x 1024, k=3 | 1 | 4.64 / 6.64 | 0.42 / 0.78 | 10.1x |
    | knn: 1024 x 20000, k=1 | 1 | 11.78 / 13.46 | 0.67 / 0.89 | 13.5x |
    | fps: 1024 of 3000, ties: first | 4 | 53.82 / 54.23 | 2.03 / 2.10 | 25.8x |
    | fps: 1024 of 3000, ties: PointNet++ kernel | 4 | 89.66 / 93.41 | 2.34 / 3.07 | 29.2x |
    | fps: 1024 of 8000, ties: first | 4 | 54.52 / 56.22 | 4.33 / 5.60 | 10.0x |
    | fps: 1024 of 8000, ties: PointNet++ kernel | 4 | 89.82 / 94.32 | 4.94 / 7.00 | 13.3x |
    | fps: 1024 of 15000, ties: first | 4 | 55.83 / 58.59 | 8.23 / 9.76 | 6.6x |
    | fps: 1024 of 15000, ties: PointNet++ kernel | 4 | 89.23 / 92.71 | 8.61 / 11.31 | 8.2x |
    | cylinder_query: 1024 x 1024 seeds, 16 neighbors | 4 | 2.40 / 2.41 | 0.14 / 0.14 | 17.4x |
    | ball_query: 1024 x 15000, 16 neighbors | 4 | 11.69 / 12.72 | 0.31 / 0.40 | 32.4x |
    | cylinder_query: 1024 x 15000, 16 neighbors | 4 | 41.30 / 46.58 | 0.65 / 1.00 | 46.7x |
    | ball_query: 1024 x 15000, 64 neighbors | 4 | 10.66 / 13.88 | 0.48 / 0.68 | 20.3x |
    | cylinder_query: 1024 x 15000, 64 neighbors | 4 | 48.22 / 55.53 | 0.97 / 1.88 | 37.5x |
    | knn: 15000 x 1024, k=3 | 4 | 15.05 / 18.48 | 0.84 / 1.20 | 13.1x |
    | knn: 1024 x 15000, k=1 | 4 | 29.47 / 32.34 | 0.41 / 0.62 | 54.5x |
    | ball_query: 1024 x 20000, 16 neighbors | 4 | 16.28 / 18.17 | 0.45 / 0.87 | 23.6x |
    | cylinder_query: 1024 x 20000, 16 neighbors | 4 | 52.57 / 59.43 | 0.67 / 0.91 | 58.3x |
    | ball_query: 1024 x 20000, 64 neighbors | 4 | 15.67 / 19.60 | 0.61 / 1.03 | 19.1x |
    | cylinder_query: 1024 x 20000, 64 neighbors | 4 | 52.46 / 70.64 | 1.03 / 1.21 | 53.8x |
    | knn: 20000 x 1024, k=3 | 4 | 18.88 / 21.17 | 1.07 / 1.43 | 14.5x |
    | knn: 1024 x 20000, k=1 | 4 | 38.52 / 44.77 | 0.54 / 0.66 | 62.1x |

??? info "Operators on the CPU, selected cases"

    | Case | Batch | `reference` (ms) | `compiled` (ms) | Ratio |
    |---|---:|---:|---:|---:|
    | fps: 1024 of 3000, ties: first | 1 | 36.42 / 36.59 | 1.52 / 1.52 | 24.0x |
    | fps: 1024 of 15000, ties: first | 1 | 62.96 / 67.61 | 7.43 / 7.43 | 9.1x |
    | fps: 1024 of 15000, ties: PointNet++ kernel | 1 | 109.69 / 114.88 | 14.25 / 14.26 | 8.0x |
    | fps: 1024 of 15000, ties: PointNet++ kernel | 4 | 750.58 / 777.96 | 14.36 / 14.39 | 54.1x |
    | cylinder_query: 1024 x 1024 seeds, 16 neighbors | 1 | 16.95 / 18.18 | 1.87 / 1.90 | 9.7x |
    | ball_query: 1024 x 20000, 16 neighbors | 1 | 118.66 / 156.01 | 0.62 / 0.62 | 252.7x |
    | ball_query: 1024 x 20000, 64 neighbors | 1 | 122.85 / 182.34 | 2.03 / 2.06 | 60.5x |
    | cylinder_query: 1024 x 20000, 16 neighbors | 1 | 207.94 / 247.31 | 4.35 / 4.52 | 50.7x |
    | cylinder_query: 1024 x 20000, 64 neighbors | 1 | 219.31 / 230.34 | 13.26 / 54.79 | 4.9x |
    | knn: 20000 x 1024, k=3 | 1 | 655.94 / 793.83 | 20.55 / 22.15 | 38.6x |
    | knn: 1024 x 20000, k=1 | 1 | 999.58 / 1012.06 | 14.89 / 15.31 | 66.1x |
    | ball_query: 1024 x 20000, 64 neighbors | 4 | 594.42 / 658.26 | 7.01 / 7.04 | 93.9x |
    | cylinder_query: 1024 x 20000, 64 neighbors | 4 | 810.68 / 937.14 | 48.78 / 50.09 | 17.6x |
    | knn: 1024 x 20000, k=1 | 4 | 2875.05 / 3010.67 | 61.12 / 73.31 | 45.7x |

## Adding a kernel

- A change of behavior is made in the reference first, with an oracle test in
  `tests/unit/test_ops.py`.
- A kernel is accepted when it returns identical indices and bit-identical distances in
  `tests/unit/test_ops_equivalence.py` and `tests/integration/test_ops_cuda.py`, and the
  stage-parity tests pass with it as the default.
- The self-check of a new kernel is added to `grasppanda/ops/backends.py`.
- Arithmetic of the reference that a kernel cannot reproduce, such as a BLAS call or a
  function that is not correctly rounded, is computed by PyTorch or handed back to the
  reference.
