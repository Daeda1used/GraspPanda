# GraspNet-baseline

[GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping](https://openaccess.thecvf.com/content_CVPR_2020/html/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.html)
(CVPR 2020) · [official implementation](https://github.com/graspnet/graspnet-baseline) at `fb2f089` ·
[GraspNet-baseline license](https://github.com/graspnet/graspnet-baseline/blob/fb2f089a9515d2a5e433b28b53827c1c914437f2/LICENSE)
(non-commercial research use)

GraspNet-baseline predicts 6-DoF parallel-jaw grasps from a single-view point cloud. A PointNet++
encoder samples seed points, an approach network scores objectness and 300 approach views per
seed, and a grasp network predicts score, in-plane angle, width and tolerance at four depths
along the selected view. This folder runs the official implementation with the released
RealSense weights on the RealSense test split of GraspNet-1Billion, with the collision filter of
`test.py` (threshold 0.01).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 47.47 | 47.84 |
| test seen, collision filter on | AP0.8 (%) | 55.90 | 56.32 |
| test seen, collision filter on | AP0.4 (%) | 41.33 | 41.66 |
| test similar, collision filter on | AP (%) | 42.27 | 42.76 |
| test similar, collision filter on | AP0.8 (%) | 51.01 | 51.67 |
| test similar, collision filter on | AP0.4 (%) | 35.40 | 35.79 |
| test novel, collision filter on | AP (%) | 16.61 | 16.94 |
| test novel, collision filter on | AP0.8 (%) | 20.84 | 21.23 |
| test novel, collision filter on | AP0.4 (%) | 8.30 | 8.66 |

<!-- results:end -->

Reported values: row "In repo" of the RealSense table in the README of the official
implementation (collision filter, threshold 0.01).

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # code, env, weights, infer, score
bash run.sh infer     # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `fb2f089` and applies [`code.patch`](code.patch). | — |
| `env` | Creates the conda environment `repro-baseline` as a clone of `repro-pcr` and builds the `pointnet2` and `knn` operators of the cloned repository. | 2 min with `repro-pcr` present |
| `weights` | Downloads `checkpoint-rs.tar` (12.5 MB) and verifies its SHA-256. | — |
| `infer` | Runs `test.py` on scenes 100-189 (23,040 frames) and writes the predictions to `out/dump_rs/`. | 4.5 h |
| `score` | Scores test seen, test similar and test novel with `python -m tools.compare_with_official` on the CPU. Writes AP, AP0.8 and AP0.4 of each split to `out/score_rs_<split>.json`. | 3 to 4 min per split |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`,
  in the layout of the official download ([dataset guide](../../../docs/user_guides/datasets.md)).
  `infer` reads the RealSense images of scenes 100-189. `score` reads `models/` and `dex_models/`.
- Environment: conda environment `repro-baseline` with Python 3.8 and PyTorch 1.13.1 (CUDA 11.7),
  cloned from `repro-pcr`. If `repro-pcr` does not exist, `env` first runs the `code` and `env`
  stages of the [PCR reproduction](../pcr/).
- CUDA toolkit: CUDA 11.x in `CUDA_HOME` for the operator build. `env` exits before it creates
  anything if `$CUDA_HOME/bin/nvcc` is not a CUDA 11.x compiler.
- GraspPanda: installed in the active environment for `score` and `all`. Run `pip install -e .`
  from the repository root ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 1.7 GB (`infer`).
- Disk: `code/` 6 MB, `weights/` 12.5 MB, `out/dump_rs/` about 310 MB and
  `out/score_rs_<split>.npy` 18 MB per split in `$GRASPPANDA_REPRO/graspnet-baseline/`. The conda
  environment takes about 6 GB.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion folder. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.x toolkit of the `env` stage. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | Compute capability the operators are built for. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `16` | Parallel compile jobs of the `env` stage. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the evaluator. |

Variables common to all scripts:
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- PyTorch 1.13.1 with CUDA 11.7 (repository: PyTorch 1.6).
- `knn` operator on the CUDA caching allocator of PyTorch (`code.patch`). The repository uses
  the THC API, which PyTorch 1.11 removed.
- `collections.abc` for `torch._six.container_abcs` (`code.patch`). PyTorch 1.13 removed
  `torch._six`.
- Evaluation with the GraspPanda evaluator. `code.patch` adds `GP_SKIP_EVAL`, which skips the
  graspnetAPI evaluation at the end of `test.py`. The evaluator returns the same result as graspnetAPI on 1,592
  recorded frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- License: the official implementation is distributed under the GraspNet-baseline Software
  License Agreement of Shanghai Jiao Tong University, which permits academic and non-profit
  research use only. The `code` stage clones it from its repository.
- The README of the official implementation lists a second RealSense row, "In paper", with
  27.56 / 26.11 / 10.55 AP on test seen / test similar / test novel.
- Library method: [GraspNet-baseline](../../../configs/graspnet_baseline/README.md). The
  [model zoo](https://daeda1used.github.io/GraspPanda/model_zoo/) lists its results with the
  same weights.

## Citation

```bibtex
@inproceedings{fang2020graspnet,
  title     = {GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping},
  author    = {Fang, Hao-Shu and Wang, Chenxi and Gou, Minghao and Lu, Cewu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020}
}
```
