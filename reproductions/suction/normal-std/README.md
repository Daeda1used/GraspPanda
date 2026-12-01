# Normal-STD

[SuctionNet-1Billion: A Large-Scale Benchmark for Suction Grasping](https://arxiv.org/abs/2103.12311)
(RA-L 2021) · [official implementation](https://github.com/graspnet/suctionnet-baseline) at
`93d604d` · no license file

Normal-STD is the analytic baseline of SuctionNet-1Billion. It scores each pixel of a depth image
by one minus the standard deviation of the normal map in a 25 x 25 window, averaged over x, y and
z and divided by its maximum over the image. The normals are Open3D normals from the 224 nearest
neighbors of each depth point.

This folder runs `normal_std/inference.py` of the official implementation on the RealSense test
split of SuctionNet-1Billion and evaluates the predictions with
[suctionnetAPI](https://github.com/graspnet/suctionnetAPI). The method has no weights and runs on
the CPU.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Top-50 AP (%) | 10.10 | 10.10 |
| test seen | Top-50 AP0.8 (%) | 1.01 | 1.01 |
| test seen | Top-50 AP0.4 (%) | 12.64 | 12.64 |
| test seen | Top-1 AP (%) | 15.40 | 15.40 |
| test seen | Top-1 AP0.8 (%) | 1.82 | 1.82 |
| test seen | Top-1 AP0.4 (%) | 18.83 | 18.83 |
| test similar | Top-50 AP (%) | 19.23 | 19.23 |
| test similar | Top-50 AP0.8 (%) | 2.26 | 2.27 |
| test similar | Top-50 AP0.4 (%) | 25.95 | 25.95 |
| test similar | Top-1 AP (%) | 31.20 | 31.21 |
| test similar | Top-1 AP0.8 (%) | 4.74 | 4.75 |
| test similar | Top-1 AP0.4 (%) | 43.46 | 43.48 |
| test novel | Top-50 AP (%) | 3.50 | 3.50 |
| test novel | Top-50 AP0.8 (%) | 0.23 | 0.22 |
| test novel | Top-50 AP0.4 (%) | 4.22 | 4.22 |
| test novel | Top-1 AP (%) | 4.89 | 4.90 |
| test novel | Top-1 AP0.8 (%) | 0.52 | 0.52 |
| test novel | Top-1 AP0.4 (%) | 5.96 | 5.96 |

<!-- results:end -->

Reported values: Table IV of the paper, row "Normal STD", RealSense. Metric and evaluation
protocol: [Notes](#notes).

## Usage

```bash
bash run.sh check          # resolved paths and missing requirements, writes nothing
bash run.sh all            # all stages in order
bash run.sh infer seen     # predictions on one split
bash run.sh eval seen      # evaluation of one split
```

| Stage | Action | Time |
|---|---|---|
| `env` | Creates the conda environment `repro-suction` with `../suctionnet-baseline/run.sh env`. | — |
| `code` | Clones the official implementation at `93d604d`. No patch is applied. | — |
| `data` | Downloads the dense point clouds of the evaluator with `../suctionnet-baseline/run.sh data`. | — |
| `infer [split]` | Runs `normal_std/inference.py` on one split, on the CPU. Default: all three splits in sequence. | 29.7-32.9 h per split on one CPU thread |
| `eval [splits]` | Evaluates the splits with `../suctionnet-baseline/run.sh eval` on `EVAL_PROC` CPU processes. Default: all three splits. | 0.25-0.29 h per split with 15 processes |

Splits are named `seen`, `similar` and `novel`, or `test_seen`, `test_similar` and `test_novel`.
A split has 7680 views. Inference takes 13.9-15.4 s per view on one thread, and normal estimation
on about 0.5 M points per view dominates the run time.

The three splits can run in parallel:

```bash
for s in seen similar novel; do bash run.sh infer "$s" & done; wait
```

Outputs under `$GRASPPANDA_REPRO/normal-std/`:

| Path | Content |
|---|---|
| `code/` | Clone of the official implementation |
| `out/normal_std/test_<split>/` | Predictions in the layout of suctionnetAPI |
| `out/normal_std/eval/res_<split>.npy` | Evaluation result of a split |
| `out/normal_std/eval/eval.log` | Evaluation log |

`eval` reuses a saved result while its predictions and the dense point clouds are unchanged.
Result files and reuse: [SuctionNet-1Billion baseline](../suctionnet-baseline/README.md#usage).

### Requirements

Dataset folder `$GRASPPANDA_DATA/suctionnet1b/`:

| Path | Content | Source |
|---|---|---|
| `scenes/scene_0100` to `scenes/scene_0189` | Test scenes of GraspNet-1Billion, including the `label/` images | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `models/` | Object models of GraspNet-1Billion | [GraspNet-1Billion](https://graspnet.net/datasets.html) |
| `dense_point_clouds/` | Dense object point clouds of the evaluator | `data` stage |

`scenes/` and `models/` can be symbolic links to an existing copy of GraspNet-1Billion. Manual
download of `dense_point_clouds.zip`:
[SuctionNet-1Billion baseline](../suctionnet-baseline/README.md#requirements).

- Environment: the conda environment `repro-suction`, shared with the SuctionNet-1Billion
  baseline.
- Disk: predictions about 1.3 GB.
- GPU memory: none. The script uses no GPU.

### Options

| Variable | Default | Description |
|---|---|---|
| `EVAL_PROC` | `6` | CPU processes of the evaluation. The scores do not depend on it. |
| `EVAL_NAME` | `eval` | Name of the result folder in `out/normal_std/`. |
| `FORCE_EVAL` | `0` | `1` evaluates a split again when a current result exists. |
| `OMP_NUM_THREADS` | `1` | CPU threads of an inference process. |

Variables common to all reproductions, including `GRASPPANDA_DATA` and `GRASPPANDA_REPRO`:
[Environment variables](../../README.md#environment-variables).

## Differences from the paper

- Software: Python 3.8, Open3D 0.17.0, NumPy 1.23.5 and PyTorch 1.13.1 on the CPU. Repository
  README: PyTorch 1.4.0 with CUDA 10.1. `requirements.txt` of the repository pins no versions.

## Notes

- A suction grasp counts as a success when the product of its seal score and its wrench score
  reaches a threshold. AP is the precision of the top-k suction grasps of a view, averaged over
  k = 1 to 50 (top-50) or taken at k = 1 (top-1), over the thresholds 0.2, 0.4, 0.6 and 0.8, and
  over the views of a split. AP0.8 and AP0.4 use one threshold.
- suctionnetAPI applies non-maximum suppression (2 cm, 181 degrees) to the suction grasps of a view
  and keeps the 10 highest-scoring grasps of each object. A grasp that collides with the object
  models or the table counts as a failure.
- The evaluation uses the dense object point clouds released for suctionnetAPI
  (`dense_point_clouds.zip` on the SuctionNet-1Billion page).
- `normal_std/inference.py` reads the ground-truth object masks of each view (`label/` images).
  Normals and scores are computed inside the bounding box of the masked objects, and the score is 0
  outside the box.
- `inference.py` names the test similar split `test_similiar` and saves its predictions under that
  name. `run.sh` passes this name and creates the link `test_similar` for the evaluator.

## Citation

```bibtex
@article{suctionnet,
  author={Cao, Hanwen and Fang, Hao-Shu and Liu, Wenhai and Lu, Cewu},
  journal={IEEE Robotics and Automation Letters},
  title={SuctionNet-1Billion: A Large-Scale Benchmark for Suction Grasping},
  year={2021},
  volume={6},
  number={4},
  pages={8718-8725},
  doi={10.1109/LRA.2021.3115406}
}
```
