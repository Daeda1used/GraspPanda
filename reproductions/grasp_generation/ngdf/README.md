# NGDF

[Neural Grasp Distance Fields for Robot Manipulation](https://arxiv.org/abs/2211.02647)
(ICRA 2023) · [official implementation](https://github.com/facebookresearch/NGDF) at `1687f92` · MIT

NGDF learns a grasp distance field that maps a gripper pose to its distance from the closest valid
grasp, conditioned on a shape embedding of the object. A grasp is the result of optimizing a query
pose on this field. This folder runs the official implementation with the released per-object
weights on the grasp level set benchmark of the paper, on a bottle, a bowl and a mug of ACRONYM.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Bottle | Grasp success | 0.88 | 0.88 |
| Bowl | Grasp success | 0.76 | 0.70 |
| Mug | Grasp success | 0.86 | 0.88 |
| Bottle | Train set error (m) | 0.029 | 0.029 |
| Bowl | Train set error (m) | 0.033 | 0.033 |
| Mug | Train set error (m) | 0.035 | 0.035 |

<!-- results:end -->

Reported values: Table I of the paper.

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # all stages in order
bash run.sh <stage>   # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `1687f92` with its submodules. | — |
| `env` | Creates the conda environment `repro-ngdf`: Python 3.7, torch 1.8.1+cu111, the pins of `ngdf_env.yml`, and the repository and its submodules in develop mode. | — |
| `weights` | Downloads the per-object models from Google Drive and the shape encoder weights of NDF from Dropbox, and verifies their SHA-256. | — |
| `data` | Downloads the evaluation data and the OMG-Planner data from Google Drive to `$GRASPPANDA_DATA/ngdf` and verifies their SHA-256. | — |
| `eval` | Runs `ngdf/evaluate.py` for each object with the arguments of `scripts/eval/grasp_level_set/perobj.sh -p`: 50 query poses, 3000 optimization steps and the PyBullet grasp test. | 82 min for the three objects |
| `all` | Runs every stage in order. | — |

A stage first runs the stages above it and skips completed steps. `eval` writes
`levelset_summary.json` and one log per object to `$GRASPPANDA_REPRO/ngdf/out/`.

### Requirements

- Data: downloaded by the `data` stage, about 4.8 GB in `$GRASPPANDA_DATA/ngdf`. The stage also
  links `data/models` in that folder to the weights under `$GRASPPANDA_REPRO`, so
  `$GRASPPANDA_DATA/ngdf` must be writable.
- Disk: about 1.1 GB for code and weights, and about 6 GB for the conda environment `repro-ngdf`.
- Tested on an RTX 3090 (compute capability 8.6).

### Options

| Variable | Default | Description |
|---|---|---|
| `OBJS` | `Bottle Bowl Mug` | Objects to evaluate. |
| `MAX_SAMPLES` | `50` | Query poses per object. |
| `MAX_ITER` | `3000` | Optimization steps per query pose. |

`GRASPPANDA_DATA` (default `<repository>/data`) and `GRASPPANDA_REPRO` (default
`<repository>/work_dirs/reproductions`) set the data folder and the work folder. All common
variables are listed in [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Three compiled modules that `omg.core` of OMG-Planner imports are replaced by import stubs: the
  EGL renderer `CppYCBRenderer`, PyKDL and the CUDA SDF loss. The PyBullet grasp test does not call
  them.
- numpy 1.21.6 (repository: 1.19.2 in `ngdf_env.yml`). The pybullet 3.1.3 wheel requires numpy
  1.20 or newer.
- sentry-sdk below 2, required by wandb 0.13.1.
- Learning rate 1e-3, the default of `evaluate.py` and the value of `perobj.sh` (paper, Sec. V-A:
  1e-4).

## Notes

- Grasp success is the share of the 50 optimized query poses that pass the PyBullet grasp test. One
  pose corresponds to 0.02.
- The PyBullet grasp test closes a free-floating Panda gripper at the optimized pose and shakes it
  linearly and rotationally.
- Train set error is the mean control-point distance between the optimized poses and their closest
  training grasps.

## Citation

```bibtex
@article{weng2022ngdf,
  title={Neural Grasp Distance Fields for Robot Manipulation},
  author={Weng, Thomas and Held, David and Meier, Franziska and Mukadam, Mustafa},
  journal={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2023}
}
```
