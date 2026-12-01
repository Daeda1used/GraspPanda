# REGNet

[REGNet: REgion-based Grasp Network for End-to-end Grasp Detection in Point Clouds](https://arxiv.org/abs/2002.12647)
(ICRA 2021) · [official implementation](https://github.com/zhaobinglei/REGNet_for_3D_Grasping) at `cacfee5` · MIT

REGNet detects parallel-jaw grasps in a single-view point cloud with three networks in sequence:
a score network that selects points, a grasp region network that proposes grasps around them,
and a refine network that adjusts the proposals. This folder downloads the official
implementation and the released weights, which are trained on the simulated dataset of REGNet.
The script runs no evaluation.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | AP (%) | 37.00 | unavailable |
| test similar | AP (%) | 27.73 | unavailable |
| test novel | AP (%) | 10.35 | unavailable |

Requires REGNet weights trained on GraspNet-1Billion, which are not released.

<!-- results:end -->

Reported values: Table II of the [HGGD paper](https://arxiv.org/abs/2403.18546) (RA-L 2023),
row "REGNet", RealSense.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, weights
```

| Stage | Action | Time |
|---|---|---|
| `code` | Clones the repository at `cacfee5`. | under 1 min |
| `weights` | Reads `score_20.model` and `region_20.model` from commit `7fe0bf2` of the repository and verifies their SHA-256. | seconds |

### Requirements

- Data: none.
- Tools: `git`.
- Disk: 28 MB in `$GRASPPANDA_REPRO/regnet/` (`code/`, `weights/`).
- GPU: none.

### Options

The script reads only the common variables listed in
[`reproductions/README.md`](../../README.md#environment-variables).

## Notes

- The released weights are trained on the simulated dataset of REGNet with its gripper model.
- The tree at the pinned commit does not contain the weight files. `run.sh` reads them from
  commit `7fe0bf2`.

## Citation

```bibtex
@inproceedings{zhao2021regnet,
  title     = {REGNet: REgion-based Grasp Network for End-to-end Grasp Detection in Point Clouds},
  author    = {Zhao, Binglei and Zhang, Hanbo and Lan, Xuguang and Wang, Haoyu and Tian, Zhiqiang and Zheng, Nanning},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2021}
}
```
