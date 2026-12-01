# M2T2

[M2T2: Multi-Task Masked Transformer for Object-centric Pick and Place](https://arxiv.org/abs/2311.00926)
(CoRL 2023) · [official implementation](https://github.com/NVlabs/M2T2) at `be2e5f6` · NVIDIA License (non-commercial)

M2T2 is a transformer that predicts contact points and gripper poses for picking and placing
from a scene point cloud. This folder runs the official implementation with the released weights
`m2t2.pth`, trained on the simulated data of M2T2, on the GraspNet-1Billion test split,
RealSense. The adapter [`g1b_dump.py`](g1b_dump.py) loads the frames and converts the grasps, and
the GraspPanda evaluator evaluates the predictions.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, width 0.08 m | AP (%) | — | 15.68 |
| test seen, width 0.08 m | AP0.8 (%) | — | 18.82 |
| test seen, width 0.08 m | AP0.4 (%) | — | 11.79 |
| test similar, width 0.08 m | AP (%) | — | 14.56 |
| test similar, width 0.08 m | AP0.8 (%) | — | 17.39 |
| test similar, width 0.08 m | AP0.4 (%) | — | 11.33 |
| test novel, width 0.08 m | AP (%) | — | 6.01 |
| test novel, width 0.08 m | AP0.8 (%) | — | 7.56 |
| test novel, width 0.08 m | AP0.4 (%) | — | 2.83 |
| test seen, predicted contact offset as width | AP (%) | — | 2.08 |
| test seen, predicted contact offset as width | AP0.8 (%) | — | 2.37 |
| test seen, predicted contact offset as width | AP0.4 (%) | — | 1.80 |
| test similar, predicted contact offset as width | AP (%) | — | 2.18 |
| test similar, predicted contact offset as width | AP0.8 (%) | — | 2.50 |
| test similar, predicted contact offset as width | AP0.4 (%) | — | 1.95 |
| test novel, predicted contact offset as width | AP (%) | — | 0.53 |
| test novel, predicted contact offset as width | AP0.8 (%) | — | 0.67 |
| test novel, predicted contact offset as width | AP0.4 (%) | — | 0.27 |

<!-- results:end -->

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, weights, dump, score
bash run.sh dump     # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `be2e5f6` and copies [`g1b_dump.py`](g1b_dump.py) into the clone. | — |
| `env` | Creates the conda environment `repro-m2t2` with Python 3.10 and PyTorch 2.0.1 (CUDA 11.8), builds `pointnet2_ops` of the repository and installs `m2t2` from the clone. | — |
| `weights` | Downloads `m2t2.pth` (138 MB) from [Hugging Face](https://huggingface.co/wentao-yuan/m2t2) at revision `a20325d` and verifies its SHA-256. | — |
| `dump` | Runs `g1b_dump.py` on scenes `SCENE_L` to `SCENE_R - 1` with the evaluation settings of `config.yaml` and `NUM_RUNS` forward passes per frame. | 9.9 h, 1.54 s per frame |
| `score` | Runs `python -m tools.compare_with_official` on both sets of predictions for the three test splits. CPU only. | about 5 min per split |

Outputs are written to `$GRASPPANDA_REPRO/m2t2/`.

| Path | Content |
|---|---|
| `code/`, `weights/` | Clone and released weights. |
| `out/dump/` | Predictions with width 0.08 m, about 0.65 GB. |
| `out/dump_offsetwidth/` | Predictions with the predicted contact offset as width, about 0.65 GB. |
| `out/score_<dump>_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). The `dump` stage
  reads the RealSense images, `camK.npy`, `camera_poses.npy` and `cam0_wrt_table.npy` in
  `scenes/`. The `score` stage reads `models/` and `dex_models/`.
- Environment: `conda` and a CUDA 11 toolkit (`CUDA_HOME`) for the `env` stage. The `score`
  stage runs in the active environment, which requires GraspPanda
  ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 0.9 GB during `dump` (`nvidia-smi`), 0.48 GiB allocated by PyTorch.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `SCENE_L`, `SCENE_R` | `100`, `190` | First scene and end of the scene range (exclusive) of the `dump` stage. |
| `NUM_RUNS` | `1` | Forward passes per frame (`eval.num_runs`). |
| `G1B_BOUNDS` | `-0.6,-0.7,-0.05,0.6,0.5,0.5` | Scene bounds of `g1b_dump.py` in the table frame: minimum x, y, z, then maximum x, y, z, in meters. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit that builds `pointnet2_ops`. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architecture of `pointnet2_ops`. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `4` | Parallel compile jobs of the `env` stage. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Input: `g1b_dump.py` applies the data loading of `demo.py` (`load_rgb_xyz` in
  `m2t2/dataset.py`) and the inference loop of `load_and_predict` to each GraspNet-1Billion
  frame. Depth is converted to points in the table frame `cam0_wrt_table @ camera_poses[view]`,
  the points are cropped to the scene bounds, and points near the table are flattened.
- Scene bounds: x [-0.6, 0.6], y [-0.7, 0.5], z [-0.05, 0.5] m in the table frame.
- Output: each grasp is converted to the graspnetAPI convention. The approach is the z axis of
  the M2T2 pose and the closing direction its x axis. The closing line lies at the contact depth
  of M2T2 (0.1034 m), with depth 0.02 m and height 0.02 m. The score is the grasp confidence.
- Width: 0.08 m, the Panda aperture, for every grasp. The second set of predictions uses the
  predicted contact offset as width.
- One forward pass per frame, `eval.num_runs 1`, the default of `config.yaml` (README demo
  command: 5).
- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- In graspnetAPI, the width is the jaw opening before the gripper closes. The contact offset of
  M2T2 is the distance between the two contacts.
- Settings of `config.yaml` as released: `mask_thresh` 0.4, `object_thresh` 0.4, 16,384 points.
  Seed 0. No collision filter.
- The simulated training data of the released weights is
  [wentao-yuan/m2t2-data](https://huggingface.co/datasets/wentao-yuan/m2t2-data) on Hugging
  Face, about 133 GiB.
- The NVIDIA License of the repository permits non-commercial use only. `g1b_dump.py` adapts
  `load_rgb_xyz` (`m2t2/dataset.py`) and `load_and_predict` (`demo.py`) and is distributed under
  the NVIDIA License ([`LICENSE-NVIDIA`](LICENSE-NVIDIA)). The Apache-2.0 license of GraspPanda
  does not apply to this file.

## Citation

```bibtex
@inproceedings{yuan2023m2t2,
  title     = {M2T2: Multi-Task Masked Transformer for Object-centric Pick and Place},
  author    = {Yuan, Wentao and Murali, Adithyavairavan and Mousavian, Arsalan and Fox, Dieter},
  booktitle = {7th Annual Conference on Robot Learning},
  year      = {2023}
}
```
