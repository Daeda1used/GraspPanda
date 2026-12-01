# RGB Matters (RGBD-Grasp)

[RGB Matters: Learning 7-DoF Grasp Poses on Monocular RGBD Images](https://arxiv.org/abs/2103.02184)
(ICRA 2021) · [official implementation](https://github.com/GouMinghao/rgb_matters) at `2e17672` · MIT

RGB Matters predicts grasp heatmaps for discrete approach directions and in-plane angles from
the RGB image with the Angle-View Net (AVN). Fast Analytic Searching (FAS) converts the heatmaps
to 7-DoF grasps with the depth image through a search over width and depth with collision and
empty-grasp filters. This folder runs the official implementation with the released RGB-only
weights, trained on Kinect images, on the RealSense test split of GraspNet-1Billion with two
FAS settings. The predictions are evaluated with the GraspPanda evaluator.

## Results

<!-- results:start -->

**RGB Matters, RealSense, FAS of demo.py**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, FAS of demo.py | AP (%) | 26.65 | 11.51 |
| test seen, FAS of demo.py | AP0.8 (%) | — | 14.21 |
| test seen, FAS of demo.py | AP0.4 (%) | — | 6.68 |
| test similar, FAS of demo.py | AP (%) | 27.81 | 12.14 |
| test similar, FAS of demo.py | AP0.8 (%) | — | 15.34 |
| test similar, FAS of demo.py | AP0.4 (%) | — | 5.25 |
| test novel, FAS of demo.py | AP (%) | 13.15 | 5.56 |
| test novel, FAS of demo.py | AP0.8 (%) | — | 6.75 |
| test novel, FAS of demo.py | AP0.4 (%) | — | 2.08 |

**RGB Matters, RealSense, FAS defaults**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, FAS defaults | AP (%) | — | 15.33 |
| test seen, FAS defaults | AP0.8 (%) | — | 19.01 |
| test seen, FAS defaults | AP0.4 (%) | — | 9.40 |
| test similar, FAS defaults | AP (%) | — | 14.57 |
| test similar, FAS defaults | AP0.8 (%) | — | 18.51 |
| test similar, FAS defaults | AP0.4 (%) | — | 7.96 |
| test novel, FAS defaults | AP (%) | — | 6.52 |
| test novel, FAS defaults | AP0.8 (%) | — | 8.09 |
| test novel, FAS defaults | AP0.4 (%) | — | 2.89 |

<!-- results:end -->

Reported values: Table II of the paper, model trained on Kinect and tested on RealSense.

## Usage

```bash
bash run.sh check                # resolved paths and missing requirements, writes nothing
SHARDS=16 bash run.sh all        # FAS arguments of demo.py, 16 processes
FAS=default bash run.sh all      # FAS defaults of convert_grasp(), 6 processes
bash run.sh dump                 # one stage
```

| Stage | Action | Time (CPU) |
|---|---|---|
| `code` | Clones the repository at `2e17672` and applies [`code.patch`](code.patch), which adds `dump_graspnet.py`. | — |
| `env` | Creates the conda environment `repro-pn2` with Python 3.8 and PyTorch 1.13.1 (CUDA 11.7). | — |
| `weights` | Downloads `kn_no_norm_76800.pth` and `rs_norm_56400.pth` (452 MB each) from the Google Drive folder of the repository README with `gdown` and verifies their SHA-256. The `dump` stage loads `kn_no_norm_76800.pth`. | — |
| `dump` | Runs `dump_graspnet.py` in `SHARDS` parallel processes on the 23,040 frames of the test split. | 3.6 h with 16 processes (`FAS=demo`), about 12.5 h with 6 processes (`FAS=default`) |
| `score` | Runs `python -m tools.compare_with_official` on the three test splits. | 16 min with 8 processes (`FAS=default`), about 21 min with 6 processes (`FAS=demo`) |

The environment `repro-pn2` is shared with [FGC-GraspNet](../fgc-graspnet/) and
[PointNetGPD](../pointnetgpd/).

Outputs are written to `$GRASPPANDA_REPRO/rgb-matters/`.

| Path | Content |
|---|---|
| `code/`, `weights/` | Patched clone and released weights (0.9 GB). |
| `out/dump_realsense_kn_no_norm_76800_fas-<FAS>/` | Predictions: 29 MB for `demo`, 153 MB for `default`. |
| `out/dump_realsense_kn_no_norm_76800_fas-<FAS>_shard<n>.log` | Log of each process. |
| `out/eval/<dump>_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). The `dump`
  stage requires `scenes/` of all 190 scenes. `dump_graspnet.py` builds the graspnetAPI index
  with `split="all"`, which reads `object_id_list.txt` of each scene. The `score` stage reads
  `models/` and `dex_models/`.
- Environment: `conda`. The `score` stage runs in the active environment, which requires
  GraspPanda ([installation](../../../docs/get_started/installation.md)).
- Network access in the `dump` stage: FastPose downloads the ImageNet ResNet-50 of torchvision
  to `TORCH_HOME`.
- GPU memory: none with `DEVICE=cpu`.

### Options

| Variable | Default | Description |
|---|---|---|
| `FAS` | `demo` | FAS setting. `demo`: the `convert_grasp()` arguments of `demo.py`, at most 30 grasps per frame. `default`: the defaults of `convert_grasp()`, at most 200 grasps per frame. |
| `DEVICE` | `cpu` | Device of the network. With `cuda:0` and `FAS=demo`, the collision filter also runs on the GPU. |
| `SHARDS` | `6` | Parallel processes of the `dump` stage. |
| `CAMERA` | `realsense` | Camera of the test split. |
| `WEIGHT` | `kn_no_norm_76800.pth` | Weights file in `weights/`. `dump_graspnet.py` passes no surface-normal images and supports RGB-only weights. |
| `SCORE_WORKERS` | `6` | Processes of the `score` stage. |
| `TORCH_HOME` | `$GRASPPANDA_REPRO/rgb-matters/torch` | Download folder of torchvision. |
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Weights trained on Kinect images, evaluated on RealSense images. The released RealSense
  weights `rs_norm_56400.pth` require surface-normal images.
- `dump_graspnet.py`, added by `code.patch`, runs the network call of `demo.py` and
  `convert_grasp()` on each frame and saves the grasps in the graspnetAPI layout.
  `convert_grasp()` receives one graspnetAPI index for all frames.
- FAS with a single width of 0.10 m and depths of -2, 0 and +2 cm (`FAS=demo`) or -1, 0 and
  +1 cm (`FAS=default`). Paper, Sec. V-B: widths of 1 to 10 cm and depths of -2 to +2 cm in
  steps of 1 cm.
- Network and collision filter on the CPU with `DEVICE=cpu` (`demo.py`: `cuda:0`).
- Training configuration of the released weights (`config/kn_kn_no_norm.yaml`): batch size 8
  (paper: 16), learning rate 4e-4 multiplied by 0.8 every 20,000 iterations (paper: 1e-3 divided
  by 10 every 20,000 batches), weights from iteration 76,800 of 120,000 (paper: 60,000 batches),
  no augmentation (paper: cropping and color jitter).
- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- The collision and empty-grasp filters of FAS are on in both settings.
- The AP ranks the top 50 grasps of a frame. `FAS=demo` keeps at most 30 grasps per frame.

## Citation

```bibtex
@inproceedings{gou2021RGB,
  title={RGB Matters: Learning 7-DoF Grasp Poses on Monocular RGBD Images},
  author={Gou, Minghao and Fang, Hao-Shu and Zhu, Zhanda and Xu, Sheng and Wang, Chenxi and Lu, Cewu},
  booktitle={Proceedings of the International Conference on Robotics and Automation (ICRA)},
  year={2021}
}

@inproceedings{fang2020graspnet,
  title={GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping},
  author={Fang, Hao-Shu and Wang, Chenxi and Gou, Minghao and Lu, Cewu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={11444--11453},
  year={2020}
}
```
