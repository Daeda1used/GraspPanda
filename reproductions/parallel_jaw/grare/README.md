# GraRe

[GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors](https://arxiv.org/abs/2608.00946)
(arXiv 2026) · [official implementation](https://github.com/Minakanmi-Yuki/grare) at `86a2361` · MIT

GraRe re-ranks the grasp candidates of a frozen grasp detector. It predicts a grasp quality from
candidate attributes, local geometry and object context and fuses it with the detector
confidence with weight lambda. This folder runs the official implementation with the released
weights for RNGNet on the GraspNet-1Billion test split, RealSense, with lambda 0.5. The
GraspPanda evaluator evaluates the candidates of RNGNet and the re-ranked candidates.

## Results

<!-- results:start -->

**GraRe on RNGNet, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| mean of the three test splits | AP (%) | 59.98 | 59.92 |
| gain over the detector, mean of the three test splits | AP (%) | 1.88 | 1.82 |
| test seen | AP (%) | 77.67 | 77.73 |
| test seen | AP0.8 (%) | — | 87.58 |
| test seen | AP0.4 (%) | — | 74.65 |
| test similar | AP (%) | 69.64 | 69.53 |
| test similar | AP0.8 (%) | — | 81.80 |
| test similar | AP0.4 (%) | — | 62.89 |
| test novel | AP (%) | 32.63 | 32.51 |
| test novel | AP0.8 (%) | — | 40.32 |
| test novel | AP0.4 (%) | — | 20.10 |

**RNGNet detector, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| mean of the three test splits | AP (%) | 58.10 | 58.10 |
| test seen | AP (%) | 75.32 | 75.32 |
| test seen | AP0.8 (%) | — | 84.81 |
| test seen | AP0.4 (%) | — | 72.26 |
| test similar | AP (%) | 66.95 | 66.96 |
| test similar | AP0.8 (%) | — | 78.45 |
| test similar | AP0.4 (%) | — | 60.96 |
| test novel | AP (%) | 32.03 | 32.03 |
| test novel | AP0.8 (%) | — | 39.86 |
| test novel | AP0.4 (%) | — | 20.02 |

<!-- results:end -->

Reported values: Table 1 of the paper, row RNGNet / RealSense. The detector entry corresponds to
lambda 0.

## Usage

```bash
bash run.sh check          # resolved paths and missing requirements, writes nothing
bash run.sh all            # all stages except clean
bash run.sh dump 0         # detector candidates of shard 0 or 1
bash run.sh score grare    # evaluation of detector, grare or both
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones GraRe at `86a2361` and, into `code/external/`, graspnetAPI at `eb57dd2`, MobileSAM at `f706ad9` and RNGNet at `b3ad0f0`. | — |
| `env` | Creates the conda environment `repro-grare` with Python 3.12, PyTorch 2.12.1 (CUDA 13.0), GraRe with its `test`, `detectors`, `hub` and `prepare` extras, graspnetAPI, MobileSAM and grasp_nms. | — |
| `weights` | Downloads the GraRe weights for RNGNet / RealSense with their training summary and history from [`jibaoyuan/grare-graspnet`](https://huggingface.co/jibaoyuan/grare-graspnet) at revision `7716a85` (94 MB) and `pretrain.pth` of Point-MAE (348 MB). Verifies the SHA-256 of these files and of the MobileSAM and RNGNet weights in the clones. | — |
| `assets` | Creates the GraRe asset workspace `out/assets` with symbolic links to data and weights, and its `grare_paths.env`. | — |
| `dump SHARD` | Runs `scripts/detectors/run_rngnet_split.py` on shard 0 or 1 of the test split: 48 centers, 10 grasps per center, NMS 3 cm / 30°, no collision filter. | about 2 h per shard |
| `labels` | Test features, step 1: analytic labels and local geometry. CPU only, `WORKERS` processes. | 5.2 h for scenes 100-139 (`WORKERS=4`) and 7.4 h for scenes 140-189 (`WORKERS=3`), run in parallel |
| `objfeat` | Test features, steps 2 and 3: MobileSAM object clouds, then the `pooled` stage. | about 9 h plus `pooled` |
| `pooled` | Test features, step 3: frozen Point-MAE pooling with batch size `PMAE_BS`. | about 1.7 h |
| `rerank` | Runs `grare.cli.rerank` with the arguments that `grare-run` builds for `configs/rngnet_realsense.yaml`, lambda 0.5. | about 1.1 h |
| `score [W]` | Runs `python -m tools.compare_with_official` on the three test splits. `W` is `detector`, `grare` or `both` (default). CPU only. | 10 to 35 min per set of predictions |
| `clean` | Deletes the `local_cloud` and `object_cloud` feature archives (about 29 GB), which no stage after `rerank` reads. Not part of `all`. | — |

`all` runs the two shards of `dump` in sequence. The shards are independent and can run in
parallel.

Outputs are written to `$GRASPPANDA_REPRO/grare/`.

| Path | Content |
|---|---|
| `code/`, `weights/` | Clones and downloaded weights, about 0.45 GB of weights. |
| `out/assets/` | GraRe workspace: detector candidates, features, re-ranked candidates and `rerank_summary.json`. |
| `out/score_<detector\|grare>_<split>.json` | AP, AP0.8 and AP0.4 of each split. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). The `dump`
  stage and the feature stages read `scenes/` and `models/`. The `score` stage reads `models/`
  and `dex_models/`.
- Environment: `conda` and an NVIDIA driver that supports CUDA 13.0. `nvidia-smi` prints the
  highest CUDA version that the driver supports. The `score` stage runs in the active
  environment, which requires GraspPanda
  ([installation](../../../docs/get_started/installation.md)).
- Disk: about 29 GB for the feature archives until `clean`.
- GPU memory: about 0.6 GB per `dump` shard. Memory allocated by PyTorch: up to 3.5 GiB for
  MobileSAM, 2.6 GiB for Point-MAE with batch size 256 and 2 GiB for `rerank`.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `WORKERS` | `6` | Processes of the `labels` stage. |
| `PATTERN` | `scene_*/realsense/*.npy` | Candidate files that the `labels` stage processes. A narrower pattern splits the stage into several jobs. |
| `PMAE_BS` | `256` | Batch size of the Point-MAE pooling. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Point-MAE pooling with batch size 256 (GraRe default: 2048).
- MobileSAM object step with `--num-workers 1` (GraRe default: 1 to 4, by GPU memory).
- Label step with 6 processes by default (GraRe default: up to 20).
- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)). The official implementation
  calls graspnetAPI in `grare-run`.

## Notes

- The detector is RNGNet with the released RealSense weights of
  [THU-VCLab/RNGNet](https://github.com/THU-VCLab/RNGNet) at `b3ad0f0`. The file has the same
  SHA-256 as the RealSense weights of the [RNGNet reproduction](../rngnet/).
- The `dump` stage runs with seed 0.
- Model, weights and lambda 0.5 follow the paper.

## Citation

```bibtex
@article{yuan2026grare,
  title   = {GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors},
  author  = {Yuan, Jibao and Zhao, Yuhui and Lv, Yinzhen and Xu, Chao and
             Li, Shun and Deng, Chenxi and Chen, Shaofei},
  journal = {arXiv preprint arXiv:2608.00946},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.00946}
}
```
