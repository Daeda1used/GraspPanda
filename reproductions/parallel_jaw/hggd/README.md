# HGGD

[Efficient Heatmap-Guided 6-Dof Grasp Detection in Cluttered Scenes](https://arxiv.org/abs/2403.18546)
(RA-L 2023) · [official implementation](https://github.com/THU-VCLab/HGGD) at `69580ff` · MIT

HGGD predicts 6-DoF parallel-jaw grasps from an RGB-D image. An encoder-decoder predicts a
heatmap of grasp centers with in-plane angle, width and depth, and a PointNet classifies
rotation anchors on the scene points around up to 48 heatmap peaks. This folder runs the
official implementation with the released RealSense weights on the RealSense test split of
GraspNet-1Billion, with the collision filter of `test_graspnet.py`.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 64.45 | 63.77 |
| test seen, collision filter on | AP0.8 (%) | — | 72.12 |
| test seen, collision filter on | AP0.4 (%) | — | 60.40 |
| test similar, collision filter on | AP (%) | 53.59 | 52.97 |
| test similar, collision filter on | AP0.8 (%) | — | 63.41 |
| test similar, collision filter on | AP0.4 (%) | — | 45.25 |
| test novel, collision filter on | AP (%) | 24.59 | 24.24 |
| test novel, collision filter on | AP0.8 (%) | — | 30.05 |
| test novel, collision filter on | AP0.4 (%) | — | 15.19 |

<!-- results:end -->

Reported values: Table II of the paper ([arXiv 2403.18546](https://arxiv.org/abs/2403.18546)),
RealSense. The README of the official implementation lists the same values in its row
"In repo".

## Usage

```bash
bash run.sh check     # resolved paths and missing requirements, writes nothing
bash run.sh all       # code, env, weights, infer, score
bash run.sh infer     # one stage
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `69580ff` and applies [`code.patch`](code.patch). | — |
| `env` | Runs the `env` stage of the [RNGNet reproduction](../rngnet/) if the conda environment `repro-rngnet` does not exist. | — |
| `weights` | Downloads `HGGD_realsense_checkpoint` (41 MB) and verifies its SHA-256. | — |
| `infer` | Runs `test_graspnet.py` on scenes 100-189 (23,040 frames). Writes the predictions to `out/dump_rs/` and the log to `out/logs/`. | 4.2 h |
| `score` | Scores test seen, test similar and test novel with `python -m tools.compare_with_official` on the CPU. Writes AP, AP0.8 and AP0.4 of each split to `out/score_rs_<split>.json`. | 3 min per split |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`,
  in the layout of the official download ([dataset guide](../../../docs/user_guides/datasets.md)).
  `infer` reads the RealSense images of scenes 100-189. `score` reads `models/` and `dex_models/`.
- Preprocessed labels: `dataset_realsense.7z` (1.2 GB) from the
  [Tsinghua Cloud folder](https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/) of the official
  implementation, extracted in `$GRASPPANDA_DATA/hggd-preprocessed`. `infer` reads
  `6dto2drefine_realsense/6d_dataset/` in that folder, and `bash run.sh check` prints its path.
- Environment: conda environment `repro-rngnet` with Python 3.8, PyTorch 1.11.0 (CUDA 11.3) and
  pytorch3d 0.7.2, shared with the RNGNet reproduction.
- GraspPanda: installed in the active environment for `score` and `all`. Run `pip install -e .`
  from the repository root ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 2.4 GB (`infer`).
- Disk: `code/` 15 MB, `weights/` 41 MB, `out/dump_rs/` about 260 MB and
  `out/score_rs_<split>.npy` 18 MB per split in `$GRASPPANDA_REPRO/hggd/`. The conda environment
  takes about 6 GB.

Download of the preprocessed labels, run from this folder:

```bash
D=${HGGD_DATA:-${GRASPPANDA_DATA:-../../../data}/hggd-preprocessed}
mkdir -p "$D"
curl -fL --retry 5 -C - -o "$D/dataset_realsense.7z" \
    'https://cloud.tsinghua.edu.cn/d/e3edfc2c8b114513b7eb/files/?p=%2Fdataset_realsense.7z&dl=1'
echo "c311dde51510d448041af06e92a82ae6f5cade873287a95fbd23bd7d1d5c90ae  $D/dataset_realsense.7z" | sha256sum -c -
7z x "$D/dataset_realsense.7z" -o"$D"
```

`7z` is part of p7zip (`conda install -c conda-forge p7zip`). `curl -C -` resumes an interrupted
download.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion folder. |
| `HGGD_DATA` | `$GRASPPANDA_DATA/hggd-preprocessed` | Folder of the extracted `dataset_realsense.7z`. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the evaluator. |

Variables common to all scripts:
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Scenes 100-189 in one run (`test_graspnet.sh`: scenes 100-129). The other arguments of
  `test_graspnet.sh` are unchanged, except `--description` and the added `--logdir`, which name
  the log.
- Evaluation with the GraspPanda evaluator. `code.patch` adds `HGGD_SKIP_EVAL`, which skips the
  customgraspnetAPI evaluation at the end of `test_graspnet.py`. The evaluator returns the same result as graspnetAPI on 1,592 recorded frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- `test_graspnet.py` applies its collision filter and NMS before it writes the predictions.
- The README of the official implementation lists a second RealSense row, "In paper", with
  59.36 / 51.20 / 22.17 AP on test seen / test similar / test novel.
- Library method: [HGGD](../../../configs/hggd/README.md). The
  [model zoo](https://daeda1used.github.io/GraspPanda/model_zoo/) lists its results with the
  same weights.

## Citation

```bibtex
@article{chen2023efficient,
  title   = {Efficient Heatmap-Guided 6-Dof Grasp Detection in Cluttered Scenes},
  author  = {Chen, Siang and Tang, Wei and Xie, Pengwei and Yang, Wenming and Wang, Guijin},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2023}
}
```
