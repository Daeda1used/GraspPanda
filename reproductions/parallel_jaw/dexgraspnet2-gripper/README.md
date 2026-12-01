# DexGraspNet 2.0 (parallel gripper)

[DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes](https://arxiv.org/abs/2410.23004)
(CoRL 2024) · [official implementation](https://github.com/PKU-EPIC/DexGraspNet2) at `26ecd76` · no license file

DexGraspNet 2.0 includes a model that predicts parallel-jaw grasps from a single-view depth
point cloud of a cluttered scene. This folder runs the official implementation with the released
weights `OURS_gripper` on the RealSense views of the GraspNet-1Billion test split, with rendered
depth as input, and evaluates the predictions with the GraspPanda evaluator. The dexterous model
is in [`dexterous/dexgraspnet2`](../../dexterous/dexgraspnet2).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | AP (%) | 77.4 | 77.36 |
| test similar | AP (%) | 72.5 | 72.49 |
| test novel | AP (%) | 39.1 | 39.05 |

<!-- results:end -->

Reported values: Table 2 of the paper, row `Ours (render) #*`, RealSense.

## Usage

```bash
bash run.sh check                    # resolved paths and missing requirements, writes nothing
bash run.sh all                      # all stages, three test splits
bash run.sh infer seen               # one stage for one split: seen, similar or novel
bash run.sh authors-scene seen 100   # graspnetAPI evaluation of one scene
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `setup` | Runs the `setup` stage of [`dexterous/dexgraspnet2`](../../dexterous/dexgraspnet2): conda environment `repro-dexgn2`, clone at `26ecd76`, data folder with links into the dataset. | — |
| `weights` | Copies `OURS_gripper` from the dataset and verifies its SHA-256. | seconds |
| `infer` | Runs `src/eval/eval_gripper.py --split test_<split> --eval 0`. | 1 h 40 min to 3 h 40 min per test split |
| `score` | Runs `python -m tools.compare_with_official --split test_<split>`. CPU only. | — |
| `authors-scene` | Optional, not part of `all`. Runs the graspnetAPI evaluation of `eval_gripper.py` on one scene. | — |

Each test split has 7,680 views, processed in 240 batches of 32 views.

Outputs are written to `$GRASPPANDA_REPRO/dexgraspnet2-gripper/`: `weights/OURS_gripper/`,
the predictions in `out/est/` and the evaluation output in `out/ours_test_<split>.json`.

### Requirements

- Data for inference: [lhrlhr/DexGraspNet2.0](https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0),
  extracted to `$GRASPPANDA_DATA/dexgraspnet2`. Required parts: `DexGraspNet2.0-ckpts/` from
  `DexGraspNet2.0-ckpts.tar`, `scenes/` with scenes 0100 to 0189 (`realsense/depth_gt`,
  `label_gt`, `edge_gt`, `meta`) and `meshdata/` from `meshdata.tar.gz`. The pose refinement of
  `eval_gripper.py` reads the object meshes.
- Data for evaluation: [GraspNet-1Billion](https://graspnet.net/datasets.html) in
  `$GRASPPANDA_DATA/graspnet1b`: `scenes/` with the annotations of scenes 100 to 189, `models/`
  and `dex_models/`.
- Environment: `repro-dexgn2` of [`dexterous/dexgraspnet2`](../../dexterous/dexgraspnet2),
  built with a CUDA 11 toolkit (`CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` of that folder). The
  `score` stage runs in the active environment, which requires GraspPanda
  ([installation](../../../docs/get_started/installation.md)).
- Disk: 0.54 GB of predictions per split, 1.6 GB for the three splits.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `WORKERS` | `8` | Processes of the `score` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11 toolkit of the `setup` stage. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)). The official implementation
  calls graspnetAPI in `eval_gripper.py`.
- NumPy 1.23.5 (repository README: 1.24.1).

## Notes

- The released configuration of `OURS_gripper` sets `data.render: 1`, and `eval_gripper.py`
  reads rendered depth from `realsense/depth_gt`.
- Marks of Table 2: `#` refined poses, `*` training grasps with a score of at least 0.9,
  `render` rendered depth.
- `eval_gripper.py` writes 1,024 grasps per view and applies no collision filter.
- The clone is shared with [`dexterous/dexgraspnet2`](../../dexterous/dexgraspnet2). The
  `code.patch` of that folder changes the Isaac Gym simulation only.
- The repository has no license file. Its README states: "This work and the dataset are licensed
  under CC BY-NC 4.0."

## Citation

```bibtex
@inproceedings{zhang2024dexgraspnet,
  title={DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes},
  author={Zhang, Jialiang and Liu, Haoran and Li, Danshi and Yu, XinQiang and Geng, Haoran and Ding, Yufei and Chen, Jiayi and Wang, He},
  booktitle={8th Annual Conference on Robot Learning},
  year={2024}
}
```
