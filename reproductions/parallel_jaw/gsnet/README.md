# GSNet

[Graspness Discovery in Clutters for Fast and Accurate Grasp Detection](https://openaccess.thecvf.com/content/ICCV2021/html/Wang_Graspness_Discovery_in_Clutters_for_Fast_and_Accurate_Grasp_Detection_ICCV_2021_paper.html)
(ICCV 2021) · [graspnet/graspness_unofficial](https://github.com/graspnet/graspness_unofficial) at `b5abf5a` ·
[GraspNet-baseline license](https://github.com/graspnet/graspness_unofficial/blob/b5abf5aaaf3a797514f89161d8ccc8dfc2ec0eca/LICENSE)
(non-commercial research use)

GSNet predicts 6-DoF parallel-jaw grasps from a single-view point cloud. It predicts a point-wise
graspness score, samples seed points with high graspness, selects one of 300 approach views per
seed, and predicts grasp score and width over in-plane angles and depths along that view. This
folder trains `graspnet/graspness_unofficial`, an unofficial implementation of the paper, on the
RealSense training split of GraspNet-1Billion and evaluates the checkpoint of epoch 10 on the
RealSense test split, without and with the collision filter of `test.py` (`--collision_thresh
0.01`).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 65.70 | 68.05 |
| test similar, collision filter off | AP (%) | 53.75 | 58.67 |
| test novel, collision filter off | AP (%) | 23.98 | 24.50 |
| test seen, collision filter on | AP (%) | 67.12 | 70.45 |
| test similar, collision filter on | AP (%) | 54.81 | 61.33 |
| test novel, collision filter on | AP (%) | 24.31 | 25.97 |

<!-- results:end -->

Reported values: Table 2 of the paper, row "Ours" (RealSense, without the collision filter). The
reported values with the collision filter are those of the paper in
[`configs/gsnet/metafile.yaml`](../../../configs/gsnet/metafile.yaml).

## Usage

```bash
bash run.sh check                     # resolved paths and missing requirements, writes nothing
GSNET_NUM_WORKERS=4 bash run.sh all   # code, env, labels, train, infer-self, score-self
```

`all` skips `labels` if `graspness/` and `grasp_label_simplified/` are complete. It evaluates the
three test splits without the collision filter. The same stages one by one:

```bash
bash run.sh code
bash run.sh env
bash run.sh labels
GSNET_NUM_WORKERS=4 bash run.sh train
for split in test_seen test_similar test_novel; do bash run.sh infer-self "$split" -1; done
bash run.sh score-self -1
for split in test_seen test_similar test_novel; do bash run.sh infer-self "$split" 0.01; done
bash run.sh score-self 0.01             # rows with the collision filter
```

| Stage | Action |
|---|---|
| `code` | Clones the repository at `b5abf5a` and applies [`code.patch`](code.patch). |
| `env` | Creates the conda environment `repro-gsnet` as a clone of `repro-pcr` and builds the `pointnet2` and `knn` operators of the cloned repository. |
| `labels` | Runs `dataset/generate_graspness.py` (RealSense, GPU) and `dataset/simplify_dataset.py` of the repository. Writes `graspness/` and `grasp_label_simplified/` into the GraspNet-1Billion folder. |
| `train` | Runs `train.py` on RealSense with the settings of `command_train.sh`: batch size 4, learning rate 0.001, 10 epochs. Writes one checkpoint per epoch to `weights/trained_rs/`. A second call resumes from the latest epoch. |
| `infer-self SPLIT CD` | Runs `test.py --infer` with the checkpoint of epoch 10 on `SPLIT` (`test_seen`, `test_similar` or `test_novel`). `CD` is the collision threshold, `-1` for no collision filter. Writes the predictions to `out/dump_self_realsense_cd<CD>/`. |
| `score-self CD` | Scores test seen, test similar and test novel with `python -m tools.compare_with_official` on the CPU. Writes AP, AP0.8 and AP0.4 of each split to `out/score_self_realsense_cd<CD>_<split>.json`. |

Stages for the two checkpoints that the README of the repository links (RealSense and Kinect):

| Stage | Action |
|---|---|
| `weights` | Downloads `minkuresunet_realsense.tar` and `minkuresunet_kinect.tar` (184 MB each) with `gdown` and verifies their SHA-256. |
| `infer CAM CD` | Runs `test.py --infer` with the linked checkpoint of `CAM` (`realsense` or `kinect`) on the three test splits. Writes the predictions to `out/dump_<CAM>_cd<CD>/`. |
| `score CAM CD` | Scores the three test splits on the CPU. Writes AP, AP0.8 and AP0.4 of each split to `out/score_<CAM>_cd<CD>_<split>.json`. |
| `score-scenes CAM CD SCENE...` | Scores the listed scenes of `out/dump_<CAM>_cd<CD>/` with [`score_scenes.py`](score_scenes.py) on the CPU. Prints AP, AP0.8, AP0.4 and the AP of each scene as JSON and writes it to `out/`. |

```bash
bash run.sh code
bash run.sh env
bash run.sh weights
bash run.sh infer realsense -1                  # RealSense checkpoint, no collision filter
bash run.sh score realsense -1
bash run.sh score-scenes realsense -1 100 101   # scenes 100 and 101 of the same predictions
```

If `gdown` cannot download a checkpoint, save it from the link in the README of the repository
to `$GRASPPANDA_REPRO/gsnet/weights/` under the same file name. `weights` then verifies its
SHA-256.

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`,
  in the layout of the official download ([dataset guide](../../../docs/user_guides/datasets.md)).
  `labels` writes into this folder.
- Environment: conda environment `repro-gsnet` with Python 3.8, PyTorch 1.13.1 (CUDA 11.7) and
  MinkowskiEngine 0.5.4, cloned from `repro-pcr`. If `repro-pcr` does not exist, `env` first runs
  the `code` and `env` stages of the [PCR reproduction](../pcr/). `weights` installs `gdown` into
  `repro-gsnet`.
- CUDA toolkit: CUDA 11.x in `CUDA_HOME` for the operator build. `env` exits before it creates
  anything if `$CUDA_HOME/bin/nvcc` is not a CUDA 11.x compiler.
- GraspPanda: installed in the active environment for the score stages and `all`. Run
  `pip install -e .` from the repository root
  ([installation](../../../docs/get_started/installation.md)).
- Time (one RTX 3090): `train` 17.7 h for 10 epochs, `infer-self` 35 min for the three test
  splits, `score-self` 9 min on the CPU.
- GPU memory: 7.9 GB (`train`, batch size 4).
- Disk: about 122 GB in the GraspNet-1Billion folder for the labels. In
  `$GRASPPANDA_REPRO/gsnet/`: `code/` 6 MB, `weights/trained_rs/` about 1.8 GB for ten
  checkpoints of 184 MB, and 369 MB for the two linked checkpoints. The conda
  environment takes about 6 GB.

Data of each stage in the GraspNet-1Billion folder:

| Stage | Reads | Writes |
|---|---|---|
| `labels` | Scenes 0-99, `grasp_label/`, `collision_label/` | `graspness/` (about 110 GB), `grasp_label_simplified/` (about 12 GB) |
| `train` | Scenes 0-99, `collision_label/`, `graspness/`, `grasp_label_simplified/` | — |
| `infer-self`, `infer` | RealSense images of scenes 100-189 (`infer kinect`: Kinect images) | — |
| `score-self`, `score`, `score-scenes` | `models/`, `dex_models/` | — |

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion folder. |
| `GSNET_NUM_WORKERS` | `0` | DataLoader workers of `train.py`. |
| `GSNET_EARLY_CKPT` | unset | Iterations of the first epoch after which `train.py` saves an additional copy of the weights (`minkuresunet_iter<N>.tar`), separated by commas. |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.x toolkit of the `env` stage. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | Compute capability the operators are built for. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `16` | Parallel compile jobs of the `env` stage. |
| `SCORE_WORKERS` | `4` | Processes of the score stages. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the evaluator. |

Variables common to all scripts:
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Implementation: `graspnet/graspness_unofficial`, a fork of
  [rhett-chen/graspness_implementation](https://github.com/rhett-chen/graspness_implementation).
- PyTorch 1.13.1 with CUDA 11.7 and MinkowskiEngine 0.5.4 (repository: PyTorch 1.8).
- `knn` operator on the CUDA caching allocator of PyTorch and an empty `utils/__init__.py`
  (`code.patch`). The repository uses the THC API, which PyTorch 1.11 removed.
- `--split` option of `test.py` (`code.patch`). `test.py` of the repository runs test seen only.
- DataLoader with 4 workers, set with `GSNET_NUM_WORKERS=4` (repository: 0).
- Evaluation with the GraspPanda evaluator (repository: graspnetAPI in `test.py --eval`). The
  evaluator returns the same result as graspnetAPI on 1,592 recorded frames
  ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- License: the repository is distributed under the GraspNet-baseline Software License Agreement
  of Shanghai Jiao Tong University, which permits academic and non-profit research use only.
- Library method: [GSNet](../../../configs/gsnet/README.md), with results in the
  [model zoo](https://daeda1used.github.io/GraspPanda/model_zoo/).

## Citation

```bibtex
@inproceedings{wang2021graspness,
  title     = {Graspness Discovery in Clutters for Fast and Accurate Grasp Detection},
  author    = {Wang, Chenxi and Fang, Hao-Shu and Gou, Minghao and Fang, Hongjie and Gao, Jin and Lu, Cewu},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021}
}
```
