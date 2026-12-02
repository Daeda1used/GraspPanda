# ZeroGrasp

[ZeroGrasp: Zero-Shot Shape Reconstruction Enabled Robotic Grasping](https://arxiv.org/abs/2504.10857)
(CVPR 2025) · [official implementation](https://github.com/sh8/ZeroGrasp) at `152f67c` · CC BY-NC 4.0

ZeroGrasp reconstructs the objects of an RGB-D scene as octrees from instance masks and predicts
grasps on the reconstructed surfaces. This folder runs the official implementation with the
released weights, trained on the synthetic ZeroGrasp-11B dataset, on the GraspNet-1Billion test
split, RealSense, with ground-truth instance masks. It also retrains the model on
GraspNet-1Billion with the training code of the official implementation. The predictions are
evaluated with the GraspPanda evaluator.

## Results

<!-- results:start -->

**ZeroGrasp, released weights, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | — | 35.35 |
| test seen, collision filter on | AP0.8 (%) | — | 43.92 |
| test seen, collision filter on | AP0.4 (%) | — | 25.49 |
| test similar, collision filter on | AP (%) | — | 31.02 |
| test similar, collision filter on | AP0.8 (%) | — | 38.04 |
| test similar, collision filter on | AP0.4 (%) | — | 21.95 |
| test novel, collision filter on | AP (%) | — | 13.18 |
| test novel, collision filter on | AP0.8 (%) | — | 16.31 |
| test novel, collision filter on | AP0.4 (%) | — | 6.74 |
| test seen, NMS only | AP (%) | — | 6.79 |
| test seen, NMS only | AP0.8 (%) | — | 8.68 |
| test seen, NMS only | AP0.4 (%) | — | 3.97 |
| test similar, NMS only | AP (%) | — | 4.72 |
| test similar, NMS only | AP0.8 (%) | — | 5.81 |
| test similar, NMS only | AP0.4 (%) | — | 2.92 |
| test novel, NMS only | AP (%) | — | 2.48 |
| test novel, NMS only | AP0.8 (%) | — | 3.00 |
| test novel, NMS only | AP0.4 (%) | — | 1.28 |

**ZeroGrasp, retrained, RealSense**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter on | AP (%) | 70.53 | 70.04 |
| test seen, collision filter on | AP0.8 (%) | 82.28 | 81.18 |
| test seen, collision filter on | AP0.4 (%) | 64.26 | 63.25 |
| test similar, collision filter on | AP (%) | 62.51 | 54.28 |
| test similar, collision filter on | AP0.8 (%) | 74.26 | 64.53 |
| test similar, collision filter on | AP0.4 (%) | 54.97 | 45.96 |
| test novel, collision filter on | AP (%) | 26.46 | 23.92 |
| test novel, collision filter on | AP0.8 (%) | 33.13 | 29.54 |
| test novel, collision filter on | AP0.4 (%) | 15.11 | 11.81 |
| test seen, NMS only | AP (%) | — | 50.49 |
| test seen, NMS only | AP0.8 (%) | — | 58.53 |
| test seen, NMS only | AP0.4 (%) | — | 46.02 |
| test similar, NMS only | AP (%) | — | 40.03 |
| test similar, NMS only | AP0.8 (%) | — | 47.12 |
| test similar, NMS only | AP0.4 (%) | — | 34.83 |
| test novel, NMS only | AP (%) | — | 18.52 |
| test novel, NMS only | AP0.8 (%) | — | 22.83 |
| test novel, NMS only | AP0.4 (%) | — | 9.20 |

<!-- results:end -->

Reported values: Table 3 of the paper, model trained on GraspNet-1Billion.

## Usage

```bash
bash run.sh check                                  # resolved paths and missing requirements, writes nothing
bash run.sh all                                    # released weights: code, env, weights, dump, score
bash run.sh cache && bash run.sh train             # training on GraspNet-1Billion, RealSense
bash run.sh dump-self && bash run.sh score-self    # retrained weights
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `152f67c` with its submodule, checks out `octree_feature_extractor` at `5e84aea` and applies [`code.patch`](code.patch). | — |
| `env` | Creates the conda environment `repro-zerograsp` with Python 3.11, PyTorch 2.2.0 (CUDA 12.1), xformers 0.0.24 and ocnn 2.2.6, and builds the feature extractor. Requires the `code` stage. | — |
| `weights` | Downloads `epoch=1-step=80000.ckpt` (224 MB) from Google Drive with `gdown` and verifies its SHA-256. | — |
| `dump` | Runs `g1b_dump.py` on scenes `SCENE_L` to `SCENE_R - 1`. Writes `out/dump/cd/` (collision filter on) and `out/dump/nocd/` (NMS only). | about 30 h, 4 to 6 s per frame |
| `score` | Runs `python -m tools.compare_with_official` on the sets of predictions in `VARIANTS` for the three test splits. CPU only. | about 6 min per set |
| `cache` | Builds the label and geometry caches of `g1b_train_data.py` for the training scenes 0 to 99 (12 MB). CPU only. | — |
| `train` | Runs `main.py --mode training` with `configs/g1b_train.yaml`: 20 epochs, 32,000 optimizer steps, AdamW, learning rate 1e-3 halved every 5,000 steps, batch size 4 with gradient accumulation over `ZG_ACCUM` steps. Saves the weights every 800 steps, resumes from the newest file and retries up to 5 times. | about 56 h |
| `dump-self` | Runs `g1b_dump.py` with the weights `SELF_CKPT` and writes `out/dump_self/`. | as `dump` |
| `score-self` | Runs the evaluation on `out/dump_self/`. | as `score` |

Outputs are written to `$GRASPPANDA_REPRO/zerograsp/`.

| Path | Content |
|---|---|
| `code/` | Patched clone. |
| `weights/` | Released weights. `weights/trained/` holds one file of 224 MB per 800 training steps. |
| `out/dump/cd/`, `out/dump/nocd/` | Predictions of the released weights, 0.4 GB and 3.0 GB. |
| `out/dump_self/` | Predictions of the retrained weights. |
| `out/score_<cd\|nocd>_<split>.json` | AP, AP0.8 and AP0.4 of each split, released weights. |
| `out/score_self_<cd\|nocd>_<split>.json` | AP, AP0.8 and AP0.4 of each split, retrained weights. |

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  with the layout of the [dataset guide](../../../docs/user_guides/datasets.md). The `dump`
  stages read `scenes/`. The `score` stages read `models/` and `dex_models/`. The `cache` and
  `train` stages read the RealSense images of the training scenes 0 to 99 in `scenes/`,
  `models/`, `grasp_label/` and `collision_label/`.
- Environment: `conda` and a CUDA 12 toolkit (`CUDA_HOME`) for the `env` stage. The `score`
  stages run in the active environment, which requires GraspPanda
  ([installation](../../../docs/get_started/installation.md)).
- GPU memory, allocated by PyTorch: 1.1 to 2.5 GiB in the `dump` stage. Training: 2.88 GiB at
  batch size 1, 5.41 GiB at batch size 2, about 11 to 13 GB at batch size 4.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion root. |
| `SCENE_L`, `SCENE_R` | `100`, `190` | First scene and end of the scene range (exclusive) of the `dump` stages. |
| `VARIANTS` | `cd nocd` | Sets of predictions that the `score` stages evaluate. |
| `SCORE_WORKERS` | `4` | Processes of the `score` stages. |
| `ZG_CACHE` | `$GRASPPANDA_REPRO/zerograsp/g1b_cache` | Folder of the training caches. |
| `ZG_ACCUM` | `4` | Gradient accumulation steps of the `train` stage. |
| `SELF_CKPT` | `$GRASPPANDA_REPRO/zerograsp/weights/trained/epoch=19-step=32000.ckpt` | Weights of the `dump-self` stage. |
| `CUDA_HOME` | `/usr/local/cuda-12.1` | CUDA 12 toolkit that builds the extensions. |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architecture of the extensions. `8.6` is the RTX 3090. |
| `MAX_JOBS` | `4` | Parallel compile jobs of the `env` stage. |
| `GRASPPANDA_CACHE` | `~/.cache/grasppanda` | Per-object cache of the GraspPanda evaluator. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Released weights: trained on ZeroGrasp-11B only (paper, Table 3: models trained on
  GraspNet-1Billion).
- `g1b_dump.py`, added by `code.patch`, runs the steps of `demo.py` for each object of each
  frame and concatenates the grasps of all objects. The steps are reconstruction, grasp
  decoding, the reconstruction-based collision filter with its width and depth refinement, and
  NMS with 3 cm and 30°.
- Instance masks: ground-truth label images (paper: fine-tuned SAM 2 masks).
- Grasp score: graspness channel, as decoded by `demo.py` (paper, Appendix B.1: graspness times
  quality).
- The collision filter runs per 4 cm cell of grasp centers against the points within 0.075 m
  and the first 16 points (`demo.py`: all points at once).
- Seed of each frame: scene × 256 + frame. The CVAE samples its latent at inference.
- The NMS-only setting skips the collision filter together with its width and depth refinement.
- `octree_feature_extractor` at `5e84aea` (submodule pointer: `d602008`). ocnn 2.2.6
  (`requirements.txt`: version not pinned).
- Retrained weights: `g1b_train_data.py` builds each training frame from the GraspNet-1Billion
  files in the format of `make_sample()`. It computes the narrow-band SDF of the meshes on the
  2.5 mm grid and per-point labels from the grasp and collision labels, with the graspness of
  GSNet and the highest-scoring grasp within 5 mm. The GraspNet-1Billion training set of the
  paper is not released.
- Retrained weights: batch size 4 with gradient accumulation over 4 steps (paper: batch size
  16), 32,000 optimizer steps and the learning-rate schedule of the paper, no validation.
  BatchNorm statistics are computed on batches of 4.
- Evaluation with the GraspPanda evaluator, which returns the same result as graspnetAPI on 1,592 recorded
  frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- The ZeroGrasp-11B dataset is not required.
- The `dump-self` stage loads the weights of the last training step,
  `epoch=19-step=32000.ckpt`.
- `code.patch` changes `main.py` and `zerograsp/utils/dataset.py` and adds `g1b_dump.py`,
  `g1b_train_data.py` and `configs/g1b_train.yaml`. In `fetch_data`, it changes an `if` to an
  `elif`, which enables `.json` camera files.
- The repository is released under CC BY-NC 4.0, for non-commercial use. `code.patch` contains
  material adapted from the repository and is distributed under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The Apache-2.0 license of
  GraspPanda does not apply to this file.

## Citation

```bibtex
@InProceedings{Iwase_CVPR_2025,
  title     = {{ZeroGrasp: Zero-Shot Shape Reconstruction Enabled Robotic Grasping}},
  author    = {Iwase, Shun and Irshad, Muhammad Zubair and Liu, Katherine and Guizilini, Vitor and Lee, Robert and Ikeda, Takuya and Amma, Ayako and Nishiwaki, Koichi and Kitani, Kris and Ambru{\c{s}}, Rare{\c{s}} and Zakharov, Sergey},
  booktitle = {CVPR},
  year      = {2025}
}
```
