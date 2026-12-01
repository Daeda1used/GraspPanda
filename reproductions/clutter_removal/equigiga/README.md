# EquiGIGA

[Equivariant Volumetric Grasping](https://arxiv.org/abs/2507.18847) (arXiv 2025) ·
[official implementation](https://github.com/mousecpn/Equivariant-Volumetric-Grasping) at `08b2e77` · Apache-2.0

EquiGIGA predicts grasp quality, orientation and width at query points of a TSDF of the scene. It
is the GIGA model with a tri-plane UNet that is equivariant to rotations by 90° about the vertical
axis.

This folder runs the official implementation on the GIGA clutter-removal protocol with the released
weights and with weights retrained on the training data of [giga-data](../giga-data/). The protocol
uses packed and pile scenes in PyBullet, one fixed side view with `dex` depth noise, and 100 rounds
for each of seeds 0-4.

## Results

<!-- results:start -->

**EquiGIGA, released weights**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 94.5 | 86.7 |
| packed | Declutter rate (%) | 91.4 | 87.1 |
| pile | Grasp success rate (%) | 79.1 | 67.2 |
| pile | Declutter rate (%) | 77.3 | 64.0 |

**EquiGIGA, retrained, packed**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 94.5 | 94.0 |
| packed | Declutter rate (%) | 91.4 | 92.2 |

**EquiGIGA, retrained, pile**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| pile | Grasp success rate (%) | 79.1 | 72.0 |
| pile | Declutter rate (%) | 77.3 | 60.4 |

<!-- results:end -->

Reported values: Table 1 of the paper (arXiv v4). Measured values are means over seeds 0-4.

## Usage

```bash
bash run.sh check                 # resolved paths and missing requirements
CKPT=official bash run.sh eval    # env, code, evaluation of the released weights
bash run.sh all                   # env, code, data, train, evaluation of the retrained weights
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-equivg` as a clone of `repro-clutter-removal` ([`../giga/run.sh env`](../giga/)) and installs escnn 1.0.11, einops 0.8.1, urchin 0.0.29, POT 0.9.4 and fpsample 0.3.3. | — |
| `code` | Clones the repository at `08b2e77` into `$GRASPPANDA_REPRO/equigiga/code` and applies [`code.patch`](code.patch). Downloads GIGA's `data.zip` (object models) with `gdown` and verifies its SHA-256. | — |
| `data` | Checks the training data folders in `$GIGA_DATA` and exits with status 1 if one is missing. [`../giga-data/run.sh generate`](../giga-data/) creates them. | — |
| `train` | Runs the training command of the official README, `train_equigiga.py --dataset <processed> --dataset_raw <raw> --num-workers $NW --epochs 12 --batch-size 128` for packed and pile. Saves the checkpoints to `weights/trained/equi_giga_<scene>/`. | 18.7 h (pile, `NW=8`), 20.2 h (packed, `NW=4`) |
| `eval` | Runs the validation command of the official README, `sim_grasp_multiple.py --num-view 1 --sideview --add-noise dex --force --best --num-rounds 100 --type equi_giga` on the checkpoint selected by `CKPT`, one process per scene type and seed. Writes `out/equi_giga_summary.json`, with the suffix `_last` or `_official` for these values of `CKPT`. | 19 min (released weights, `JOBS=3`) |

Outputs are written to `$GRASPPANDA_REPRO/equigiga/`. A finished training is skipped when the
script runs again. An interrupted training restarts from the first epoch.

### Requirements

| Item | Requirement |
|---|---|
| Data | None for the released weights. For `train`: `data_<scene>_train_raw` (with `occ/`) and `data_<scene>_train_processed_dex_noise` for packed and pile in `$GRASPPANDA_DATA/giga`, 105.7 GB. [giga-data](../giga-data/) generates them. |
| Compiler | `gfortran` for the `env` stage. py3nj 0.2.1, a dependency of escnn, is built from source. |
| Conda environment | `repro-equivg`, 8.5 GB, in addition to `repro-clutter-removal`, 8.5 GB |
| GPU memory | 8.7 GB for training at batch size 128, 0.9 GB per evaluation job |

If `gdown` fails with a Google Drive quota error, download
[`data.zip`](https://drive.google.com/file/d/13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD) in a browser and
save it as `$GRASPPANDA_REPRO/_assets/giga-vgn/giga_drive_data.zip`.

### Options

| Variable | Default | Description |
|---|---|---|
| `CKPT` | `best` | Evaluated checkpoint: `best` (highest validation AP), `last` (last epoch) or `official` (released weights). `best` and `last` require a finished training. |
| `SCENES` | `packed pile` | Scene types for training and evaluation |
| `JOBS` | `3` | Evaluation jobs in parallel |
| `NW` | `8` | DataLoader workers of the training |
| `GIGA_DATA` | `$GRASPPANDA_DATA/giga` | Folder of the training data |
| `EPOCHS` | `12` | Training epochs |
| `BS` | `128` | Batch size |
| `OCC_CACHE` | `0` | Occupancy files that the data loader keeps open: `0` none, `N` at most N, `-1` all, as in the official implementation |
| `MICRO` | `0` | Chunk size for gradient accumulation within a batch. `0` disables it. |
| `SAVE_AT` | `0` | Iteration after which an additional copy of the weights is saved. `0` disables it. |
| `EQUI_MODEL` | `equi_giga` | `equi_igd` selects EquiIGD. [`../equiigd/run.sh`](../equiigd/) sets it. |

`OCC_CACHE`, `MICRO` and `SAVE_AT` set the variables `EQUI_OCC_CACHE`, `EQUI_MICRO_BATCH` and
`EQUI_SAVE_AT` that `code.patch` adds to the official implementation. Variables common to all
scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Retrained weights: training data generated by [giga-data](../giga-data/) with the scripts of
  GIGA. The paper trains on data from the data collection pipeline of the authors, with 1.5M grasps
  in 5,000 packed scenes and 4M grasps in 10,000 pile scenes.
- Retrained weights: 8 DataLoader workers by default (official README: 12). The recorded packed
  training uses `NW=4`.
- Retrained weights: `OCC_CACHE=0` by default, which reads each occupancy file without keeping it
  open (added by `code.patch`; official implementation: all files open, `OCC_CACHE=-1`). The
  recorded pile training uses `OCC_CACHE=-1`.
- numpy 1.23.5 (`requirements.txt`: 1.24.0), POT 0.9.4 (`requirements.txt`: version not pinned).
- fpsample 0.3.3 added. `dataset/dataset_voxel.py` imports it, and `requirements.txt` does not
  list it.

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the seeds.
- Population standard deviation over the 5 seeds, as grasp success rate / declutter rate. Released
  weights: measured 1.0 / 1.8 on packed and 2.8 / 2.7 on pile, reported 1.3 / 1.2 and 2.2 / 3.9.
  Retrained weights: 1.5 / 2.8 on packed and 2.4 / 2.5 on pile.
- The released weights and the code at the pinned commit implement the model of arXiv v4.
- The simulator of the repository renders 848 × 480 images with fx = fy = 426.7. The simulator of
  GIGA renders 640 × 480 images with fx = fy = 540.
- The recorded pile result of the retrained weights uses the checkpoint of epoch 11, which has the
  highest validation AP (0.9484) of the 12 epochs.
- After a run with other values of `EPOCHS` or `BS`, delete
  `weights/trained/equi_giga_<scene>` to train again.
- The `eval` stage reuses finished seeds. It exits if a results folder holds results of another
  checkpoint, identified by `checkpoint.sha256` in that folder.

## Citation

```bibtex
@article{song2025equivariant,
  title={Equivariant Volumetric Grasping},
  author={Song, Pinhao and Hu, Yutong and Li, Pengteng and Detry, Renaud},
  journal={arXiv preprint arXiv:2507.18847},
  year={2025}
}
```
