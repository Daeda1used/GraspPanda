# EquiIGD

[Equivariant Volumetric Grasping](https://arxiv.org/abs/2507.18847) (arXiv 2025) ·
[official implementation](https://github.com/mousecpn/Equivariant-Volumetric-Grasping) at `08b2e77` · Apache-2.0

EquiIGD is the rotation-equivariant variant of IGD. It combines the equivariant tri-plane UNet of
EquiGIGA with equivariant deformable-attention decoders and a flow-matching model that samples
grasp orientations.

This folder runs the official implementation on the GIGA clutter-removal protocol with the released
weights and with weights retrained on the training data of [giga-data](../giga-data/). The protocol
uses packed and pile scenes in PyBullet, one fixed side view with `dex` depth noise, and 100 rounds
for each of seeds 0-4.

## Results

<!-- results:start -->

**EquiIGD, released weights**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 98.0 | — |
| packed | Declutter rate (%) | 92.0 | — |
| pile | Grasp success rate (%) | 79.5 | 75.0 |
| pile | Declutter rate (%) | 77.0 | 75.1 |

**EquiIGD, retrained**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 98.0 | 88.4 |
| packed | Declutter rate (%) | 92.0 | 93.7 |
| pile | Grasp success rate (%) | 79.5 | 68.0 |
| pile | Declutter rate (%) | 77.0 | 66.4 |

<!-- results:end -->

Reported values: Table 1 of the paper (arXiv v4), row EquiIGD (N=1). Measured values are means over
seeds 0-4.

## Usage

```bash
bash run.sh check                 # resolved paths and missing requirements
CKPT=official bash run.sh eval    # env, code, evaluation of the released pile weights
bash run.sh all                   # env, code, data, train, evaluation of the retrained weights
```

The script calls [`../equigiga/run.sh`](../equigiga/) with `EQUI_MODEL=equi_igd`.

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-equivg` as a clone of `repro-clutter-removal` ([`../giga/run.sh env`](../giga/)) and installs escnn 1.0.11, einops 0.8.1, urchin 0.0.29, POT 0.9.4 and fpsample 0.3.3. | — |
| `code` | Clones the repository at `08b2e77` into `$GRASPPANDA_REPRO/equigiga/code` and applies [`../equigiga/code.patch`](../equigiga/code.patch). Downloads GIGA's `data.zip` (object models) with `gdown` and verifies its SHA-256. | — |
| `data` | Checks the training data folders in `$GIGA_DATA` and exits with status 1 if one is missing. [`../giga-data/run.sh generate`](../giga-data/) creates them. | — |
| `train` | Runs the training command of the official README, `train_equiigd.py --dataset <processed> --dataset_raw <raw> --num-workers $NW --epochs 12 --batch-size 128` for packed and pile. Saves the checkpoints to `weights/trained/equi_igd_<scene>/`. | 16.1 h (pile), 32.8 h (packed) |
| `eval` | Runs the validation command of the official README, `sim_grasp_multiple.py --num-view 1 --sideview --add-noise dex --force --best --num-rounds 100 --type equi_igd` on the checkpoint selected by `CKPT`, one process per scene type and seed. Writes `out/equi_igd_summary.json`, with the suffix `_last` or `_official` for these values of `CKPT`. | 22 min (released pile weights, `JOBS=2`) |

Outputs are written to `$GRASPPANDA_REPRO/equiigd/`. A finished training is skipped when the script
runs again. An interrupted training restarts from the first epoch.

### Requirements

| Item | Requirement |
|---|---|
| Data | None for the released weights. For `train`: `data_<scene>_train_raw` (with `occ/`) and `data_<scene>_train_processed_dex_noise` for packed and pile in `$GRASPPANDA_DATA/giga`, 105.7 GB. [giga-data](../giga-data/) generates them. |
| Compiler | `gfortran` for the `env` stage. py3nj 0.2.1, a dependency of escnn, is built from source. |
| Conda environment | `repro-equivg`, 8.5 GB, shared with [EquiGIGA](../equigiga/), in addition to `repro-clutter-removal`, 8.5 GB |
| GPU memory | 9.4 GB for training at batch size 128, 1.8 GB per evaluation job |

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
| `EPOCHS` | `12` | Training epochs, at least 2 |
| `BS` | `128` | Batch size |
| `OCC_CACHE` | `0` | Occupancy files that the data loader keeps open: `0` none, `N` at most N, `-1` all, as in the official implementation |
| `MICRO` | `0` | Chunk size for gradient accumulation within a batch. `0` disables it. |
| `SAVE_AT` | `0` | Iteration after which an additional copy of the weights is saved. `0` disables it. |

`OCC_CACHE`, `MICRO` and `SAVE_AT` set the variables `EQUI_OCC_CACHE`, `EQUI_MICRO_BATCH` and
`EQUI_SAVE_AT` that `code.patch` adds to the official implementation. Variables common to all
scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Retrained weights: training data generated by [giga-data](../giga-data/) with the scripts of
  GIGA. The paper trains on data from the data collection pipeline of the authors, with 1.5M grasps
  in 5,000 packed scenes and 4M grasps in 10,000 pile scenes.
- Retrained weights: 8 DataLoader workers by default (official README: 12). The recorded trainings
  use `NW=4`.
- Retrained weights: the training reads each occupancy file without keeping it open
  (`OCC_CACHE=0`, added by `code.patch`). The official implementation keeps the files open.
- numpy 1.23.5 (`requirements.txt`: 1.24.0), POT 0.9.4 (`requirements.txt`: version not pinned).
- fpsample 0.3.3 added. `dataset/dataset_voxel.py` imports it, and `requirements.txt` does not
  list it.

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the seeds.
- The repository contains released EquiIGD weights for pile scenes only,
  `checkpoints/full_equiigd_pile_dex_randview.pt`. They are evaluated with the fixed side view of
  the validation command.
- Population standard deviation over the 5 seeds, as grasp success rate / declutter rate. Released
  weights: measured 1.4 / 3.2 on pile. Retrained weights: measured 1.9 / 0.8 on packed and 1.6 / 2.5
  on pile. Reported: 0.6 / 1.5 on packed and 1.3 / 1.1 on pile.
- After a run with other values of `EPOCHS` or `BS`, delete
  `weights/trained/equi_igd_<scene>` to train again.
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
