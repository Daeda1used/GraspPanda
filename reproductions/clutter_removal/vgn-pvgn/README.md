# VGN

[Volumetric Grasping Network: Real-time 6 DOF Grasp Detection in Clutter](https://arxiv.org/abs/2101.01132)
(CoRL 2020) · [official implementation](https://github.com/ethz-asl/vgn) at `d7af062` · BSD-3-Clause

VGN predicts grasp quality, orientation and width for each voxel of a TSDF of the scene.

This folder runs the official implementation with the released weights (`vgn_conv.pth`) on the VGN
clutter-removal protocol. The protocol uses packed and pile scenes with 5 objects in PyBullet, a
TSDF fused from 6 views on a circle, no depth noise, a random grasp among those above the quality
threshold, and 200 rounds.

The single-view VGN weights released with GIGA are evaluated on the GIGA protocol in
[vgn](../vgn/).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Success rate (%) | 87.6 | 88.1 |
| packed | Percent cleared (%) | 80.4 | 83.4 |
| pile | Success rate (%) | 62.3 | 62.5 |
| pile | Percent cleared (%) | 46.4 | 45.1 |

<!-- results:end -->

Reported values: Table 1 of the paper, rows with ε = 0.90, the default threshold of the official
implementation. Measured values are from one run of 200 rounds per scene type.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh all     # env, code, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Runs `../giga/run.sh env`, which creates the conda environment `repro-clutter-removal`. | — |
| `code` | Clones `ethz-asl/vgn` at `d7af062` and applies [`code.patch`](code.patch). | — |
| `data` | Downloads the data folder of the VGN README (6.5 MB, object models and `vgn_conv.pth`) from Google Drive with `gdown`, verifies the SHA-256 of the archive and of the weights, and extracts it to `$GRASPPANDA_REPRO/_assets/giga-vgn`. | — |
| `eval` | Runs `scripts/sim_grasp.py --model vgn_conv.pth --scene {packed,pile} --object-set {packed,pile}/test --num-rounds 200` with the defaults of the script: 5 objects, seed 42, 6 views, quality threshold 0.90. Writes `out/summary.json`. | 34 min (`JOBS=1`) |

Outputs are written to `$GRASPPANDA_REPRO/vgn-pvgn/`. Finished steps are skipped when the script
runs again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The `data` stage downloads all files. |
| Conda environment | `repro-clutter-removal`, 8.5 GB, shared with [GIGA](../giga/) |
| Disk | Less than 50 MB for code, data and outputs |
| GPU memory | 0.8 GB per evaluation process |

If `gdown` fails with a Google Drive quota error, download the
[data folder](https://drive.google.com/file/d/1MysYHve3ooWiLq12b58Nm8FWiFBMH-bJ) in a browser and
save it as `$GRASPPANDA_REPRO/_assets/giga-vgn/vgn_drive_data.zip`.

### Options

| Variable | Default | Description |
|---|---|---|
| `JOBS` | `1` | Scene types in parallel |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- One run of 200 rounds per scene type with seed 42, the default of `scripts/sim_grasp.py`.
- `code.patch` makes `from vgn import vis` optional in `src/vgn/detection.py` and
  `src/vgn/experiments/clutter_removal.py`. `vis` requires ROS and is used only with `--rviz`.

## Notes

- Success rate and percent cleared are computed by `vgn.experiments.clutter_removal.Data` of the
  official implementation. Percent cleared is pooled over the rounds with at least one grasp, 195
  of 200 packed rounds and 198 of 200 pile rounds.
- `--seed 42` fixes the scene generation. The executed grasp is drawn with the unseeded global
  NumPy generator, and results vary between runs.
- Binomial standard error of the success rate: 1.3 points on packed (649 grasps) and 1.9 points on
  pile (685 grasps).
- The scene generator places up to 5 objects per round. The 200 packed rounds contain 696
  objects and the 200 pile rounds 958.
- The `eval` stage deletes the per-grasp TSDF files and keeps `rounds.csv` and `grasps.csv`.

## Citation

```bibtex
@inproceedings{breyer2020volumetric,
 title={Volumetric Grasping Network: Real-time 6 DOF Grasp Detection in Clutter},
 author={Breyer, Michel and Chung, Jen Jen and Ott, Lionel and Siegwart, Roland and Nieto, Juan},
 booktitle={Conference on Robot Learning},
 year={2020},
}
```
