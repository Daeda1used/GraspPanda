# IGD

[Implicit Grasp Diffusion: Bridging the Gap between Dense Prediction and Sampling-based Grasping](https://proceedings.mlr.press/v270/song25b.html)
(CoRL 2024) · [official implementation](https://github.com/mousecpn/Implicit-Grasp-Diffusion) at `4495e02` · MIT

IGD extracts local features from an implicit representation of a TSDF of the scene and samples
grasp orientations with a diffusion model conditioned on these features.

This folder runs the official implementation with the released weights on the GIGA clutter-removal
protocol, with one sampling round per grasp (N=1). The protocol uses packed and pile scenes in
PyBullet, one fixed side view with `dex` depth noise, and 100 rounds for each of seeds 0-4.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 92.9 | 94.9 |
| packed | Declutter rate (%) | 86.7 | 88.5 |
| pile | Grasp success rate (%) | 68.2 | 77.9 |
| pile | Declutter rate (%) | 50.6 | 55.2 |

<!-- results:end -->

Reported values: Table 1 of the paper, row IGD (N=1). Measured values are means over seeds 0-4.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh all     # env, code, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Runs `../giga/run.sh env`, which creates the conda environment `repro-clutter-removal`. The environment contains diffusers and einops. | — |
| `code` | Clones Implicit-Grasp-Diffusion at `4495e02`, applies [`code.patch`](code.patch) and builds the ConvONets extensions. | — |
| `data` | Downloads GIGA's `data.zip` (object models) and the weights `IGD_packed.pt` and `IGD_pile.pt` from Google Drive with `gdown` and verifies their SHA-256. | — |
| `eval` | Runs `scripts/sim_grasp_multiple.py --num-view 1 --sideview --add-noise dex --force --best --num-rounds 100 --type igd`, one process per scene type and seed. Writes `out/summary.json` with the mean and the standard deviation over the seeds. | 1.8 h (`JOBS=1`) |

Outputs are written to `$GRASPPANDA_REPRO/igd/`. Finished steps are skipped when the script runs
again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The `data` stage downloads all files. |
| Conda environment | `repro-clutter-removal`, 8.5 GB, shared with [GIGA](../giga/) |
| Disk | About 30 MB for code, weights and outputs |
| GPU memory | 2.9 GB per evaluation job |

If `gdown` fails with a Google Drive quota error, download the files in a browser. Save
[`data.zip`](https://drive.google.com/file/d/13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD) as
`$GRASPPANDA_REPRO/_assets/giga-vgn/giga_drive_data.zip` and the weights from the
[IGD README](https://github.com/mousecpn/Implicit-Grasp-Diffusion#pretrained-model) as
`$GRASPPANDA_REPRO/igd/weights/IGD_packed.pt` and `IGD_pile.pt`.

### Options

| Variable | Default | Description |
|---|---|---|
| `JOBS` | `1` | Evaluation jobs in parallel |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- `code.patch` makes the ROS imports optional: `rospy` in `scripts/sim_grasp_multiple.py` and
  `igd.vis` in `src/igd/detection.py`. `--type igd` uses neither.
- numpy 1.23.5 (`requirements.txt`: 1.24.4).
- Object models from the Google Drive copy of GIGA's `data.zip` (IGD README: UT Box copy).
- One process per scene type and seed, each with `--seeds <seed>`. The command of the IGD
  README runs all seeds in one process.
- Gripper TCP offset `T_body_tcp`: 0.022 m, the value at the pinned commit (before commit
  `79d78fe`: 0.03 m).

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the seeds.
- Population standard deviation over the 5 seeds, as grasp success rate / declutter rate: measured
  1.9 / 2.0 on packed and 3.4 / 2.5 on pile, reported 1.8 / 1.8 and 1.9 / 1.5.
- N=1 is the default number of sampling rounds (`sample_rounds`) of the official implementation.
- The `eval` stage deletes the per-grasp TSDF and mesh files of each job and keeps `rounds.csv` and
  `grasps.csv`.

## Citation

```bibtex
@inproceedings{song2024b,
  author = {Song, Pinhao and Li, Pengteng and Detry, Renaud},
  title = {Implicit Grasp Diffusion: Bridging the Gap between Dense Prediction and Sampling-based Grasping},
  year = {2024},
  booktitle = {Conference on Robot Learning},
}
```
