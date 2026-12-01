# GIGA

[Synergies Between Affordance and Geometry: 6-DoF Grasp Detection via Implicit Representations](https://arxiv.org/abs/2104.01542)
(RSS 2021) · [official implementation](https://github.com/UT-Austin-RPL/GIGA) at `c7a98b4` · MIT

GIGA predicts grasp quality, orientation and width at query points of a TSDF of the scene,
together with the occupancy of the scene, as implicit functions.

This folder runs the official implementation with the released weights on the GIGA clutter-removal
protocol. The protocol uses packed and pile scenes in PyBullet, one fixed side view with `dex`
depth noise, and 100 rounds for each of seeds 0-4.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 83.5 | 84.6 |
| packed | Declutter rate (%) | 84.3 | 85.2 |
| pile | Grasp success rate (%) | 69.3 | 71.6 |
| pile | Declutter rate (%) | 49.8 | 51.4 |

<!-- results:end -->

Reported values: Table I of the paper. Measured values are means over seeds 0-4.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh all     # env, code, data, weights, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-clutter-removal`: Python 3.8, PyTorch 1.13.1 (CUDA 11.7), torch-scatter 2.1.0, PyG 2.2.0, pybullet 2.7.9, Open3D 0.12.0. | — |
| `code` | Clones GIGA at `c7a98b4` and builds the ConvONets extensions. | — |
| `data` | Downloads GIGA's `data.zip` (16 MB, object models and weights) from Google Drive with `gdown`, verifies its SHA-256 and extracts it to `$GRASPPANDA_REPRO/_assets/giga-vgn`. | — |
| `weights` | Copies `data/models/giga_{packed,pile}.pt` to `weights/` and verifies their SHA-256. | — |
| `eval` | Runs `scripts/sim_grasp_multiple.py --num-view 1 --sideview --add-noise dex --force --best --num-rounds 100 --type giga`, one process per scene type and seed. Writes `out/summary.json` with the mean and the standard deviation over the seeds. | 24 min (`JOBS=3`) |

Outputs are written to `$GRASPPANDA_REPRO/giga/`. Finished steps are skipped when the script runs
again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The `data` stage downloads all files. |
| Conda environment | `repro-clutter-removal`, 8.5 GB |
| Disk | Less than 100 MB for code, data and outputs |
| GPU memory | 0.9 GB per evaluation job |
| CPU | One thread per evaluation job |

If `gdown` fails with a Google Drive quota error, download
[`data.zip`](https://drive.google.com/file/d/13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD) in a browser and
save it as `$GRASPPANDA_REPRO/_assets/giga-vgn/giga_drive_data.zip`.

### Options

| Variable | Default | Description |
|---|---|---|
| `JOBS` | `3` | Evaluation jobs in parallel |
| `SCENES` | `packed pile` | Scene types |
| `GIGA_TYPE` | `giga` | Model type: `giga`, `vgn` or `giga_aff`. The work folder is `$GRASPPANDA_REPRO/giga`, `vgn` or `giga-aff`. |
| `GIGA_ID` | derived from `GIGA_TYPE` | Name of the work folder under `$GRASPPANDA_REPRO` |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

The scripts of [VGN (GIGA protocol)](../vgn/), [GIGA-Aff](../giga-aff/) and
[GIGA (retrained)](../giga-self/) call this script. The `env` stage creates the environment of
[EdgeGraspNet](../edgegrasp/), [VN-EdgeGraspNet](../vn-edgegrasp/), [IGD](../igd/),
[VGN](../vgn-pvgn/) and [GIGA training data](../giga-data/).

## Differences from the paper

- PyTorch 1.13.1 with CUDA 11.7 (`requirements.txt`: 1.7.0).
- Weights and object models from the `data.zip` on Google Drive that
  [GIGA issue #2](https://github.com/UT-Austin-RPL/GIGA/issues/2) links. The README at the pinned
  commit links a copy on UT Box.
- One process per scene type and seed, each with `--seeds <seed>`. The command of the GIGA
  README runs all seeds in one process.

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the seeds.
- Population standard deviation over the 5 seeds, as grasp success rate / declutter rate: measured
  1.0 / 0.8 on packed and 3.2 / 3.5 on pile, reported 2.4 / 2.2 and 3.3 / 3.9.
- The scene generator places up to 5 objects per round. The 500 packed rounds contain 1,701
  objects and the 500 pile rounds 2,406.
- The `eval` stage deletes the per-grasp TSDF and mesh files of each job and keeps `rounds.csv` and
  `grasps.csv`.

## Citation

```bibtex
@article{jiang2021synergies,
 author = {Jiang, Zhenyu and Zhu, Yifeng and Svetlik, Maxwell and Fang, Kuan and Zhu, Yuke},
 journal = {Robotics: science and systems},
 title = {Synergies Between Affordance and Geometry: 6-DoF Grasp Detection via Implicit Representations},
 year = {2021}
}
```
