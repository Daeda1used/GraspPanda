# VGN (GIGA protocol)

[Volumetric Grasping Network: Real-time 6 DOF Grasp Detection in Clutter](https://arxiv.org/abs/2101.01132)
(CoRL 2020) · [GIGA implementation](https://github.com/UT-Austin-RPL/GIGA) at `c7a98b4` · MIT

VGN predicts grasp quality, orientation and width for each voxel of a TSDF of the scene.

This folder runs the single-view VGN weights released with GIGA on the GIGA clutter-removal
protocol, with the evaluation script of the GIGA implementation. The protocol uses packed and pile
scenes in PyBullet, one fixed side view with `dex` depth noise, and 100 rounds for each of seeds
0-4.

The weights and the protocol of the VGN paper are evaluated in [vgn-pvgn](../vgn-pvgn/).

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| packed | Grasp success rate (%) | 74.5 | 74.5 |
| packed | Declutter rate (%) | 79.2 | 76.9 |
| pile | Grasp success rate (%) | 60.7 | 63.6 |
| pile | Declutter rate (%) | 44.0 | 46.8 |

<!-- results:end -->

Reported values: Table I of the GIGA paper (RSS 2021), row VGN. Measured values are means over
seeds 0-4.

## Usage

```bash
bash run.sh check   # resolved paths and missing requirements
bash run.sh all     # env, code, data, weights, eval
```

The script calls [`../giga/run.sh`](../giga/) with `GIGA_TYPE=vgn`.

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-clutter-removal`: Python 3.8, PyTorch 1.13.1 (CUDA 11.7), torch-scatter 2.1.0, PyG 2.2.0, pybullet 2.7.9, Open3D 0.12.0. | — |
| `code` | Clones GIGA at `c7a98b4` and builds the ConvONets extensions. | — |
| `data` | Downloads GIGA's `data.zip` (16 MB, object models and weights) from Google Drive with `gdown`, verifies its SHA-256 and extracts it to `$GRASPPANDA_REPRO/_assets/giga-vgn`. | — |
| `weights` | Copies `data/models/vgn_{packed,pile}.pt` to `weights/` and verifies their SHA-256. | — |
| `eval` | Runs `scripts/sim_grasp_multiple.py --num-view 1 --sideview --add-noise dex --force --best --num-rounds 100 --type vgn`, one process per scene type and seed. Writes `out/summary.json` with the mean and the standard deviation over the seeds. | 27 min (`JOBS=2`) |

Outputs are written to `$GRASPPANDA_REPRO/vgn/`. Finished steps are skipped when the script runs
again.

### Requirements

| Item | Requirement |
|---|---|
| Data | None. The `data` stage downloads all files. |
| Conda environment | `repro-clutter-removal`, 8.5 GB, shared with [GIGA](../giga/) |
| Disk | Less than 100 MB for code, data and outputs |
| GPU memory | About 0.9 GB per evaluation job |

If `gdown` fails with a Google Drive quota error, download
[`data.zip`](https://drive.google.com/file/d/13vlsR9797qW097bYXhJ8lN8b7Eb_UdgD) in a browser and
save it as `$GRASPPANDA_REPRO/_assets/giga-vgn/giga_drive_data.zip`.

### Options

| Variable | Default | Description |
|---|---|---|
| `JOBS` | `3` | Evaluation jobs in parallel |
| `SCENES` | `packed pile` | Scene types |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Single-view weights trained by the GIGA authors, evaluated on the GIGA protocol. The VGN paper
  uses a multi-view protocol. The reported values are those of the GIGA paper.
- PyTorch 1.13.1 with CUDA 11.7 (`requirements.txt` of GIGA: 1.7.0).
- Weights and object models from the `data.zip` on Google Drive that
  [GIGA issue #2](https://github.com/UT-Austin-RPL/GIGA/issues/2) links. The README at the pinned
  commit links a copy on UT Box.
- One process per scene type and seed, each with `--seeds <seed>`. The command of the GIGA
  README runs all seeds in one process.

## Notes

- Grasp success rate is the share of grasp attempts that succeed. Declutter rate is the share of
  placed objects that are removed. Both are averaged over the seeds.
- Population standard deviation over the 5 seeds, as grasp success rate / declutter rate: measured
  2.0 / 2.2 on packed and 3.3 / 4.4 on pile, reported 1.3 / 2.3 and 4.2 / 4.9.
- The scene generator places up to 5 objects per round. The 500 packed rounds contain 1,706
  objects and the 500 pile rounds 2,416.
- The `eval` stage deletes the per-grasp TSDF and mesh files of each job and keeps `rounds.csv` and
  `grasps.csv`.

## Citation

```bibtex
@inproceedings{breyer2020volumetric,
 title={Volumetric Grasping Network: Real-time 6 DOF Grasp Detection in Clutter},
 author={Breyer, Michel and Chung, Jen Jen and Ott, Lionel and Siegwart, Roland and Nieto, Juan},
 booktitle={Conference on Robot Learning},
 year={2020},
}
@article{jiang2021synergies,
 author = {Jiang, Zhenyu and Zhu, Yifeng and Svetlik, Maxwell and Fang, Kuan and Zhu, Yuke},
 journal = {Robotics: science and systems},
 title = {Synergies Between Affordance and Geometry: 6-DoF Grasp Detection via Implicit Representations},
 year = {2021}
}
```
