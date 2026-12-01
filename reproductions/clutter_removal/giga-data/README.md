# GIGA training data

Training data of [GIGA](https://github.com/UT-Austin-RPL/GIGA) (RSS 2021) for packed and pile
scenes, generated with the scripts of the official implementation at `c7a98b4`.
[GIGA (retrained)](../giga-self/), [EquiGIGA](../equigiga/) and [EquiIGD](../equiigd/) train on
this data. The folder has no results.

## Usage

```bash
bash run.sh check          # resolved paths and missing folders
bash run.sh generate 16    # 16 processes per scene type, then merge and post-processing
```

| Stage | Action | Time |
|---|---|---|
| `generate [K]` | Runs `gen` for both scene types in parallel with K processes each (default 16), then `merge`, then `post` with 12 processes per scene type. | 29 h (K = 16, CPU only) |
| `gen <scene> <K>` | Splits the missing trials of a scene type over K single-process runs of `scripts/generate_data_parallel.py`. Each run writes its own folder under `parts/<scene>/`. | — |
| `merge <scene>` | Joins the folders of `parts/<scene>/` into `data_<scene>_train_raw` and writes `merge_report.json` with the rows and scenes of each folder. | — |
| `post <scene> <N>` | Runs `clean_balance_data.py`, `construct_dataset_parallel.py` and `save_occ_data_parallel.py` with N processes. | — |
| `all` | Runs `generate` with K = 16. | 29 h |

`<scene>` is `pile` or `packed`. The stages `generate`, `gen`, `merge` and `post` first run the
`env`, `code` and `data` stages of [`../giga/run.sh`](../giga/).

The stages run the commands of the GIGA README at `c7a98b4`:

```bash
python scripts/generate_data_parallel.py --scene <scene> --object-set <scene>/train --num-grasps 4000000 ...
python scripts/clean_balance_data.py <raw>
python scripts/construct_dataset_parallel.py --single-view --add-noise dex <raw> <processed>
python scripts/save_occ_data_parallel.py <raw> 100000 2
```

### Output

```text
$GRASPPANDA_DATA/giga/
├── data_pile_train_raw/                  grasps.csv  grasps_all_trials.csv  setup.json  merge_report.json  scenes/  mesh_pose_list/  occ/
├── data_pile_train_processed_dex_noise/  grasps.csv  scenes/  point_clouds/
├── data_packed_train_raw/                (as pile)
└── data_packed_train_processed_dex_noise/
```

| Path | Content |
|---|---|
| `data_<scene>_train_raw/scenes/` | Side-view depth image and camera extrinsics of each scene |
| `data_<scene>_train_raw/mesh_pose_list/` | Object mesh paths and poses of each scene |
| `data_<scene>_train_raw/grasps.csv` | Grasp trials after `clean_balance_data.py` |
| `data_<scene>_train_raw/grasps_all_trials.csv` | All grasp trials |
| `data_<scene>_train_raw/occ/` | Occupancy samples, 2 × 100,000 points per scene |
| `data_<scene>_train_processed_dex_noise/scenes/` | TSDF grids from noisy single side views |
| `data_<scene>_train_processed_dex_noise/grasps.csv` | Grasps in voxel coordinates |

| Folder | pile | packed |
|---|---:|---:|
| `data_<scene>_train_raw` without `occ/` | 4.5 GB | 4.8 GB |
| `data_<scene>_train_raw/occ` | 46.7 GB | 46.7 GB |
| `data_<scene>_train_processed_dex_noise` | 1.4 GB | 1.6 GB |

### Requirements

| Item | Requirement |
|---|---|
| Conda environment | `repro-clutter-removal` of [GIGA](../giga/), 8.5 GB |
| Disk | 105.7 GB for the data |
| CPU | K processes per scene type for `gen`, N for `post`. No GPU is used. |

### Options

| Variable | Default | Description |
|---|---|---|
| `GIGA_DATA` | `$GRASPPANDA_DATA/giga` | Output folder |
| `GIGA_TOTAL` | `4000000` | Grasp trials per scene type |

Variables common to all scripts: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the GIGA README

- `gen` starts K single-process runs with one output folder each, and `merge` joins the folders.
  The command of the GIGA README runs one process pool that appends to a single `grasps.csv`.
- [`gen_buffered.py`](gen_buffered.py) runs `scripts/generate_data_parallel.py` and appends the 120
  rows of a scene to `grasps.csv` in one write. The official script opens the file for every grasp.
  The rows and their order are unchanged.
- `post` copies `grasps.csv` to `grasps_all_trials.csv` before `clean_balance_data.py` rewrites
  `grasps.csv` in place.

## Notes

- Each generation process seeds NumPy with a random integer below 1000 plus its rank, as in the
  official script. The generated data differs between runs.
- `gen` counts the trials in `parts/<scene>/` and generates the missing ones. `merge` and `post`
  skip a scene type that is finished (`merge_report.json`, `.post_<scene>.done`).
- If `post` stops before it finishes, delete `data_<scene>_train_processed_dex_noise` before the
  next run. `construct_dataset_parallel.py` does not write into an existing folder.
- The generator runs whole scenes of 120 trials.

Training data of the retrained weights of GIGA, EquiGIGA and EquiIGD:

| | pile | packed |
|---|---:|---:|
| Grasp trials (`grasps_all_trials.csv`) | 3,998,191 | 3,998,430 |
| Successful trials | 336,962 | 650,959 |
| Scenes | 33,326 | 33,327 |
| Rows of `grasps.csv` after `clean_balance_data.py` | 624,936 | 1,277,558 |
| Positive rows of `grasps.csv` | 312,468 | 638,779 |

## License

- GIGA is released under the MIT license. VGN, on which the data generation of GIGA builds, is
  released under the BSD-3-Clause license.
- `gen_buffered.py` imports this code and contains none of it.
- `mesh_pose_list` stores mesh paths (`data/urdfs/...`) and poses. The object meshes come from
  GIGA's `data.zip` and are not part of this repository.

## Citation

```bibtex
@article{jiang2021synergies,
 author = {Jiang, Zhenyu and Zhu, Yifeng and Svetlik, Maxwell and Fang, Kuan and Zhu, Yuke},
 journal = {Robotics: science and systems},
 title = {Synergies Between Affordance and Geometry: 6-DoF Grasp Detection via Implicit Representations},
 year = {2021}
}
@inproceedings{breyer2020volumetric,
 title={Volumetric Grasping Network: Real-time 6 DOF Grasp Detection in Clutter},
 author={Breyer, Michel and Chung, Jen Jen and Ott, Lionel and Siegwart, Roland and Nieto, Juan},
 booktitle={Conference on Robot Learning},
 year={2020},
}
```
