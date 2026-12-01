# DGS-Net

[DGS-Net: Learning Dexterous Grasps from Single-View Point Clouds via a Multi-Object Scene Dataset](https://arxiv.org/abs/2603.15410)
(T-ASE 2026) · [official implementation](https://github.com/4taotao8/DGS-Net) at `14b497c` · MIT

DGS-Net predicts dexterous grasps from a single-view point cloud of a cluttered scene with a Point
Transformer V3 backbone. Its outputs are graspable regions, 6-D hand rotations, offsets from the
observed points to the tool center point of the hand, and the 20 joint values of the pre-grasp and
of the final grasp. This folder runs the inference script of the official implementation with the
released weights on the README example and on the 256 views of one validation scene of the DGS-Net
dataset.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| 10 objects per scene | SR (%) | 79.80 | unavailable |
| 10 objects per scene | CR (%) | 87.24 | unavailable |

Requires the closed-loop evaluation script and the 240 test scenes of the paper, which are not released.

<!-- results:end -->

Reported values: Table IV of the paper (arXiv v2).

## Usage

```bash
bash run.sh check                      # resolved paths and missing requirements, writes nothing
bash run.sh all                        # all stages in order
bash run.sh <stage>                    # one stage
SCENE=201 VIEWS=64 bash run.sh infer   # validation scene 201, views 0 to 63
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Uses the conda environment `repro-graspgen` of [GraspGen](../../grasp_generation/graspgen) (Python 3.10, torch 2.1.0+cu121, spconv-cu120, flash-attn 2.7.2.post1). Runs the `env` stage of GraspGen if a required package is missing. | — |
| `infer` | Clones the code at `14b497c` and downloads the weights (Git LFS object, SHA-256 verified). Runs `infer_rgbd.py --visualize-count 0` on the README example, then `infer_rgbd.predict()` on every view of validation scene `SCENE` with [`validation_scene.py`](validation_scene.py). | 6 min |

`infer` writes to `$GRASPPANDA_REPRO/dgs-net/out/`: `example_grasps.npz` for the README example, and
one `.npz` file per view with `summary.json` in `scene_0200/` for scene 200.

### Requirements

| Requirement | Details |
|---|---|
| Data | None to download manually. `infer` fetches one validation scene from `scenes.zip` of [4taotao8/DGS-Net](https://huggingface.co/datasets/4taotao8/DGS-Net) by HTTP range requests into `$GRASPPANDA_DATA/dgs-net/scenes` (196 MB for scene 200; the archive is 20.5 GB). The validation scenes are 200 to 239 (`test_range` in `config.yaml`). |
| Environment | A CUDA 12 toolkit in `CUDA_HOME` (default `/usr/local/cuda-12.1`) and g++ 12 or older (`/usr/bin/g++`, or the compiler in `CXX`) for the extensions that the `env` stage of GraspGen builds. |
| Disk | Weights 206 MB, scene 200 196 MB, outputs of its 256 views 24 MB. |
| GPU memory | 1.7 GB (1,668 MiB allocated by PyTorch). |

### Options

| Variable | Default | Description |
|---|---|---|
| `SCENE` | `200` | Validation scene of `infer`. |
| `VIEWS` | `256` | Number of views of the scene, starting at view 0. |

## Differences from the paper

- torch 2.1.0+cu121 and spconv-cu120 (README: torch 2.0.1+cu117 and spconv-cu117 2.3.6).
- timm 1.0.15 (`requirements.txt`: 0.9.12).

## Notes

- The benchmark of Table IV has 240 test scenes of 10 objects, generated with the simulator of the
  paper. Each trial takes one random view on a hemisphere of radius 1 m and executes the top-scored
  grasp with its pre-grasp and final joint values. A grasp succeeds if the object is lifted by at
  least 10 cm.
- SR is the grasp success rate and CR the scene clearance rate. An object is removed after a
  successful grasp or after 3 failures.
- The repository at `14b497c` contains inference, training and the PyBullet data-generation
  simulator (`simulation_data/`). The closed-loop evaluation script and the list of test scenes are
  not released.
- arXiv v1 reports this experiment as Table III, with different values for 10 objects.
- Reference output of `infer`: 126 grasps after NMS on the README example, and 232.99 grasps per
  view on average over the 256 views of scene 200 (1.16 s per view, model loading included).

## Citation

The README of the official implementation refers to the
[IEEE Xplore entry](https://ieeexplore.ieee.org/document/11719723) for the BibTeX.

```bibtex
@article{geng2026dgsnet,
  title={DGS-Net: Learning Dexterous Grasps from Single-View Point Clouds via a Multi-Object Scene Dataset},
  author={Geng, Tao and Yang, Dapeng and Liu, Ziwei and Zhang, Le and Qi, Le and Li, WangYang and Ren, Yi and Luo, Shan and Ni, Fenglei},
  journal={IEEE Transactions on Automation Science and Engineering},
  year={2026},
  url={https://ieeexplore.ieee.org/document/11719723}
}
```
