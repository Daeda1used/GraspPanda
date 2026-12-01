# Contact-GraspNet (GraspClutter6D port)

[Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes](https://arxiv.org/abs/2103.14127)
(ICRA 2021) · [PyTorch port by the GraspClutter6D authors](https://github.com/SeungBack/gc6d-contact-graspnet) at `2caa95b` · no license file

Contact-GraspNet predicts grasp contacts on a depth point cloud, each with the approach
direction, the closing direction and the opening width of a parallel-jaw grasp. This folder runs
the PyTorch port of the GraspClutter6D authors with its two sets of released weights, trained on
GraspNet-1Billion and on GraspClutter6D, on the GraspClutter6D test split, RealSense D435 (235
scenes, 3,055 frames). The predictions are evaluated with graspclutter6dAPI with the collision
filter of the port off and on.

## Results

<!-- results:start -->

**Contact-GraspNet, trained on GraspNet-1Billion**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| collision filter on | AP (%) | 10.73 | 9.90 |
| collision filter on | AP0.8 (%) | 13.18 | 12.15 |
| collision filter on | AP0.4 (%) | 5.75 | 5.44 |
| collision filter off | AP (%) | — | 6.34 |
| collision filter off | AP0.8 (%) | — | 7.79 |
| collision filter off | AP0.4 (%) | — | 3.37 |

**Contact-GraspNet, trained on GraspClutter6D**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| collision filter on | AP (%) | — | 22.61 |
| collision filter on | AP0.8 (%) | — | 27.86 |
| collision filter on | AP0.4 (%) | — | 12.88 |
| collision filter off | AP (%) | — | 20.02 |
| collision filter off | AP0.8 (%) | — | 24.60 |
| collision filter off | AP0.4 (%) | — | 11.42 |

<!-- results:end -->

Reported values: Table IX of the [GraspClutter6D paper](https://arxiv.org/abs/2504.06866),
Contact-GraspNet trained on GraspNet-1Billion.

## Usage

```bash
bash run.sh check        # resolved paths and missing requirements, writes nothing
bash run.sh all          # all stages, both sets of weights
bash run.sh infer g1b    # one stage for one set of weights: g1b or gc6d
bash run.sh eval g1b
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-cgnet` with Python 3.10, PyTorch 2.5.1 (CUDA 12.1), `SeungBack/graspnetAPI` at `d71df90` and `SeungBack/graspclutter6dAPI` at `a7798be`. | about 10 min |
| `code` | Clones the repository at `2caa95b`. | seconds |
| `weights` | Downloads `train_g1b_rs.pth` and `train_gc6d_rs.pth` (26.5 MB each) from Google Drive with `gdown` and verifies their SHA-256. | seconds |
| `infer CKPT` | Runs `test.py --infer` on the test split. `CKPT` is `g1b` or `gc6d`. | 1 h 42 min (`g1b`), 2 h 01 min (`gc6d`) |
| `eval CKPT` | Runs `test.py --eval` on the predictions with `--collision_thresh 0` and with `--collision_thresh 0.01`. CPU only. | per set of weights: 20 to 35 min (filter off), 4.9 to 5.5 h (filter on) |

Outputs are written to `$GRASPPANDA_REPRO/contact-graspnet-gc6d/`.

| Path | Content |
|---|---|
| `code/`, `weights/` | Clone of the port and the released weights. |
| `out/<ckpt>_to_gc6d/dump/` | Predictions of `test.py --infer`. |
| `out/<ckpt>_to_gc6d/dump_cd/` | Predictions after the collision filter. |
| `out/<ckpt>_to_gc6d/eval_cd0.json` | `ap`, `ap_0.8` and `ap_0.4` as fractions, collision filter off. |
| `out/<ckpt>_to_gc6d/eval_cd0.01.json` | `ap`, `ap_0.8` and `ap_0.4` as fractions, collision filter on. |

### Requirements

- Data: [GraspClutter6D](https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D), about
  220 GB, in `$GRASPPANDA_DATA/graspclutter6d` with the layout of the
  [dataset guide](../../../docs/user_guides/datasets.md). Inference reads `scenes/` and
  `split_info/`. The evaluation also reads `grasp_label/`, `collision_label/`, `models_m/` and
  `dex_models/`.
- Environment: `conda`. The `env` stage creates `repro-cgnet`.
- Disk: 53 MB for `weights/`, 0.8 GB for `dump/` of `g1b`, 0.2 to 0.3 GB for each `dump_cd/`.
- GPU memory: 3168 MiB during inference (`nvidia-smi`). The evaluation uses no GPU.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPCLUTTER6D_ROOT` | `$GRASPPANDA_DATA/graspclutter6d` | GraspClutter6D root. The script passes it to `test.py` as `GC6D_ROOT`. |
| `EVAL_WORKERS` | `6` | Processes of the `eval` stage. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- The collision filter of the `eval` stage runs on the CPU with `--device cpu` (port: GPU).

## Notes

- Collision filter on corresponds to `--collision_thresh 0.01`, the setting of the README of the
  port. The filter is `ModelFreeCollisionDetectorGPU` of the port.
- The evaluator is graspclutter6dAPI at `a7798be`. The GraspClutter6D evaluator of the GraspPanda
  library follows graspclutter6dAPI at `ddb2ee7`. The evaluation code of the two commits differs
  in rectangle grasps and in the de-duplication of object ids.
- The port builds on
  [elchun/contact_graspnet_pytorch](https://github.com/elchun/contact_graspnet_pytorch), a
  PyTorch implementation of Contact-GraspNet.
- The repository of the port has no license file. The original Contact-GraspNet implementation
  ([NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet)) is released under an
  NVIDIA license for non-commercial use.

## Citation

```bibtex
@inproceedings{sundermeyer2021contact,
  title={{Contact-GraspNet}: Efficient 6-{DoF} Grasp Generation in Cluttered Scenes},
  author={Sundermeyer, Martin and Mousavian, Arsalan and Triebel, Rudolph and Fox, Dieter},
  booktitle={2021 IEEE international conference on robotics and automation (ICRA)},
  pages={13438--13444},
  year={2021},
  organization={IEEE}
}

@article{back2025graspclutter6d,
  title={{GraspClutter6D}: A Large-Scale Real-World Dataset for Robust Perception and Grasping in Cluttered Scenes},
  author={Back, Seunghyeok and Lee, Joosoon and Kim, Kangmin and Rho, Heeseon and Lee, Geonhyup and Kang, Raeyoung and Lee, Sangbeom and Noh, Sangjun and Lee, Youngjin and Lee, Taeyeop and others},
  journal={IEEE Robotics and Automation Letters},
  year={2025},
  publisher={IEEE}
}
```
