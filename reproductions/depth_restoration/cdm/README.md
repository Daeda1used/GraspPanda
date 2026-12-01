# CDM

[Manipulation as in Simulation: Enabling Accurate Geometry Perception in Robots](https://arxiv.org/abs/2509.02530)
(ICLR 2026) · [official implementation](https://github.com/ByteDance-Seed/manip-as-in-sim-suite) at `757b2ea` · Apache-2.0

A Camera Depth Model (CDM) predicts metric depth from an RGB image and the raw depth of a depth
camera. Each camera has its own ViT-L model. This folder runs the released CDM-D435 and CDM-L515
weights zero-shot on the HAMMER dataset with `eval_hammer.py`, an evaluation script of this
repository.

## Results

<!-- results:start -->

**CDM-D435**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| HAMMER D435 | L1 (m) | 0.0258 | unavailable |
| HAMMER D435 | RMSE (m) | 0.0404 | unavailable |
| HAMMER D435 | AbsRel | 0.0312 | unavailable |
| HAMMER D435 | δ0.5 | 0.9842 | unavailable |
| HAMMER D435 | δ1 | 0.9951 | unavailable |

Requires the HAMMER evaluation code of the paper, which is not released.

**CDM-L515**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| HAMMER L515 | L1 (m) | 0.0156 | unavailable |
| HAMMER L515 | RMSE (m) | 0.0297 | unavailable |
| HAMMER L515 | AbsRel | 0.0229 | unavailable |
| HAMMER L515 | δ0.5 | 0.9754 | unavailable |
| HAMMER L515 | δ1 | 0.9919 | unavailable |

Requires the HAMMER evaluation code of the paper, which is not released.

<!-- results:end -->

Reported values: Table 1 of the paper, Holed input.

## Usage

```bash
bash run.sh check                        # resolved paths and missing requirements
bash run.sh all                          # env, weights, data, eval
CAMS=d435 bash run.sh eval               # one checkpoint
SCENES='scene\d+_' bash run.sh eval      # all 32 sequences with objects
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-cdm` and clones the official implementation at `757b2ea`. | — |
| `weights` | Downloads `cdm_d435.ckpt` and `cdm_l515.ckpt` from Hugging Face and verifies their SHA-256. | — |
| `data` | Downloads the HAMMER files that `eval_hammer.py` reads to `$GRASPPANDA_DATA/hammer/`, verifies the CRC-32 of each file and verifies that all 36,067 files are present. | about 70 min |
| `eval` | Runs `eval_hammer.py` with each checkpoint of `CAMS` on the sequences selected by `SCENES`. | 78-83 min per checkpoint |

Outputs of the `eval` stage in `$GRASPPANDA_REPRO/cdm/out/`:

| File | Content |
|---|---|
| `hammer_cdm_<camera>.json` | Mean metrics per sensor for the model (`cdm`) and for the raw sensor depth (`raw`), over the selected sequences and over test scenes 12 to 14. |
| `hammer_cdm_<camera>_per_image.tsv` | One row of metrics per image, sensor and kind. |
| `eval_cdm_<camera>.log` | Log of the run with its wall time. |
| `peak_mem_mib_<camera>.txt` | Peak GPU memory of the run in MiB. |

### Requirements

| Item | Requirement |
|---|---|
| Data | [HAMMER](https://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/_dataset_processed.zip), a 170 GB archive. The `data` stage downloads 16.3 GB of it with HTTP range requests (`../dfnet/remotezip.py`): RGB, the three sensor depths, the ground truth and `intrinsics.txt` of the 32 sequences with objects. Folder: `$GRASPPANDA_DATA/hammer/`. |
| Weights | [CDM-D435](https://huggingface.co/depth-anything/camera-depth-model-d435) and [CDM-L515](https://huggingface.co/depth-anything/camera-depth-model-l515), 5.5 GB each. |
| Environment | conda environment `repro-cdm` with Python 3.10 and PyTorch 2.4.1+cu121. The `data` stage uses the system `python3`. |
| Disk | 18.5 GB for the data, 5.5 GB per checkpoint. |
| GPU memory | 5.7 GiB peak. |

### Options

| Variable | Default | Description |
|---|---|---|
| `CAMS` | `d435 l515` | Checkpoints that the `eval` stage runs. |
| `SCENES` | `scene1[234]_` | Regular expression on the sequence name. The default selects the HAMMER test scenes 12 to 14. `scene\d+_` selects all 32 sequences with objects. |

Common variables (`GRASPPANDA_DATA`, `GRASPPANDA_REPRO`, `REPRO_ENV_PREFIX`, `REPRO_CONDA_ENVS`,
`CUDA_VISIBLE_DEVICES`): [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Evaluation with `eval_hammer.py` of this repository. The official implementation contains
  inference code only (`cdm/infer.py`).

## Notes

The output of `eval_hammer.py` is not recorded as a measured value. Protocol of `eval_hammer.py`:

| Setting | Value |
|---|---|
| Model call | As in `cdm/infer.py`: holed input, depth above 25 m set to 0, input size 518, ViT-L. |
| Sensors | Each checkpoint is evaluated on the depth of the three HAMMER sensors: `d435` (RealSense D435), `l515` (RealSense L515) and `tof` (Lucid Helios). The three depths of a frame run as one batch. |
| Frames | Sequences with objects. The default `SCENES` selects 9 sequences with 1,414 frames. |
| Resolution | 1088x832, the resolution of the HAMMER RGB camera. |
| Mask | Ground truth > 0 and prediction > 0, over the whole image. |
| Depth range | Not limited. |
| Averaging | Mean of the per-image metrics. |
| L1, RMSE, AbsRel, δ0.5 | Definitions of [PromptDA](https://arxiv.org/abs/2412.14015), Table 6. δ0.5 is the share of pixels with max(d/d\*, d\*/d) < 1.25^0.5. |
| δ1 | Share of pixels with max(d/d\*, d\*/d) < 1.25. |

- δ0.5 and δ1 are fractions between 0 and 1, as in Table 1 of the paper.
- The raw sensor depth is evaluated with the same metrics over ground truth > 0 and raw depth > 0.
- xformers is not installed in `repro-cdm`. The DINOv2 layers use standard attention.

## Citation

```bibtex
@article{liu2025manipulation,
  title   = {Manipulation as in Simulation: Enabling Accurate Geometry Perception in Robots},
  author  = {Liu, Minghuan and Zhu, Zhengbang and Han, Xiaoshen and Hu, Peng and Lin, Haotong and
             Li, Xinyao and Chen, Jingxiao and Xu, Jiafeng and Yang, Yichu and Lin, Yunfeng and
             Li, Xinghang and Yu, Yong and Zhang, Weinan and Kong, Tao and Kang, Bingyi},
  journal = {arXiv preprint arXiv:2509.02530},
  year    = {2025}
}
```
