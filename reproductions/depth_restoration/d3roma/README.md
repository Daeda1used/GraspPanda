# D3RoMa

[D3RoMa: Disparity Diffusion-based Depth Sensing for Material-Agnostic Robotic Manipulation](https://arxiv.org/abs/2409.14365)
(CoRL 2024) · [official implementation](https://github.com/songlin/d3roma) at `e120688` · no license file (README: CC BY-NC 4.0)

D3RoMa predicts disparity with a diffusion model and converts it to depth, for scenes with
transparent and specular objects. The model is conditioned on an IR stereo pair and the raw sensor
depth (Left+Right+Raw) or on an RGB image and the raw sensor depth (RGB+Raw). This folder runs
`evaluate.py` of the official implementation with the two released checkpoints on the HISS test
set, and with the RGB+Raw checkpoint on STD-CatKnown and STD-CatNovel.

## Results

<!-- results:start -->

**D3RoMa, Left+Right+Raw, HISS**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| HISS | RMSE (m) | 0.0378 | 0.0831 |
| HISS | REL | 0.0067 | 0.0388 |
| HISS | MAE (m) | 0.0084 | 0.0426 |
| HISS | δ1.05 (%) | 97.86 | 83.23 |
| HISS | δ1.10 (%) | 99.22 | 93.75 |
| HISS | δ1.25 (%) | 99.76 | 97.48 |

**D3RoMa, RGB+Raw, HISS**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| HISS | RMSE (m) | 0.0378 | 0.0909 |
| HISS | REL | 0.0067 | 0.0384 |
| HISS | MAE (m) | 0.0084 | 0.0450 |
| HISS | δ1.05 (%) | 97.86 | 80.93 |
| HISS | δ1.10 (%) | 99.22 | 91.82 |
| HISS | δ1.25 (%) | 99.76 | 97.39 |

**D3RoMa, RGB+Raw, STD**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| STD-CatKnown | RMSE (m) | 0.0109 | 0.0170 |
| STD-CatKnown | REL | 0.0051 | 0.0167 |
| STD-CatKnown | MAE (m) | 0.0036 | 0.0122 |
| STD-CatKnown | δ1.05 (%) | 98.41 | 96.55 |
| STD-CatKnown | δ1.10 (%) | 99.46 | 99.57 |
| STD-CatKnown | δ1.25 (%) | 99.94 | 99.95 |
| STD-CatNovel | RMSE (m) | 0.0390 | 0.0182 |
| STD-CatNovel | REL | 0.0177 | 0.0221 |
| STD-CatNovel | MAE (m) | 0.0104 | 0.0132 |
| STD-CatNovel | δ1.05 (%) | 91.19 | 93.72 |
| STD-CatNovel | δ1.10 (%) | 96.17 | 98.05 |
| STD-CatNovel | δ1.25 (%) | 99.51 | 99.93 |

<!-- results:end -->

Reported values: Table 11 in Appendix H of the paper (HISS) and Table 2 of the paper, D3RoMa
conditioned on RGB+Raw without guidance (STD).

## Usage

```bash
bash run.sh check                                    # resolved paths and missing requirements
bash run.sh all                                      # env, weights, data, eval
EVALS="hiss_ep199 hiss_rgbraw" bash run.sh all       # HISS runs only, no STD data required
EVAL_BS=4 bash run.sh eval                           # batch size 4 in every run
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `env` | Creates the conda environment `repro-d3roma`, clones the official implementation at `e120688` and applies `code.patch`. | — |
| `weights` | Downloads the two checkpoint archives from Hugging Face, verifies their SHA-256 and unpacks them. | — |
| `data` | Downloads the HISS test set to `$GRASPPANDA_DATA/hiss/`, verifies its SHA-256 and links HISS and STD into the folder layout of the official implementation. | — |
| `eval` | Runs `evaluate.py` once per run of `EVALS` and prints the final metrics of each run. Exits with status 1 if a run fails or its data are missing. | 10 min to 10.4 h per run |

Runs of the `eval` stage:

| Run (`EVALS`) | Checkpoint | Test set | Batch size | Time (one RTX 3090) | Peak GPU memory |
|---|---|---|---:|---:|---:|
| `hiss_ep199` | Left+Right+Raw | HISS, 195 frames | 2 | 16 min | 7.2 GiB |
| `hiss_rgbraw` | RGB+Raw | HISS, 195 frames | 4 | 10 min | 8.2 GiB |
| `std_catknown_rgbraw` | RGB+Raw | STD-CatKnown, 22,500 frames | 2 | 10.4 h | 7.2 GiB |
| `std_catnovel_rgbraw` | RGB+Raw | STD-CatNovel, 4,500 frames | 2 | 2.1 h | 7.2 GiB |

Outputs of the `eval` stage in `$GRASPPANDA_REPRO/d3roma/out/<run>/`:

| File | Content |
|---|---|
| `stdout.log` | Output of `evaluate.py`. The final metrics are the last `default` block. |
| `eval.log` | Log written by `evaluate.py`. |
| PNG files | Error maps of every run and denoising figures of the HISS runs. |
| `peak_mem_mib.txt` | Peak GPU memory of the run in MiB. |

### Requirements

| Item | Requirement |
|---|---|
| Data, HISS | [`hiss-val.tar.gz`](https://huggingface.co/datasets/songlinwei/HISS), 299 MB, downloaded by the `data` stage. Folder: `$GRASPPANDA_DATA/hiss/hssd-isaac-sim-300hq/`. |
| Data, STD | `$GRASPPANDA_DATA/std/STD-CatKnown/real_data` and `$GRASPPANDA_DATA/std/STD-CatNovel/real_data_novel`, required by the STD runs only. `bash ../swindrnet/run.sh data` writes both folders and the two DREDS test sets. |
| Weights | [`ldm_sf-mixed.ep199.tar.gz` and `ldm_sf-mixed.raw+rgb.ep56.tar.gz`](https://huggingface.co/songlinwei/d3roma), 10.3 GB unpacked. |
| Environment | conda environment `repro-d3roma` with Python 3.8, PyTorch 1.12.1+cu113 and diffusers 0.30.3. |
| Disk | 10.3 GB for the weights, 47.2 GB for STD-CatKnown and 8.8 GB for STD-CatNovel. |
| GPU memory | 7.2 GiB peak at batch size 2, 8.2 GiB at batch size 4. |

STD without the DREDS test sets: download `STD-CatKnown.tar.gz` (44.5 GB) and `STD-CatNovel.tar.gz`
(8.2 GB) from the [DREDS mirror](https://mirrors.pku.edu.cn/dl-release/DREDS_ECCV2022/data/), set
`GRASPPANDA_DATA` and extract each archive into its own folder.

```bash
mkdir -p "$GRASPPANDA_DATA/std/STD-CatKnown" "$GRASPPANDA_DATA/std/STD-CatNovel"
tar xzf STD-CatKnown.tar.gz -C "$GRASPPANDA_DATA/std/STD-CatKnown"   # creates STD-CatKnown/real_data
tar xzf STD-CatNovel.tar.gz -C "$GRASPPANDA_DATA/std/STD-CatNovel"   # creates STD-CatNovel/real_data_novel
```

### Options

| Variable | Default | Description |
|---|---|---|
| `EVALS` | `hiss_ep199 hiss_rgbraw std_catknown_rgbraw std_catnovel_rgbraw` | Runs of the `eval` stage, separated by spaces. |
| `EVAL_BS` | `2` or `4` per run | Batch size of every run. |

Common variables (`GRASPPANDA_DATA`, `GRASPPANDA_REPRO`, `REPRO_ENV_PREFIX`, `REPRO_CONDA_ENVS`,
`CUDA_VISIBLE_DEVICES`): [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Released weights trained on mixed datasets: SceneFlow, DREDS and HISS for Left+Right+Raw
  (`ldm_sf-mixed.ep199`), and DREDS, HISS and ClearPose for RGB+Raw (`ldm_sf-mixed.raw+rgb.ep56`).
  Table 2 of the paper reports a model trained on DREDS, whose weights are not released.
- Guidance off, the default of the configurations (`guide_source=None`,
  `flow_guidance_weights=[0.0]`).
- Evaluation at 320x180 with 10 DDPM steps and without scale-and-shift alignment of the
  prediction, as in the configurations shipped with the released weights (`eval_ldm_mixed`,
  `eval_ldm_mixed_rgb+raw`). The per-benchmark configurations of the repository
  (`eval_dreds_reprod`, `eval_his_sim`) use 224x126, 128 sampling steps and alignment to the
  ground-truth disparity (`safe_ssi`).
- Batch size 2 for `hiss_ep199` and the STD runs (configurations: 4).
- `seed=42` and `PYTHONHASHSEED=0`.
- `code.patch`: `ActiveStereoDataset` takes its length and its index wrap from the RGB image list.
  The official implementation takes both from the IR image list, which is empty for STD. The
  patch does not change the HISS runs.
- diffusers 0.30.3, transformers 4.44.2 and accelerate 0.34.2 (repository README: not pinned).
  `h5py` 3.11.0 is added to the environment.
- HISS test set as released: 4 scenes, 205 frames (paper: 300 images of 5 scenes).

## Notes

- The HISS loader skips paths that contain `bed`, `glass` or `mirror`. 195 of the 205 frames are
  evaluated.
- STD has no IR stereo pair. Only the RGB+Raw checkpoint runs on STD.
- Metrics are averaged over the frames of a batch and then over batches, and the sampling noise is
  drawn per batch. The results depend on the batch size.
- The data loader shuffles and sampling is stochastic. `seed=42` fixes both.
- With diffusers 0.30.3, `evaluate.py` stops with `StopIteration` for some values of
  `PYTHONHASHSEED`. The script sets `PYTHONHASHSEED=0`.
- The STD runs set `task.plot_denoised_images=false` and `task.plot_error_map=false`.
  `evaluate.py` writes one error-map PNG per batch in every run: 11,250 files for STD-CatKnown and
  2,250 for STD-CatNovel.
- The weights of the models of Tables 1 (DREDS-CatKnown), 3 (SynTODD), 4 (ClearPose) and
  5 (SceneFlow) of the paper are not released.
- The repository has no license file at the pinned commit. Its README licenses the work and the
  dataset under CC BY-NC 4.0, which excludes commercial use.

## Citation

```bibtex
@inproceedings{wei2024droma,
  title     = {D3RoMa: Disparity Diffusion-based Depth Sensing for Material-Agnostic Robotic Manipulation},
  author    = {Songlin Wei and Haoran Geng and Jiayi Chen and Congyue Deng and Wenbo Cui and Chengyang Zhao
               and Xiaomeng Fang and Leonidas Guibas and He Wang},
  booktitle = {8th Annual Conference on Robot Learning},
  year      = {2024},
  url       = {https://openreview.net/forum?id=7E3JAys1xO}
}
```
