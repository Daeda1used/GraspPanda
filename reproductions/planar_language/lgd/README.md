# LGD

[Language-driven Grasp Detection](https://arxiv.org/abs/2406.09489)
(CVPR 2024) · [official implementation](https://github.com/Fsoft-AIC/LGD) at `501904d` · MIT

LGD detects a 4-DoF grasp for a text prompt with a diffusion model conditioned on the image and
the text. The paper introduces Grasp-Anything++, the language-annotated version of
Grasp-Anything. This folder runs the official implementation with the released weights on the
seen and unseen objects of the Grasp-Anything++ test split.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| seen (1363 samples) | Success rate, top-1 | 0.48 | 0.3617 |
| unseen (595 samples) | Success rate, top-1 | 0.42 | 0.3277 |
| seen and unseen | H, harmonic mean | 0.45 | 0.3439 |

<!-- results:end -->

Reported values: Table 2 of the paper, row LGD with CLIP.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, weights, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `501904d`. | — |
| `env` | Creates the conda environment `repro-lgd`. | — |
| `weights` | Downloads `CVPR_2024_weights.zip` (2.0 GB) from the link in the README of the repository, verifies its SHA-256 and extracts `model_lgd_grasp_anything++`. | — |
| `data` | Extracts the files of the test objects from the two Grasp-Anything++ archives to `grasp-anything-pp-test/` and links them with the Grasp-Anything images, masks and scene descriptions into the layout of the data loader. | — |
| `eval` | Runs `evaluate_diffusion` for seen and unseen. Logs: `out/eval_seen1.log` and `out/eval_seen0.log`. | 35 h (45 to 72 s per image) |

Paths in the table are relative to `$GRASPPANDA_REPRO/lgd/`. The `data` stage requires 1977
extracted files per archive and repeats an incomplete extraction on the next run.

### Requirements

- Grasp-Anything: `$GRASPPANDA_DATA/grasp-anything/` with `image/`, `mask/` and
  `scene_description/`, from the Grasp-Anything
  [download form](https://airvlab.github.io/grasp-anything/docs/download/). The images are
  distributed as split archives, which the README of the dataset describes how to concatenate.
  The grasp label folders of Grasp-Anything are not required.
- Grasp-Anything++: `$GRASPPANDA_DATA/grasp-anything-pp/` with `grasp_label_positive.zip`
  (3.9 GB) and `grasp_instructions.zip` (1.5 GB) from
  [airvlab/Grasp-Anything-pp](https://huggingface.co/datasets/airvlab/Grasp-Anything-pp). The
  archives stay packed, and the other archives of the dataset are not required.
- Environment: conda environment `repro-lgd` (Python 3.9, PyTorch 1.12.1+cu113, numpy 1.23.5 and
  the `requirements.txt` of the repository without its GUI, camera and system packages).
- Tools: `unzip` for the `weights` and `data` stages, in addition to the tools that `check` lists.
- Disk: 2.0 GB for the weights archive and 2.2 GB for the extracted checkpoint.
- GPU memory: 4.6 GB.

### Options

The script reads only the common variables listed in
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Evaluated on the public Grasp-Anything++ release. The README of the repository states that the
  paper used a larger dataset.
- The test files of the public release cover 515 of the 573 seen and 212 of the 230 unseen
  objects of the test split.
- 4 data-loader workers (default: 8).

## Notes

- A top-1 grasp is correct if its IoU with a ground-truth rectangle exceeds 0.25 and the angle
  difference is below 30°. H is the harmonic mean of seen and unseen.
- With its default `--split 0.01`, `evaluate_diffusion.py` skips the first 1% of the 1376 seen
  and 601 unseen grasp files and evaluates 1363 and 595 samples.
- The data loader of the official implementation uses the object name of the Grasp-Anything scene
  description as the text query.
- The forward pass of the released network encodes the query with the BERT text encoder of ALBEF
  (`inference/models/lgdm/network.py`).
- Sampling runs 1000 diffusion steps per image with the random seed 123 of
  `evaluate_diffusion.py`. The measured values are from one run.

## Citation

```bibtex
@inproceedings{Vuong_2024_CVPR,
  author    = {Vuong, An Dinh and Vu, Minh Nhat and Huang, Baoru and Nguyen, Nghia and Le, Hieu and Vo, Thieu and Nguyen, Anh},
  title     = {Language-driven Grasp Detection},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2024},
  pages     = {17902--17912}
}
```
