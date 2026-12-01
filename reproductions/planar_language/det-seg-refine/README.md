# Det-Seg-Refine

[End-to-end Trainable Deep Neural Network for Robotic Grasp Detection and Semantic Segmentation from RGB](https://arxiv.org/abs/2107.05287)
(ICRA 2021) · [official implementation](https://github.com/stefan-ainetter/grasp_det_seg_cnn) at `48aeb67` · BSD-3-Clause

Det-Seg-Refine detects 4-DoF grasp rectangles and segments object classes from one RGB image. The
paper introduces OCID-Grasp, 1,763 RGB-D images of cluttered scenes from OCID with class masks and
annotated grasp rectangles. This folder runs the official implementation with the released weights
on the released test fold of OCID-Grasp.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| OCID-Grasp, test fold 0 | Grasp accuracy (class-level Jaccard index) (%) | 89.02 | 88.98 |
| OCID-Grasp, test fold 0 | Segmentation IoU (%) | 94.05 | 93.93 |

<!-- results:end -->

Reported values: Table V of the paper, row Det Seg.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, weights, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `48aeb67` and applies `code.patch`. | — |
| `env` | Creates the conda environment `repro-planar` and builds inplace_abn v1.1.0 and the C++/CUDA extensions of the repository. | — |
| `weights` | Downloads the released checkpoint `model_last.pth.tar` (505 MB) and verifies its SHA-256. | — |
| `data` | Downloads `OCID_grasp.zip` (5.3 GB), verifies its SHA-256, extracts it and deletes the archive. | — |
| `eval` | Runs `scripts/evaluate_det_seg_OCID.py` on the 352 test images. Log: `out/eval.log`. Visualizations: `out/vis/`. | 9 min |

Paths in the table are relative to `$GRASPPANDA_REPRO/det-seg-refine/`.

### Requirements

- Data: `$GRASPPANDA_DATA/ocid-grasp/OCID_grasp/`. The `data` stage downloads it from the
  [share](https://cloud.tugraz.at/index.php/s/NA7icqiJ5SeNSA6?dir=/Grasp_det_seg_cnn/OCID_grasp)
  linked in the README of the repository.
- Environment: conda environment `repro-planar` (Python 3.8, PyTorch 1.13.1+cu117, numpy 1.23.5,
  scipy 1.10.1, inplace_abn v1.1.0), also used by CROG and GR-ConvNet.
- CUDA toolkit: a CUDA 11.x toolkit in `CUDA_HOME` for the `env` stage. The stage exits if the
  toolkit has another major version. nvcc 11.8 requires gcc 11 or older as host compiler, set with
  `CC=gcc-11 CXX=g++-11`.
- Tools: `patch` for the `env` stage and `unzip` for the `data` stage, in addition to the tools
  that `check` lists.
- Disk: 5.3 GB for the archive during extraction, 12.6 GB for the extracted `OCID_grasp/`, 0.5 GB
  for the weights.
- GPU memory: 1.7 GB.

### Options

| Variable | Default | Description |
|---|---|---|
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.x toolkit for the `env` stage |
| `TORCH_CUDA_ARCH_LIST` | `8.6` | GPU architecture of the compiled extensions. `8.6` is the RTX 30 series. |
| `MAX_JOBS` | `8` | Parallel compile jobs of the `env` stage |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Evaluated on test fold 0, the fold in the dataset archive (paper: mean of 5-fold
  cross-validation).
- PyTorch 1.13.1 with CUDA 11.7 (repository: PyTorch 1.1).
- `code.patch` replaces `AT_CHECK` with `TORCH_CHECK` in the C++/CUDA sources, as PyTorch 1.5 and
  later require. No Python code is changed.
- inplace_abn v1.1.0 (repository: master branch).

## Notes

- The released code and weights are those of Det-Seg, the network without the refinement module.
- Grasp accuracy is the class-level Jaccard index of `evaluate_det_seg_OCID.py`. For each class,
  the most confident grasp whose center lies on the predicted mask is correct if its IoU with a
  ground-truth rectangle exceeds 0.25 and the angle difference is below 30°.
- The released weights are distributed under CC BY-NC-SA 4.0.

## Citation

```bibtex
@inproceedings{ainetter2021end,
  title     = {End-to-end Trainable Deep Neural Network for Robotic Grasp Detection and Semantic Segmentation from RGB},
  author    = {Ainetter, Stefan and Fraundorfer, Friedrich},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  pages     = {13452--13458},
  year      = {2021}
}
```

OCID-Grasp is built on OCID:

```bibtex
@inproceedings{suchi2019easylabel,
  title        = {EasyLabel: a semi-automatic pixel-wise object annotation tool for creating robotic RGB-D datasets},
  author       = {Suchi, Markus and Patten, Timothy and Fischinger, David and Vincze, Markus},
  booktitle    = {2019 International Conference on Robotics and Automation (ICRA)},
  pages        = {6678--6684},
  year         = {2019},
  organization = {IEEE}
}
```
