# GR-ConvNet

[Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network](https://arxiv.org/abs/1909.04810)
(IROS 2020) · [official implementation](https://github.com/skumra/robotic-grasping) at `183c6f6` · BSD-3-Clause

GR-ConvNet is a generative residual network that predicts grasp quality, angle and width for every
pixel of an RGB-D image. The pixel with the highest quality gives a 4-DoF grasp rectangle. This
folder runs `evaluate.py` of the official implementation with the two released Cornell checkpoints
(16 and 32 channels) on the last 10% of the Cornell images.

## Results

<!-- results:start -->

**GR-ConvNet, Cornell**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| image-wise split, 32-channel checkpoint | Grasp accuracy (%) | 97.7 | 86.52 |
| image-wise split, 16-channel checkpoint | Grasp accuracy (%) | 97.7 | 86.52 |
| sequential split, 32-channel checkpoint | Grasp accuracy (%) | — | 97.75 |
| sequential split, 16-channel checkpoint | Grasp accuracy (%) | — | 96.63 |

**GR-ConvNet, Jacquard**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Jacquard | Grasp accuracy (%) | 94.6 | unavailable |

Requires the full Jacquard dataset, which is distributed on request (<https://jacquard.liris.cnrs.fr/>).

<!-- results:end -->

Reported values: Table III (Cornell, RGB-D, image-wise) and Table IV (Jacquard, RGB-D) of the
paper.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, data, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `183c6f6`, which contains the checkpoints. | — |
| `env` | Creates the conda environment `repro-planar` if it is absent and installs imageio, tensorboardX, torchsummary and matplotlib 3.7.5. | — |
| `data` | Downloads the 10 Cornell tarballs (4.3 GB) from the Internet Archive, verifies their SHA-256, extracts them and converts the point clouds to depth images with `generate_cornell_depth` of the repository. | 11 min of depth conversion on the CPU |
| `eval` | Verifies the SHA-256 of both checkpoints and runs `evaluate.py --iou-eval` for each checkpoint with and without `--ds-shuffle`. Logs: `out/eval_<ch16\|ch32>_<readme\|shuffle>.log`. | 10 s per evaluation |

Paths in the table are relative to `$GRASPPANDA_REPRO/grconvnet/`.

### Requirements

- Data: `$GRASPPANDA_DATA/cornell/` with `01/` to `10/`. The `data` stage downloads the original
  tarballs from the Internet Archive.
- Environment: conda environment `repro-planar` (Python 3.8, PyTorch 1.13.1+cu117), also used by
  Det-Seg-Refine and CROG.
- Disk: 4.3 GB for the tarballs, which are deleted after extraction, and 11.8 GB for `cornell/`
  after extraction and depth conversion.
- GPU memory: 0.8 GB.

### Options

The script reads only the common variables listed in
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Each checkpoint is evaluated once on one split of 89 images (paper: image-wise accuracy
  cross-validated over three seeds).

## Notes

- A top-1 grasp is correct if its IoU with a ground-truth rectangle exceeds 0.25 and the angle
  difference is below 30°.
- The image-wise split is the last 10% of the images after the shuffle of `--ds-shuffle` (seed
  123). The sequential split is the last 10% in file order, the split of the evaluation command
  in the README of the repository.
- Under the seed-123 shuffle, 80 of the 89 images of the sequential split are in the training
  part.
- The reported image-wise value is listed against both checkpoints.
- The evaluated checkpoints are `epoch_30_iou_0.97` (16 channels) and `epoch_19_iou_0.98` (32
  channels), the last checkpoint of each released folder. The accuracies in the file names are
  validation accuracies of `train_network.py` under random rotation and zoom.

## Citation

```bibtex
@inproceedings{kumra2020antipodal,
  author    = {Kumra, Sulabh and Joshi, Shirin and Sahin, Ferat},
  title     = {Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network},
  booktitle = {2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2020},
  pages     = {9626--9633},
  doi       = {10.1109/IROS45743.2020.9340777}
}
```
