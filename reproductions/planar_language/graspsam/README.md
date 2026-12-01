# GraspSAM

[GraspSAM: When Segment Anything Model Meets Grasp Detection](https://arxiv.org/abs/2409.12521)
(ICRA 2025) · [official implementation](https://github.com/gist-ailab/GraspSAM) at `bce5a1d` · no license file

GraspSAM adapts a Segment Anything model to prompt-driven grasp detection. A SAM-family image
encoder with adapters and a decoder with learnable grasp tokens predict the object mask and 4-DoF
grasp maps for a point, box or text prompt. This folder trains GraspSAM-t (EfficientSAM ViT-t)
with the official implementation on Grasp-Anything and evaluates it on the Base (seen) and New
(unseen) objects.

## Results

<!-- results:start -->

**GraspSAM-t, released weights**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Base (seen objects) | Success rate, top-1 | 0.83 | unavailable |
| New (unseen objects) | Success rate, top-1 | 0.81 | unavailable |
| Base and New | H, harmonic mean | 0.82 | unavailable |

Requires GraspSAM weights, which are not released.

**GraspSAM-t, retrained**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| Base (seen objects) | Success rate, top-1 | 0.83 | pending |
| New (unseen objects) | Success rate, top-1 | 0.81 | pending |
| Base and New | H, harmonic mean | 0.82 | pending |

<!-- results:end -->

Reported values: Table I of the paper, row GraspSAM-t (EfficientSAM ViT-t).

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, weights, train, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `bce5a1d` and applies `code.patch`. | — |
| `env` | Creates the conda environment `repro-ga2` if it is absent and installs missing packages. | — |
| `weights` | Downloads the EfficientSAM ViT-t backbone checkpoint, verifies its SHA-256 and links it into the clone. | — |
| `train` | Runs the training command of the README on the Base objects for 50 epochs. One checkpoint per epoch: `weights/trained/seen_eff_vit_t_w_ad_default/grasp_anything/<time>/`. | 35 min per epoch |
| `eval` | Runs `eval.py` on New and, with `--seen-set`, on Base with the checkpoint `CKP`. Logs: `out/eval/<TAG>_new.log` and `out/eval/<TAG>_base.log`. | — |

Paths in the table are relative to `$GRASPPANDA_REPRO/graspsam/`.

### Requirements

- Data: `$GRASPPANDA_DATA/grasp-anything/` with `image/`, `mask/` and `grasp_label_positive/`,
  from the Grasp-Anything
  [download form](https://airvlab.github.io/grasp-anything/docs/download/). The images are
  distributed as split archives, which the README of the dataset describes how to concatenate.
  `grasp_label_negative/` is not required. The split files are part of the repository.
- Environment: conda environment `repro-ga2` (Python 3.10, PyTorch 2.1.1+cu118, timm 0.9.10),
  also used by GraspMamba.
- Disk: 35 MB per checkpoint, 1.7 GB for 50 epochs.
- GPU memory: 15.1 GB reserved by PyTorch for training with `MICRO=4`. The CUDA context is not
  included.

### Options

| Variable | Default | Description |
|---|---|---|
| `MICRO` | `4` | Samples per forward pass of the `train` stage |
| `ACCUM` | `2` | Gradient-accumulation steps of the `train` stage. The batch size is `MICRO` × `ACCUM`. |
| `CKP` | `epoch49.pth` of the newest training run | Checkpoint of the `eval` stage |
| `TAG` | `eval` | Prefix of the log names of the `eval` stage |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- `code.patch` passes `crop_size=1024` to `GraspAnythingDataset` in `train.py` and `eval.py`
  (released code: the default 224), as the Jacquard calls of both scripts do and as
  [issue #7](https://github.com/gist-ailab/GraspSAM/issues/7) of the repository proposes.
- `code.patch` converts `didx`, `rot` and `zoom_factor` to Python scalars in `eval.py`.
- 50 epochs at batch size 8 on one GPU, as micro-batch 4 with 2 gradient-accumulation steps
  (paper: four RTX 3090). The defaults of `train.py` are 200 epochs and batch size 4. The
  BatchNorm layers of the decoder see 4 samples per forward pass.
- PyTorch 2.1.1 (repository: 2.0.1).
- The checkpoint of the last epoch is evaluated. The code has no validation split, and the
  `--validate` option of `train.py` is not used.
- Training uses the 8223 Base samples and evaluation the 4198 New instances that have grasp files
  in the public Grasp-Anything release (split files: 15089 seen and 8009 unseen instances).

## Notes

- `eval.py --seen-set` builds the Base set from the training part of the seen files. Base is
  measured on training samples, and New is held out.
- `data/grasp_anything_data.py` splits the seen files 90/10 in glob order before it sorts them.
  The split depends on the directory order of the file system.
- The README of the repository states that the code is released for academic use only.

## Citation

```bibtex
@article{noh2024graspsam,
  title   = {GraspSAM: When Segment Anything Model Meets Grasp Detection},
  author  = {Noh, Sangjun and Kim, Jongwon and Nam, Dongwoo and Back, Seunghyeok and Kang, Raeyoung and Lee, Kyoobin},
  journal = {arXiv preprint arXiv:2409.12521},
  year    = {2024}
}
```
