# GraspMamba

[GraspMamba: A Mamba-based Language-driven Grasp Detection Framework with Hierarchical Feature Learning](https://arxiv.org/abs/2409.14403)
(IROS 2025) · [official implementation](https://github.com/Eric-nguyen1402/Grasp_Mamba) at `3b62f66` · no license file

GraspMamba detects a 4-DoF grasp for the object named in a text prompt from one RGB image. It
fuses SigLIP text features with the features of a MambaVision backbone at several levels. This
folder trains the model with the official implementation on Grasp-Anything and evaluates it on
the seen and unseen objects.

## Results

<!-- results:start -->

**GraspMamba, released weights**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| seen | Success rate | 0.73 | unavailable |
| unseen | Success rate | 0.44 | unavailable |
| seen and unseen | H | 0.59 | unavailable |

Requires GraspMamba weights, which are not released.

**GraspMamba, retrained**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| seen (9137 samples, 8223 of them training samples) | Success rate, top-5 | 0.73 | 0.6589 |
| unseen (4198 samples) | Success rate, top-5 | 0.44 | 0.3533 |
| seen and unseen, top-5 | H, arithmetic mean | 0.59 | 0.5061 |
| seen and unseen, top-5 | H, harmonic mean | — | 0.4599 |
| held-out 10% of seen (914 validation samples) | Success rate, top-5 | — | 0.5284 |
| held-out 10% of seen (914 validation samples) | Success rate, top-1 | — | 0.4508 |
| unseen (4198 samples) | Success rate, top-1 | — | 0.2923 |
| held-out seen and unseen, top-1 | H, harmonic mean | — | 0.3546 |

<!-- results:end -->

Reported values: Table I of the IROS 2025
[camera-ready paper](https://www.csc.liv.ac.uk/~anguyen/assets/pdfs/2025_IROS_GraspMamba.pdf),
row GraspMamba + SigLIP.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, train, eval
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `3b62f66` and applies `code.patch`. | — |
| `env` | Creates the conda environment `repro-ga2` and builds mamba-ssm and causal-conv1d with the toolkit in `CUDA_HOME`. | — |
| `train` | Runs `train_network.py` with the settings of `run_training.sh` for 50 epochs. Checkpoints: `weights/trained/<time>_training_grasp_mamba/`. | 11 h |
| `eval` | Runs `evaluate_test.py` five times with the checkpoint `MODEL`: top-5 on seen and unseen, top-1 on unseen, top-5 and top-1 on the held-out seen samples. Logs: `out/eval/`. | 3 h |

Paths in the table are relative to `$GRASPPANDA_REPRO/graspmamba/`.

### Requirements

- Data: `$GRASPPANDA_DATA/grasp-anything/` with `image/`, `mask/`, `scene_description/` and
  `grasp_label_positive/`, from the Grasp-Anything
  [download form](https://airvlab.github.io/grasp-anything/docs/download/). The images are
  distributed as split archives, which the README of the dataset describes how to concatenate.
  `grasp_label_negative/` is not required. The split files are part of the repository.
- Models: `google/siglip-base-patch16-224` and `nvidia/MambaVision-L-1K`, downloaded from the
  Hugging Face Hub on first use into `weights/hf/`.
- Environment: conda environment `repro-ga2` (Python 3.10, PyTorch 2.1.1+cu118, mamba-ssm 1.1.4,
  causal-conv1d 1.1.3.post1, transformers 4.44.0), also used by GraspSAM.
- CUDA toolkit: a CUDA 11.x toolkit in `CUDA_HOME` for the `env` stage. The stage exits if the
  toolkit has another major version. nvcc 11.8 requires gcc 11 or older as host compiler, set with
  `CC=gcc-11 CXX=g++-11`.
- Disk: about 25 GB per training run (1.79 GB per checkpoint), 1.7 GB for the Hub models.
- GPU memory: 7.7 GB for training with `MICRO=2`.

### Options

| Variable | Default | Description |
|---|---|---|
| `MICRO` | `2` | Samples per forward pass of the `train` stage |
| `ACCUM` | `4` | Gradient-accumulation steps of the `train` stage. The batch size is `MICRO` × `ACCUM`. |
| `MODEL` | checkpoint with the best validation accuracy of the newest training run | Checkpoint of the `eval` stage |
| `CUDA_HOME` | `/usr/local/cuda-11.8` | CUDA 11.x toolkit for the `env` stage |

`MICRO=8 ACCUM=1` runs the batch of 8 in one forward pass.

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Batch size 8 as micro-batch 2 with 4 gradient-accumulation steps and 4000 micro-batches per
  epoch (`run_training.sh`: batch size 8, 1000 batches per epoch). The BatchNorm layers of
  MambaVision see 2 samples per forward pass.
- 4 data-loader workers (`run_training.sh`: 0).
- Learning rate 1e-4, as in `run_training.sh` (paper: 1e-3).
- Training and evaluation use the object instances with grasp files in the public Grasp-Anything
  release: 9137 of the 15089 seen and 4198 of the 8009 unseen instances of the split files.
- `code.patch` builds the network in `evaluate_test.py` with the constructor call of
  `train_network.py`.
- `code.patch` adds `GRASPMAMBA_EVAL_TOPK` and `GRASPMAMBA_EVAL_HELDOUT` to `evaluate_test.py` for
  the top-1 and held-out rows. Their defaults are the released settings.
- `wandb.log()` is a no-op while no wandb run is active.

## Notes

- `evaluate_test.py` scores the top 5 grasps. A grasp is correct if its IoU with a ground-truth
  rectangle exceeds 0.25 and the angle difference is below 30°.
- The seen set of `evaluate_test.py` contains the 8223 training samples. The held-out rows use
  the last 10% of the sorted seen files (914 samples), the validation set of `train_network.py`.
  The evaluated checkpoint is selected on this set.
- H is listed as the arithmetic mean and as the harmonic mean of seen and unseen. The reported H
  is the arithmetic mean of the reported seen and unseen values, rounded to two decimals.
- The `eval` stage evaluates the checkpoint with the best validation accuracy. The measured
  checkpoint is `epoch_30_iou_0.43` of 50 epochs.
- The released code is the SigLIP variant (`inference/models/mamba/mamba_L_Siglip.py`).
- The code loads the two Hub models without a pinned revision. The measured values used revisions
  `7fd15f0` (SigLIP) and `63df00c` (MambaVision). The `train` and `eval` stages print a warning if
  the `main` revision of a model differs.

## Citation

```bibtex
@misc{nguyen2024graspmambamambabasedlanguagedrivengrasp,
  title         = {GraspMamba: A Mamba-based Language-driven Grasp Detection Framework with Hierarchical Feature Learning},
  author        = {Huy Hoang Nguyen and An Vuong and Anh Nguyen and Ian Reid and Minh Nhat Vu},
  year          = {2024},
  eprint        = {2409.14403},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2409.14403}
}
```
