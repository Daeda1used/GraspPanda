# CROG

[Language-guided Robot Grasping: CLIP-based Referring Grasp Synthesis in Clutter](https://arxiv.org/abs/2311.05779)
(CoRL 2023) · [official implementation](https://github.com/HilbertXu/CROG) at `1eeee85` · MIT

CROG predicts a segmentation mask and a 4-DoF grasp for the object that a natural-language
expression refers to, from one RGB image of a cluttered scene. This folder runs the official
implementation on the OCID-VLG test set (multiple split, 17,749 expressions) with the released
weights and with retrained weights.

## Results

<!-- results:start -->

**CROG, released weights**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test | IoU (%) | 81.1 | 80.05 |
| test | Pr@50 (%) | 96.9 | 96.39 |
| test | Pr@60 (%) | 94.8 | 94.55 |
| test | Pr@70 (%) | 87.2 | 87.09 |
| test | Pr@80 (%) | 64.1 | 65.73 |
| test | Pr@90 (%) | 16.4 | 18.12 |
| test | J@1 (%) | 77.2 | 81.69 |
| test | J@5 (paper: J@Any) (%) | 87.7 | 89.94 |

**CROG, retrained**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test | IoU (%) | 81.1 | 80.35 |
| test | Pr@50 (%) | 96.9 | 97.45 |
| test | Pr@60 (%) | 94.8 | 95.29 |
| test | Pr@70 (%) | 87.2 | 87.92 |
| test | Pr@80 (%) | 64.1 | 64.68 |
| test | Pr@90 (%) | 16.4 | 16.33 |
| test | J@1 (%) | 77.2 | 86.43 |
| test | J@5 (paper: J@Any) (%) | 87.7 | 92.17 |

<!-- results:end -->

Reported values: Table 2 of the paper. `test_crog.py` prints J@5, which is listed against the
J@Any column of the paper.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, env, weights, data, test-author, train, test, dump
```

Released weights only:

```bash
for stage in code env weights data test-author; do bash run.sh "$stage"; done
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `1eeee85` and applies `code.patch`. | — |
| `env` | Creates the conda environment `repro-planar` if it is absent and installs the CROG packages. | — |
| `weights` | Downloads CLIP RN50 and the released checkpoint (1.8 GB) and verifies their SHA-256. | — |
| `data` | Downloads `OCID-VLG.zip` (5.35 GB), verifies its SHA-256 and extracts it. | — |
| `test-author` | Runs `test_crog.py` with the released checkpoint. Log: `out/test_author_issue2.log`. | 1 to 4 h |
| `train` | Trains with `config/OCID-VLG/crog_multiple_r50.yaml` for 50 epochs. Checkpoints: `weights/trained/CROG_multiple_R50/`. | 59 h |
| `test` | Runs `test_crog.py` with the checkpoint `CKPT`. Log: `out/<TAG>.log`. | 1 to 4 h |
| `dump` | Runs `test_crog.py` on the retrained best and last checkpoints and scores the stored predictions with `jindex_variants.py`. Output: `out/analysis/`. | — |

Paths in the table are relative to `$GRASPPANDA_REPRO/crog/`.

### Requirements

- Data: `$GRASPPANDA_DATA/ocid-vlg/` with `ARID10/`, `ARID20/` and `refer/`. The `data` stage
  downloads it from the Google Drive link of the
  [OCID-VLG](https://github.com/gtziafas/OCID-VLG) README.
- Environment: conda environment `repro-planar` (Python 3.8, PyTorch 1.13.1+cu117), also used by
  Det-Seg-Refine and GR-ConvNet.
- Tools: `unzip` for the `data` stage, in addition to the tools that `check` lists.
- Disk: 12.9 GB for the extracted dataset, 1.8 GB per checkpoint (training keeps three), 0.26 GB
  for CLIP RN50.
- GPU memory: 8.8 GB for training with `MICRO=8`, 18.9 GB with `MICRO=24 ACCUM=1`.

### Options

| Variable | Default | Description |
|---|---|---|
| `MICRO` | `8` | Samples per forward pass of the `train` stage |
| `ACCUM` | `3` | Gradient-accumulation steps of the `train` stage. The batch size is `MICRO` × `ACCUM`. |
| `RESUME` | empty | Checkpoint (`last_model.pth`) from which the `train` stage continues |
| `CKPT` | retrained `best_jindex_model.pth` | Checkpoint of the `test` stage |
| `TAG` | `test` | Name of the log of the `test` stage |
| `PROCS` | number of CPUs | Parallel processes of `jindex_variants.py` in the `dump` stage |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Batch size 24 as micro-batch 8 with 3 gradient-accumulation steps on one GPU (config: 24 in one
  pass). The SyncBatchNorm layers see 8 samples per forward pass.
- 4 data-loader workers (config: 2).
- `resume` is empty for training and set to the evaluated checkpoint for testing. The checkpoint
  path of the released config is not part of the repository.
- Expressions are truncated at 17 tokens, the `word_len` of the released config (paper: maximum
  text length 20).

## Notes

- The released weights are the checkpoint linked in
  [issue #2](https://github.com/HilbertXu/CROG/issues/2) of the repository. The issue states that
  the file may differ from the checkpoint of the paper.
- The `test` stage evaluates `best_jindex_model.pth`, the checkpoint with the best validation J@1
  that `train_crog.py` keeps. The measured checkpoint is epoch 44 of 50.
- J@1 and J@5 are computed by `utils/grasp_eval.py` of the official implementation.
  `jindex_variants.py` describes this metric and the seven variants that the `dump` stage scores.

## Citation

```bibtex
@inproceedings{tziafas2023language,
  title     = {Language-guided Robot Grasping: CLIP-based Referring Grasp Synthesis in Clutter},
  author    = {Tziafas, Georgios and Xu, Yucheng and Goel, Arushi and Kasaei, Mohammadreza and Li, Zhibin and Kasaei, Hamidreza},
  booktitle = {7th Annual Conference on Robot Learning},
  year      = {2023}
}
```
