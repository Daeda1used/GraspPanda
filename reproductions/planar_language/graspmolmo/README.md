# GraspMolmo

[GraspMolmo: Generalizable Task-Oriented Grasping via Large-Scale Synthetic Data Generation](https://arxiv.org/abs/2505.13441)
(CoRL 2025) · [official implementation](https://github.com/abhaybd/GraspMolmo) at `73990b5` · MIT

GraspMolmo is Molmo-7B fine-tuned on PRISM, a synthetic dataset of task-oriented grasps. From an
image and a task description it predicts an image point, which selects one of the candidate
grasps. This folder evaluates the released weights on PRISM-Test with `prism_test_eval.py`.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| PRISM-Test | Top-1 accuracy (%) | 62.5 | pending |

<!-- results:end -->

Reported values: Table 1 of the paper.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code, weights, data, env, eval
```

The `eval` stage stores one result per row and skips rows that are already scored. It can be
stopped and restarted at any row:

```bash
PRISM_MAX_ROWS=1000 bash run.sh eval    # scores the next 1000 rows and stops
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `73990b5`. | — |
| `weights` | Downloads `allenai/GraspMolmo` at a pinned revision (32.1 GB) and verifies file sizes and SHA-256 against the file listing of the Hub. | — |
| `data` | Downloads PRISM-Test from `allenai/PRISM` at a pinned revision (26.2 GB), verified in the same way. | — |
| `env` | Creates the conda environment `repro-molmo`. | — |
| `eval` | Runs `prism_test_eval.py`. Output: `out/prism_test/predictions.jsonl` and `out/prism_test/result.json`. | 56 h (6.0 s per row) |

Paths in the table are relative to `$GRASPPANDA_REPRO/graspmolmo/`.

### Requirements

- Data: `$GRASPPANDA_DATA/prism/` with `PRISM-test/*.tar`, `test.csv` and `README.md` from
  [allenai/PRISM](https://huggingface.co/datasets/allenai/PRISM). The `data` stage downloads it.
  The scenes are read from the tar archives in place.
- Environment: conda environment `repro-molmo` (Python 3.11, PyTorch 2.7.0+cu126, transformers
  4.52.4, accelerate 1.7.0, tensorflow 2.x, numpy 1.26.4, pillow 10.2). transformers requires
  tensorflow to load the Molmo processor.
- Tools: `python3` for the `weights` and `data` stages, which run before the `env` stage and use
  the standard library only.
- Disk: 32.1 GB for the weights and 26.2 GB for the data.
- GPU memory: 15.2 GB.

### Options

| Variable | Default | Description |
|---|---|---|
| `PRISM_MAX_ROWS` | `0` | Number of rows that the `eval` stage scores before it stops. `0` scores all rows. |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- PRISM-Test is scored by `prism_test_eval.py` with the rule stated in
  [issue #4](https://github.com/abhaybd/GraspMolmo/issues/4) of the repository. The predicted
  point selects the candidate grasp of the view with the nearest `grasp_point_px`, and a row is
  correct if that candidate is the `obs_id` of the row. The repository contains no PRISM-Test
  evaluation script.
- Candidates are matched by the `grasp_point_px` of the dataset (released `pred_grasp()`:
  projection of the candidate grasps through the point cloud).
- An output without a parsable point counts as incorrect. Distance ties go to the lowest candidate
  index.
- The weights are loaded in bfloat16 on one GPU and generation runs under
  `torch.autocast(bfloat16)`, as in the Molmo model card (released class: float32 with
  `device_map='auto'`).
- `prism_test_eval.py` adds a batch dimension to the processor outputs with `.unsqueeze(0)`, as in
  the `allenai/GraspMolmo` model card.

## Notes

- Rows are scored in a fixed random order, set by `SEED` in `prism_test_eval.py`. The value over
  all rows does not depend on the order.
- Until every row is scored, `result.json` holds the accuracy of the scored prefix of that order.
- `LocalGraspMolmo._pred` in `prism_test_eval.py` adapts `GraspMolmo._pred` of the official
  implementation (MIT License, Copyright (c) 2025 Abhay Deshpande).

## Citation

```bibtex
@misc{deshpande2025graspmolmo,
  title         = {GraspMolmo: Generalizable Task-Oriented Grasping via Large-Scale Synthetic Data Generation},
  author        = {Abhay Deshpande and Yuquan Deng and Arijit Ray and Jordi Salvador and Winson Han and Jiafei Duan and Kuo-Hao Zeng and Yuke Zhu and Ranjay Krishna and Rose Hendrix},
  year          = {2025},
  eprint        = {2505.13441},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2505.13441}
}
```
