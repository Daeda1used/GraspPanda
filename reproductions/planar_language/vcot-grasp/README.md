# VCoT-Grasp

[VCoT-Grasp: Grasp Foundation Models with Visual Chain-of-Thought Reasoning for Language-driven Grasp Generation](https://arxiv.org/abs/2510.05827)
(IROS 2026) · [official implementation](https://github.com/zhanghr2001/VCoT-Grasp) at `8fea4b3` · MIT

VCoT-Grasp fine-tunes PaliGemma2-3B to generate a 4-DoF grasp for a language instruction in an
image of a cluttered scene. It predicts a bounding box of the target as an intermediate step and
outputs the grasp through an action head. The paper introduces VCoT-GraspSet, built on
Grasp-Anything images. This folder runs the official implementation with the released weights of
three action heads on the seen and unseen test sets.

## Results

<!-- results:start -->

**VCoT-Grasp, LM head, pretrained token**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Success rate (%) | 83.60 | 83.63 |
| test unseen | Success rate (%) | 58.98 | 59.58 |
| seen and unseen | Avg. (harmonic mean) (%) | 69.16 | 69.59 |

**VCoT-Grasp, MLP head**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Success rate (%) | 73.37 | 73.43 |
| test unseen | Success rate (%) | 52.25 | 52.39 |
| seen and unseen | Avg. (harmonic mean) (%) | 61.03 | 61.15 |

**VCoT-Grasp, diffusion head**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Success rate (%) | 57.50 | 58.17 |
| test unseen | Success rate (%) | 41.29 | 40.42 |
| seen and unseen | Avg. (harmonic mean) (%) | 48.07 | 47.69 |

**VCoT-Grasp, LM head, new token**

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen | Success rate (%) | 82.89 | unavailable |
| test unseen | Success rate (%) | 58.80 | unavailable |

Requires the weights of the LM head with a new token, which are not released.

<!-- results:end -->

Reported values: Tables III and IV of the paper.

## Usage

```bash
bash run.sh check                     # resolved paths and missing requirements, writes nothing
bash run.sh all                       # MLP head: code, env, weights, eval
HEAD=LM_pretrained bash run.sh all    # LM head with a pretrained token
HEAD=Diffusion bash run.sh all        # diffusion head
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones the repository at `8fea4b3` and links `mllm_data/grasp_anything`, the dataset path of `constants.py`, to `$GRASPPANDA_DATA/grasp-anything`. | — |
| `env` | Creates the conda environment `repro-vcot`. | — |
| `weights` | Downloads the checkpoint of `HEAD` (6.1 GB) and `google/paligemma2-3b-mix-224` (6.1 GB) at pinned revisions and verifies the SHA-256 of the checkpoint. | — |
| `eval` | Runs `eval_cli.py --test-split all --use-bbox --action-head $HEAD`. Results: `out/<head>/results/seen.txt` and `out/<head>/results/unseen.txt`. | 42 min (MLP head) |

Paths in the table are relative to `$GRASPPANDA_REPRO/vcot-grasp/`. The LM and diffusion heads
take 87 min together.

### Requirements

- Data: `$GRASPPANDA_DATA/grasp-anything/` with `image/`, `mask/`, `scene_description/` and
  `grasp_label_positive/`, from the Grasp-Anything
  [download form](https://airvlab.github.io/grasp-anything/docs/download/). The images are
  distributed as split archives, which the README of the dataset describes how to concatenate.
  `grasp_label_negative/` is not required. The test lists are part of the repository
  (`split/vcot/`).
- Hugging Face login: `google/paligemma2-3b-mix-224` is a gated model. Accept its license on the
  model page, run `bash run.sh env`, then log in before the `weights` stage:

  ```bash
  "$(conda info --base)/envs/${REPRO_ENV_PREFIX:-repro-}vcot/bin/hf" auth login
  ```

  Alternatively, export `HF_TOKEN`. With `REPRO_CONDA_ENVS` set, the command is
  `$REPRO_CONDA_ENVS/${REPRO_ENV_PREFIX:-repro-}vcot/bin/hf`.
- Environment: conda environment `repro-vcot` (Python 3.9, PyTorch 2.2.0+cu121, transformers
  4.48.3).
- Disk: 6.1 GB per head checkpoint and 6.1 GB for PaliGemma2.
- GPU memory: 7.4 GB (MLP head, bfloat16).

### Options

| Variable | Default | Description |
|---|---|---|
| `HEAD` | `MLP` | Action head: `MLP`, `LM_pretrained` or `Diffusion` |
| `HF_TOKEN` | unset | Hugging Face token of an account that accepted the PaliGemma2 license |
| `HF_TOKEN_PATH` | `${HF_HOME:-$HOME/.cache/huggingface}/token` | Token file written by `hf auth login` |

Common variables: [`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

None. The `eval` stage runs `eval_cli.py` with the flags of `scripts/eval.sh` on the released test
lists.

## Notes

- Avg. is the harmonic mean of seen and unseen.
- `eval_cli.py` counts an invalid prediction as a failure.
- The diffusion head samples noise without a seed. Its results vary between runs.
- The code loads the PaliGemma2 base weights before the checkpoint, and the processor reads the
  PaliGemma2 tokenizer. Both downloads of the `weights` stage are required.
- The code loads `google/paligemma2-3b-mix-224` by name. The `weights` stage downloads revision
  `8e40ab4`, and the `eval` stage exits with status 3 if the `main` revision on the Hub differs.

## Citation

```bibtex
@article{zhang2025vcot,
  title   = {VCoT-Grasp: Grasp Foundation Models with Visual Chain-of-Thought Reasoning for Language-driven Grasp Generation},
  author  = {Zhang, Haoran and Bai, Shuanghao and Zhou, Wanqi and Zhang, Yuedi and Zhang, Qi and Ding, Pengxiang and Chi, Cheng and Wang, Donglin and Chen, Badong},
  journal = {arXiv preprint arXiv:2510.05827},
  year    = {2025}
}
```
