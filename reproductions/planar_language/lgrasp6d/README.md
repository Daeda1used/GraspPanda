# LGrasp6D

[Language-Driven 6-DoF Grasp Detection Using Negative Prompt Guidance](https://arxiv.org/abs/2407.13842)
(ECCV 2024) · [official implementation](https://github.com/Fsoft-AIC/Language-Driven-6-DoF-Grasp-Detection-Using-Negative-Prompt-Guidance) at `ed31348` · no license file

LGrasp6D detects 6-DoF grasps for a language prompt in a cluttered point cloud with a diffusion
model. Negative prompt guidance steers the samples away from objects other than the target. The
paper introduces Grasp-Anything-6D. This folder records the reported results.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test | Coverage rate (CR) | 0.6694 | unavailable |
| test | Earth mover's distance (EMD) | 0.4013 | unavailable |
| test | Collision-free rate (CFR) | 0.7706 | unavailable |

Requires LGrasp6D weights, which are not released.

<!-- results:end -->

Reported values: Table 1 of the paper.

## Usage

This folder has no `run.sh`. The official implementation trains with
`train.py --config <config>`, generates grasps for the test scenes with `generate.py` and
evaluates the generated `all_data.pkl` with `eval.py`.

## Notes

- Grasp-Anything-6D is distributed on request through the
  [project page](https://airvlab.github.io/grasp-anything/).
- The training configuration of the official implementation is 200 epochs at batch size 128
  (`config/Denoiser.py`). The paper trains on eight A100 GPUs.

## Citation

```bibtex
@inproceedings{nguyen2024language,
  title     = {Language-driven 6-dof grasp detection using negative prompt guidance},
  author    = {Nguyen, Toan and Vu, Minh Nhat and Huang, Baoru and Vuong, An and Vuong, Quan and Le, Ngan and Vo, Thieu and Nguyen, Anh},
  booktitle = {ECCV},
  year      = {2024}
}
```
