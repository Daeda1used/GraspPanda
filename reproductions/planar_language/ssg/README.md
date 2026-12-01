# SSG

[Instance-wise Grasp Synthesis for Robotic Grasping](https://arxiv.org/abs/2302.07824)
(ICRA 2023) · [official implementation](https://github.com/HilbertXu/CROG) at `1eeee85` (`train_ssg.py`) · MIT

SSG is a single-stage network that segments object instances in an image and synthesizes 4-DoF
grasps for each instance. The CROG paper evaluates it on OCID-VLG as SSG + CLIP, where CLIP
selects the instance that the expression refers to. This folder records the reported results.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test | IoU (%) | 33.6 | unavailable |
| test | J@1 (%) | 33.5 | unavailable |
| test | J@Any (%) | 34.7 | unavailable |

Requires SSG weights and the CLIP stage of SSG + CLIP, which are not released.

<!-- results:end -->

Reported values: Table 2 of the [CROG paper](https://arxiv.org/abs/2311.05779), row SSG + CLIP.

## Usage

This folder has no `run.sh`. The SSG code is `train_ssg.py` in the CROG repository, with the
config `config/OCID-Grasp/ssg_r50.yaml`.

## Notes

- The repository contains one SSG config, `config/OCID-Grasp/ssg_r50.yaml`: ResNet-50 on
  OCID-Grasp, 5000 epochs at batch size 32 on two GPUs. It loads the ImageNet backbone file
  `exp/pretrain_resnet/backbone_res50.pth`, which is not released.
- The SSG paper evaluates on OCID-Grasp with a ResNet-101 backbone (Table II of the paper).
- The repository of the SSG paper,
  [HilbertXu/Instance-wise-grasp-synthesis](https://github.com/HilbertXu/Instance-wise-grasp-synthesis),
  refers to the CROG repository for the code (issue #2).

## Citation

```bibtex
@inproceedings{xu2023instance,
  author    = {Xu, Yucheng and Kasaei, Mohammadreza and Kasaei, Hamidreza and Li, Zhibin},
  title     = {Instance-wise Grasp Synthesis for Robotic Grasping},
  booktitle = {2023 IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2023},
  pages     = {1744--1750},
  doi       = {10.1109/ICRA48891.2023.10161149}
}
```
