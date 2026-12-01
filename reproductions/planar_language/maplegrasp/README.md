# MapleGrasp

[MapleGrasp: Mask-guided Feature Pooling for Language-driven Efficient Robotic Grasping](https://arxiv.org/abs/2506.06535)
(WACV 2026) · [official implementation](https://github.com/vineet2104/MapleGrasp) at `c1b1f48` · no license file

MapleGrasp predicts a segmentation mask of the object that a language expression refers to, from
CLIP vision-language features of one RGB image, and pools features inside the mask to predict
pixel-level 4-DoF grasps. It builds on CROG and trains in two stages. This folder clones the
official implementation and records the reported results.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test | Top-1 grasp accuracy (J@1) (%) | 88.15 | unavailable |
| test | Top-5 grasp accuracy (J@5) (%) | 92.98 | unavailable |

Requires config/OCID-VLG/maplegrasp_multiple_r50.yaml and MapleGrasp weights, which are not released.

<!-- results:end -->

Reported values: Table 2 of the paper.

## Usage

```bash
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # code
```

| Stage | Action | Time |
|---|---|---|
| `code` | Clones the repository at `c1b1f48`. Exits with status 2 if `config/OCID-VLG/maplegrasp_multiple_r50.yaml` is absent. | seconds |

With the config, the training and evaluation commands of the README of the repository are:

```bash
python train_maplegrasp.py --config config/OCID-VLG/maplegrasp_multiple_r50.yaml    # stage 1, then stage 2
python test.py --config config/OCID-VLG/maplegrasp_multiple_r50.yaml
```

### Requirements

- Data: none for the `code` stage. Training and evaluation read OCID-VLG in
  `$GRASPPANDA_DATA/ocid-vlg/`.
- Environment: the code base is that of CROG. The conda environment, the CLIP RN50 weights and
  OCID-VLG are set up by [`../crog`](../crog/).
- GPU: none for the `code` stage.

### Options

The script reads only the common variables listed in
[`reproductions/README.md`](../../README.md#environment-variables).

## Notes

- At `c1b1f48` the repository contains the CROG configs and no MapleGrasp config.
- `train_maplegrasp.py` reads its stage-1 and stage-2 switches from the config.
- The paper trains for 32 epochs, about 8 h on one RTX 4090.
- The README of the repository states the MIT license.

## Citation

```bibtex
@article{bhat2025maplegrasp,
  title   = {MapleGrasp: Mask-guided Feature Pooling for Language-driven Efficient Robotic Grasping},
  author  = {Bhat, Vineet and Patel, Naman and Krishnamurthy, Prashanth and Karri, Ramesh and Khorrami, Farshad},
  journal = {arXiv preprint arXiv:2506.06535},
  year    = {2025}
}
```
