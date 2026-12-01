# Experimental configs

Each config in this folder is a config of a library method with one component replaced. The files
are written by `grasppanda compose`. The model zoo holds no result for these configs.

## Configs

| Method | Config | Replaced component | Probe record |
|---|---|---|---|
| GraspNet-baseline | `graspnet-baseline_sunet14-fps_g1b-realsense_18e` | scene encoder `sparse-unet14` in the adapter `FurthestPointSubsample` | [`runs`](https://daeda1used.github.io/GraspPanda/explorer/#m=GraspNet-baseline&backbone=sparse-unet14) · `encoder/GraspNet-baseline/SparseUNet14` |
| GSNet | `gsnet_ptv3_g1b-realsense_10e` | scene encoder `ptv3` | [`runs`](https://daeda1used.github.io/GraspPanda/explorer/#m=GSNet&backbone=ptv3) · `encoder/GSNet/PTv3@ptv3` |
| Scale-Balanced-Grasp | `sbg_ptv3_g1b-realsense_18e` | scene encoder `ptv3` in the adapter `FurthestPointSubsample` | [`runs`](https://daeda1used.github.io/GraspPanda/explorer/#m=Scale-Balanced-Grasp&backbone=ptv3) · `encoder/Scale-Balanced-Grasp/PTv3@ptv3` |
| EconomicGrasp | `economicgrasp_ptv3_g1b-realsense_10e` | scene encoder `ptv3` | [`runs`](https://daeda1used.github.io/GraspPanda/explorer/#m=EconomicGrasp&backbone=ptv3) · `encoder/EconomicGrasp/PTv3@ptv3` |
| FineGrasp | `finegrasp_ptv3_g1b-realsense_10e` | scene encoder `ptv3` with the 6 point features of FineGrasp | [`runs`](https://daeda1used.github.io/GraspPanda/explorer/#m=FineGrasp&backbone=ptv3) · `encoder/FineGrasp/PTv3@ptv3` |
| HGGD | `hggd_dinov2-small-reg-depth-stem_g1b-realsense_15e` | image encoder `dinov2-small-reg-depth-stem` | [`runs`](https://daeda1used.github.io/GraspPanda/explorer/#m=HGGD&image_encoder=dinov2-small-reg-depth-stem) · `family-slot/HGGD/image_encoder/dinov2-small-reg-depth-stem` |

Further scene encoders for GSNet:

| Config | Scene encoder | Probe record |
|---|---|---|
| `gsnet_litept_g1b-realsense_10e` | `LitePT` (LitePT-S), 5 mm grid | `runs` · `encoder/GSNet/LitePT@litept` |
| `gsnet_oacnns_g1b-realsense_10e` | `OACNNs`, 5 mm grid | `runs-unstable` · `encoder/GSNet/OACNNs` |
| `gsnet_spunet_g1b-realsense_10e` | `SpUNet`, 5 mm grid | `runs` · `encoder/GSNet/SpUNet@spunet` |
| `gsnet_pointnet2-fp_g1b-realsense_10e` | `PointNet2` in the adapter `FeaturePropagation` | `runs` · `encoder/GSNet/PointNet2` |
| `gsnet_pointnext_g1b-realsense_10e` | `PointNeXt` with the radius of a tabletop scene | `runs-empty` · `encoder/GSNet/PointNeXt@pointnext` |

A probe is 20 training iterations on 8 RealSense frames of one GraspNet-1Billion scene, followed
by a prediction. The config hash of each file equals the config hash of its probe record. The
[explorer](https://daeda1used.github.io/GraspPanda/explorer/) shows the records.

| Probe result | Meaning |
|---|---|
| `runs` | Training and prediction finish without an error. |
| `runs-unstable` | Training and prediction finish. A loss or a weight is non-finite, or an iteration has no valid seed. |
| `runs-empty` | Training finishes. The prediction on the probe frames holds no grasp. |

## Usage

```bash
grasppanda compose finegrasp/finegrasp_sunet14_g1b-realsense_10e --set backbone=ptv3 \
    -o configs/experimental/finegrasp_ptv3_g1b-realsense_10e.yaml
grasppanda print-config experimental/finegrasp_ptv3_g1b-realsense_10e --check
grasppanda train experimental/finegrasp_ptv3_g1b-realsense_10e
```

`compose` writes the config. The header of each file holds its compose command and the settings
to tune for the replaced component. `print-config --check` validates the config. Training
requires the label assets of the method, which the README of the method folder lists.

The values of a replaced component come from the presets in `grasppanda/presets/<slot>/`.
`python -m tools.make_combination_docs` rewrites the files of this folder from the presets.

## Notes

- [`projects/encoder_comparison`](../../projects/encoder_comparison/) holds results of trainings
  of `gsnet_ptv3_g1b-realsense_10e` and `gsnet_spunet_g1b-realsense_10e` on the complete test
  split.
- [Config composition](https://daeda1used.github.io/GraspPanda/user_guides/combinations/)
  describes `compose` and `probe`.
