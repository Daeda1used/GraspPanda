# Third-party notices

GraspPanda is licensed under the Apache License, Version 2.0 (`LICENSE`, `NOTICE`). This file
lists the third-party material that the repository adapts, serves or clones.

| Part | Content |
|---|---|
| Adapted code, from [Pointcept](#pointcept) to [OpenPCDet](#openpcdet) | One section per upstream repository: repository, commit, license with its copyright line, and the files of this repository that contain adapted code |
| [Fonts of the documentation site](#fonts-of-the-documentation-site) | The font files that the documentation site and the wheel carry |
| [Repositories cloned by the reproductions](#repositories-cloned-by-the-reproductions) | The upstream repositories that the scripts in `reproductions/` clone, and the files in `reproductions/` that patch or adapt their code |

Each file with adapted code keeps the upstream copyright notice at its top.

Components with the status `bridge` call a library that is installed as an optional extra. A
bridge contains no code of that library, and the library keeps its own license. A bridge that
also adapts source from a research repository (`OctFormer`, `PointMamba`, `Uni3D`) is listed
for that source.

An e-mail address appears in this repository only inside an upstream copyright line that a
license requires to be kept.

<!-- Adapted code: one section per upstream repository, in the form of the sections below.
     tools/make_method_pages.py reads the repository, commit and license lines of each section. -->

## Pointcept

- Repository: https://github.com/Pointcept/Pointcept
- Commit: `1342eda30e96cbb5fadf5374ff8eb18f6de15c71`
- License: MIT. `Copyright (c) 2023 Pointcept`
- Files with adapted code:
  - `grasppanda/models/backbones/point_transformer.py` (Point Transformer V1 and V2, from
    `pointcept/models/point_transformer/point_transformer_seg.py` and
    `pointcept/models/point_transformer_v2/point_transformer_v2m2_base.py`)
  - `grasppanda/transforms/pointcept.py` (`RandomJitter`, `RandomDropout`, `RandomShift`,
    from `pointcept/datasets/transform.py`)
- Files whose module structure and parameter names follow Pointcept, so that its released
  weights load. Their code is written for this repository on `grasppanda.ops.sparse`. Short
  passages follow the upstream statement by statement, for example the relative position
  encoding of PTv3.
  - `grasppanda/models/backbones/ptv3.py` (after `pointcept/models/point_transformer_v3`
    and the `sonata`, `concerto` and `utonia` models beside it)
  - `grasppanda/models/backbones/spunet.py` (after `pointcept/models/sparse_unet`)
  - `grasppanda/models/backbones/oacnns.py` (after `pointcept/models/oacnns`)
  - `grasppanda/models/backbones/litept.py` (after `pointcept/models/litept`)

## Point-MAE

- Repository: https://github.com/Pang-Yatian/Point-MAE
- Commit: `7445a68`
- License: MIT. `Copyright (c) 2022 PANG-Yatian, YUAN-Li`
- Files: `grasppanda/models/backbones/point_tokens.py` (point-patch tokenizer and
  transformer encoder, from `models/Point_MAE.py`)

## PointMamba

- Repository: https://github.com/LMD0311/PointMamba
- Commit: `80858e0`
- License: Apache-2.0. The license file carries no copyright line. `models/block_scan.py`
  carries `Copyright (c) 2023, Tri Dao, Albert Gu`.
- Files: `grasppanda/models/backbones/point_tokens.py` (class `PointMamba`, from
  `models/point_mamba_scan.py`: token order, order scaling and block layout)
- Changes (Apache-2.0, section 4b): packed batches of clouds, a per-center read-out in place
  of the pooled classification feature, operators of `grasppanda.ops`.

## Uni3D

- Repository: https://github.com/baaivision/Uni3D
- Commit: `64e03c3`
- License: MIT. `Copyright (c) 2023 BAAI-Vision`
- Files: `grasppanda/models/backbones/point_tokens.py` (class `Uni3D`, layout of the point
  encoder, from `models/point_encoder.py`). The transformer blocks are built by `timm`.

## Volt

- Repository: https://github.com/YilmazKadir/Volt
- Commit: `8dcd608`
- License: MIT. `Copyright (c) 2026 Kadir Yilmaz`
- Files: `grasppanda/models/backbones/volt.py` (from `pointcept/models/volt/volt_base.py`
  and `pointcept/models/volt/decoder.py`)

## OctFormer

- Repository: https://github.com/octree-nn/octformer
- Commit: `c2975ab`
- License: MIT. `Copyright (c) 2023 Peng-Shuai Wang <wangps@hotmail.com>`
- Files: `grasppanda/models/backbones/octformer.py` (from `models/octformer.py` and
  `models/octformerseg.py`)

## votenet

- Repository: https://github.com/facebookresearch/votenet
- Commit: `2f6d6d36ff98d96901182e935afe48ccee82d566`
- License: MIT. `Copyright (c) Facebook, Inc. and its affiliates.`
- Its `pointnet2/pointnet2_modules.py` is "modified based on"
  https://github.com/erikwijmans/Pointnet2_PyTorch (commit
  `b5ceb6d9ca0467ea34beb81023f96ee82228f626`, Unlicense), whose multi-scale segmentation
  layout is the default of `PointNet2MSGDense`.
- Files: `grasppanda/models/backbones/pointnet2_msg.py`

## PointMetaBase

- Repository: https://github.com/linhaojia13/PointMetaBase
- Commit: `c364a671ee255453c0a03b2474af555664604db9`
- License: MIT. `Copyright (c) Guocheng Qian.`
- Files: `grasppanda/models/backbones/pointnext_family.py` (class `PointMetaBase`)

## openpoints

- Repository: https://github.com/guochengqian/openpoints
- Commit: `bc778ec20c51fa9a72861c0ffe32718815367b6a`
- License: MIT. `Copyright (c) Guocheng Qian.`
- Files:
  - `grasppanda/models/backbones/pointnext_family.py` (class `PointVector`, from
    `models/backbone/pointvector.py`, "Official implementation of PointVector" by Xin Deng,
    WenYu Zhang, Qing Ding and XinMing Zhang)
  - `grasppanda/models/backbones/assanet.py` (class `ASSANet`, from
    `models/layers/local_aggregation.py` and `models/backbone/pointnetv2.py`; layout of
    `cfgs/s3dis/assanet.yaml` in https://github.com/guochengqian/PointNeXt, commit
    `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`, MIT, `Copyright (c) Guocheng Qian.`)

## dgcnn.pytorch

- Repository: https://github.com/antao97/dgcnn.pytorch
- Commit: `07d534c2702905010ec9991619f552d8cacae45b`
- License: MIT. `Copyright (c) 2020 An Tao`
- Files: `grasppanda/models/backbones/dgcnn.py`

## Open3D-ML

- Repository: https://github.com/isl-org/Open3D-ML
- Commit: `a3d0f7a51d4eef0b94b9000a7d74af05e2d54c4f`
- License: MIT. `Copyright (c) 2020 www.open3d.org`
- Files: `grasppanda/models/backbones/randlanet.py`

## pointMLP-pytorch

- Repository: https://github.com/ma-xu/pointMLP-pytorch
- Commit: `1ab7f04e88d2aeb8fd16921a2b2fc4fba950b6df`
- License: Apache-2.0. The license file is the unmodified license text and names no copyright
  holder. The code is by Xu Ma and the contributors of that repository.
- Changes (Apache-2.0, section 4b): packed batches of clouds of any size, anchors by ratio,
  GraspPanda's operators in place of `pointnet2_ops`, no object category token, no
  classifier, no batch norm on the per-cloud context vector.
- Files: `grasppanda/models/backbones/pointmlp.py`

## DeLA

- Repository: https://github.com/Matrix-ASC/DeLA
- Commit: `0f427c36c5a991a28397ffdaaf8c205b80d6b30d`
- License: MIT. `Copyright (c) 2023 Matrix-ASC`
- Files: `grasppanda/models/backbones/dela.py`

## MinkowskiEngine

- Repository: https://github.com/NVIDIA/MinkowskiEngine
- Commit: `02fc608bea4c0549b0a7b00ca1bf15dee4a0b228`
- License: MIT. `Copyright (c) 2020 NVIDIA CORPORATION.`
  `Copyright (c) 2018-2020 Chris Choy (chrischoy@ai.stanford.edu)`
- Files: `grasppanda/models/backbones/minkunet.py` (the layer plan of `examples/minkunet.py`,
  the blocks of `MinkowskiEngine/modules/resnet_block.py` and the initialization of
  `examples/resnet.py`, rewritten on `grasppanda.ops.sparse`). No MinkowskiEngine code is
  called.

## RGB Matters

- Repository: https://github.com/GouMinghao/rgb_matters
- Commit: `2e176728f6`
- License: MIT. `Copyright (c) 2022 Gou Minghao`
- Files: `grasppanda/models/views/angular_cost.py` (the angular class loss, from
  `rgbd_graspnet/net/loss.py`)

## MMDetection

- Repository: https://github.com/open-mmlab/mmdetection
- Commit: `cfd5d3a985b0249de009b67d04f37263e11cdf3d`
- License: Apache-2.0. `Copyright 2018-2023 OpenMMLab.`
- Changes (Apache-2.0, section 4b): the loss functions of `mmdet/models/losses/gfocal_loss.py`,
  `varifocal_loss.py`, `ghm_loss.py` and `balanced_l1_loss.py` as GraspPanda loss primitives
  (a penalty per element, a mask, weights, `weight x mean`), without the registry, the
  reductions by an average factor and the label conventions of the detection heads. The last
  bin is a valid target of the distribution focal loss. GHM counts only the supervised
  elements of a call.
- Files: `grasppanda/models/losses/detection.py`

## OpenPCDet

- Repository: https://github.com/open-mmlab/OpenPCDet
- Commit: `233f849`
- License: Apache-2.0. The license file names no copyright holder. The pooling kernels are
  signed "Written by Shaoshuai Shi".
- Files: `grasppanda/models/groupers/roi_pool.py` (classes `RoIGridGroup`, `RoIAwareGroup`
  and `VoxelSetAbstractionGroup`; RoI-grid pooling, RoI-aware pooling and voxel set
  abstraction, from `pcdet/models/roi_heads/pvrcnn_head.py`,
  `pcdet/models/roi_heads/partA2_head.py`, `pcdet/ops/roiaware_pool3d` and
  `pcdet/models/backbones_3d/pfe/voxel_set_abstraction.py`)
- Changes (Apache-2.0, section 4b), also listed at the top of the file: the region is a
  gripper-aligned box, operators of this package replace the CUDA extensions, and a linear
  layer per cell replaces the sparse convolutions of Part-A².

## Fonts of the documentation site

| Font | Source | License | Copyright |
|---|---|---|---|
| Inter 4.1 | https://github.com/rsms/inter | OFL-1.1 | `Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter)` |
| JetBrains Mono 2.304 | https://github.com/JetBrains/JetBrainsMono | OFL-1.1 | `Copyright 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono)` |

- Files: `docs/assets/fonts/*.woff2`, subsets of the released files converted to WOFF2. The
  license text is in `docs/assets/fonts/LICENSE.txt`.
- The documentation site serves these files. The wheel carries them with the license text in
  `grasppanda/_explorer/fonts/` for the page of `grasppanda explore`.

## Repositories cloned by the reproductions

The scripts in `reproductions/` clone the repositories below at the listed commits and run
their code. No file of these repositories is part of this repository.

- A `code.patch` modifies the repository it applies to and contains lines of that
  repository. It is provided under the license of that repository. The Apache License,
  Version 2.0 does not apply to it (`NOTICE`).
- A repository without a license file grants no license to its code. The patches to such
  repositories are provided for research reproduction only.
- The scripts install further dependencies from PyPI, conda or repositories at pinned
  commits, named in each `run.sh`. Their code is not distributed with this repository, and
  each keeps its own license.
- Released weights and datasets are not listed in this file. The `README.md` and
  `results.json` of each method name their sources.

| Column | Content |
|---|---|
| License | License file of the repository at the pinned commit, as an SPDX identifier where one exists. The copyright line is given where a `code.patch` modifies the repository. `no license file` is followed by the license statement of the repository's README, where it has one. |
| Used by | Method folders of the family that use the repository. `(patch)` marks a folder whose `code.patch` applies to the repository. |

### Parallel-jaw grasp detection in clutter

| Repository | Commit | License | Used by |
|---|---|---|---|
| [graspnet/graspnet-baseline](https://github.com/graspnet/graspnet-baseline) | `fb2f089a9515d2a5e433b28b53827c1c914437f2` | GraspNet-baseline software license agreement of Shanghai Jiao Tong University (academic or non-profit, non-commercial research use only) | `graspnet-baseline` (patch) |
| [graspnet/graspness_unofficial](https://github.com/graspnet/graspness_unofficial) | `b5abf5aaaf3a797514f89161d8ccc8dfc2ec0eca` | GraspNet-baseline software license agreement (as above) | `gsnet` (patch) |
| [iSEE-Laboratory/EconomicGrasp](https://github.com/iSEE-Laboratory/EconomicGrasp) | `7361bb6ae578a28a3ca8418564712bbdc22112eb` | MIT, `Copyright (c) iSEE lab.` | `economicgrasp` (patch) |
| [mahaoxiang822/Scale-Balanced-Grasp](https://github.com/mahaoxiang822/Scale-Balanced-Grasp) | `995d6f892474c91fbfcdf58f7d79589be4cbb41c` | MIT, `Copyright (c) [2022] [Haoxiang Ma]` | `scale-balanced-grasp` (patch) |
| [THU-VCLab/HGGD](https://github.com/THU-VCLab/HGGD) | `69580ffefc70247e982f08f3d80d619561919b5e` | MIT, `Copyright (c) 2023 THU-VCLab` | `hggd` (patch) |
| [THU-VCLab/RegionNormalizedGrasp](https://github.com/THU-VCLab/RegionNormalizedGrasp) | `25a60d0a4232e9e6061193200837dc4f8a18a508` | no license file | `rngnet` (patch) |
| [Minakanmi-Yuki/grare](https://github.com/Minakanmi-Yuki/grare) | `86a2361aba96e61d176d43f95e934da99d732cf0` | MIT | `grare` |
| [wang-h-w/GraNet](https://github.com/wang-h-w/GraNet) | `d9992e16defd648bd33f4b971926ec1fc8ae3e69` | MIT, `Copyright (c) 2023 Haowen Wang` | `granet` (patch) |
| [luyh20/FGC-GraspNet](https://github.com/luyh20/FGC-GraspNet) | `dedc17ced937b00d81d9dde7c34a1a4de982c0c9` | no license file | `fgc-graspnet` (patch) |
| [mahaoxiang822/Generalizing-Grasp](https://github.com/mahaoxiang822/Generalizing-Grasp) | `45fdb5f533f97588666f95ece2d8a6c9bb7f980a` | no license file | `pcr` (patch) |
| [graspnet/PointNetGPD_revised](https://github.com/graspnet/PointNetGPD_revised) | `d9d47f6315b44b8c3f87d42f43f798b51526006c` | no license file | `pointnetgpd` (patch) |
| [GouMinghao/rgb_matters](https://github.com/GouMinghao/rgb_matters) | `2e176728f6dae5e878447240ce6a2423bf770f36` | MIT, `Copyright (c) 2022 Gou Minghao` | `rgb-matters` (patch) |
| [zhaobinglei/REGNet_for_3D_Grasping](https://github.com/zhaobinglei/REGNet_for_3D_Grasping) | `cacfee5d722e25f7d9bad803421775d8ffbbcea2` | MIT | `regnet` |
| [NVlabs/M2T2](https://github.com/NVlabs/M2T2) | `be2e5f6feae2f961615ab0f7b643f0f98b0c3a50` | NVIDIA License (non-commercial use only) | `m2t2` |
| [sh8/ZeroGrasp](https://github.com/sh8/ZeroGrasp) | `152f67c27269ff3f089783bd2f041d67641fa506` | CC-BY-NC-4.0 | `zerograsp` (patch) |
| [SeungBack/gc6d-contact-graspnet](https://github.com/SeungBack/gc6d-contact-graspnet) | `2caa95b9d0d88d086209cc9c4b20ba478e5c7010` | no license file | `contact-graspnet-gc6d` |
| [PKU-EPIC/DexGraspNet2](https://github.com/PKU-EPIC/DexGraspNet2) | `26ecd76121e3c8218ad53db9840cf34f6b81b076` | no license file; README: CC BY-NC 4.0 | `dexgraspnet2-gripper` (the clone and patch of `dexterous/dexgraspnet2`) |

- EconomicGrasp: the vendored `libs/pointnet2` includes the cylinder-query operator of
  GraspNet-baseline, whose license agreement allows non-commercial research use only.
- Scale-Balanced-Grasp: the README states that the code is based on GraspNet-baseline.
- GraNet: `code.patch` applies to `GraNet-unsort.zip`, the code archive that the repository's
  README links (MIT, `Copyright (c) 2022 Haowen Wang`). The script clones the repository for
  reference only. One file that the patch modifies derives from the dataset code of
  GraspNet-baseline and is under that license agreement, as stated at the top of the patch.
- RNGNet: only the vendored folders `customgraspnetAPI/utils/dexnet` (Regents of the
  University of California: educational, research and not-for-profit use) and
  `.../dexnet/grasping/meshpy` (Apache-2.0) carry license files.
- FGC-GraspNet: the `pointnet2` operators carry the MIT notice of votenet, from which they
  are adapted.
- PointNetGPD: the original repository, lianghongzhuo/PointNetGPD, is under the MIT license.
- Contact-GraspNet: the original code, NVlabs/contact_graspnet, is under an NVIDIA license
  for non-commercial use.
- ZeroGrasp: `code.patch` states at its top that it is distributed under CC BY-NC 4.0.
- M2T2: `reproductions/parallel_jaw/m2t2/g1b_dump.py` adapts code of the repository and is
  under the NVIDIA License ([Adapted helper files](#adapted-helper-files)).

### Clutter removal in simulation

| Repository | Commit | License | Used by |
|---|---|---|---|
| [ethz-asl/vgn](https://github.com/ethz-asl/vgn) | `d7af0622433f52ae88ebe81533f12b46b33e951a` | BSD-3-Clause, `Copyright (c) 2020, ETHZ ASL` | `vgn-pvgn` (patch) |
| [UT-Austin-RPL/GIGA](https://github.com/UT-Austin-RPL/GIGA) | `c7a98b481d6f1b12f4b262e206659bc53348984f` | MIT, `Copyright (c) 2021 UT Robot Perception and Learning Lab` | `giga`, `giga-aff`, `giga-self` (patch), `vgn`, `giga-data` |
| [mousecpn/Implicit-Grasp-Diffusion](https://github.com/mousecpn/Implicit-Grasp-Diffusion) | `4495e02e82cab4d4fb26badc98d85423e27f64bb` | MIT, `Copyright (c) 2024 EdSong` | `igd` (patch) |
| [mousecpn/Equivariant-Volumetric-Grasping](https://github.com/mousecpn/Equivariant-Volumetric-Grasping) | `08b2e77823c961716428eb14c751a9d1d193d5c9` | Apache-2.0; the license file names no copyright holder | `equigiga` (patch), `equiigd` |
| [HaojHuang/Edge-Grasp-Network](https://github.com/HaojHuang/Edge-Grasp-Network) | `4a38e4a08a00fc61bc4d51098eb0e01c4a28cd47` | MIT, `Copyright (c) 2023 Haojie Huang` | `edgegrasp` (patch), `vn-edgegrasp` (patch) |
| [renezurbruegg/icg_benchmark](https://github.com/renezurbruegg/icg_benchmark) | `b0f0bcc9e3ae3b10dc24e5ca3fae81f50bb46ec8` | MIT | `icgnet` |
| [renezurbruegg/icg_net](https://github.com/renezurbruegg/icg_net) | `22bc2e1a8704e28aa0ed923736af3f3c0ebf4435` | MIT | `icgnet` |
| [BoceHu/orbitgrasp](https://github.com/BoceHu/orbitgrasp) | `42ddb02c11345e9567ca5c947d79019b3ecaefc2` | MIT, `Copyright (c) 2024 Boce` | `orbitgrasp` (patch) |
| [targo-benchmark/targo](https://github.com/targo-benchmark/targo) | `52374aad6c0296e5f538ab78215a3372982d3ec0` | MIT | `targo` |

- ICGNet: the license files of icg_benchmark and icg_net hold the MIT license text. Their
  READMEs name the BSD-2-Clause license.
- `equiigd` runs the script and the patch of `equigiga`.

### Object-level grasp generation

| Repository | Commit | License | Used by |
|---|---|---|---|
| [NVlabs/6dof-graspnet](https://github.com/NVlabs/6dof-graspnet) | `cd08b6c559e51a187ab65faea6415f51239808b8` | MIT | `6dof-graspnet` |
| [robotgradient/grasp_diffusion](https://github.com/robotgradient/grasp_diffusion) | `59b633c5bdfec1c9c5505ea0f4f8d963beeed252` | MIT, `Copyright (c) 2022 Julen Urain` | `se3dif` (patch) |
| [facebookresearch/NGDF](https://github.com/facebookresearch/NGDF) | `1687f925d34133c76d90195a51e2c8f87d1952d5` | MIT | `ngdf` |
| [constrained-grasp-diffusion/constrained-grasp-diffusion](https://github.com/constrained-grasp-diffusion/constrained-grasp-diffusion) | `57d0a3c60d95cf271c538c4cec49350e2fbbc48d` | MIT | `cgdf` |
| [kuldeepbrd1/graspLDM](https://github.com/kuldeepbrd1/graspLDM) | `747687402eaebd8fb3ca8d954ed0cf8b772d070e` | Apache-2.0 | `graspldm` |
| [bdlim99/EquiGraspFlow](https://github.com/bdlim99/EquiGraspFlow) | `514035e2bd713b5393c74c7b2615e46cb4b94a8d` | MIT, `Copyright (c) 2025 Byeongdo Lim` | `equigraspflow` (patch) |
| [NVlabs/GraspGen](https://github.com/NVlabs/GraspGen) | `2dd8852e1be60f5f9d277fafcc621835cdf59110` | NVIDIA License (non-commercial use only) | `graspgen` |
| [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX) | `16349a5c5d5cea1da6c3b0541d60c8312f0b0db6` | Apache-2.0 | `graspgen-x` |

### Suction grasping

| Repository | Commit | License | Used by |
|---|---|---|---|
| [graspnet/suctionnet-baseline](https://github.com/graspnet/suctionnet-baseline) | `93d604dd752d2ef865c80c8ecba96218560b516f` | no license file | `suctionnet-baseline` (patch), `normal-std` |
| [TAO-TAO-TAO-TAO-TAO/Diffusion_Suction](https://github.com/TAO-TAO-TAO-TAO-TAO/Diffusion_Suction) | `c91f0c76b54aedeb22c29f0ecf100efe9198c827` | no license file | `diffusion-suction` (patch) |
| [rcao-hk/UISN](https://github.com/rcao-hk/UISN) | `4ad50bfb4c29fc47f1e80eb8e4d95e666e8e48f2` | Apache-2.0; the license file names no copyright holder | `uisn` (patch) |

### Dexterous grasping

| Repository | Commit | License | Used by |
|---|---|---|---|
| [PKU-EPIC/DexGraspNet2](https://github.com/PKU-EPIC/DexGraspNet2) | `26ecd76121e3c8218ad53db9840cf34f6b81b076` | no license file; README: CC BY-NC 4.0 | `dexgraspnet2` (patch) |
| [matthewmzy/CADGrasp](https://github.com/matthewmzy/CADGrasp) | `ce234ac421fe5778d0d23ba74bdb686784a7c966` | no license file; README and `pyproject.toml`: MIT | `cadgrasp` (patch) |
| [matthewmzy/LASDiffusion](https://github.com/matthewmzy/LASDiffusion) | `8d1c278c45bcb7f7a7196fc4cc2b3f419db311c8` | no license file | `cadgrasp` (patch), as the LASDiffusion submodule of CADGrasp |
| [4taotao8/DGS-Net](https://github.com/4taotao8/DGS-Net) | `14b497ca7b28fd39d2100e986f3c3531d88099d2` | MIT | `dgs-net` |
| [Barrybarry-Smith/TROGraspV2](https://github.com/Barrybarry-Smith/TROGraspV2) | `449db5a16754412f3f31f516dbf4a601897f58ff` | no license file | `tro-grasp` (patch) |

### Planar and language-conditioned grasping

| Repository | Commit | License | Used by |
|---|---|---|---|
| [skumra/robotic-grasping](https://github.com/skumra/robotic-grasping) | `183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d` | BSD-3-Clause | `grconvnet` |
| [stefan-ainetter/grasp_det_seg_cnn](https://github.com/stefan-ainetter/grasp_det_seg_cnn) | `48aeb67e5a70f54dc22b2397fdd350de73d8222a` | BSD-3-Clause, `Copyright (c) 2019, mapillary` | `det-seg-refine` (patch) |
| [HilbertXu/CROG](https://github.com/HilbertXu/CROG) | `1eeee85de1fe6bffdc66c9ed9a622028ea04578e` | MIT, `Copyright (c) 2022 HilbertXu` | `crog` (patch) |
| [Fsoft-AIC/LGD](https://github.com/Fsoft-AIC/LGD) | `501904dc5c30c8fad58d90f7e4f49b4095f11eb0` | MIT | `lgd` |
| [gist-ailab/GraspSAM](https://github.com/gist-ailab/GraspSAM) | `bce5a1db83f5036c1f9bd529271ca9cc03fb6701` | no license file; README: academic use only, referring to a `LICENSE.md` that is not in the repository | `graspsam` (patch) |
| [Eric-nguyen1402/Grasp_Mamba](https://github.com/Eric-nguyen1402/Grasp_Mamba) | `3b62f6623a749df6e9a5430ea2e2315709bae068` | no license file | `graspmamba` (patch) |
| [vineet2104/MapleGrasp](https://github.com/vineet2104/MapleGrasp) | `c1b1f48e7ff24caaf39daa127d47d9469b93c7a1` | no license file; README: MIT | `maplegrasp` |
| [abhaybd/GraspMolmo](https://github.com/abhaybd/GraspMolmo) | `73990b5c5121ac5ab5fd402453bfeeefd270d153` | MIT | `graspmolmo` |
| [zhanghr2001/VCoT-Grasp](https://github.com/zhanghr2001/VCoT-Grasp) | `8fea4b3887f3d582970dd68ce0cb252b5bb7e2d8` | MIT | `vcot-grasp` |

### Depth restoration for transparent objects

| Repository | Commit | License | Used by |
|---|---|---|---|
| [Shreeyak/cleargrasp](https://github.com/Shreeyak/cleargrasp) | `0688647e49380139e440bacbe8562132bb2afbd7` | Apache-2.0; the license file names no copyright holder | `cleargrasp` (patch) |
| [Galaxies99/TransCG](https://github.com/Galaxies99/TransCG) | `f80708ac4243e9f9d3f5a7b11afd863b21506f76` | CC-BY-NC-SA-4.0 | `dfnet` |
| [PKU-EPIC/DREDS](https://github.com/PKU-EPIC/DREDS) | `1b0ac3091dbf0af91a48ce28d000fb4e2fe31350` | no license file; README: CC BY-NC 4.0 | `swindrnet` (patch) |
| [songlin/d3roma](https://github.com/songlin/d3roma) | `e120688851c929dafbd57e39595b892e3f3d1650` | no license file; README: CC BY-NC 4.0 | `d3roma` (patch) |
| [ByteDance-Seed/manip-as-in-sim-suite](https://github.com/ByteDance-Seed/manip-as-in-sim-suite) | `757b2ea26bcf7992c92ac80485d82b905e961850` | Apache-2.0 | `cdm` |

### Repositories referenced without a clone

The folders below contain no script and clone nothing. Their `results.json` names the listed
repository.

| Repository | Commit | License | Referenced by |
|---|---|---|---|
| [HorizonRobotics/robo_orchard_lab](https://github.com/HorizonRobotics/robo_orchard_lab) | `221ec0e1030b1fa0a57a3d92c22e8603f4419c93` | Apache-2.0 | `parallel_jaw/finegrasp` |
| [Fsoft-AIC/Language-Driven-6-DoF-Grasp-Detection-Using-Negative-Prompt-Guidance](https://github.com/Fsoft-AIC/Language-Driven-6-DoF-Grasp-Detection-Using-Negative-Prompt-Guidance) | `ed313481467525d6095d5682945b24cb94732a12` | no license file | `planar_language/lgrasp6d` |
| [HilbertXu/CROG](https://github.com/HilbertXu/CROG) | `1eeee85de1fe6bffdc66c9ed9a622028ea04578e` | MIT, `Copyright (c) 2022 HilbertXu` | `planar_language/ssg` |

- FineGrasp: `configs/finegrasp/metafile.yaml` records that the FineGrasp sources derive from
  EconomicGrasp and, through it, from GraspNet-baseline, whose license agreement allows
  non-commercial research use only.

### Adapted helper files

The files below are in `reproductions/` and adapt upstream code. Each follows the upstream
license.

| File | Adapted from | License |
|---|---|---|
| `reproductions/parallel_jaw/m2t2/g1b_dump.py` | `load_rgb_xyz` (`m2t2/dataset.py`) and `load_and_predict` (`demo.py`) of NVlabs/M2T2 at `be2e5f6` | NVIDIA License, which allows non-commercial use only. `Copyright (c) 2023, NVIDIA CORPORATION.` The license text is in `reproductions/parallel_jaw/m2t2/LICENSE-NVIDIA`. |
| `reproductions/planar_language/crog/jindex_variants.py` | The box construction of `calculate_iou` (`utils/grasp_eval.py`) of HilbertXu/CROG at `1eeee85`, in `iou_axes` | MIT, `Copyright (c) 2022 HilbertXu` |
| `reproductions/planar_language/graspmolmo/prism_test_eval.py` | `GraspMolmo._pred` (`graspmolmo/inference/grasp_predictor.py`) of abhaybd/GraspMolmo at `73990b5`, in `LocalGraspMolmo._pred` | MIT, `Copyright (c) 2025 Abhay Deshpande` |
