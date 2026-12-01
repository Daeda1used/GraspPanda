# Encoder verification

Scene encoders are verified against their official implementations at one of three levels.
The tables give the level of each encoder, the measured output differences, forward time and
memory, and the released weights that load into each class. Grasp-detection results are in the
[model zoo](model_zoo.md). [Registered classes](components.md#scene-encoders) lists every
registered scene encoder, and
[Measured combinations](advanced_guides/measured_combinations.md#scene-encoders) lists the
encoders under each method.

## Verification levels

| Status | What it runs |
|---|---|
| `tested` | Unit tests on CPU: output shape and channels, binding to the correct point set, gradients on every parameter, deterministic evaluation, batch independence, batches of variable size, rejection of invalid input. |
| `tested` + parity | The unit tests, and a comparison of the outputs with the official implementation on the same analytic or hashed weights. No released weights are loaded. |
| `weights-verified` | The unit tests, and a comparison of the outputs with the official implementation on the same input, with released weights that load with no missing and no unexpected key. |

Measurement settings of the comparisons:

- Precision: float32, TF32 disabled.
- Input: one fixed tabletop scene of 20,000 points.
- Devices: CPU and one RTX A6000.

[Running the comparisons](#running-the-comparisons) names the tests, the fixtures and the
required files.

## Encoders

| Encoder | Paper | `output` | Status | Optional dependency |
|---|---|---|---|---|
| `PointNet2` | Qi et al., NeurIPS 2017 | `subsampled` | `weights-verified` | none |
| `PointNet2Dense` | Qi et al., NeurIPS 2017 | `dense` | `tested` | none |
| `FeaturePropagation` | Qi et al., NeurIPS 2017, §3.4 | `dense` | `tested` | none |
| `FurthestPointSubsample` | Qi et al., NeurIPS 2017, §3.2 | `subsampled` | `tested` | none |
| `PTv3` | Wu et al., CVPR 2024 | `dense` | `weights-verified` | spconv |
| `PTv3Sonata` | Wu et al., CVPR 2025 (Sonata); Zhang et al., NeurIPS 2025 (Concerto) | `dense` | `weights-verified` | spconv |
| `PTv3Utonia` | Zhang et al., ICML 2026 | `dense` | `weights-verified` | spconv |
| `LitePT` | Yue et al., CVPR 2026 | `dense` | `weights-verified` | spconv |
| `PointNeXt` | Qian et al., NeurIPS 2022 | `dense` | `tested` + parity | none |
| `OACNNs` | Peng et al., CVPR 2024 | `dense` | `tested` + parity | spconv |
| `MinkUNet` | Choy et al., CVPR 2019 | `dense` | `tested` | spconv |
| `SpUNet` | Choy et al., CVPR 2019 | `dense` | `tested` + parity | spconv |

`FeaturePropagation` and `FurthestPointSubsample` are adapters that wrap another encoder.
`grasppanda compose` inserts them.

## Official implementations and configurations

Parameter counts are those of the default configuration of each class.

??? note "Official implementation, default configuration and parameter count"

    | Encoder | Official implementation, license | Default configuration | Parameters, GraspPanda / official |
    |---|---|---|---|
    | `PointNet2` | [charlesq34/pointnet2](https://github.com/charlesq34/pointnet2) (MIT); PyTorch versions [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) (Unlicense) and [VoteNet](https://github.com/facebookresearch/votenet) (MIT) | GraspNet-baseline backbone: SA 2048/1024/512/256 points, radii 0.04/0.1/0.2/0.3 m, 64/32/16/16 neighbors, 2 FP levels, 1024 seeds × 256 ch, xyz only | 641,856 / 641,856 |
    | `PointNet2Dense` | as `PointNet2` | Semantic-segmentation network of the paper (`pointnet2_sem_seg`): SA 1024/256/64/16 points, radii 0.1/0.2/0.4/0.8 m, 32 neighbors, 4 FP levels, 128 ch | 945,824 / 945,824 from the published layer list; 949,536 with the conv biases of the TensorFlow code |
    | `FeaturePropagation` | as `PointNet2` | One propagation level as in GraspNet-baseline: 3 neighbors, inverse distance, MLP 256-256 | 132,096 in addition to `PointNet2` / — |
    | `FurthestPointSubsample` | as `PointNet2` | The 1024 seeds of GraspNet-baseline, sampled over the scene coordinates with the rules of `PointNet2`; features of the wrapped encoder at those points | 0 in addition to the wrapped encoder / — |
    | `PTv3` | [Pointcept](https://github.com/Pointcept/Pointcept), [PointTransformerV3](https://github.com/Pointcept/PointTransformerV3) (MIT) | ScanNet `semseg-pt-v3m1-0-base`: enc 2-2-2-6-2 blocks, 32 to 512 ch, dec 2-2-2-2, patch 1024, 4 curves, grid 0.02 m, 6 in, 64 out | 46,166,272 / 46,166,272; paper: 46.2 M |
    | `PTv3Sonata` | [sonata](https://github.com/facebookresearch/sonata), [Concerto](https://github.com/Pointcept/Concerto) (code Apache-2.0) | Released base encoder (`sonata`, `concerto_base`): encoder only, 3-3-3-12-3 blocks, 48 to 512 ch, grid 0.02 m, 9 in, five stages concatenated, 1232 out | 108,461,376 / 108,461,376 tensor elements of `concerto_base.pth` |
    | `PTv3Utonia` | [Utonia](https://github.com/Pointcept/Utonia) (code Apache-2.0) | Released `utonia` encoder: as `PTv3Sonata` with 54 to 576 ch and rotary embedding (base 10), grid 0.01 m, 1386 out | 137,253,744 / 137,253,744 |
    | `LitePT` | [LitePT](https://github.com/prs-eth/LitePT) (MIT); also in Pointcept | ScanNet `semseg-litept-small-v1m1` (LitePT-S): enc 2-2-2-6-2 blocks, 36 to 504 ch, sparse convolution in stages 0 to 2, attention with PointROPE in stages 3 and 4, decoder of unpooling steps only, patch 1024, 4 curves, grid 0.02 m, 6 in, 72 out | 12,712,932 / 12,712,932; paper: 12.7 M. LitePT-S*: 15,988,716 (16.0 M). LitePT-B: 45,112,788 (45.1 M). LitePT-L: 85,880,448 (85.9 M) |
    | `PointNeXt` | [PointNeXt](https://github.com/guochengqian/PointNeXt), [openpoints](https://github.com/guochengqian/openpoints) (MIT) | PointNeXt-S for S3DIS: width 32, stride 4 × 4 stages, radius 0.1 m × 2 per stage, 32 neighbors, 4 in, 32 out | 790,720 / 790,720 for the official `BaseSeg` without head. With the official head: S 0.792 M, B 3.828 M, L 7.125 M, XL 41.576 M |
    | `OACNNs` | [Pointcept](https://github.com/Pointcept/Pointcept) `oacnns-v1m1` (MIT) | ScanNet `semseg-oacnns-v1m1-0-base`, OA-CNN (L) of the paper: stem 64 ch, enc 3-3-9-8 blocks with 64-64-128-256 ch, dec 256 ch, 4 pooling grids per stage (8-12-16-16, 6-9-12-12, 4-6-8-8, 3-4-6-6 cells), grid 0.02 m, 9 in, 20 out | 51,494,484 / 51,494,484 |
    | `MinkUNet` | [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) `examples/minkunet.py` at `02fc608` (MIT), adapted to `grasppanda.ops.sparse` | MinkUNet34C / Res16UNet34C: 3³ stem, enc 2-3-4-6 blocks with 32-64-128-256 ch, dec 2-2-2-2 with 256-128-96-96 ch, grid 0.02 m, 3 in, 96 out without the final layer. `layers`, `planes` and `block` select MinkUNet 14A to 14D, 18A, 18B, 18D, 34A to 34C, 50 and 101 | 37,847,808 with a 32-channel final layer, equal to the tensor elements of the released PointContrast Res16UNet34C without batch-norm counters |
    | `SpUNet` | [Pointcept](https://github.com/Pointcept/Pointcept) `SpUNet-v1m1` (MIT) | ScanNet `semseg-spunet-v1m1-0-base`: 5³ stem 32 ch, enc 2-3-4-6 blocks with 32-64-128-256 ch, dec 2-2-2-2 blocks with 256-128-96-96 ch, grid 0.02 m, 6 in, 20 out. `out_channels: null` returns the 96 decoder channels | 39,157,844 / 39,157,844; 39,155,904 without the final layer |

    Loads without an output comparison (`tests/integration/test_backbone_released_weights.py`):

    - `sonata.pth`, `sonata_small.pth` and `concerto_base_origin.pth` load into `PTv3Sonata` with no
      missing and no unexpected key.
    - The PointContrast and Mask3D backbones load into `MinkUNet` with no missing and no
      unexpected key.

    A unit test compares the point indices of `FurthestPointSubsample` with those of `PointNet2`
    for 4 rule combinations and for the full GraspNet-baseline configuration. The indices are
    equal.

## Output differences

Each row gives the largest absolute difference between the features of GraspPanda and of the
official implementation over the stored rows of a fixture, on CPU and on CUDA. The per-channel
mean and standard deviation over the 20,000 points agree within 2e-5 in every row.

| Weights | Definition |
|---|---|
| released | A released checkpoint, loaded with no missing and no unexpected key. |
| analytic | Both implementations fill every tensor of their state dict with the same closed-form function of the tensor name and shape. |
| hashed, batch norm calibrated | Every value is a 32-bit integer hash of the tensor name and flat index. Each implementation then sets the batch-norm statistics with one training-mode pass over the input. |

A comparison on analytic or hashed weights fails when the two state dicts differ in a key or
a shape.

??? note "Largest output difference per encoder and weight file"

    | Encoder | Official implementation | Weights | Load | Max. difference, CPU / CUDA | Largest feature |
    |---|---|---|---|---|---|
    | `PointNet2` | GraspNet-baseline `Pointnet2Backbone` with its CUDA extension | `checkpoint-rs.tar`, released | strict | 5.2e-6 / 9.5e-7; all 1024 seed indices and coordinates identical | 4.1 |
    | `PTv3` | `PointTransformerV3/model.py` at `3229e9b` | Pointcept `scannet-semseg-pt-v3m1-0-base`, released, MIT | strict | 2.1e-5 / 1.3e-5 | 3.0 |
    | `PTv3` | `PointTransformerV3/model.py` at `3229e9b` | analytic, with relative position bias, post-norm and patch sizes 64/64/48/16 | same keys and shapes | 4.8e-7 / 4.8e-7 | 1.5 |
    | `PTv3Sonata` | `concerto` package at `5b41117` | `concerto_tiny.pth` | strict | 2.5e-6 / 2.9e-6 | 3.6 |
    | `PTv3Sonata` | `concerto` package at `5b41117` | `concerto_small.pth` | strict | 7.6e-6 / 1.4e-6 | 5.5 |
    | `PTv3Sonata` | `concerto` package at `5b41117` | `concerto_base.pth` | strict | 6.4e-6 / 2.9e-6 | 8.1 |
    | `PTv3Sonata` | `concerto` package at `5b41117` | `concerto_large.pth` | strict | 9.1e-6 / 3.8e-6 | 8.7 |
    | `PTv3Sonata` | `sonata` at `18c09ff` and `concerto` packages | analytic, with decoder and layer scale | same keys and shapes | 1.1e-5 / 1.2e-5 | 4.7 |
    | `PTv3Utonia` | `utonia` package at `da776a0` | `utonia.pth` | strict | 9.5e-6 / 2.5e-6 | 7.7 |
    | `PTv3Utonia` | `utonia` package at `da776a0` | analytic, with decoder and layer scale | same keys and shapes | 1.1e-5 / 5.5e-6 | 4.7 |
    | `LitePT` | `LitePT/litept/model.py` at `436d048`, float32 attention | `scannet-semseg-litept-small-v1m1`, released, MIT: LitePT-S | strict | 1.0e-5 / 1.7e-6 | 4.4 |
    | `LitePT` | `LitePT/litept/model.py` at `436d048`, float32 attention | `scannet-insseg-litept-small-v1m2`: LitePT-S*, with decoder blocks | strict | 1.7e-5 / 4.1e-6 | 5.1 |
    | `LitePT` | `LitePT/litept/model.py` at `436d048`, float32 attention | `structured3d-semseg-litept-base-v1m1`: LitePT-B | strict | 2.6e-5 / 1.7e-6 | 4.3 |
    | `LitePT` | `LitePT/litept/model.py` at `436d048`, float32 attention | `structured3d-semseg-litept-large-v1m1`: LitePT-L | strict | 1.2e-5 / 2.6e-6 | 5.0 |
    | `LitePT` | `LitePT/litept/model.py` at `436d048`, float32 attention | analytic: a stage with convolution and attention, decoder blocks of both kinds, a stride of 3, PointROPE bases from 10 to 100 | same keys and shapes | 5.6e-6 / 1.9e-6 | 6.2 |
    | `LitePT` | `LitePT/litept/model.py` at `436d048`, float32 attention | analytic: attention from the input level, two curves, post-norm, no query, key or value bias, fixed attention scale | same keys and shapes | 2.2e-5 / 1.4e-5 | 2.4 |
    | `PointNeXt` (S and B) | openpoints `BaseSeg` at `bc778ec` with its CUDA extension, built from the published YAML | analytic | same keys and shapes | 1.3e-7 / 1.2e-7 | 0.35 |
    | Serialization codes | `PointTransformerV3/serialization` | — | — | equal for all 4 orders at depths 1/3/7/10/16 | — |
    | `OACNNs` | Pointcept `oacnns_v1m1_base.py` at `1342eda`, built from the published config file | hashed, batch norm calibrated | same keys and shapes | 3.2e-5 / 4.2e-5; CUDA: largest of 60 runs, smallest 2.5e-5 | 10.6 |
    | `OACNNs` | Pointcept `oacnns_v1m1_base.py` at `1342eda`; three stages, a different width at every level, one to three pooling grids per stage | analytic | same keys and shapes | 1.5e-7 / 1.5e-7 | 0.21 |
    | `OACNNs` | the model of the row above, on a synthetic cloud of 2,583 voxels whose second level does not start at cell 0 | hashed, batch norm calibrated | same keys and shapes | 3.9e-5 / 3.5e-5; CUDA: largest of 60 runs | 7.4 |
    | `SpUNet` | Pointcept `spconv_unet_v1m1_base.py` at `1342eda`, built from the published config file | hashed, batch norm calibrated | same keys; same shapes except the 1×1 kernels, which load through `convert_pointcept_state` | 3.2e-5 / 3.7e-5; CUDA: largest of 20 runs | 13.9 |
    | `SpUNet` | Pointcept `spconv_unet_v1m1_base.py` at `1342eda`; three stages, all widths different, one to three blocks per stage, no final layer | analytic | same keys; same shapes except the 1×1 kernels | 3.0e-7 / 0 | 0.90 |

The official LitePT attention casts queries, keys and values to float16 and calls
flash-attention. The fixtures hold two outputs of the official implementation. One uses
float32 attention, with the cast disabled and a softmax attention in place of flash-attention.
The other is the released model with flash-attention 2.6.3 and the official CUDA PointROPE
extension. The main table compares with the float32 output.

??? note "LitePT with float16 and float32 attention"

    | Weights | Official implementation, float16 against float32 attention, all points | `LitePT` against the official implementation as released, stored rows, CPU / CUDA |
    |---|---|---|
    | LitePT-S, ScanNet | 7.5e-4 | 5.1e-4 / 5.1e-4 |
    | LitePT-S*, ScanNet instances | 2.0e-3 | 9.2e-4 / 9.2e-4 |
    | LitePT-B, Structured3D | 7.4e-4 | 5.4e-4 / 5.3e-4 |
    | LitePT-L, Structured3D | 6.4e-4 | 4.7e-4 / 4.7e-4 |

    The fixtures with released weights use 1.25 mm voxels. At that grid the two attention
    stages hold 4,265 and 1,215 voxels of the scene. With the official PyTorch PointROPE and a
    softmax attention under PyTorch 2.7.1, the difference of `LitePT` to the six official
    outputs is at most 2.7e-5.

Unit tests that need no official implementation:

- `PointNet2` and `PointNet2Dense` equal a NumPy implementation of the definition in the paper,
  in float64 within 1e-10, for five configurations.
- The Hilbert code equals the algorithm of Skilling.
- The first block of a small `OACNNs` network equals the adaptive aggregation computed cell
  by cell on a batch of two clouds.
- A converted 1×1 kernel of `SpUNet` equals the 1×1 convolution of spconv.

PyTorch enables TF32 for cuDNN convolutions by default. With TF32 on one RTX A6000, the
`PointNet2` features of the official implementation change by 4.6e-3. A run disables TF32
unless its config sets `runtime.tf32: true`
([Training and evaluation](user_guides/train_test.md#reproducibility)).

## Forward time and memory

Settings: one RTX A6000, PyTorch 2.7.1 + cu118, spconv 2.3.8, float32, evaluation mode, default
CUDA settings. The input is the 20,000-point scene. Batch 4 holds the scene and three mirrored
or shifted copies. Time is the minimum and the median of 12 runs after warm-up. Memory is the
peak allocated by PyTorch. Forward time varies by up to ±40 % between repeated measurements.

??? note "Forward time and peak memory per encoder"

    | Encoder, configuration | Batch 1: ms (min / median) | Batch 1: GiB | Batch 4: ms (min / median) | Batch 4: GiB |
    |---|---|---|---|---|
    | `PointNet2`, default | 306 / 427 | 0.16 | 270 / 294 | 0.64 |
    | `PointNet2Dense`, default | 111 / 181 | 0.19 | 125 / 144 | 0.73 |
    | `PointNet2Dense`, GraspNet-baseline points and radii | 209 / 280 | 0.36 | 251 / 357 | 1.43 |
    | `FeaturePropagation` around `PointNet2` | 262 / 328 | 0.20 | 292 / 347 | 0.77 |
    | `PTv3`, grid 0.02 m (1,227 voxels) | 29 / 40 | 0.19 | 33 / 34 | 0.23 |
    | `PTv3`, grid 0.005 m (10,993 voxels) | 35 / 35 | 0.24 | 69 / 74 | 0.41 |
    | `PTv3Sonata` base, grid 0.02 m | 87 / 103 | 0.73 | 56 / 75 | 1.29 |
    | `PTv3Sonata` base, grid 0.005 m | 62 / 128 | 0.82 | 107 / 134 | 1.52 |
    | `PTv3Sonata` tiny, grid 0.005 m | 44 / 44 | 0.56 | 51 / 68 | 0.85 |
    | `PTv3Utonia`, grid 0.01 m (4,266 voxels) | 63 / 95 | 1.21 | 90 / 126 | 1.95 |
    | `PTv3Utonia`, grid 0.005 m | 79 / 108 | 1.40 | 162 / 227 | 2.67 |
    | `LitePT` S, grid 0.02 m | 23 / 34 | 0.19 | 27 / 33 | 0.22 |
    | `LitePT` S, grid 0.005 m | 28 / 37 | 0.21 | 36 / 43 | 0.31 |
    | `LitePT` S* (decoder blocks), grid 0.005 m | 32 / 43 | 0.23 | 45 / 48 | 0.33 |
    | `LitePT` B, grid 0.005 m | 37 / 49 | 0.37 | 52 / 56 | 0.48 |
    | `LitePT` L, grid 0.005 m | 39 / 53 | 0.53 | 63 / 95 | 0.66 |
    | `PointNeXt` S | 540 / 617 | 1.70 | 677 / 724 | 4.36 |
    | `PointNeXt` B | 536 / 678 | 1.71 | 794 / 978 | 4.37 |
    | `OACNNs`, grid 0.005 m, 3 in, 512 out | 82 / 113 | 0.30 | 88 / 123 | 0.60 |
    | `SpUNet`, grid 0.005 m, 3 in, 512 out | 20 / 24 | 0.27 | 31 / 40 | 0.61 |
    | `SpUNet`, grid 0.02 m, 3 in, 512 out | 19 / 19 | 0.24 | 22 / 23 | 0.48 |

The PointNet++ classes run furthest point sampling with the PyTorch reference operator, one
Python step per sample.

## Released weights

GraspPanda does not distribute these files. [Sparse-voxel networks](slots/scene_encoders_sparse.md)
lists the released weights that load by `pretrained:` name.

??? note "Sonata, Concerto and Utonia"

    | File | Content | Source | Loads into | Configuration stored in the file |
    |---|---|---|---|---|
    | `concerto_tiny.pth` (SHA-256 `2d5ac74f…`) | Concerto: PTv3 encoder pre-trained by joint 2D and 3D self-supervised learning | [Pointcept/Concerto](https://huggingface.co/Pointcept/Concerto) | `PTv3Sonata` | enc 1-1-1-3-1, 16 to 256 ch, heads 1-2-4-8-16; 4.86 M parameters |
    | `concerto_small.pth` (`251441d9…`) | Concerto | [Pointcept/Concerto](https://huggingface.co/Pointcept/Concerto) | `PTv3Sonata` | enc 2-2-2-6-2, 32 to 512 ch, heads 2-4-8-16-32; 38.65 M |
    | `concerto_base.pth` (`845ec7de…`) | Concerto | [Pointcept/Concerto](https://huggingface.co/Pointcept/Concerto) | `PTv3Sonata`, default configuration | enc 3-3-3-12-3, 48 to 512 ch, heads 3-6-12-24-32; 108.46 M |
    | `concerto_large.pth` (`04de4954…`) | Concerto | [Pointcept/Concerto](https://huggingface.co/Pointcept/Concerto) | `PTv3Sonata` | enc 3-3-3-12-3, 64 to 768 ch, heads 4-8-16-32-48; 207.67 M |
    | `utonia.pth` (`a0a2e5e2…`) | Utonia: one PTv3 encoder pre-trained across domains, with rotary position embedding | [Pointcept/Utonia](https://huggingface.co/Pointcept/Utonia) | `PTv3Utonia`, default configuration | enc 3-3-3-12-3, 54 to 576 ch, heads 3-6-12-24-32, `rope_base` 10; 137.25 M |
    | `sonata.pth`, `sonata_small.pth` | Sonata: self-supervised PTv3 encoder | [facebook/sonata](https://huggingface.co/facebook/sonata) | `PTv3Sonata` with `pretrained: sonata` or `sonata-small` | as `concerto_base` and `concerto_small` |
    | `concerto_base_origin.pth` | The Concerto model of the paper | [Pointcept/Concerto](https://huggingface.co/Pointcept/Concerto) | `PTv3Sonata` with `pretrained: concerto-base-origin` | as `concerto_base` |

    Licenses:

    - Concerto and Utonia: code Apache-2.0. The repository README states CC BY-NC 4.0 for the
      weights. The model card metadata states Apache-2.0.
    - Sonata: code Apache-2.0. The repository README states CC BY-NC 4.0 for the weights. The
      model card states no license.
    - `concerto_base_origin.pth`: CC BY-NC 4.0 according to the model card.

    According to the model card of `Pointcept/Concerto`, the default files
    `concerto_{tiny,small,base,large}.pth` are pre-release versions of Utonia, and
    `concerto_base_origin.pth` is the model of the Concerto paper. The fixtures use the default
    files.

    Facts for loading:

    - The files hold an encoder without a decoder (`enc_mode: true`). The state dict has
      `embedding.*` and `enc.*`. Dense features are the encoder stages concatenated through the
      pooling maps (`concat_stages`). `enc_mode: false` adds a decoder with random weights.
    - The encoders expect 9 input channels: coordinates, color and normal. The model card
      advises zeros for a missing modality. The encoder does not apply the coordinate
      preprocessing of the official data pipeline.
    - The files contain a `mask_token`. Keep `mask_token: true` to load with no unexpected key.
    - The stored `enable_flash: true` selects an attention backend. flash-attention is not
      required.

    ```yaml
    model:
      backbone:
        type: PTv3Sonata              # concerto_small
        grid_size: 0.005
        enc_depths: [2, 2, 2, 6, 2]
        enc_channels: [32, 64, 128, 256, 512]
        enc_num_head: [2, 4, 8, 16, 32]
    ```

??? note "LitePT, PTv3, GraspNet-baseline and SpUNet"

    | File | Content | Loads into | Backbone parameters |
    |---|---|---|---|
    | `scannet-semseg-litept-small-v1m1.pth` (SHA-256 `4fc1c778…`) | LitePT-S trained for ScanNet semantic segmentation | `LitePT`, default configuration | 12.71 M |
    | `scannet-insseg-litept-small-v1m2.pth` (`86408c63…`) | LitePT-S* trained for ScanNet instance segmentation (PointGroup) | `LitePT` with `dec_depths: [2, 2, 2, 2]`, `dec_conv: [true, true, true, false]`, `dec_attn: [false, false, false, true]` | 15.99 M |
    | `structured3d-semseg-litept-base-v1m1.pth` (`53b18ba6…`) | LitePT-B trained for Structured3D semantic segmentation | `LitePT` with enc 3-3-3-12-3, 54 to 576 ch, heads 3-6-12-24-32, `dec_channels: [72, 108, 216, 432]`, `dec_num_head: [4, 6, 12, 24]` | 45.11 M |
    | `structured3d-semseg-litept-large-v1m1.pth` (`e50bd216…`) | LitePT-L trained for Structured3D semantic segmentation | `LitePT` with enc 3-3-3-12-3, 72 to 864 ch, heads 4-8-16-32-48, `dec_channels: [72, 144, 288, 576]`, `dec_num_head: [4, 8, 16, 32]` | 85.88 M |

    Source of the LitePT files: [prs-eth/LitePT](https://huggingface.co/prs-eth/LitePT) at
    revision `a8e76e9`, file `<name>/model/model_best.pth`. Code and weights are MIT. The files
    are Pointcept training checkpoints with the backbone in `state_dict` under the prefix
    `module.backbone.`.

    - The LitePT weights expect 6 input channels, color and normal. A backbone with another
      `in_channels` has a stem convolution that these weights do not fit.
    - The models are trained at 0.02 m voxels with float16 attention.
    - Attention runs in the two coarsest stages, on voxels of 8 and 16 grid cells. At a 5 mm
      grid the 20,000-point scene has 308 and 80 voxels in these stages, fewer than one patch
      of 1024.

    ```yaml
    model:
      backbone:
        type: LitePT                  # LitePT-S with random weights, 5 mm grid
        in_channels: 3
        grid_size: 0.005
    ```

    | File | Source | License | Backbone keys |
    |---|---|---|---|
    | `scannet-semseg-pt-v3m1-0-base/model/model_best.pth` (SHA-256 `40206376…`) | [Pointcept/PointTransformerV3](https://huggingface.co/Pointcept/PointTransformerV3) | MIT | `module.backbone.` |
    | `checkpoint-rs.tar` | GraspNet-baseline, RealSense | non-commercial research license | `view_estimator.backbone.` |

    Released `SpUNet-v1m1` checkpoints load into `SpUNet` with no missing and no unexpected key
    after `convert_pointcept_state` (`tests/integration/test_backbone_released_weights.py`).
    Their outputs are not compared.

    | Release | Files | License | `SpUNet` options |
    |---|---|---|---|
    | [RayYoh/GaussianCross](https://huggingface.co/RayYoh/GaussianCross) (GaussianCross, ACM MM 2025) | `scannet/semseg-spunet-base-lin` (157 MB), `scannet/semseg-spunet-base` (470 MB) | MIT (model card) | `out_channels: null` for the linear-probing file, defaults for the fine-tuned file |
    | [KadirYilmaz/Volt](https://huggingface.co/KadirYilmaz/Volt) `teacher_weights/` (Volt, ECCV 2026) | `scannet_unet_teacher.pth` (470 MB) | MIT (model card) | defaults |

## Differences from the official implementations

Each row names a behavior of the official implementation that the GraspPanda class replaces,
and the effect on the output.

??? note "Differences per encoder"

    | Topic | Official implementation | GraspPanda | Effect |
    |---|---|---|---|
    | PTv3 attention backend | flash-attention in half precision; without flash-attention, the patch size shrinks to the smallest cloud of the batch | `scaled_dot_product_attention` in the input precision with the fixed-patch layout of the flash-attention path | No dependency on flash-attention. The output of a cloud does not depend on the other clouds of the batch. |
    | PTv3 serialization depth | one depth for the batch, from its largest cloud; the Hilbert curve depends on it | one depth per cloud | The output of a cloud does not depend on the other clouds of the batch. |
    | PTv3 order shuffling | on every forward pass, also in evaluation mode | training mode only | Evaluation is deterministic. |
    | PTv3 voxel representative | a random point of each voxel (training transform) | the first point of each voxel | Deterministic. Features map back to the points of the voxel. |
    | PTv3 multi-dataset norms (`pdnorm_*`, PPT) | one set of normalization layers per training dataset, selected per sample by a `condition` | one set, selected when the weights are loaded (`pretrained_condition`) | The released `ppt` checkpoints load with the statistics of the selected dataset. The other sets are dropped. |
    | PTv3 `cls_mode` (encoder without decoder) | returns the coarsest level | `enc_mode: true` returns the deepest `concat_stages` encoder stages concatenated on every input voxel | One feature per point. Encoder-only checkpoints load with no missing and no unexpected key. |
    | LitePT attention backend | flash-attention on float16 queries, keys and values | `scaled_dot_product_attention` in the input precision, on the same patches | No dependency on flash-attention. With the released weights, the official output changes by 6e-4 to 2e-3 between float16 and float32 attention. |
    | LitePT PointROPE | a CUDA extension, or a PyTorch fallback with a lookup table | computed in PyTorch from the grid coordinates | No compiled code. The fixtures cover both official variants. |
    | LitePT serialization depth | one depth for the batch, from its largest cloud | one depth per cloud | The output of a cloud does not depend on the other clouds of the batch. |
    | LitePT order shuffling | at every pooling, on every forward pass, also in evaluation mode; `shuffle_orders` applies to the input level only | training mode only, at every level, controlled by `shuffle_orders` | Evaluation is deterministic. |
    | LitePT patch size of a decoder stage with attention | ignored; the level keeps the layout of its encoder stage | must equal the patch size of the encoder stage; another value raises an error | The config holds no patch size without effect. |
    | LitePT voxel representative | a random point of each voxel (training transform) | the first point of each voxel | Deterministic. Features map back to the points of the voxel. |
    | LitePT `enc_mode` (encoder without decoder) | supported | not implemented | The released LitePT checkpoints listed above do not use it. |
    | PointNet++ sampling below the first level | runs furthest point sampling again | takes the first rows of the previous sample | Identical result, about half the sampling time. |
    | OA-CNNs sparse grid | the bounding box of the batch | the bounding box of each cloud | The output of a cloud does not depend on the other clouds of the batch. |
    | OA-CNNs voting weights | `exp(logit - m) / (sum + 1e-6)` with `m` the largest logit of the batch | `m` is the largest logit of the cloud | The output of a cloud does not depend on the other clouds of the batch. |
    | OA-CNNs pooling grids | anchored at the lowest occupied cell of the batch at each level | anchored at the lowest occupied cell of the cloud | The output of a cloud does not depend on the other clouds of the batch. |
    | OA-CNNs voxel representative | a random point of each voxel (training transform) | the first point of each voxel | Deterministic. Features map back to the points of the voxel. |
    | OA-CNNs arguments `groups`, `enc_num_ref`, `dec_depth`, `down_ratio` | accepted; none enters the computation | not parameters | The config holds no key without effect. |
    | SpUNet 1×1 convolutions (final layer, projected shortcuts) | spconv convolutions of kernel size 1, stored as `(out, 1, 1, 1, in)` and applied as that memory viewed as `(in, out)` | `Linear` layers with an `(out, in)` weight | `convert_pointcept_state` rearranges an official state dict without changing a value. |
    | SpUNet `enc_mode` (no decoder, one pooled vector per cloud) | supported | not implemented | A scene encoder returns one feature per point. |
    | SpUNet voxel representative | a random point of each voxel (training transform) | the first point of each voxel | Deterministic. Features map back to the points of the voxel. |

    In the official `OACNNs`, batching the scene with its left half changes the features of both
    clouds by up to 1.1 at a largest feature of 10.6. In GraspPanda, the batched and the
    single-cloud outputs agree within 2e-5.

Behaviors of the official implementations that are kept:

- `PointNet2.fps_skip_near_origin`: the sampling kernel does not select a point within 3.2 cm
  of the frame origin.
- `PTv3.fuse_before_decoder_cpe`: the first positional convolution of each decoder stage reads
  the skip features only, as in PT-v3m1.
- `OACNNs.crop_odd_extent: true`: the sparse grid is the bounding box of the voxels. Voxels in
  the last cell of an axis with an odd number of cells are excluded from down-sampling and
  receive zeros from up-sampling. A cloud needs at least 16 voxels along every axis.
  `crop_odd_extent: false` keeps every voxel. The two settings agree when every extent is a
  multiple of 16.
- `PTv3` uses the serialization-depth rule of the original release. Pointcept 1.6 and later
  add one to the largest coordinate first. The results differ only when that coordinate plus
  one is a power of two.

Settings for a tabletop scene:

- The 20,000-point scene is 15 voxels deep at the published 0.02 m grid of `OACNNs`. Use a
  finer grid or `crop_odd_extent: false`.
- `OACNNs.point_grid_size` is counted in cells. The published 8 to 16 cells of the first stage
  cover 0.32 to 0.64 m at a 0.02 m grid and 0.08 to 0.16 m at a 5 mm grid.

## Running the comparisons

```bash
# unit tests of the encoders and operators, CPU, no files required
pytest tests/unit -k "backbone or ops"

# comparisons with the official implementations
GRASPPANDA_WEIGHTS=/path/to/weights pytest tests/integration/test_backbone_oracle.py -rs
GRASPPANDA_WEIGHTS=/path/to/weights pytest tests/integration/test_backbone_litept_oracle.py -rs
pytest tests/integration/test_backbone_sparse_cnn_oracle.py -rs
```

A test is skipped when its file is absent and fails when the SHA-256 of the file differs from
the recorded one. The comparisons on analytic and hashed weights need no file.

| Test file | Files under `$GRASPPANDA_WEIGHTS` |
|---|---|
| `test_backbone_oracle.py` | `graspnet_baseline/checkpoint-rs.tar`, `components/concerto_{tiny,small,base,large}.pth`, `components/utonia.pth`, `components/scannet-semseg-pt-v3m1-0-base.pth` |
| `test_backbone_litept_oracle.py` | `components/{scannet-semseg-litept-small-v1m1,scannet-insseg-litept-small-v1m2}.pth`, `components/structured3d-semseg-litept-{base,large}-v1m1.pth` |
| `test_backbone_sparse_cnn_oracle.py` | none |

`tools/make_backbone_fixtures.py` records the fixtures from the official implementations. It
does not import `grasppanda`. Its docstring lists the commands.

| Fixtures | Environment |
|---|---|
| Other encoders | torch_scatter, timm, addict, and the compiled extensions of graspnet-baseline and openpoints |
| `LitePT` | PyTorch 2.4.1 + cu118, flash-attention 2.6.3, spconv 2.3.8, torch_scatter, timm, addict, colorhash, NumPy 1.26, and the official PointROPE extension. Without flash-attention and the extension, `make_backbone_fixtures.py litept` uses the official PyTorch PointROPE and a softmax attention and records the backend in the fixture. |
| `OACNNs`, `SpUNet` | Pointcept at `1342eda` (MIT), spconv 2.3.8, timm, torch_geometric 2.6.1, torch_cluster 1.6.3 |
