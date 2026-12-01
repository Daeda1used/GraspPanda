# Composition rules

<span class="gp-chip">Seed-based methods</span>

The contract rules state which stages of a seed-based detector can be combined.
GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp and FineGrasp share the stages
scene encoder, seed proposal, view, assigner, grouper and head bundle. HGGD has stages of its
own and one slot, the [image encoder](../slots/image_encoders.md).

The config check applies the rules to every config before a model is built.
`grasppanda compose` applies them to a request and inserts the settings that resolve a
`fixed-by-compose` refusal ([Config composition](../user_guides/combinations.md)). The tables
of this page are generated from the rules by `tools/make_component_docs.py`.

## Usage

```bash
grasppanda compose graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
    --set backbone=ptv3 -o baseline_ptv3.yaml
grasppanda print-config baseline_ptv3.yaml --check
```

`compose` wraps PTv3 in `FurthestPointSubsample`, because the proposal of GraspNet-baseline
reads features on a subsample. The same encoder set by hand without the adapter fails the
config check.

??? example "Config check of the encoder without the adapter"

    ```text
    $ grasppanda print-config \
          graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e --check \
          --opts "model.backbone={type: PTv3, in_channels: 3, grid_size: 0.005}"
    ✗ 1 config problem in configs/graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e.yaml

      model
        SubsampledSeeds requires 'subsampled' scene features, but PTv3 returns 'dense' ones (one
        feature per scene point). Choose a proposal that selects seeds from dense features
        (GraspnessFPS, SampledSeeds, ScoredSeeds), or wrap the backbone in the explicit adapter
        `{type: FurthestPointSubsample, backbone: {...}}`, which keeps the features of a
        furthest-point subsample.
        set in: configs/_base_/models/graspnet_baseline.yaml
    ```

    A config file with the same encoder under EconomicGrasp passes the check:

    ```yaml
    _base_: [../economicgrasp/economicgrasp_sunet14_g1b-realsense_10e.yaml]
    model:
      backbone: {type: PTv3, in_channels: 3, grid_size: 0.005}
    ```

    A node with another `type` replaces the inherited node and drops its options.

## Checked attributes

Each stage class declares its contract as class attributes
([Registered classes](../components.md)). The rules compare the attributes with the
constructor defaults resolved. The result is the same under every seed-based detector type,
for a config file and for `DETECTORS.build(...)` in Python.

| Rule | Compares | Kind of refusal |
|---|---|---|
| Feature location | `backbone.output` with `proposal.requires` | `fixed-by-compose` |
| Feature axes | `grouper.out_axes` with `head.in_axes` | `fixed-by-compose`. `structural` for an axis adapter under a head bundle with other axes. `not-implemented` for a `scene`-support crop without a depth axis under a head bundle with one. |
| Label set | `assigner.label_format` with `head.label_format` and `view.label_formats` | `structural` |
| Matched-label fields | `view.needs_matched` and `head.needs_matched` with `assigner.optional_outputs` | `fixed-by-compose`. `structural` for an assigner that does not return the field. |
| Seed scores | `seed_scores` of proposal and view with `head.required_seed_scores` | `fixed-by-compose` for a stage with an option that drops the score, `structural` otherwise |
| Seed width | output width of the encoder with `grouper.required_seed_channels` | `fixed-by-compose` for a grouper with a projected variant, `not-a-combination` otherwise |
| Depth bins | `len(grouper.hmax)` or `grouper.num_depth` with `head.num_depth` | `not-a-combination` |
| Score definition | `score_target` and `max_friction` of view and head bundle | `not-a-combination` |
| Angle bins | `view.num_angle` with `head.num_angle` | `not-a-combination` |
| Seed count | `proposal.num_seeds` with the points per cloud of the encoder, for a proposal with `seeds_from_backbone` | `not-a-combination` |
| Option range | `option_problems` of each stage | `not-a-combination` |
| Loss terms | `loss_terms` of a stage with `accepts` of its loss | `structural` |
| Seed weights | `assigner.optional_outputs["weight"]` with `applies_seed_weights` of view and head bundle | No refusal. A warning in the report of `grasppanda compose` and when the model is built. |

## Refusal kinds

The config check and `grasppanda compose` print the kind of each refusal in brackets. The
documentation pages and the [explorer](../explorer/index.md) print the label.

<!-- generated:refusals:begin -->
| Kind | Label | Meaning | Resolution |
|---|---|---|---|
| `structural` | incompatible by design | The components do not work together with any options. | Select another component for one of the two slots. |
| `not-implemented` | not supported | No registered component joins the two stages. | Select another component for one of the two slots. |
| `fixed-by-compose` | requires a setting that compose adds | An adapter or an option that the config does not contain resolves the refusal. | Compose the config with `grasppanda compose`, or add the adapter or option that the message names. |
| `not-a-combination` | requires the settings of a preset | Two options of the config disagree, or an option is missing. | Set the option that the message names, or select the preset of the component. |
| `policy` | requires consent | The component runs model code from a hub repository. | Set `accept_remote_code: true` in the node of the component. |
<!-- generated:refusals:end -->

The settings that `grasppanda compose` inserts are listed in
[Config composition](../user_guides/combinations.md#inserted-settings). The `--json` report of
`compose` lists the kinds in `refusal_kinds`.

## Encoders

<!-- generated:encoders:begin -->
The registry holds 29 scene encoders besides adapters and wrappers: 23 return `dense` features, 6 return `subsampled` features. The rules accept each encoder under each seed-based method, alone or inside the adapter that `grasppanda compose` inserts.

??? note "Scene encoders under each method"

    <div data-search-exclude markdown>

    | Encoder | `output` | Width | Status | Extras | GraspNet-baseline | GSNet | Scale-Balanced-Grasp | EconomicGrasp | FineGrasp |
    |---|---|---|---|---|---|---|---|---|---|
    | `ASSANet` | `dense` | 64 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `DGCNN` | `dense` | 256 (`out_channels`) | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `DeLA` | `dense` | 256 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `LitePT` | `dense` | 72 | `weights-verified` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `MinkUNet` | `dense` | 96 (`out_channels`) | `tested` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `OACNNs` | `dense` | 20 (`out_channels`) | `tested` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `OctFormer` | `dense` | 168 (`out_channels`) | `bridge` | `ocnn` | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PTv3` | `dense` | 64 | `weights-verified` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PTv3Sonata` | `dense` | 1232 | `weights-verified` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PTv3Utonia` | `dense` | 1386 | `weights-verified` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointMLP` | `dense` | 128 (`out_channels`) | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointMamba` | `subsampled` | 384 (`out_channels`) | `bridge` | `mamba-ssm` | ✓ | in `FeaturePropagation` | ✓ | in `FeaturePropagation` | in `FeaturePropagation` |
    | `PointMetaBase` | `dense` | 32 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointNeXt` | `dense` | 32 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointNet2` | `subsampled` | 256 | `weights-verified` | — | ✓ | in `FeaturePropagation` | ✓ | in `FeaturePropagation` | in `FeaturePropagation` |
    | `PointNet2Dense` | `dense` | 128 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointNet2MSG` | `subsampled` | 256 | `tested` | — | ✓ | in `FeaturePropagation` | ✓ | in `FeaturePropagation` | in `FeaturePropagation` |
    | `PointNet2MSGDense` | `dense` | 128 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointNet2Transformer` | `subsampled` | 256 | `weights-verified` | — | ✓ | in `FeaturePropagation` | ✓ | in `FeaturePropagation` | in `FeaturePropagation` |
    | `PointTransformerV1` | `dense` | 32 (`out_channels`) | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointTransformerV2` | `dense` | 48 (`out_channels`) | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointVector` | `dense` | 32 | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `PointViT` | `subsampled` | 384 (`out_channels`) | `tested` | — | ✓ | in `FeaturePropagation` | ✓ | in `FeaturePropagation` | in `FeaturePropagation` |
    | `PyGPointEncoder` | `dense` | 256 (`out_channels`) | `bridge` | `torch_geometric` | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `RandLANet` | `dense` | 32 (`out_channels`) | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `SpUNet` | `dense` | 20 (`out_channels`) | `tested` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `SparseUNet14` | `dense` | 512 (`out_channels`) | `tested` | `spconv-cu118` (or another `spconv-*` build) | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |
    | `Uni3D` | `subsampled` | once built (`out_channels`) | `bridge` | `timm` | ✓ | in `FeaturePropagation` | ✓ | in `FeaturePropagation` | in `FeaturePropagation` |
    | `Volt` | `dense` | 256 (`out_channels`) | `tested` | — | in `FurthestPointSubsample` | ✓ | in `FurthestPointSubsample` | ✓ | ✓ |

    </div>

    - ✓: the encoder output is the kind of features that the proposal of the method reads.
    - in `<adapter>`: the rules refuse the encoder alone and accept `{type: <adapter>, backbone: {type: <encoder>}}`.
    - Width: the output channels with the constructor defaults (`Backbone.output_channels`). `(out_channels)` marks an encoder with an option of that name. `once built`: the width is known after the encoder is built.
    - Status: the verification level ([Registered classes](../components.md#status)).
    - `DepthCylinderGroup` of Scale-Balanced-Grasp adds the seed features to its crop features and requires an encoder width of 256 channels. `grasppanda compose` sets `out_channels` of the encoder or selects the projected variant of the grouper.
<!-- generated:encoders:end -->

### Adapters

| Adapter | Input | Output | Operation |
|---|---|---|---|
| `FeaturePropagation` | `subsampled` | `dense` | Inverse-distance interpolation over the three nearest points of the subsample, then a shared MLP. The features of every scene point have the resolution of the subsample. |
| `FurthestPointSubsample` | `dense` | `subsampled` | Furthest point sampling of the scene coordinates. The seeds spread over the whole cloud, table included. With the sampling options of `PointNet2`, it keeps the points of `PointNet2` in the same order. |

### Encoder defaults

The constructor defaults of each encoder apply to a node `{type: <encoder>}` without further
options.

??? note "Unit of length, receptive field and settings to tune"

    | Encoder | Unit of length | Receptive field | Seeds under its method | Settings to tune |
    |---|---|---|---|---|
    | `SparseUNet14` | `voxel_size`, 5 mm | Four stride-2 stages. The coarsest voxel is 16 times the grid, 8 cm at 5 mm. | 1024 by `GraspnessFPS` from predicted graspness | None. Encoder of GSNet, EconomicGrasp and FineGrasp. |
    | `SpUNet` | `grid_size`, default 2 cm | The four stride-2 stages of `SparseUNet14` with 2, 3, 4 and 6 residual blocks per level | as `SparseUNet14` | `grid_size`; `out_channels` (default 20); `in_channels` (default 6); learning rate |
    | `PTv3` | `grid_size`, default 2 cm | Four stride-2 poolings and attention over patches of 1024 serialized voxels | as `SparseUNet14` | `grid_size` (5 mm in the presets); `enc_patch_size` and `dec_patch_size` for small clouds; learning rate and schedule |
    | `PTv3Sonata`, `PTv3Utonia` | `grid_size`, default 2 cm and 1 cm | As `PTv3`, encoder only. The dense features are the pooled stages copied back, without a learned decoder. | as `SparseUNet14` | `grid_size`; input channels and weights (see [Unchecked settings](#unchecked-settings)) |
    | `LitePT` | `grid_size`, default 2 cm | 3×3×3 sparse convolutions in the three finest stages, attention in the two coarsest. At 5 mm a tabletop frame has fewer voxels in these stages than one patch of 1024. | as `SparseUNet14` | `grid_size`; `in_channels` (default 6); `drop_path` (0.3); output width 72 |
    | `OACNNs` | `grid_size`, default 2 cm | Four stride-2 stages of 3×3×3 sparse convolutions and adaptive pooling grids counted in cells (`point_grid_size`). The 8 to 16 cells of the first stage are 0.32 to 0.64 m at 2 cm and 0.08 to 0.16 m at 5 mm. | as `SparseUNet14` | `grid_size`; `point_grid_size`; `out_channels` (default 20); `in_channels` (default 9); learning rate |
    | `PointNeXt` | `radius`, default 0.1 m, doubled per stage | Ball radii per stage, stride 4 per stage | as `SparseUNet14` | `radius` (0.04 m in the GraspNet-baseline layout); `in_channels` (default 4) |
    | `PointNet2Dense` | `radii`, default 0.1, 0.2, 0.4 and 0.8 m | Ball radii and the points kept per level: 1024, 256, 64, 16 | as `SparseUNet14` | `npoints`, `radii` |
    | `PointNet2` | `radii`, 0.04, 0.1, 0.2 and 0.3 m | Ball radii, 2048, 1024, 512 and 256 points | The 1024 points of the second level, by furthest point sampling of the scene | None. Encoder of GraspNet-baseline. |
    | `PointNet2Transformer` | `radii`, 0.04 and 0.1 m | Two levels, each with attention over the 16 nearest points | as `PointNet2` | None. Encoder of Scale-Balanced-Grasp. |

## Stage pairs

Each table pairs two stages with their default options. `✓`: the rules accept the pair.
`✗ (n)`: the rules refuse the pair. Item n under the table holds the kind of the refusal and
the first sentence of its message. `grasppanda compose` accepts a `fixed-by-compose` pair and
inserts the setting that the message names.

<!-- generated:pairs:begin -->
??? note "Encoder output and proposal: 5 of 10 pairs refused"

    | backbone ↓ · proposal → | `GraspnessFPS` | `SampledSeeds` | `ScoredSeeds` | `ScoredSeeds (select_by: graspness_only)` | `SubsampledSeeds` |
    |---|---|---|---|---|---|
    | `dense` | ✓ | ✓ | ✓ | ✓ | ✗ (1) |
    | `subsampled` | ✗ (2) | ✗ (3) | ✗ (4) | ✗ (4) | ✓ |

    1. [fixed-by-compose] SubsampledSeeds requires 'subsampled' scene features, but a dense encoder returns 'dense' ones (one feature per scene point).
    2. [fixed-by-compose] GraspnessFPS requires 'dense' scene features, but a subsampled encoder returns 'subsampled' ones (features on a sub-sampled point set).
    3. [fixed-by-compose] SampledSeeds requires 'dense' scene features, but a subsampled encoder returns 'subsampled' ones (features on a sub-sampled point set).
    4. [fixed-by-compose] ScoredSeeds requires 'dense' scene features, but a subsampled encoder returns 'subsampled' ones (features on a sub-sampled point set).

??? note "Proposal and view stage: 2 of 40 pairs refused"

    | proposal ↓ · view → | `DirectionViewStage` | `HealpixViewStage` | `IcosphereViewStage` | `LatticeViewStage` | `ObjectnessViewStage` | `RomaRotationViewStage` | `TemplateViewStage` | `TwoVectorViewStage` |
    |---|---|---|---|---|---|---|---|---|
    | `GraspnessFPS` | ✓ | ✓ | ✓ | ✓ | ✗ (1) | ✓ | ✓ | ✓ |
    | `SampledSeeds` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
    | `ScoredSeeds` | ✓ | ✓ | ✓ | ✓ | ✗ (2) | ✓ | ✓ | ✓ |
    | `ScoredSeeds (select_by: graspness_only)` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
    | `SubsampledSeeds` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

    1. [fixed-by-compose] GraspnessFPS and ObjectnessViewStage both predict and supervise the 'objectness' of a seed; a detector needs exactly one owner for it.
    2. [fixed-by-compose] ScoredSeeds and ObjectnessViewStage both predict and supervise the 'objectness' of a seed; a detector needs exactly one owner for it.

??? note "View stage and assigner: 2 of 32 pairs refused"

    | view ↓ · assigner → | `CompactLabelAssigner` | `NearestLabelAssigner` | `NearestLabelAssigner (supervise: object_seeds, view_widths: true)` | `ScaleBalancedAssigner` |
    |---|---|---|---|---|
    | `DirectionViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `HealpixViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `IcosphereViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `LatticeViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `ObjectnessViewStage` | ✗ (1) | ✗ (2) | ✓ | ✓ |
    | `RomaRotationViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `TemplateViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `TwoVectorViewStage` | ✓ | ✓ | ✓ | ✓ |

    1. [structural] ObjectnessViewStage computes its targets from 'dense' matched labels, but CompactLabelAssigner returns 'compact' ones.
    2. [fixed-by-compose] ObjectnessViewStage reads 'on_object' and 'view_width' of the matched labels, which NearestLabelAssigner returns only with `supervise: object_seeds` and `view_widths: true`.

??? note "Assigner and head bundle: 6 of 16 pairs refused"

    | assigner ↓ · head → | `DecoupledGridHead` | `EconomicHead` | `OperationHead` | `SWADHead` |
    |---|---|---|---|---|
    | `CompactLabelAssigner` | ✗ (1) | ✓ | ✗ (2) | ✗ (3) |
    | `NearestLabelAssigner` | ✓ | ✗ (4) | ✓ | ✓ |
    | `NearestLabelAssigner (supervise: object_seeds, view_widths: true)` | ✓ | ✗ (4) | ✓ | ✓ |
    | `ScaleBalancedAssigner` | ✓ | ✗ (5) | ✓ | ✓ |

    1. [structural] CompactLabelAssigner returns 'compact' matched labels, but DecoupledGridHead is supervised with 'dense' ones.
    2. [structural] CompactLabelAssigner returns 'compact' matched labels, but OperationHead is supervised with 'dense' ones.
    3. [structural] CompactLabelAssigner returns 'compact' matched labels, but SWADHead is supervised with 'dense' ones.
    4. [structural] NearestLabelAssigner returns 'dense' matched labels, but EconomicHead is supervised with 'compact' ones.
    5. [structural] ScaleBalancedAssigner returns 'dense' matched labels, but EconomicHead is supervised with 'compact' ones.

??? note "Grouper and head bundle: 22 of 56 pairs refused"

    | grouper ↓ · head → | `DecoupledGridHead` | `EconomicHead` | `OperationHead` | `SWADHead` |
    |---|---|---|---|---|
    | `CylinderGroup` | ✓ | ✓ | ✗ (1) | ✓ |
    | `CylinderInteractionGroup` | ✓ | ✓ | ✗ (2) | ✓ |
    | `DepthCylinderGroup` | ✗ (3) | ✗ (4) | ✓ | ✗ (5) |
    | `DepthCylinderProjectionGroup` | ✗ (6) | ✗ (7) | ✓ | ✗ (8) |
    | `DepthEmbedGroup` | ✗ (9) | ✗ (10) | ✓ | ✗ (11) |
    | `DepthLocalGroup` | ✗ (12) | ✗ (13) | ✓ | ✗ (14) |
    | `DepthPoolGroup` | ✓ | ✓ | ✗ (15) | ✓ |
    | `LocalGroup` | ✓ | ✓ | ✗ (16) | ✓ |
    | `MultiRadiusGroup` | ✓ | ✓ | ✗ (17) | ✓ |
    | `MultiScaleGroup` | ✓ | ✓ | ✗ (18) | ✓ |
    | `PyGConvGroup` | ✓ | ✓ | ✗ (19) | ✓ |
    | `RoIAwareGroup` | ✓ | ✓ | ✗ (20) | ✓ |
    | `RoIGridGroup` | ✓ | ✓ | ✗ (21) | ✓ |
    | `VoxelSetAbstractionGroup` | ✓ | ✓ | ✗ (22) | ✓ |

    1. [fixed-by-compose] CylinderGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    2. [fixed-by-compose] CylinderInteractionGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    3. [fixed-by-compose] DepthCylinderGroup emits features with axes ('seed', 'depth', 'channel'), but DecoupledGridHead expects ('seed', 'channel').
    4. [fixed-by-compose] DepthCylinderGroup emits features with axes ('seed', 'depth', 'channel'), but EconomicHead expects ('seed', 'channel').
    5. [fixed-by-compose] DepthCylinderGroup emits features with axes ('seed', 'depth', 'channel'), but SWADHead expects ('seed', 'channel').
    6. [fixed-by-compose] DepthCylinderProjectionGroup emits features with axes ('seed', 'depth', 'channel'), but DecoupledGridHead expects ('seed', 'channel').
    7. [fixed-by-compose] DepthCylinderProjectionGroup emits features with axes ('seed', 'depth', 'channel'), but EconomicHead expects ('seed', 'channel').
    8. [fixed-by-compose] DepthCylinderProjectionGroup emits features with axes ('seed', 'depth', 'channel'), but SWADHead expects ('seed', 'channel').
    9. [structural] DepthEmbedGroup emits features with axes ('seed', 'depth', 'channel'), but DecoupledGridHead expects ('seed', 'channel').
    10. [structural] DepthEmbedGroup emits features with axes ('seed', 'depth', 'channel'), but EconomicHead expects ('seed', 'channel').
    11. [structural] DepthEmbedGroup emits features with axes ('seed', 'depth', 'channel'), but SWADHead expects ('seed', 'channel').
    12. [fixed-by-compose] DepthLocalGroup emits features with axes ('seed', 'depth', 'channel'), but DecoupledGridHead expects ('seed', 'channel').
    13. [fixed-by-compose] DepthLocalGroup emits features with axes ('seed', 'depth', 'channel'), but EconomicHead expects ('seed', 'channel').
    14. [fixed-by-compose] DepthLocalGroup emits features with axes ('seed', 'depth', 'channel'), but SWADHead expects ('seed', 'channel').
    15. [structural] DepthPoolGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    16. [fixed-by-compose] LocalGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    17. [fixed-by-compose] MultiRadiusGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    18. [fixed-by-compose] MultiScaleGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    19. [fixed-by-compose] PyGConvGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    20. [fixed-by-compose] RoIAwareGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    21. [fixed-by-compose] RoIGridGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').
    22. [not-implemented] VoxelSetAbstractionGroup emits features with axes ('seed', 'channel'), but OperationHead expects ('seed', 'depth', 'channel').

??? note "View stage and head bundle: 0 of 32 pairs refused"

    | view ↓ · head → | `DecoupledGridHead` | `EconomicHead` | `OperationHead` | `SWADHead` |
    |---|---|---|---|---|
    | `DirectionViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `HealpixViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `IcosphereViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `LatticeViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `ObjectnessViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `RomaRotationViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `TemplateViewStage` | ✓ | ✓ | ✓ | ✓ |
    | `TwoVectorViewStage` | ✓ | ✓ | ✓ | ✓ |
<!-- generated:pairs:end -->

??? note "Properties of the stages in the tables"

    | Stage | Property |
    |---|---|
    | `GraspnessFPS` | Scores every scene point. Requires the graspness asset of the dataset (`grasppanda prepare graspnet1b --graspness`). |
    | `SubsampledSeeds` | Takes every point of the encoder subsample as a seed and scores none. Without `ObjectnessViewStage`, a grasp is decoded for object seeds and for table seeds. |
    | `TemplateViewStage` | Samples the training view from its scores (`train_selection: multinomial`). Reads dense and compact labels. |
    | `ObjectnessViewStage` | Takes the view with the highest score in training and in inference, predicts objectness and reads two optional fields of dense labels. |
    | Grouper with `seeds` support | Gathers the other seeds of the frame with their learned features. No depth axis. |
    | Grouper with `scene` support | Gathers the raw coordinates of the whole cloud without learned features. Has a depth axis. |
    | Head bundle | Prediction layers, target encoder, loss and decoder share one grasp parameterization. |
    | `SWADHead`, `OperationHead` | Read dense label grids. `OperationHead` also reads the tolerance asset. |
    | `EconomicHead` | Reads compact labels: `compact_labels:` in the dataset config, built by `grasppanda prepare graspnet1b --compact-labels`. |

## Legal stage sets {#every-legal-set-of-stages}

<!-- generated:stage-sets:begin -->
The rules accept **3014 of 17920** combinations of the registered stage classes. An assigner with options that enable optional fields counts as two variants. A proposal with an option that leaves a seed score to the view stage counts as two variants.

| Head bundle | `dense` encoder | `subsampled` encoder | Methods |
|---|---|---|---|
| `DecoupledGridHead` | 880 | 230 | — |
| `EconomicHead` | 280 | 70 | EconomicGrasp, FineGrasp |
| `OperationHead` | 352 | 92 | GraspNet-baseline, Scale-Balanced-Grasp |
| `SWADHead` | 880 | 230 | GSNet |

[stage_sets.json](stage_sets.json) lists every set, one per line, as indices into `variants`. `methods` holds the set of each method config. [Sets of stages](measured_combinations.md#sets-of-stages) lists the probe results of a sample of the sets.
<!-- generated:stage-sets:end -->

The detector `type` does not change the result of the rules.

HGGD proposes grasps from an image heat map and has no view stage and no grouper. Its image
encoder is a slot ([Image encoders](../slots/image_encoders.md)). Its other parts are options
of the detector (`grasppanda components HGGD`).

## Check stages

| Stage | Checks | Error |
|---|---|---|
| `grasppanda print-config <config> --check`, start of `train` and `test` | Unknown keys and types. The contract rules with the constructor defaults resolved. | `ConfigError` with every problem, its config path and the file that sets it |
| Model construction | The contract rules on the built stages. Channel widths. Values that a constructor validates. | `ContractError`, `ValueError` or `BuildError` with the component and the values |
| First batch | Shapes that depend on the data: seeds per frame against the encoder subsample, label views against the view template, missing label assets | `ContractError` with both sides |

## Unchecked settings

The rules compare the kinds of features and labels. The settings below pass every check.

??? note "Settings that the rules do not compare"

    | Setting | Effect | Action |
    |---|---|---|
    | Grid size, radii | The grid is the unit of length of an encoder. A layer covers a region four times as wide at 2 cm as at 5 mm. The defaults of room-scale encoders are 2 cm. Pretrained weights belong to the grid of their training. | Set `grid_size`, `voxel_size` or `radii` ([Encoder defaults](#encoder-defaults)). |
    | Object-level encoders (`PointViT`, `PointMamba`, `Uni3D`) | Registered as subsampling scene encoders over patch tokens, with random weights. The features lie on the token centers. Their released weights come from pretraining on single normalized objects. A scene scaled to object size changes the units of the crop radii and depth bins. | Each preset states its scale. |
    | Sonata, Concerto and Utonia weights | The checkpoints are encoder-only, have other depths and widths, read nine input channels (coordinates, color, normal) and were trained on a 2 cm or rescaled grid. They load into `PTv3Sonata` and `PTv3Utonia`. Loading into `PTv3` fails with the key report. | Select the presets `ptv3-sonata`, `ptv3-sonata-small` or `ptv3-utonia`. |
    | PointNet++ implementations | Furthest point sampling and ball queries differ in start index, tie rule and fill order between implementations. | Set `fps_tie_break` and `fps_skip_near_origin`. Released weights require the values of their implementation. |
    | Label statistics | The targets depend on the seeds that reach the head. GSNet normalizes score targets with the extrema of the batch (`head.score_target: log_friction_batch_norm`). EconomicGrasp supervises seeds within 5 mm of a label point (`assigner.max_match_distance`), logged as `metric/supervised_seeds`. Scale-Balanced-Grasp weights seeds by a width histogram of the training labels. | Retrain the head after a change of encoder or proposal. Recompute priors such as the width histogram. |
    | Training recipe | Learning rate, schedule, batch size and number of points in `configs/_base_/schedules/` are the values of the official implementation for its encoder. | Tune them for the new encoder. |
    | View regression | The label files are indexed by the 300 template views. `direction-regression` and `direction-vmf` snap the regressed direction to this lattice for the label lookup. Training crops use the snapped view, inference uses the regressed one, up to 9 degrees apart. | None |
    | Seed weights | Each view stage and head bundle of the library applies `MatchedLabels.weight` as a weighted mean over its supervised entries. | A stage without `applies_seed_weights` gives a warning. |
    | Scores across head bundles | GSNet decodes an unbounded regressed score, EconomicGrasp a weighted sum of logits, `OperationHead` a product with a tolerance (`score_kind`, [Registered classes](../components.md#head-bundles)). | Fit thresholds and score fusion per head bundle. |
    | Checkpoints | `runtime.load_from` stops on missing, unexpected or mis-shaped keys and prints the key report. `allow_weight_mismatch` loads the matching keys. The weights of the other stages were trained on the features of the former encoder. | Retrain after a change of stage. |
    | Weight licenses | Sonata-family weights are CC BY-NC 4.0 under Apache-2.0 code. A model trained from them is non-commercial. | [Encoder verification](../model_zoo_backbones.md) lists the license of each file. |

## Composed configs

`configs/experimental/` holds configs written by `grasppanda compose`. The model zoo holds no
result for them
([`configs/experimental/README.md`](https://github.com/Daeda1used/GraspPanda/blob/main/configs/experimental/README.md)).

<!-- generated:configs:begin -->
| Method | Config | `--set` |
|---|---|---|
| EconomicGrasp | `experimental/economicgrasp_ptv3_g1b-realsense_10e` | `backbone=ptv3` |
| FineGrasp | `experimental/finegrasp_ptv3_g1b-realsense_10e` | `backbone=ptv3` |
| GraspNet-baseline | `experimental/graspnet-baseline_sunet14-fps_g1b-realsense_18e` | `backbone=sparse-unet14` |
| GSNet | `experimental/gsnet_litept_g1b-realsense_10e` | `backbone=litept` |
| GSNet | `experimental/gsnet_oacnns_g1b-realsense_10e` | `backbone=oacnns` |
| GSNet | `experimental/gsnet_pointnet2-fp_g1b-realsense_10e` | `backbone=pointnet2` |
| GSNet | `experimental/gsnet_pointnext_g1b-realsense_10e` | `backbone=pointnext` |
| GSNet | `experimental/gsnet_ptv3_g1b-realsense_10e` | `backbone=ptv3` |
| GSNet | `experimental/gsnet_spunet_g1b-realsense_10e` | `backbone=spunet` |
| HGGD | `experimental/hggd_dinov2-small-reg-depth-stem_g1b-realsense_15e` | `image_encoder=dinov2-small-reg-depth-stem` |
| Scale-Balanced-Grasp | `experimental/sbg_ptv3_g1b-realsense_18e` | `backbone=ptv3` |
<!-- generated:configs:end -->

## Test coverage

`tests/unit/test_swap_matrix.py` runs on the CPU on two synthetic frames of 96 points with
random dense and compact labels and a width histogram, with one small configuration per
registered component. A synthetic probe of a composed config
(`grasppanda probe <config> --synthetic`) runs the same check at the sizes of the config.

??? note "Combinations and checks of the matrix test"

    | Combinations | Check |
    |---|---|
    | Each registered scene encoder under each seed-based detector type | The detector builds, trains one step with a gradient to the encoder and predicts. A refused encoder is refused with the adapter by name, and the adapted model passes. |
    | Each grouper under each head bundle | Pairs with equal axes pass. A refused grouper passes inside its axis adapter. A pair without an adapter is refused as `structural` or `not-implemented`. |
    | Each proposal under both kinds of encoder output | As for the encoders |
    | The product of proposals, view stages, assigners, groupers and head bundles under both kinds of encoder output | Each accepted set trains one step and predicts under the detector type with the fewest and with the most checks. Each refused set is refused by the built detector. |
    | Each head bundle | The per-seed weight is applied as a weighted mean. Uniform weights give the unweighted losses. |

The test runs no dataset frame. [Measured combinations](measured_combinations.md) lists the
probe results on dataset frames.

## Adding a component

1. Declare the contract attributes of the slot, `status`, `source` and, if needed, `extras`
   ([Registered classes](../components.md), [Custom components](add_component.md)).
2. Add one small configuration of the component to the tables of
   `tests/unit/test_swap_matrix.py`. The test fails for a registered stage without one.
3. Run `python -m tools.make_component_docs` to regenerate this page and
   [Registered classes](../components.md).
