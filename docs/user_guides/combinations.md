# Config composition

`grasppanda compose` writes a child config that places another component in a slot of a
method config. `grasppanda probe` trains the composed model for a few iterations on dataset
frames and reports one of six results.

```bash
grasppanda compose <method config> --list <slot>
grasppanda compose <method config> --set <slot>=<option> -o my.yaml
grasppanda probe my.yaml
grasppanda train my.yaml
```

## Prerequisites

<div class="gp-keys" markdown>

| Step | Requirement |
|---|---|
| `compose` | GraspPanda installed ([Installation](../get_started/installation.md)) |
| `probe` | The dataset of the config and the label assets of its `sample` split ([Probe requirements](#what-a-probe-needs)) |
| `train` | The dataset and the label assets of the training split ([Datasets](datasets.md)) |

</div>

The [explorer](../explorer/index.md) provides the listing and the composition in a browser
page.

## Slots

| Keys of `--set` | Methods |
|---|---|
| `backbone`, `proposal`, `view`, `assigner`, `grouper`, `head`, `loss` | Seed-based |
| `image_encoder` | HGGD |
| `post`, `optimizer`, `schedule`, `hooks`, `augment`, `recipe` | All |

The seed-based methods are GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp and
FineGrasp. A loss is set as an option of a stage, as in `--set head.score_loss=focal`.
[Components](../slots/index.md) describes each slot.

## Options of a slot

```bash
grasppanda compose gsnet/gsnet_sunet14_g1b-realsense_10e --list backbone
```

<div class="gp-keys" markdown>

| Command | Output |
|---|---|
| `grasppanda compose <method config> --list <slot>` | The options of the slot under the method with their recorded probe results, and the options that the config check refuses, with the reason |
| `grasppanda compose <method config> --list` | The slots of the method |
| `grasppanda compose --list backbone` | The presets of a slot |
| `grasppanda compose --show backbone=ptv3` | One preset with its notes |

</div>

An option is a preset or the name of a registered class. A preset is a file
`grasppanda/presets/<slot>/<name>.yaml` with the settings of one component for the depth
clouds of GraspNet-1Billion, and its header lists the settings to tune for other data. A
class named by its type, as in `--set grouper=CylinderGroup`, is built with its constructor
defaults, which `grasppanda components <type>` lists.

## Composition

=== "GraspNet-baseline"

    ```bash
    grasppanda compose graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
        --set backbone=ptv3 -o baseline_ptv3.yaml
    ```

    PTv3 returns one feature per point, and the proposal of GraspNet-baseline requires the
    subsample of the encoder. `compose` wraps PTv3 in the adapter `FurthestPointSubsample`.

=== "GSNet"

    ```bash
    grasppanda compose gsnet/gsnet_sunet14_g1b-realsense_10e \
        --set grouper=roi-grid -o gsnet_roi-grid.yaml
    ```

    The RoI-grid pooling of PV-RCNN replaces the cylinder grouper of GSNet.

=== "Scale-Balanced-Grasp"

    ```bash
    grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
        --set backbone=ptv3 -o sbg_ptv3.yaml
    ```

    `compose` wraps PTv3 in `FurthestPointSubsample`. PTv3 returns 64 channels and the
    grouper requires 256, and `compose` selects the projected variant of the grouper.

=== "EconomicGrasp"

    ```bash
    grasppanda compose economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
        --set grouper=multi-scale -o economicgrasp_multi-scale.yaml
    ```

    The grouper of FineGrasp, with crops at 4 radii and attention fusion, replaces the
    grouper of EconomicGrasp.

=== "FineGrasp"

    ```bash
    grasppanda compose finegrasp/finegrasp_sunet14_g1b-realsense_10e \
        --set head=swad -o finegrasp_swad.yaml
    ```

    The head of GSNet reads dense labels and FineGrasp trains on compact labels. `compose`
    sets the training data and the assigner to dense labels.

=== "HGGD"

    ```bash
    grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e \
        --set image_encoder=resnet34 -o hggd_resnet34.yaml
    ```

    The image encoder is a timm ResNet-34 with ImageNet weights.

`compose` checks the contracts between the stages, validates the config and writes it to the
file of `-o`. Without `-o`, it prints the result and writes no file. The composed file is a
child config of the method config. Its header holds the command, the inserted settings and
the tuning notes of each preset.

??? example "Output of the Scale-Balanced-Grasp example"

    ```text
    grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e --set backbone=ptv3

    slot      component                       from
    ────────  ──────────────────────────────  ────────────────────────────────────────────────────
    backbone  PTv3 in FurthestPointSubsample  preset `ptv3`, in the adapter FurthestPointSubsample
    proposal  SubsampledSeeds                 base config
    view      ObjectnessViewStage             base config
    assigner  ScaleBalancedAssigner           base config
    grouper   DepthCylinderProjectionGroup    base config, projected
    head      OperationHead                   base config
    ...
    contracts
      ✓ backbone · proposal
      ✓ backbone · grouper
      ✓ proposal · view
      ✓ view · assigner
      ✓ assigner · head
      ✓ grouper · head
      ✓ view · head
      ✓ proposal · view · head

    config check
      ✓ valid  (hash 7f9112c56063)

    ✓ written sbg_ptv3.yaml
      next: grasppanda probe sbg_ptv3.yaml
    ```

    ```yaml
    _base_:
      - /…/configs/scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e.yaml

    model:
      backbone:
        type: FurthestPointSubsample
        npoint: 1024
        fps_skip_near_origin: true
        fps_tie_break: pointnet2_cuda
        backbone:
          type: PTv3
          in_channels: 3
          grid_size: 0.005
      grouper:
        type: DepthCylinderProjectionGroup
        radius: 0.08
        ...
    ```

### Inserted settings

`compose` inserts the settings that make a refused pair of stages valid and lists each of
them in its output. `--no-adapter` disables the insertions.

| Setting | Condition |
|---|---|
| Encoder adapter | `FeaturePropagation` around a subsampling encoder for a proposal that scores each point. `FurthestPointSubsample` around a dense encoder for a proposal that takes the subsample of the encoder as seeds. |
| Channel width | `out_channels` of the new encoder is set to the width that the grouper requires. For an encoder without this option, the projected variant of the grouper (`DepthCylinderProjectionGroup`) is selected. |
| Axis adapter | `DepthEmbedGroup` (preset `depth-embed`) or `DepthPoolGroup` (preset `depth-pool`) between a grouper and a head bundle with different feature axes |
| Stage options | Assigner options that return a field another stage reads, and the decode option of a head for a score that no stage predicts |
| Label set | A head bundle with dense labels in a config with compact labels, or the reverse, receives the dataset section and the assigner of the matching label set. `--set labels=dense` and `--set labels=compact` select it explicitly. |
| Dataset section | The `tolerance`, `scale_statistic` or `graspness` section of a preset whose stage reads a label asset. `grasppanda prepare` builds the asset. |

A composed file is a valid base of another `compose` command. The new request is merged with
the request in the header of the file and composed from the original base config. `--opts`
adds further overrides.

```bash
grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
    --set backbone=ptv3 --opts model.backbone.grid_size=0.01 -o sbg_ptv3_1cm.yaml
```

### Refused requests

A refused request writes no file. Each refusal names the two components and gives its kind
in brackets.

<div class="gp-keys" markdown>

| Kind | Meaning |
|---|---|
| `structural` | The components are incompatible by design |
| `not-implemented` | The combination is not supported |
| `fixed-by-compose` | The combination requires a setting that `compose` inserts. It is shown with `--no-adapter` and for a config written by hand. |
| `not-a-combination` | The component requires the settings of a preset |
| `policy` | The component requires an explicit setting of the user, such as `accept_remote_code: true` |

</div>

```text
$ grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e --set backbone=ptv3
✗ HGGD has no slot 'backbone'. Its slots: image_encoder. HGGD is a detector family of its own: the
  stages of the seed-based methods (backbone, proposal, view, grouper, head) do not exist in it.
```

[Composition rules](../advanced_guides/swapping.md) lists the contract rules.

## Probe

```bash
grasppanda probe my.yaml
```

A probe runs the trainer with the optimizer, the schedule and the hooks of the config for 20
iterations on the 8 frames of the `sample` split, then predicts on 2 of the frames. The
`sample` split of GraspNet-1Billion holds the frames 0, 32, …, 224 of scene 0. A probe writes
no files. A probe result states that a model trains on a few frames and carries no
information on AP.

??? example "Output for GraspNet-baseline with PTv3"

    ```text
    $ grasppanda probe baseline_ptv3.yaml
      config      baseline_ptv3.yaml  (hash 147c5d6fd28d)
      model       GraspNetBaseline · 46,418,380 parameters
      data        8 frames of the config's dataset · 2 per iteration
      probe       as `grasppanda train` with data.train.dataset.split=sample data.train.num_workers=0 evaluation.interval=0 evaluation.save_best=null train.epochs=5 data.val.dataset.split=sample data.val.dataset.frame_step=4 data.val.num_workers=0
      device      cuda
      trained     20 of 20 iterations · 0.22 s per iteration (median, without data; data 0.20 s), measured on this machine now
      memory      peak 4.1 GiB on the GPU, this process
      losses      first → last · fall from the first active value to the mean of the last quarter
        loss/objectness             0.7379 → 0.3549       fell 43 %
        loss/view                   0.2098 → 0.05278      fell 74 %
        loss/score                  0.07834 → 0.02856     fell 59 %
        loss/angle                  0.525 → 0.4638        fell 17 %
        loss/width                  0.491 → 0.1616        fell 65 %
        loss/tolerance              1.145 → 0.3681        fell 65 %
        loss                        3.187 → 1.43          fell 52 %
      seeds       real: min 1.00, mean 1.00 of the seed slots per iteration
                  supervised: 0.51 → 0.50, min 0.47
      predicted   2 frame(s) · 492, 494 grasps
      scores      min / median / max per frame: -17.1 / 1.9 / 49.9; -17 / 2.19 / 32
      gradient    reached every one of 9 units of 4 part(s)
      changed     every part
      lr          0.001 at the first step → 0.001 at the last, ×1 at the last step

    ✓ runs: trained 20 iterations on 8 frames of the dataset and predicted on 2 frame(s), with finite losses and real seeds in every iteration.
      (28 s)
    ```

### Probe requirements {#what-a-probe-needs}

A probe reads the dataset of the config and the label assets of the `sample` split. The
commands of [Label assets](datasets.md#label-assets) build them with the option
`--split sample`.

```bash
grasppanda prepare graspnet1b --check --split sample --config my.yaml
grasppanda prepare graspnet1b --labels --split sample
grasppanda prepare graspnet1b --graspness --camera realsense --split sample
```

A config with a `scale_statistic` section reads a grasp-width histogram of the training
split. This applies to the configs composed from Scale-Balanced-Grasp and to
`--set assigner=scale-balanced`. The generator refuses the histogram of 8 frames. For a
probe, import `statistic/scale_distribution.npy` of the
[official implementation](https://github.com/mahaoxiang822/Scale-Balanced-Grasp/tree/995d6f8):

```bash
sha256sum <file>
grasppanda compose scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
    --opts data.train.dataset.scale_statistic.source=legacy_import \
           data.train.dataset.scale_statistic.reference_sha256=<sha256> \
    -o sbg_reference_histogram.yaml
grasppanda prepare graspnet1b --scale-statistic --import-legacy \
    --scale-statistic-file <file> --config sbg_reference_histogram.yaml
```

A composed config or a probe then takes the same two `--opts`. Without the dataset or
without an asset, the probe prints the missing items, runs two iterations on a synthetic
scene with random labels and reports `wired`. `--synthetic` selects this check directly.

### Probe results

A probe reports one of six results.

<div class="gp-keys" markdown>

| Result | Exit status | Meaning |
|---|---|---|
| `runs` | 0 | All iterations ran on dataset frames with finite losses and at least one real seed, each top-level part of the model with trainable parameters received a gradient, and at least one grasp was predicted |
| `runs-empty` | 0 | As `runs`, with no predicted grasp on any frame |
| `runs-unstable` | 1 | A loss or a weight became non-finite, an iteration had no real seed, no iteration supervised a seed, or a top-level part received no gradient |
| `fails` | 1 | An exception was raised after the config check passed. The report names the phase, the component and the message. |
| `refused` | 2 | The config check refused the config, as `grasppanda print-config --check --for train` does |
| `wired` | 3, or 0 with `--synthetic` | The stages connect on a synthetic scene with random labels. No dataset frame was read. |

</div>

- A probe is one run. Config hash, parameter count and first losses repeat between runs.
  Later losses, seed fractions and grasp counts differ.
- One config can give `runs` in one probe and `runs-unstable` or `runs-empty` in the next.
- `runs-empty` occurs for a method that keeps grasps above a score threshold when no seed
  passes the threshold after 20 iterations.
- A class named by its type is built with its constructor defaults.
  `--set backbone=OACNNs` uses a 2 cm grid under GSNet and gives `fails`. The preset
  `oacnns` sets 5 mm.
- A probe that ends with `CUDA out of memory` reports `fails` with a note.

### Probe report

| Line | Content |
|---|---|
| `losses` | Each loss term at the first and the last iteration, and its fall from the first active value to the mean of the last quarter. Flags: `flat` for a change below 5 %, `rising`, `zero at end`, `constant`. |
| `seeds`, real | The fraction of seed slots with a real seed. Below 1, the proposal passed fewer points than it has seeds. |
| `seeds`, supervised | The fraction of seeds in the grasp losses |
| `predicted` | Grasps per predicted frame |
| `scores` | Minimum, median and maximum score of the grasps of each predicted frame |
| `gradient` | The units of the model without a gradient before an optimizer step. A unit is a sub-module at depth 2. |
| `changed` | The top-level parts whose trainable weights are equal at the first and the last optimizer step |
| `lr` | The learning rate at the first and the last step |

`--schedule recipe`, the default, runs the scheduler of the config over the epochs of the
probe. `--schedule constant` removes the scheduler and trains each step at the peak learning
rate of the config, scaled by the ratio of the batch sizes if the batches of the probe are
smaller. The config hash is the same for both.

## Training

```bash
grasppanda train my.yaml
```

A composed config is a config of `train` and `test`
([Training and evaluation](train_test.md)). It keeps the optimizer, the schedule, the batch
size and the number of points of the method config. The header of the composed file lists
the settings to tune.

## Presets

```yaml
# One sentence that states the content of the preset.
#
# Source and scope of the settings.
#
# Settings to tune:
# * option: value, and the condition that changes it
model:
  backbone:
    type: MyEncoder
    grid_size: 0.005
```

A preset is saved as `grasppanda/presets/<slot>/<name>.yaml`.
`tests/unit/test_combine_presets.py` requires a preset for each registered scene encoder.
[Custom components](../advanced_guides/add_component.md) describes the registration of the
component.

## Reference

### Options of `compose`

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--set SLOT=CHOICE` | Places a preset or a registered class in a slot. The option can be repeated. `post=collision+nms+top-k=50` defines a post-processing variant. |
| `--opts KEY=VALUE ...` | Writes further overrides to the composed config |
| `--unset KEY` | Resets an option of the base config to the default of its component |
| `--no-adapter` | Disables the inserted settings |
| `-o FILE`, `--force` | Writes the composed config. `--force` replaces an existing file. |
| `--list [SLOT]`, `--show SLOT=PRESET` | List presets and options, print one preset |
| `--json` | Prints the report as JSON |

</div>

<div class="gp-keys" markdown>

| Exit status of `compose` | Meaning |
|---|---|
| 0 | The request is accepted and, with `-o`, written |
| 1 | The contract rules or the config check refuse the request |
| 2 | The request names an unknown slot, preset or component, or an output file that exists |

</div>

### Options of `probe`

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--iters N`, `--frames N`, `--predict-frames N` | Training iterations, training frames and predicted frames. The defaults are 20, 8 and 2. |
| `--split SPLIT` | Split of the frames. The default is `sample`. |
| `--schedule {recipe,constant}` | Learning-rate schedule of the probe |
| `--synthetic` | Runs the check on a synthetic scene |
| `--device NAME`, `--workers N` | Device and number of data-loader processes |
| `--opts KEY=VALUE ...` | Overrides config values |
| `--json` | Prints the report with the values of each iteration |

</div>

### Related pages

<div class="gp-keys" markdown>

| Page | Content |
|---|---|
| [Explorer](../explorer/index.md) | Each option under each method with its probe result and the commands |
| [Measured combinations](../advanced_guides/measured_combinations.md) | Probe results of each option under each method |
| [Training comparison](../advanced_guides/learns_like_reference.md) | Losses of an option and of the shipped component over a longer training |
| [Trained combinations](../advanced_guides/trained_swaps.md) | AP of trained combinations |
| [`configs/experimental/`](https://github.com/Daeda1used/GraspPanda/tree/main/configs/experimental) | Composed configs of the repository |

</div>
