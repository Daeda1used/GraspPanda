# Replacing a component

`grasppanda compose` replaces a component of a method config and checks the composed config.
`grasppanda probe` trains the composed model for a few iterations and reports a verdict.
`grasppanda train` and `grasppanda test` train and evaluate it on the full dataset.

## Slots

A slot is a stage of a detector that `compose` can replace. An option is a preset or the name
of a registered class. The seed-based methods are GraspNet-baseline, GSNet,
Scale-Balanced-Grasp, EconomicGrasp and FineGrasp.

<div class="gp-keys" markdown>

| Slot | Key of `--set` | Methods | Options |
|---|---|---|---|
| Scene encoder | `backbone` | Seed-based | [Scene encoders](../slots/scene_encoders.md) |
| Seed proposal | `proposal` | Seed-based | [Seed proposal](../slots/proposal.md) |
| View | `view` | Seed-based | [View](../slots/view.md) |
| Grouper | `grouper` | Seed-based | [Grouper](../slots/grouper.md) |
| Head bundle | `head` | Seed-based | [Heads and assigners](../slots/head_loss.md) |
| Image encoder | `image_encoder` | HGGD | [Image encoders](../slots/image_encoders.md) |
| Post-processing | `post` | All | [Post-processing](../slots/post.md) |
| Training recipe | `recipe` | All | [Training recipe](../slots/recipe.md) |

</div>

`grasppanda compose <method config> --list` prints all slots of a method with their options.
[Components](../slots/index.md) lists the remaining slots.

## Requirements

<div class="gp-keys" markdown>

| Step | Requirement | Result |
|---|---|---|
| `compose` | Installation | Composed config, or a refusal with its reason |
| `probe --synthetic` | Installation | Verdict `wired` |
| `probe` | Scene 0 of [GraspNet-1Billion](../user_guides/datasets.md) and the label assets of the `sample` split | Verdict on dataset frames |
| `train` and `test` | GraspNet-1Billion with the label assets of the training split | Checkpoints and AP on the test split |

</div>

The examples use Point Transformer V3 as scene encoder, which requires a `spconv-*` extra, and
a DINOv2 image encoder, which requires the `timm` extra ([Installation](installation.md)).

## Composition

=== "GraspNet-baseline"

    ```bash
    grasppanda compose \
        graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
        --set backbone=ptv3 -o baseline_ptv3.yaml
    ```

=== "GSNet"

    ```bash
    grasppanda compose gsnet/gsnet_sunet14_g1b-realsense_10e \
        --set backbone=ptv3 -o gsnet_ptv3.yaml
    ```

=== "Scale-Balanced-Grasp"

    ```bash
    grasppanda compose \
        scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
        --set backbone=ptv3 -o sbg_ptv3.yaml
    ```

=== "EconomicGrasp"

    ```bash
    grasppanda compose economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
        --set backbone=ptv3 -o economicgrasp_ptv3.yaml
    ```

=== "FineGrasp"

    ```bash
    grasppanda compose finegrasp/finegrasp_sunet14_g1b-realsense_10e \
        --set backbone=ptv3 -o finegrasp_ptv3.yaml
    ```

=== "HGGD"

    ```bash
    grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e \
        --set image_encoder=dinov2-small-reg-depth-stem -o hggd_dinov2.yaml
    ```

`compose` checks the contracts between the stages, validates the config and writes it to the
file of `-o`. It inserts an adapter where the next stage requires one and lists each inserted
setting. A refused request prints the reason and exits with status 1. A request with
an unknown slot or preset, or with an output file that exists, exits with status 2.

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--set SLOT=CHOICE` | Places a preset or a registered class in a slot. The option can be repeated. |
| `--opts KEY=VALUE ...` | Writes further overrides to the composed config |
| `--list [SLOT]` | Lists the options of one slot or of all slots |
| `--show SLOT=PRESET` | Prints a preset |
| `--no-adapter` | Disables inserted adapters and settings |

</div>

[Composition rules](../advanced_guides/swapping.md) lists the accepted and the refused
combinations.
[Measured combinations](../advanced_guides/measured_combinations.md) records the probe verdict
of each option under each method.

## Probe

A probe trains the composed model for 20 iterations on 8 frames of the `sample` split and
predicts on 2 frames. The `sample` split holds 8 frames of scene 0.

=== "GraspNet-baseline"

    ```bash
    export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
    grasppanda prepare graspnet1b --labels --tolerance \
        --split sample --config baseline_ptv3.yaml
    grasppanda probe baseline_ptv3.yaml
    ```

=== "GSNet"

    ```bash
    export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
    grasppanda prepare graspnet1b --labels --graspness \
        --split sample --config gsnet_ptv3.yaml
    grasppanda probe gsnet_ptv3.yaml
    ```

=== "Scale-Balanced-Grasp"

    The config of Scale-Balanced-Grasp reads a grasp-width histogram of the training split.
    For a probe, the histogram is imported from the file `statistic/scale_distribution.npy`
    of the [official implementation](https://github.com/mahaoxiang822/Scale-Balanced-Grasp/tree/995d6f8).
    `<file>` is the path of this file and `<sha256>` its SHA-256.

    ```bash
    export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
    sha256sum <file>
    grasppanda compose sbg_ptv3.yaml -o sbg_ptv3_probe.yaml --opts \
        data.train.dataset.scale_statistic.source=legacy_import \
        data.train.dataset.scale_statistic.reference_sha256=<sha256>
    grasppanda prepare graspnet1b --scale-statistic --import-legacy \
        --scale-statistic-file <file> --config sbg_ptv3_probe.yaml
    ```

    ```bash
    grasppanda prepare graspnet1b --labels --tolerance \
        --split sample --config sbg_ptv3_probe.yaml
    grasppanda probe sbg_ptv3_probe.yaml
    ```

=== "EconomicGrasp"

    ```bash
    export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
    grasppanda prepare graspnet1b --labels --graspness --compact-labels \
        --split sample --config economicgrasp_ptv3.yaml
    grasppanda probe economicgrasp_ptv3.yaml
    ```

=== "FineGrasp"

    ```bash
    export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
    grasppanda prepare graspnet1b --labels --graspness --compact-labels \
        --split sample --config finegrasp_ptv3.yaml
    grasppanda probe finegrasp_ptv3.yaml
    ```

=== "HGGD"

    ```bash
    export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
    grasppanda prepare graspnet1b --labels --view-grasps \
        --split sample --config hggd_dinov2.yaml
    grasppanda probe hggd_dinov2.yaml
    ```

`grasppanda prepare graspnet1b --check --split sample --config <composed config>` verifies the
dataset tree and lists the missing assets. Without the dataset or the assets, `probe` runs on a
synthetic scene and reports `wired`.

<div class="gp-keys" markdown>

| Verdict | Exit status | Meaning |
|---|---|---|
| `runs` | 0 | All iterations ran on dataset frames with finite losses, each part of the model received a gradient, and at least one grasp was predicted |
| `runs-empty` | 0 | As `runs`, with no predicted grasp on any frame |
| `runs-unstable` | 1 | A loss or a weight became non-finite, or a part of the model received no gradient |
| `fails` | 1 | An exception was raised after the config check passed |
| `refused` | 2 | The config check refused the config |
| `wired` | 3, or 0 with `--synthetic` | The stages connect on a synthetic scene with random labels. No dataset frame was read. |

</div>

A probe verdict states that a model trains on a few frames. It carries no information on AP.

## Training and evaluation

```bash
grasppanda prepare graspnet1b --check --config <composed config>
grasppanda train <composed config>
grasppanda test <composed config> --weights <run directory>/checkpoints/<checkpoint>
```

A composed model has no weights before training. Training requires the label assets of the
training split, which `prepare --check` lists. [Training and evaluation](train_test.md)
describes the run directory and the result records, and
[Trained combinations](../advanced_guides/trained_swaps.md) reports AP of trained
combinations.
