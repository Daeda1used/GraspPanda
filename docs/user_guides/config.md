# Configuration

A config is one YAML file that defines a run: model, data, optimization, evaluation and
runtime settings. `grasppanda print-config` validates a config and prints it.

## Prerequisites

GraspPanda is installed ([Installation](../get_started/installation.md)). The examples
require no dataset.

## Config structure

A component is a mapping with a `type` and the arguments of its class. `type` names a class
of the registry of its slot: `model` is looked up in `DETECTORS`, `model.backbone` in
`BACKBONES`, `optimizer` in `OPTIMIZERS`. `OPTIMIZERS` holds the optimizers of `torch.optim`.

```yaml
_base_:
  - _base_/default_runtime.yaml
  - _base_/schedules/adam_10e.yaml

model:
  type: ToyDetector
  backbone: {type: ToyBackbone, out_channels: 64}
  head:     {type: ToyHead, num_angle: 12, num_depth: 4}
```

The example is an excerpt of the toy detector config of the
[example project](https://github.com/Daeda1used/GraspPanda/tree/main/projects/example_project).
`grasppanda components` lists the registered classes with their contracts
([Registered classes](../components.md)). The set of [top-level keys](#top-level-keys) is
closed, and an unknown key is an error.

## Inheritance {#inheritance}

`_base_` lists the files a config inherits from.

```yaml
_base_: [economicgrasp/economicgrasp_sunet14_g1b-realsense_10e.yaml]

train:
  epochs: 20
```

An entry of `_base_` is a path relative to the file. If no such file exists, the entry is the
name of a shipped config, with or without `.yaml`: `_base_/default_runtime.yaml` for a
fragment, `<method>/<config>` for a method config. Shipped names resolve from any working
directory and from an installed wheel.

### Merge rules {#merge-rules}

<div class="gp-keys" markdown>

| Case | Behavior |
|---|---|
| Depth | A config inherits from a file that inherits from `_base_/` fragments. A third level is an error. |
| Sibling bases | Two files of one `_base_` list that set the same value are an error. The message names both files. |
| Mappings | A mapping merges with the inherited mapping key by key. |
| Changed `type` | A child that sets another `type` replaces the inherited node. The command prints the removed keys. |
| `_delete_: true` | Replaces an inherited mapping that has no `type`. |
| Lists | A list replaces the inherited list. |

</div>

```yaml
# base:   optimizer: {type: Adam, lr: 1e-3, betas: [0.9, 0.99]}
optimizer: {type: SGD, momentum: 0.9}
# result: optimizer: {type: SGD, momentum: 0.9}
```

## Command-line overrides

```bash
grasppanda print-config projects/example_project/configs/toy_train.yaml \
    --opts train.epochs=20 optimizer.lr=3e-4 data.train.batch_size=8
```

`--opts` takes `KEY=VALUE` pairs with dotted keys. A number in a key is a list index, as in
`hooks.0.interval=5`. Values are parsed as YAML: `true`, `null`, `1e-3` and `[1, 2]` have the
meaning they have in a file. Overrides pass the same validation as the file, and an override
of `type` follows the merge rule for a changed `type`.

## Validation

```bash
grasppanda print-config projects/example_project/configs/toy_train.yaml --check
```

```text
✓ projects/example_project/configs/toy_train.yaml is valid
  inherits    toy_detector.yaml, default_runtime.yaml, adam_10e.yaml
  components  evaluation.variants.centre.0: ToyCentreFilter · evaluation.evaluator: ToyEvaluator · optimizer: Adam · scheduler: ExponentialLR · model: ToyDetector · model.backbone: ToyBackbone · model.grouper: ToyGrouper · model.head: ToyHead · data.train.dataset: ToyScenes · data.val.dataset: ToyScenes · data.test.dataset: ToyScenes
  hash        be81c4b1301a
```

Validation runs before a dataset is opened or a module is built and reports all problems of
a config together. `train`, `test`, `infer` and `probe` run the same validation and exit with
status 2 for an invalid config.

<div class="gp-keys" markdown>

| Check | Scope |
|---|---|
| Schema | Top-level keys and the keys of the fixed sections |
| Component signature | The arguments of each `{type: X}` against the parameters of `X.__init__` |
| Contracts | What each component produces against what the next component requires |

</div>

??? example "Output for an unknown key and an unknown argument"

    ```text
    ✗ 2 config problems in projects/example_project/configs/toy_train.yaml

      runtim
        unknown top-level key 'runtim'. Did you mean 'runtime'? Valid keys: custom_imports, model, data, optimizer, scheduler, train, evaluation, hooks, runtime.
        set in: <command line>

      model.head.num_angles
        ToyHead has no parameter 'num_angles'. Did you mean 'num_angle'? Parameters: num_angle, num_depth, depth_step, max_width, width_weight, in_channels.
        set in: <command line>
    ```

## Config hash

The hash identifies the experiment and is stored in each checkpoint and result record.
`runtime.work_dir`, `runtime.run_id`, `runtime.resume`, `runtime.allow_config_mismatch` and
`runtime.gpu_memory_fraction` are not part of the hash. A run stores the config with all
defaults as `config.resolved.yaml`, which loads as a config with the same hash
([Run directory](train_test.md#run-directory)).

## Interpolation

`${path.to.value}` refers to another value of the config. References are resolved after
inheritance and overrides. `${config_name}` is the file name of the config without its
extension.

```yaml
runtime:
  work_dir: work_dirs/${config_name}/seed${runtime.seed}
```

## Modules outside the package

```yaml
custom_imports:
  - my_package.my_heads          # an importable module
  - ../my_components.py          # a file, relative to this config
```

`custom_imports` lists modules that are imported before validation. A `.py` path is loaded
as a standalone module and requires no installation
([Custom components](../advanced_guides/add_component.md)).

## Reference

### Top-level keys {#top-level-keys}

<div class="gp-keys" markdown>

| Key | Content |
|---|---|
| `_base_` | Files to inherit from |
| `custom_imports` | Modules imported before validation |
| `model` | The detector |
| `data` | `train`, `val`, `test`, each with `dataset`, `batch_size`, `num_workers`, `shuffle`, `drop_last` |
| `optimizer`, `scheduler` | Optimizer and learning-rate scheduler |
| `train` | `epochs`, `amp`, `accumulate`, `grad_clip`, `grad_clip_mode`, `ema`, `sync_bn`, `scheduler_unit` |
| `evaluation` | `interval`, `evaluator`, `variants`, `save_best`, `split`, `weights`, `num_workers` |
| `hooks` | Additional training hooks |
| `runtime` | `work_dir`, `run_id`, `device`, `gpu_memory_fraction`, `seed`, `deterministic`, `tf32`, `resume`, `allow_config_mismatch`, `load_from`, `allow_weight_mismatch`, `checkpoint`, `log`, `ops` |

</div>

[Training and evaluation](train_test.md#config-keys) describes each key.

### Options of `print-config`

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--opts KEY=VALUE ...` | Overrides config values |
| `--check` | Validates and prints a summary in place of the config |
| `--no-check` | Prints the merged config without validation |
| `--defaults` | Prints the config with all defaults, as `config.resolved.yaml` of a run |
| `--for COMMAND` | Also requires the sections that a command reads, for example `--for train` |
| `--list [REGISTRY]` | Lists the registered classes of one registry or of all registries |

</div>

### YAML parsing

- `lr: 1e-3` is read as a number.
- A duplicate key in a mapping is an error.
