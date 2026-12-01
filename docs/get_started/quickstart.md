# Configuration tour

A config is a YAML file that names the components of a run and their parameters.
`grasppanda print-config` validates a config and prints it. The examples use the config of the
[example project](https://github.com/Daeda1used/GraspPanda/tree/main/projects/example_project),
a toy detector that requires no dataset.

## Validation

```bash
grasppanda print-config projects/example_project/configs/toy_detector.yaml \
    --check
```

```text
✓ projects/example_project/configs/toy_detector.yaml is valid
  inherits    default_runtime.yaml, adam_10e.yaml
  components  optimizer: Adam · scheduler: ExponentialLR · model: ToyDetector · model.backbone: ToyBackbone · model.grouper: ToyGrouper · model.head: ToyHead
  hash        53bed832c67f
```

`--check` validates the config and prints the inherited files, the class of each component
and the config hash. The toy config inherits `_base_/default_runtime.yaml` and
`_base_/schedules/adam_10e.yaml`. The schedule file sets Adam with a learning rate of 1e-3
and 10 epochs.

## Resolved config

```bash
grasppanda print-config projects/example_project/configs/toy_detector.yaml \
    --defaults
```

`--defaults` prints the config after inheritance, overrides and interpolation, with each
default value of GraspPanda written out. A run stores this output as `config.resolved.yaml`
in its run directory, and the file loads as a config with the same hash. Arguments of
`torch.optim` classes that the config omits keep the defaults of the installed PyTorch
version.

??? example "Output"

    ```yaml
    train:
      amp: false
      accumulate: 1
      epochs: 10
      grad_clip: null
      grad_clip_mode: norm
      ema: null
      sync_bn: false
      scheduler_unit: epoch
    evaluation:
      interval: 1
      variants:
        raw: []
      evaluator: null
      save_best: null
      split: test
      weights: model
      num_workers: 0
    runtime:
      work_dir: work_dirs/toy_detector
      seed: 0
      deterministic: false
      checkpoint:
        interval: 1
        keep_last: 3
      log:
        interval: 50
        backends:
        - text
      run_id: null
      device: auto
      gpu_memory_fraction: null
      tf32: false
      resume: false
      allow_config_mismatch: false
      load_from: null
      allow_weight_mismatch: false
      ops: {}
    optimizer:
      type: Adam
      lr: 0.001
      weight_decay: 0.0
    scheduler:
      type: ExponentialLR
      gamma: 0.95
    custom_imports:
    - ../toy_components.py
    model:
      type: ToyDetector
      num_seeds: 64
      backbone:
        type: ToyBackbone
        out_channels: 64
        in_channels: 3
      grouper:
        type: ToyGrouper
        radius: 0.05
        nsample: 16
      head:
        type: ToyHead
        num_angle: 12
        num_depth: 4
        depth_step: 0.01
        max_width: 0.1
        width_weight: 10.0
    data: null
    hooks: []
    ```

## Error messages

A key that is not a parameter of its component is an error. The message names the closest
parameter.

```bash
grasppanda print-config projects/example_project/configs/toy_detector.yaml \
    --opts model.head.num_angles=6
```

```text
✗ 1 config problem in projects/example_project/configs/toy_detector.yaml

  model.head.num_angles
    ToyHead has no parameter 'num_angles'. Did you mean 'num_angle'? Parameters: num_angle, num_depth, depth_step, max_width, width_weight, in_channels.
    set in: <command line>
```

A component whose output does not match the input of the next stage is an error. The check
runs before a model is built.

```bash
grasppanda print-config projects/example_project/configs/toy_detector.yaml \
    --opts model.grouper.type=ToyDepthGrouper
```

```text
✗ 1 config problem in projects/example_project/configs/toy_detector.yaml

  model
    ToyDepthGrouper emits features with axes ('seed', 'depth', 'channel'), but ToyHead expects ('seed', 'channel'). Use a grouper and a head that agree; a depth axis is never added or squeezed implicitly.
    set in: projects/example_project/configs/toy_detector.yaml
```

Both commands exit with status 2.

## Options

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--check` | Validates the config and prints a summary |
| `--defaults` | Prints the config with each default value |
| `--opts KEY=VALUE ...` | Overrides config values |
| `--for COMMAND` | Also requires the sections of a command, for example `train` or `test` |
| `--list [REGISTRY]` | Lists the registered components of one registry or of all registries |

</div>

`train`, `test`, `demo`, `compose` and `probe` accept `--opts` with the same syntax.

## Python API

```python
import torch
from grasppanda.config import Config
from grasppanda.registry import DETECTORS
from grasppanda.structures import Observation, PointSet, SampleKey

config = Config.load("projects/example_project/configs/toy_detector.yaml")
model = DETECTORS.build(config["model"]).eval()
points = PointSet.from_dense(torch.rand(1, 2048, 3))
observation = Observation(keys=[SampleKey("demo", 0, "none", 0)], points=points)
grasps = model.predict(observation)[0]
print(len(grasps), grasps.to_graspnet_array().shape)   # 64 (64, 17)
```

`DETECTORS.build` builds the model of a config. The toy detector has random weights.

## Further pages

<div class="gp-keys" markdown>

| Page | Content |
|---|---|
| [Configuration](../user_guides/config.md) | Inheritance, merge rules, overrides and interpolation |
| [Custom components](../advanced_guides/add_component.md) | Registration of a class outside the package |
| [Registered classes](../components.md) | Classes that a config can name with `type` |

</div>
