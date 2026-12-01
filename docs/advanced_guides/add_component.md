# Custom components

A class outside the package becomes a component by registration: it subclasses the base
class of its slot, is registered and is named in a config. Scene encoders, stages, head
bundles, post-processors, transforms, hooks and evaluators are registered in this way.

## Prerequisites

GraspPanda is installed ([Installation](../get_started/installation.md)). The
[example project](https://github.com/Daeda1used/GraspPanda/tree/main/projects/example_project)
holds a complete example with a detector, a dataset and an evaluator.

## Registration

`my_components.py`:

```python
from grasppanda.models import Backbone
from grasppanda.registry import BACKBONES

@BACKBONES.register()
class MyBackbone(Backbone):
    """One sentence that states what the class is."""

    output = "dense"  # contract: one feature per input point

    def __init__(self, in_channels: int = 3, out_channels: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.out_channels = out_channels
```

<div class="gp-keys" markdown>

| Item | Rule |
|---|---|
| Base class | The base class of the slot (`Backbone`, `Grouper`, `HeadBundle`, …) selects the registry and the config slot |
| Annotations | Each constructor parameter is annotated. Config values are validated against the annotations. The annotation names are imported at runtime, outside `TYPE_CHECKING`. |
| `**kwargs` | Registration refuses a constructor with `**kwargs` |
| `status`, `source`, `extras` | Class attributes: verification status, the paper or library the class implements, and the optional dependencies |
| Docstring | `grasppanda components` and [Registered classes](../components.md) print the first sentence with `status`, `source` and `extras` |

</div>

## Config

```yaml
custom_imports: [../my_components.py]     # or an importable module name

model:
  backbone: {type: MyBackbone, depth: 6}
```

The lines belong in a config that inherits a method config
([Configuration](../user_guides/config.md#inheritance)).
[Components](../slots/index.md) lists the slots of each method.

## Validation and probe

```bash
grasppanda print-config my_config.yaml --check
grasppanda probe my_config.yaml
```

`print-config --check` prints `✓ my_config.yaml is valid` with the config hash. A key that the
class does not have is reported before a module is built, for example
`MyBackbone has no parameter 'depths'. Did you mean 'depth'?`. `probe` trains the config for
20 iterations on dataset frames and predicts
([Config composition](../user_guides/combinations.md#probe)).

## Nested components

A parameter that holds another component is annotated with `Cfg[Base]`. The annotation names
the registry of the slot, and the nested config is validated without construction.

```python
from grasppanda.models import Backbone, BaseGraspDetector, HeadBundle
from grasppanda.registry import BACKBONES, DETECTORS, HEADS, Cfg


@DETECTORS.register()
class MyDetector(BaseGraspDetector):
    def __init__(self, backbone: Cfg[Backbone], head: Cfg[HeadBundle]) -> None:
        super().__init__()
        self.backbone = BACKBONES.build(backbone)
        self.head = HEADS.build(head, in_channels=self.backbone.out_channels)
```

## Injected arguments

A parameter with the default `INJECTED` receives its value from the parent component.

```python
from grasppanda.registry import HEADS, INJECTED


@HEADS.register()
class MyHead(HeadBundle):
    in_axes = ("seed", "channel")

    def __init__(self, num_angle: int = 12, in_channels: int = INJECTED) -> None: ...
```

The config omits `in_channels`, and the parent passes it in `HEADS.build(...)`. A config
value that differs from the value of the parent is an error at construction.

## Contracts

A component declares its inputs and outputs as class attributes. The config check compares
the attributes of adjacent stages and refuses a mismatch with a message that names both
components.

<div class="gp-keys" markdown>

| Slot | Contract attributes |
|---|---|
| Scene encoder (`backbone`) | `output`, `output_channels(options)` |
| Proposal | `requires`, `seed_scores`, `needs_supervision` |
| View stage | `seed_scores`, `label_formats`, `needs_matched`, `applies_seed_weights` |
| Assigner | `label_format`, `optional_outputs`, `needs_supervision` |
| Grouper | `support`, `out_axes`, `required_seed_channels(options)` |
| Head bundle | `in_axes`, `label_format`, `score_kind`, `applies_seed_weights`, `needs_supervision`, `required_seed_scores(options)` |
| Image encoder | `in_channels`, `input_layout`, `out_channels`, `out_strides` |

</div>

The first six slots are the stages of the seed-based detectors. `stage_contract_problems` in
`grasppanda.models.detectors.seed_based` compares their attributes on the config and on the
built stages. The widths of an image encoder are not compared by the config check.
[Registered classes](../components.md) describes each attribute.

<div class="gp-keys" markdown>

| Attribute | Definition |
|---|---|
| `output_channels(options)` | The width that a scene encoder returns for its options. The default reads an integer `out_channels` option. `None` states that the width is known after construction, and the config check then builds the encoder once without weights. |
| `required_seed_channels(options)` | The width of the seed features that a grouper requires. `projected_variant` names the grouper that accepts each width. |
| `needs_supervision` | The fields of the training `Supervision` that a stage reads: `objects`, `objects.tolerance`, `point_labels.<name>`, `extras.<name>`, each with the option that enables the read or `None`. A detector outside the seed-based family declares it on the detector class. |
| `served_supervision(node)` | Method of a dataset reader that returns the fields a config serves. The config check refuses a training dataset that does not serve the fields the model reads. |
| `check_config(cls, node)` | Class method of a component with nested slots. Each message it yields is a config error at the node. |

</div>

```python
@classmethod
def check_config(cls, node):
    grouper = GROUPERS.get(node["grouper"]["type"])
    head = HEADS.get(node["head"]["type"])
    if grouper.out_axes != head.in_axes:
        yield f"{grouper.__name__} emits {grouper.out_axes}, but {head.__name__} expects {head.in_axes}."
```

`tests/unit/test_swap_matrix.py` compares `output_channels(options)` with the `out_channels`
of the built encoder. `tests/unit/test_supervision_contract.py` trains each valid set of
stages on a batch that holds the declared fields.

## Head bundles

A head bundle is one class with the prediction module, the target encoder, the loss and the
decoder. These parts share one grasp parameterization: angle and depth grids, width scale
and score definition. A head bundle is replaced as a whole.

## Hooks

A hook subclasses `grasppanda.engine.hooks.Hook`, is registered in `HOOKS` and is listed
under `hooks` of a config. The methods `before_run`, `before_epoch`, `before_step`,
`after_iter`, `after_epoch` and `after_run` receive the `TrainState`.

```python
from grasppanda.engine.hooks import Hook
from grasppanda.registry import HOOKS


@HOOKS.register()
class FreezeBackbone(Hook):
    def __init__(self, epochs: int = 1) -> None:
        self.epochs = epochs

    def before_epoch(self, state) -> None:  # state.epoch: index of the next epoch
        state.model.backbone.requires_grad_(state.epoch >= self.epochs)
```

`TrainState` holds the model, the optimizers, the schedulers, the epoch and iteration
counters, the outputs of the last iteration, the latest evaluation metrics and the run
directory.

## Optional dependencies

A component imports an optional dependency in its constructor with `require`. The package
then imports without the extra, and a missing extra stops with the `pip` command that
installs it.

```python
from grasppanda.utils.imports import require


class SparseThing(Backbone):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        spconv = require("spconv.pytorch", extra="spconv-cu118", purpose="SparseThing")
```

## Components of the package

A component inside the `grasppanda` package has three further requirements, which the unit
tests check:

- `source` is declared on the class. A subclass does not inherit it.
- A stage of the seed-based detectors has a configuration in `tests/unit/test_swap_matrix.py`.
- `python -m tools.make_component_docs` regenerates the component pages.

## Distribution

A project folder `projects/<name>/` holds components, configs and a README
([projects](https://github.com/Daeda1used/GraspPanda/blob/main/projects/README.md)). An
installed package with an entry point in the group `grasppanda.plugins` is imported
automatically.
