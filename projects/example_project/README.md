# Example project

Support level: `example`.

A template for a method outside the library. The project registers a toy detector, a dataset of
synthetic scenes and an evaluator, and runs training, evaluation and inference on the CPU with the
commands of a shipped method. The labels of a scene are functions of its point coordinates.

## Usage

Run the commands from the root of the repository, or from the parent folder of a copy of this
folder.

### Config check

```bash
grasppanda print-config projects/example_project/configs/toy_detector.yaml --check
grasppanda print-config projects/example_project/configs/toy_train.yaml --for train --check
```

An unknown key is an error with a suggestion. A component whose slot contract does not match the
next stage is rejected before a model is built:

```bash
grasppanda print-config projects/example_project/configs/toy_detector.yaml --opts model.head.num_angles=6
grasppanda print-config projects/example_project/configs/toy_detector.yaml --opts model.grouper.type=ToyDepthGrouper
```

### Training, evaluation and inference

```bash
CFG=projects/example_project/configs/toy_train.yaml

grasppanda train $CFG --opts runtime.run_id=demo
grasppanda test  $CFG --weights work_dirs/toy_train/demo/checkpoints/best.pth
grasppanda infer $CFG --weights work_dirs/toy_train/demo/checkpoints/best.pth --input val --output out/toy_val
```

### Python API

```python
import torch
from grasppanda.config import Config
from grasppanda.registry import DETECTORS
from grasppanda.structures import Observation, PointSet, SampleKey

config = Config.load("projects/example_project/configs/toy_detector.yaml")
model = DETECTORS.build(config["model"]).eval()
observation = Observation(
    keys=[SampleKey("demo", 0, "none", 0)],
    points=PointSet.from_dense(torch.rand(1, 2048, 3)),
)
grasps = model.predict(observation)[0]  # GraspGroup with 64 grasps
```

## Files

| File | Content |
|---|---|
| `toy_components.py` | Registered components with slot contracts (`output`, `out_axes`, `in_axes`), injected arguments (`INJECTED`), a config check that compares the contracts before a model is built, a `loss` that returns `loss/*` terms and a metric, and a post-processor. |
| `toy_data.py` | A dataset addressed by `SampleKey` whose labels reach the model through `Supervision` only, and an evaluator that reads the saved predictions and returns per-frame precision tables. |
| `configs/toy_detector.yaml` | The model. Inherits shipped base configs by name (`_base_/default_runtime.yaml`, resolved from any directory and from an installed wheel) and loads the project code with `custom_imports`. |
| `configs/toy_train.yaml` | Data sections, evaluator, post-processing variants and the metric that selects `best.pth`. |

## Notes

- `train` evaluates on the validation scenes after each epoch and keeps `best.pth` by `raw/AP`.
- `test` writes one result record per variant of `evaluation.variants`: `raw` is the output of
  the model, `centre` the output after `ToyCentreFilter`.
- The toy evaluator counts a missing grasp among the top ten as a failure. The grasps that
  `ToyCentreFilter` removes lower the AP of `centre`.
- The AP of the toy detector is not a grasp detection result.
- [Training and evaluation](../../docs/user_guides/train_test.md) describes the commands.
