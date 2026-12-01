# Architecture

GraspPanda is a PyTorch package for 6-DoF grasp detection. A run is defined by one
config file, each component of the config is a registered class, and typed structures
carry data between datasets, models, post-processors and evaluators.

## Package layout

| Module | Content |
|---|---|
| `grasppanda.config` | Loading, merging and validation of configs, the config hash, run snapshots |
| `grasppanda.registry` | Registries, `Cfg[...]` slot annotations, `INJECTED` arguments, component building |
| `grasppanda.structures` | Data structures exchanged between components |
| `grasppanda.datasets` | Readers of GraspNet-1Billion and GraspClutter6D, split manifests, the derived-asset store |
| `grasppanda.transforms` | Image-space and point-space transforms of the data pipeline |
| `grasppanda.models` | Slot base classes, detectors and registered stages |
| `grasppanda.ops` | Geometric operators, operator backends and the sparse-convolution layers |
| `grasppanda._ops` | Sources and build of the compiled operator kernels |
| `grasppanda.engine` | Trainer, hooks, checkpoints, evaluation loop, run directory, distributed training |
| `grasppanda.evaluation` | Evaluators, protocols, prediction files and result records |
| `grasppanda.apis` | `GraspInferencer`, file readers and a synthetic example scene |
| `grasppanda.hub` | Metafiles of the model zoo, weight download with SHA-256 check |
| `grasppanda.combine` | `compose` and `probe`: configs from presets and short trainings on real frames |
| `grasppanda.presets`, `grasppanda.recipes` | YAML presets of model stages and of training recipes |
| `grasppanda.cli` | The `grasppanda` command |

| Folder | Content |
|---|---|
| `configs/` | Method configs, `_base_/` fragments, one `metafile.yaml` per method |
| `tools/` | Checkpoint conversion, result recording, benchmarks, documentation generators |
| `projects/` | Example and study projects that use the package from outside |
| `reproductions/` | Scripts that run official implementations at a pinned commit |
| `tests/` | Unit tests (CPU, no dataset) and integration tests (dataset or GPU) |

## Config system

A config is a YAML file with the top-level keys `_base_`, `custom_imports`, `model`,
`data`, `optimizer`, `scheduler`, `train`, `evaluation`, `hooks` and `runtime`. The set
of keys is closed. [Configuration](../user_guides/config.md) describes the format.

### Loading and merging

`Config.load(path, overrides, command=...)` resolves the path or the name of a shipped
config, loads the inheritance tree, applies overrides, resolves interpolations and
validates. `grasppanda.config.loader` implements the rules.

| Rule | Behavior |
|---|---|
| Depth | A config inherits from files that inherit from fragments. A third level is an error. |
| `_base_` entry | A path relative to the file, else the name of a shipped config |
| Sibling bases | Two bases that set the same value are an error |
| Mappings | Merged key by key |
| Changed `type` | Replaces the inherited node. The removed keys are reported. |
| `_delete_: true` | Replaces an inherited mapping without `type` |
| Lists | Replace the inherited list |
| Overrides | `KEY=VALUE` pairs with dotted keys, values parsed as YAML |
| Interpolation | `${path}` and `${config_name}`, resolved after merging and overrides |

`Config.source_of(path)` returns the file that set a value, or `<command line>` for an
override.

### Validation

`grasppanda.config.validate` runs three layers before a dataset is opened or a module is
built, and reports all problems of a config in one `ConfigError`.

| Layer | Check |
|---|---|
| Schema | Top-level keys and the keys of the fixed sections, against the dataclasses of `grasppanda.config.schema` |
| Signatures | The arguments of every `{type: X}` node against the parameters of `X.__init__` |
| Rules | Cross-field rules of `grasppanda.config.checker` and the `check_config` method of each detector |

Each refusal carries a kind from `REFUSAL_KINDS`.

| Kind | Meaning |
|---|---|
| `structural` | The components cannot work together with any options |
| `not-implemented` | The code that joins the two parts does not exist |
| `fixed-by-compose` | An adapter or an option lifts the refusal, and `grasppanda compose` inserts it |
| `not-a-combination` | A component lacks a required option, or two options disagree |
| `policy` | Refused until the config permits code from a model hub to run |

The cross-field rules compare sections with each other. Examples: the training dataset
serves every supervision field the model reads, `evaluation.save_best` names a declared
variant, a post-processor that reads `full_points` has a dataset section that keeps them,
and `train.amp` requires a detector with `amp_ready = True`.

### Config hash and snapshot

`Config.digest()` hashes the resolved config with the defaults of GraspPanda's schema
and components. `runtime.work_dir`, `runtime.run_id`, `runtime.resume`,
`runtime.allow_config_mismatch` and `runtime.gpu_memory_fraction` are excluded. Defaults
of library classes, such as PyTorch optimizers, are excluded. Checkpoints and result
records store the hash. `grasppanda.config.snapshot` writes the run snapshot:
`config.resolved.yaml`, the source files, `run.json`, `git.json`, `env.json`, a code
archive and uncommitted changes.

## Registry and builder

Each component class is registered in one flat `Registry` of `grasppanda.registry`.

| Registry | Base class | Package |
|---|---|---|
| `DETECTORS` | `BaseGraspDetector` | `grasppanda.models.detectors` |
| `BACKBONES` | `Backbone` | `grasppanda.models.backbones` |
| `IMAGE_ENCODERS` | `ImageEncoder` | `grasppanda.models.image_encoders` |
| `PROPOSALS` | `Proposal` | `grasppanda.models.proposals` |
| `SAMPLERS` | `Sampler` | `grasppanda.models.samplers` |
| `VIEWS` | `ViewStage` | `grasppanda.models.views` |
| `GROUPERS` | `Grouper` | `grasppanda.models.groupers` |
| `ASSIGNERS` | `Assigner` | `grasppanda.models.assigners` |
| `HEADS` | `HeadBundle` | `grasppanda.models.heads` |
| `LOSSES` | `Loss` | `grasppanda.models.losses` |
| `POSTPROCESSORS` | `PostProcessor` | `grasppanda.models.postprocessors` |
| `DATASETS` | `BaseDataset` | `grasppanda.datasets` |
| `TRANSFORMS` | `Transform` | `grasppanda.transforms` |
| `EVALUATORS` | `Evaluator` | `grasppanda.evaluation` |
| `HOOKS` | `Hook` | `grasppanda.engine.hooks` |
| `OPTIMIZERS` | `torch.optim.Optimizer` | `torch.optim` and `grasppanda.engine.optimizers` |
| `SCHEDULERS` | `LRScheduler` | `torch.optim.lr_scheduler` and `grasppanda.engine.schedulers` |

| Behavior | Definition |
|---|---|
| Registration | `@REGISTRY.register()` registers a class under its name. A duplicate name is an error. A class must subclass the base class of the registry. |
| Signatures | A registered class may not take `**kwargs`. Every config key is checked against the signature. |
| Lookup | The first lookup imports every module of the package of the registry and the entry points of the group `grasppanda.plugins` |
| Failed lookup | The error lists close names, the registry that holds the name if another one does, and import errors of the package |
| Slots | `backbone: Cfg[Backbone]` names the registry of a slot. A slot takes a config node or a built object. |
| Injection | `Registry.build(node, **injected)` fills parameters whose default is `INJECTED`. A node that sets an injected parameter to another value is an error. |
| Provided arguments | `params` and `model` of an optimizer and `optimizer` of a scheduler are supplied by the engine. `T_max` of a scheduler is filled when the config omits it. |

A detector builds its stages and injects what it knows: channel counts, the view
template and the gripper. `grasppanda components` lists every registered class with its
contract ([Registered classes](../components.md)).

## Data structures

| Structure | Content |
|---|---|
| `SampleKey` | Dataset, scene, camera and frame of one evaluation unit |
| `Observation` | Inputs of a batch at inference time: intrinsics, depth, color, points, point features, the full cloud, masks with provenance |
| `Supervision` | Training labels: dense labels per object, point labels, method-specific extras |
| `Batch` | An `Observation` and its optional `Supervision` |
| `PointSet`, `PointFeatures` | Points with batch offsets and an identity, and features bound to one point set |
| `SeedSet`, `ApproachSet`, `GroupFeatures` | Outputs of the proposal, view and grouper stages |
| `GraspGroup` | The grasps of one frame, the output of every detector |

Each structure checks its shapes when it is built and raises `ContractError`.
`Observation.gt_assisted()` lists inputs derived from ground truth, and result records
store the list. [Data contracts](../advanced_guides/data_flow.md) lists fields, shapes
and types.

## Datasets and transforms

A dataset returns a `Batch` of one frame, and `collate` merges frames. A scene dataset
applies its pipeline in three steps.

| Step | Content |
|---|---|
| `preprocess` | Image transforms (`ImageTransform`) that decide which pixels become points: back-projection, workspace crop. Their configuration forms the preprocessing fingerprint. |
| Label alignment | The cloud is formed, and point labels (`objectness`, `instance`, `graspness`) are attached to it |
| `transforms` | Point transforms (`PointTransform`): sampling, grasp-label selection, augmentation. They move points and labels together. |

Derived labels (graspness, tolerance, compact labels, per-view grasps, the label store)
live in an asset store below `$GRASPPANDA_CACHE`. The directory of an asset is a hash of
its generator, parameters, dataset inputs and preprocessing fingerprint. A reader with
another configuration looks for another directory, and a missing asset is an error.
`grasppanda prepare` builds the assets a config reads. Readers do not write into the
dataset tree. [Datasets](../user_guides/datasets.md) and
[Data loading](../advanced_guides/data_loading.md) describe the datasets and the label store.

## Detector families

Every detector subclasses `BaseGraspDetector`.

| Member | Definition |
|---|---|
| `loss(observation, supervision)` | Named scalars. Keys that start with `loss/` are summed, the other keys are logged. |
| `predict(observation)` | One `GraspGroup` per frame |
| `required_inputs` | Observation fields the detector reads |
| `needs_supervision` | Supervision fields the detector reads, compared with what the training dataset serves |
| `amp_ready` | Whether `loss` runs under `torch.autocast` |
| `check_config(node)` | Problems visible in the config node, run by the config check |
| `configure_optimizers(optimizer)` | Optional parameter groups or several optimizers |

Training and evaluation behavior follow `nn.Module.training`.

| Family | Detector types | Stages |
|---|---|---|
| Seed-based | `GraspNetBaseline`, `GSNet`, `ScaleBalancedGrasp`, `EconomicGrasp` (also used by FineGrasp) | backbone, proposal, view, assigner, grouper, head bundle |
| Image-to-region | `HGGD` | image encoder, heat-map proposal, region stage, local network, anchor head |

### Seed-based detectors

`SeedGraspDetector` in `grasppanda.models.detectors.seed_based` runs the stages in this
order.

| Step | Call | Training | Inference |
|---|---|---|---|
| 1 | `backbone(points, feats)` | Scene features | Scene features |
| 2 | `proposal(feats, observation)` | Seeds from the predicted scores | Seeds from the predicted scores |
| 3 | `view(seeds)` | One approach per seed | One approach per seed |
| 4 | `assigner(seeds, approach, supervision)` | Matched labels, crop centers and crop frames | Not run |
| 5 | `grouper(support, centres, rotation)` | Crops at the assigner's centers and frames | Crops at the seeds, template frame of the chosen view |
| 6 | `head(groups)` | Raw predictions and losses | Raw predictions, decoded to a `GraspGroup` |

The assigner is the only stage that reads `Supervision`. `predict` drops padded seeds,
and a frame can yield fewer grasps than seeds. `run_stages` returns every intermediate
result (`StageOutputs`) and accepts recorded seed and view indices.

| Method | Backbone | Proposal | View | Assigner | Grouper | Head |
|---|---|---|---|---|---|---|
| GraspNet-baseline | `PointNet2` | `SubsampledSeeds` | `ObjectnessViewStage` | `NearestLabelAssigner` | `DepthCylinderGroup` | `OperationHead` |
| GSNet | `SparseUNet14` | `GraspnessFPS` | `TemplateViewStage` | `NearestLabelAssigner` | `CylinderGroup` | `SWADHead` |
| Scale-Balanced-Grasp | `PointNet2Transformer` | `SubsampledSeeds` | `ObjectnessViewStage` | `ScaleBalancedAssigner` | `DepthCylinderGroup` | `OperationHead` |
| EconomicGrasp | `SparseUNet14` | `GraspnessFPS` | `TemplateViewStage` | `CompactLabelAssigner` | `CylinderInteractionGroup` | `EconomicHead` |
| FineGrasp | `SparseUNet14` | `GraspnessFPS` | `TemplateViewStage` | `CompactLabelAssigner` | `MultiScaleGroup` | `EconomicHead` |

### Stage contracts

Each slot base class in `grasppanda.models.base` declares class attributes that the
config check compares before a module is built.

| Base class | Interface | Contract attributes |
|---|---|---|
| `Backbone` | `forward(points, feats) -> PointFeatures` | `output` (`dense` or `subsampled`), `in_channels`, `out_channels` |
| `Proposal` | `forward(feats, observation) -> (SeedSet, scores)`, `loss(scores, supervision)` | `requires`, `seed_scores`, `loss_terms`, `needs_supervision` |
| `ViewStage` | `forward(seeds) -> (ApproachSet, SeedSet)`, `loss(approach, matched)`, `template` | `label_formats`, `needs_matched`, `seed_scores`, `applies_seed_weights`, `loss_terms` |
| `Assigner` | `__call__(seeds, approach, supervision) -> matched labels` | `label_format`, `optional_outputs`, `needs_supervision` |
| `Grouper` | `forward(support, centres, rotation) -> GroupFeatures` | `support` (`seeds` or `scene`), `out_axes`, `out_channels`, `uses_seed_features` |
| `HeadBundle` | `forward(groups)`, `loss(raw, matched)`, `decode(raw, seeds, approach) -> GraspGroup` | `in_axes`, `score_kind`, `label_format`, `needs_matched`, `loss_terms` |
| `Loss` | `forward(prediction, target, mask, weights)` | `accepts` (`class`, `unit`, `value`, `bins`), `prediction`, `applies_weights` |
| `PostProcessor` | `__call__(grasps, observation) -> GraspGroup` | `reads_full_points` |

`stage_contract_problems(**stages)` runs the contract rules on config nodes, classes or
built stages. The config check, the detector constructor, `grasppanda compose` and the
compatibility tables of the documentation use it.

| Rule | Compares |
|---|---|
| Encoder | Backbone `output` against proposal `requires` |
| Axes | Grouper `out_axes` against head `in_axes` |
| Label format | Assigner `label_format` against the view stage and the head bundle |
| Matched fields | Optional matched-label fields a stage reads against what the assigner returns |
| Seed scores | One stage per score, and every score the decoder reads is predicted |
| Seed width | Encoder width against the width a grouper fixes |
| Depth bins, angle bins | Grid sizes of grouper, view stage and head bundle |
| Shared score | One score definition for view stage and head bundle |
| Seed count | Seeds of a proposal that takes the encoder's points against the points the encoder returns |
| Option ranges | Option values a stage checks without being built |
| Loss terms | Kind of each loss term against the kinds a primitive loss accepts |

### Head bundles

A head bundle is one registered class that holds a prediction module, a target encoder,
a loss and a decoder. `HEADS` contains bundles only. Proposal and view stages own their
targets and losses in the same way.

The parts of a shipped bundle share one `AngleDepthCodec` (`grasppanda.models.heads.codec`).
The codec defines the angle and depth grids, the order of grid cells in the network
channels, the units of regressed values and the mapping to `GraspGroup`.

### Ownership of constants

Each constant has one owner. Other components receive it at build time or are compared
with it by the config check.

| Constant | Owner |
|---|---|
| Maximum width, finger height | `Gripper` of the detector |
| Approach views | `ViewTemplate` of the view stage |
| Label grid of the dataset (views, angles, depths) | `LabelGrid` of the label store |
| Angle and depth grid of the predictions | Codec of the head bundle |
| Seed count, graspness threshold | Proposal stage |
| Voxel size of the encoder | Sparse backbone |
| Cylinder radius and height range | Grouper |
| Points per frame | Sampling transform |
| Workspace margin | Workspace transform, part of the preprocessing fingerprint |
| Voxel size and thresholds of the collision filter | Collision post-processor |
| Evaluator constants | `Protocol` of the evaluator |

### HGGD

`HGGD` reads an RGB-D image. The image network predicts a heat-map and in-plane angles,
the heat-map stage turns its peaks into partial grasps (`PartialGraspSet`), the region
stage lifts each to a point region, the local network encodes the region, and the anchor
head decodes a `GraspGroup`. The image encoder is a registered slot (`IMAGE_ENCODERS`).
The other stages and their structures are private to the detector. Training targets are
built from per-view grasp labels.

## Training engine

`grasppanda.engine.commands.train(config)` starts a run and runs the `Trainer`.

| Module | Content |
|---|---|
| `run` | Run directory, snapshot, log, device |
| `builders` | Model, datasets, loaders with a reproducible order, hooks |
| `optim` | Optimizers, schedulers, gradient clipping, weight average, AMP scaler |
| `checkpoint` | Saving, resuming, weight loading with a key report |
| `evaluation` | Prediction and scoring of a split |
| `distributed` | Rank detection and collectives under `torchrun` |
| `seeding` | Seeds, random states, TF32 setting |

The loop of `Trainer.train` runs, per batch: move to the device, `model.loss`, sum of the
`loss/` terms, backward pass. After `train.accumulate` batches it clips the gradients,
steps the optimizers, updates the weight average and, with `train.scheduler_unit:
iteration`, steps the schedulers. A non-finite sum raises `NonFiniteLossError`.

Logging, checkpoints and evaluation are hooks. A hook defines any of `before_run`,
`before_epoch`, `before_step`, `after_iter`, `after_epoch` and `after_run`. Hooks run in
ascending `priority`: default 50, evaluation 70, checkpoint 80, loggers 90.

| Item | Behavior |
|---|---|
| Checkpoint | Model, optimizers, schedulers, scaler, weight average, random states of each process, epoch, iteration, the metric value of `best.pth`, config hash, package version. Read with `weights_only=True`. |
| Resume | Continues in the run directory when the config hash and the run location match, otherwise in a new run directory |
| Weight loading | `runtime.load_from` with a report of matched, missing and unexpected keys. A mismatch is an error unless `runtime.allow_weight_mismatch: true`. |
| Distributed training | `torchrun` starts one process per GPU. The main process writes files. |
| Run directory | `<runtime.work_dir>/<run id>/`. A new `train`, and each `test` and `infer`, refuses a directory that holds a run. |

[Training and evaluation](../user_guides/train_test.md) describes the commands and the
config keys.

## Evaluation

`grasppanda.engine.evaluation` predicts and scores a split. `grasppanda test`, `infer`
and the evaluation hook use it.

| Step | Behavior |
|---|---|
| `predict` | Runs `model.predict` over the split and writes the raw grasps to `<root>/raw/`. Each variant of `evaluation.variants` with a non-empty post-processing chain is applied per frame and written to `<root>/<variant>/`. |
| `score` | Passes each variant directory and every key of the split to the evaluator, and writes one `ResultRecord` per variant |

Prediction runs in full precision under its own seed. Under `torchrun`, each process
predicts a disjoint share of the frames, and the main process scores. An empty prediction
is scored. A frame without a prediction file is reported as missing, and a variant with
missing frames has no headline metric.

| Evaluator | Protocol | Constants |
|---|---|---|
| `GraspNet1BEvaluator` | `graspnet1b-sv-v1` | `graspnetAPI` 1.2.x: 256 frames per scene and camera, top 50 ranks, friction coefficients 0.2 to 1.2, NMS at 0.03 m and 30°, 10 grasps per object, table slab in the collision scene |
| `GraspClutter6DEvaluator` | `graspclutter6d-sv-v1` | `graspclutter6dAPI` at `ddb2ee7`: 13 frames per scene and camera, maximum width 0.14 m, grasps further than 0.05 m from every object dropped before NMS, no table, normalized closing axis |

A `Protocol` of `grasppanda.evaluation.graspnet1b.protocol` holds every constant of an
evaluator, and the order of operations is defined in `grasppanda.evaluation.graspnet1b.frame`.
`AP` is the mean of the precision tables of all scored frames. `AP0.8` and `AP0.4` are
the means of the columns for friction 0.8 and 0.4.

| Field of `ResultRecord` | Content |
|---|---|
| `variant`, `postprocessing`, `grasp_counts` | Variant, its chain with all parameters, grasps left after each step |
| `protocol`, `dataset`, `split`, `cameras` | Evaluation protocol and data |
| `requested`, `scored`, `missing` | Frames asked for, frames scored, frames without a prediction |
| `gt_assisted` | Inputs derived from ground truth |
| `config_hash`, `code`, `weights`, `seed` | Config hash, code version, weight file with SHA-256, seed |
| `metrics`, `per_scene`, `breakdown` | Metrics as fractions in `[0, 1]`, per-scene values, AP by scene and object |

### Equality with the official evaluator

The evaluators are implemented in `grasppanda.evaluation` and import no code of the
official tools. `tools/make_eval_fixtures.py` records the intermediate values of
`graspnetAPI` and `graspclutter6dAPI` per frame. For predictions without tied scores,
every stage is equal: selection after NMS, object assignment, grasps kept by the cuts,
collision and emptiness masks, friction scores and the `(50, 6)` precision table. A frame
with tied scores is counted and not compared. [Evaluator
verification](../user_guides/datasets.md#evaluator-parity) lists the recorded frames and
tests.

## Inference

| Entry point | Input | Output |
|---|---|---|
| `GraspInferencer(config, weights)` | Depth image with intrinsics, point cloud, or dataset frame | One `GraspGroup` in the camera frame |
| `grasppanda demo` | Depth image, point cloud, dataset frame or the synthetic example scene | The highest-scoring grasps, printed and drawn on the image |
| `grasppanda infer` | A `data` section or a folder | `(G, 17)` prediction files per variant |
| `grasppanda explore` | Selections in a browser page served on `127.0.0.1` | Compose check of a selection, predictions on the example scene or an uploaded depth image |

`GraspInferencer` builds the transforms of the test pipeline of the config
(`data.<evaluation.split>`) and applies `preprocess`, `transforms`, `model.predict` and,
on request, a post-processing chain of the config. A dataset frame goes through the
dataset reader and yields the grasps that `grasppanda test` writes for that frame.
Without `weights`, the inferencer takes `runtime.load_from`, then retrained weights of the
model zoo for the config. [Inference](../user_guides/inference.md) describes the inputs.

`grasppanda.hub` reads the metafiles of `configs/<method>/metafile.yaml`. A model entry
lists retrained weights (`source: grasppanda`), which load without conversion, or
released weights (`source: author`), which `tools/convert_checkpoint.py` converts.
`fetch` checks the SHA-256 of a downloaded file and reuses a cached copy with a matching
checksum.

## Extension points

| Extension | Base class or form | Registration |
|---|---|---|
| Detector | `BaseGraspDetector` | `DETECTORS` |
| Stage of the seed-based skeleton | `Backbone`, `Proposal`, `ViewStage`, `Assigner`, `Grouper`, `HeadBundle` | The registry of the slot |
| Seed sampler | `Sampler` | `SAMPLERS` |
| Image encoder | `ImageEncoder` | `IMAGE_ENCODERS` |
| Primitive loss | `Loss` | `LOSSES` |
| Post-processor | `PostProcessor` | `POSTPROCESSORS` |
| Dataset | `BaseDataset` | `DATASETS` |
| Transform | `ImageTransform`, `PointTransform` | `TRANSFORMS` |
| Evaluator | `Evaluator` with a `Protocol` | `EVALUATORS` |
| Hook | `Hook` | `HOOKS` |
| Optimizer, scheduler | `torch.optim` classes | `OPTIMIZERS`, `SCHEDULERS` |
| Config rule | Function decorated with `@rule` | `grasppanda.config.checker` |
| Stage or recipe preset | YAML file | `grasppanda/presets/<slot>/`, `grasppanda/recipes/<slot>/` |
| Operator kernel | Kernel and self-check | `grasppanda/_ops/src/`, `grasppanda/ops/backends.py` |
| Sparse-convolution backend | Module with the names of `grasppanda.ops.sparse` | `BACKENDS` of `grasppanda.ops.sparse` |

A module outside the package is loaded with `custom_imports` in a config or with an
entry point of the group `grasppanda.plugins`. [Custom
components](../advanced_guides/add_component.md) describes registration, injected
arguments, contracts and hooks.
