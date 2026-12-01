# Training and evaluation

`grasppanda train` trains a method from its config. `grasppanda test` evaluates a checkpoint
and writes one result record per post-processing variant. `grasppanda infer` writes
predictions without evaluation.

## Prerequisites

<div class="gp-keys" markdown>

| Requirement | Detail |
|---|---|
| Dataset | GraspNet-1Billion with the label assets of the method ([Datasets](datasets.md)) |
| Extra | `spconv-*` for GSNet, EconomicGrasp and FineGrasp ([Installation](../get_started/installation.md#sparse-convolution)) |
| Device | `runtime.device: auto` selects a CUDA GPU if one is visible, otherwise the CPU |

</div>

The [example project](#example-project) requires no dataset and no GPU.

## Training

=== "GraspNet-baseline"

    ```bash
    grasppanda train graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
        --opts runtime.run_id=run1
    ```

=== "GSNet"

    ```bash
    grasppanda train gsnet/gsnet_sunet14_g1b-realsense_10e \
        --opts runtime.run_id=run1
    ```

=== "Scale-Balanced-Grasp"

    ```bash
    grasppanda train scale_balanced_grasp/sbg_pointnet2-transformer_g1b-realsense_18e \
        --opts runtime.run_id=run1
    ```

=== "EconomicGrasp"

    ```bash
    grasppanda train economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
        --opts runtime.run_id=run1
    ```

=== "FineGrasp"

    ```bash
    grasppanda train finegrasp/finegrasp_sunet14_g1b-realsense_10e \
        --opts runtime.run_id=run1
    ```

=== "HGGD"

    ```bash
    grasppanda train hggd/hggd_r34w8_g1b-realsense_15e \
        --opts runtime.run_id=run1
    ```

The run directory is `work_dirs/<config name>/<run id>/`. Without `runtime.run_id`, the run
id is the start time. The suffix of a config name gives the number of epochs, for example
`_18e` for 18 epochs.

After each epoch, `train` evaluates on ten scenes of the training split (`val_dev`, every
16th frame) and writes `checkpoints/epoch_NNNN.pth`. The three latest checkpoints are kept.

A run that stops before its first checkpoint keeps its directory. A new `train` with the
same `runtime.run_id` is refused, and `--resume` finds no checkpoint. Delete
`work_dirs/<config name>/<run id>` or set another `runtime.run_id` before the next attempt.

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--opts KEY=VALUE ...` | Overrides config values, for example `train.epochs=20` |
| `--work-dir DIR` | Sets `runtime.work_dir` |
| `--resume [CHECKPOINT]` | Sets `runtime.resume`: the latest checkpoint of the run directory, or a file |

</div>

The options are stored with the run as config overrides.

## Evaluation

```bash
grasppanda test <method config> \
    --weights work_dirs/<config name>/run1/checkpoints/epoch_NNNN.pth
```

`test` evaluates on test seen, test similar and test novel, once per post-processing variant
of `evaluation.variants`. The shipped configs define the variants `raw` and `cd`, without and
with the collision filter.

`test` writes one result record per variant to
`work_dirs/<config name>/<start time>-test/results/<variant>.json`. With `runtime.run_id`,
the records are in `work_dirs/<config name>/<run id>/results/`. `test` creates its own run
directory and refuses a directory that holds a run. The evaluation after a training epoch
writes `results/epoch_NNNN/<variant>.json` to the run directory of the training.

`evaluation.num_workers` sets the number of evaluator processes. The default is `0`, and
the evaluator then processes one scene after another in the process of the command. With
`--opts evaluation.num_workers=8`, each scene is evaluated in its own process, 8 at a time.

<div class="gp-keys" markdown>

| Option | Effect |
|---|---|
| `--weights PATH` | Sets `runtime.load_from` |
| `--split {train,val,test}` | Sets `evaluation.split`, the `data` section to evaluate. The default is `test`. |
| `--work-dir DIR` | Sets `runtime.work_dir` |
| `--post STEP ...` | Adds the variant `post` with this chain of post-processing steps, for example `collision nms top-k=50` |
| `--opts KEY=VALUE ...` | Overrides config values, for example `data.test.dataset.split=test_seen` |

</div>

`evaluation.weights=ema` evaluates the averaged weights of a run trained with `train.ema`.
Released weights are evaluated with the same command after conversion
([Inference with released weights](../get_started/run_a_method.md)).
[Result analysis](analysis.md) describes the report of `grasppanda analyze` for a result
record.

## Resuming a run

```bash
grasppanda train <method config> --opts runtime.run_id=run1 --resume
grasppanda train <method config> --resume path/to/epoch_0004.pth
```

The first command resumes from the latest checkpoint of the run, the second from a file.

<div class="gp-keys" markdown>

| Case | Behavior |
|---|---|
| Same config hash, and `runtime.work_dir` and `runtime.run_id` name the run of the checkpoint | The run continues in its directory. The snapshot of the new invocation is stored in `resumes/<time>/`. |
| Another `--work-dir` or `runtime.run_id`, or a checkpoint file outside a run directory | A new run directory is created below `runtime.work_dir`. Its `run.json` records `resumed_from`. |
| Another config hash | The command stops with a `ResumeError`. With `runtime.allow_config_mismatch=true`, the run continues in a new run directory. |

</div>

`train.epochs` is part of the config hash. Training for more epochs than the config of the
checkpoint requires `runtime.allow_config_mismatch=true`.

## Weight loading

`runtime.load_from` loads model weights without optimizer state, for `test` and `infer`
(`--weights`) and as the initialization of a training. The command prints the matched,
missing and unexpected keys. A difference is an error unless
`runtime.allow_weight_mismatch: true`.

Accepted files are a GraspPanda checkpoint, a state dict, and a mapping with a `state_dict`
or `model_state_dict` entry. A `module.` prefix on all keys is removed. Files are read with
`weights_only=True`. `tools/convert_checkpoint.py` converts the released weights of the
methods ([Inference with released weights](../get_started/run_a_method.md)).

## Multi-GPU training

```bash
torchrun --nproc_per_node=4 -m grasppanda.cli.main train <method config>
torchrun --nproc_per_node=4 -m grasppanda.cli.main test <method config> --weights <checkpoint>
```

`torchrun` starts one process per GPU. The config has no setting for distributed training.

<div class="gp-keys" markdown>

| Item | Behavior |
|---|---|
| Seeds | Each process builds the model from `runtime.seed` and then draws random numbers from `runtime.seed + rank` |
| Training data | One shuffle of the training set is divided among the processes. `batch_size` is per process. |
| Batch normalization | `train.sync_bn: true` converts batch normalization to its synchronized form. It requires CUDA. |
| Evaluation | Each process predicts a disjoint share of the frames. The main process merges the predictions and evaluates. |
| Files | The main process writes the files and the log. A checkpoint stores the random state of each process. |
| `DistributedDataParallel` | Runs with its default arguments. `find_unused_parameters` is not configurable. |

</div>

`train.accumulate` keeps the effective batch size of a config on fewer GPUs. Eight processes with
batch size 4 correspond to 4 processes with `train.accumulate=2` and to one process with
`train.accumulate=8`. `runtime.gpu_memory_fraction=0.45` limits a process to a share of the
GPU memory, which allows two runs on one GPU.

## Parallel runs

`grasppanda sweep` expands a sweep file into runs, trains and evaluates each run, and writes
a summary table.

```yaml
# encoders.yaml
base: gsnet/gsnet_sunet14_g1b-realsense_10e
seeds: [0, 1, 2]
axes:
  backbone:
    sunet14: []
    ptv3: ["model.backbone={type: PTv3}"]
```

```bash
grasppanda sweep encoders.yaml --dry-run
grasppanda sweep encoders.yaml --gpus 0,1,2,3
```

<div class="gp-keys" markdown>

| Item | Behavior |
|---|---|
| Cells | Each combination of axis values and seed is one config. The configs are validated before the first run starts. |
| `--dry-run` | Validates and prints the plan |
| Without `--gpus` | The runs follow each other in one process |
| `--gpus 0,1,2,3` | Each run is a process with one GPU, one run per named GPU at a time. A GPU named twice takes two runs. |
| `--cell ptv3/seed0` | Runs one cell, for a job scheduler |
| `base` with several configs | `base: {a: <config>, b: <config>}` adds the axis `config` |
| Run | Trains and, if the config has a `data.test` section, evaluates the last checkpoint |
| Output | `work_dirs/<sweep>/<variant>/seed<k>/` per run with its console output in `sweep_cell.log`, and `work_dirs/<sweep>/summary_test.md` and `.csv` with mean and spread over the seeds |
| Repeated invocation | Finished runs are skipped and failed runs start again. A failed run does not stop the other runs. |

</div>

`overrides` in the sweep file and `--opts` on the command line apply to each cell. The
[FineGrasp ablation](https://github.com/Daeda1used/GraspPanda/tree/main/projects/finegrasp_ablation)
is a sweep file with several axes.

## Run directory {#run-directory}

Each invocation of `train`, `test` and `infer` has the run directory
`<runtime.work_dir>/<run id>/`. The run id is `runtime.run_id` or the start time, with the
suffix `-test` or `-infer` for these commands.

<div class="gp-keys" markdown>

| File | Content |
|---|---|
| `config.resolved.yaml` | Config with all defaults. It loads as a config with the same hash. |
| `config.sources/` | The files the config was merged from, and `overrides.txt` |
| `run.json`, `git.json`, `env.json` | Run id and command, code version, environment |
| `code.tar.gz`, `diff.patch` | Code archive and uncommitted changes |
| `log.txt` | Log of the run |
| `checkpoints/` | `epoch_NNNN.pth`, and `best.pth` with `evaluation.save_best` |
| `predictions/<variant>/` | Predicted grasps of each frame as `(G, 17)` arrays, for example `scene_0100/realsense/0000.npy` |
| `results/` | `<variant>.json` of `test`, `epoch_NNNN/<variant>.json` of a training |
| `resumes/<time>/` | Snapshot of each invocation that resumed the run |

</div>

A new `train`, and each `test` and `infer`, refuses to write to a directory that holds a run.

## Prediction without evaluation

```bash
grasppanda infer <method config> --weights <checkpoint> --input test --output <dir>
```

`infer` writes the predictions of each variant to `<dir>/predictions/<variant>/` as
`(G, 17)` arrays and requires no evaluator. `--output` sets the run directory. `--input` is
a `data` section (`train`, `val`, `test`) or a folder, which is passed to the dataset reader
of that section as `root`.

The shipped readers read the folder layout of their dataset. For depth images of another
camera, use `grasppanda demo` or `GraspInferencer`
([Inference](inference.md#your-own-camera)).

## Example project

The [example project](https://github.com/Daeda1used/GraspPanda/tree/main/projects/example_project)
trains a toy detector on synthetic scenes on the CPU with the commands of a method.

```bash
CFG=projects/example_project/configs/toy_train.yaml
grasppanda train $CFG --opts runtime.run_id=demo
grasppanda test  $CFG --weights work_dirs/toy_train/demo/checkpoints/best.pth
```

??? example "Output of `train`"

    ```text
      train
      config      projects/example_project/configs/toy_train.yaml  (hash be81c4b1301a)
      run         work_dirs/toy_train/demo
      device      cpu · 1 process · seed 0 · deterministic off
      model       ToyDetector · 7,601 parameters (7,601 trainable)
      data        32 frames · 8 batches of 4 per epoch
      schedule    5 epochs · Adam(lr=0.005, weight_decay=0.0) · ExponentialLR(gamma=0.95) per epoch
      evaluation  data.val every 1 epoch(s) · variants raw, centre · best by raw/AP
      hooks       EvaluationHook, CheckpointHook, TextLoggerHook
    epoch 1/5  iter 4/8  loss 3.9746  loss/score 3.8631  loss/width 0.1115  cell_accuracy 0.0410  lr 5.000e-03  data 0.001s  iter 0.012s  eta 0:00:00
    ...
    evaluation after epoch 1 (8 frames, 0.1 s)
    protocol toy-synthetic-v0 · dataset toy · split val · cameras toy · ground-truth-assisted inputs: none
    variant  frames  AP     AP_tight
    ───────  ──────  ─────  ────────
    raw      8/8     1.31   0.68
    centre   8/8     15.46  7.75
    best checkpoint: raw/AP = 1.3054 at epoch 1
    ```

## Python API

```python
from grasppanda.config import Config
from grasppanda.engine import commands

config = Config.load(
    "projects/example_project/configs/toy_train.yaml", ["train.epochs=2"], command="train"
)
state = commands.train(config)  # state.run.dir, state.model, state.best
```

`commands.test(config)` returns an `Evaluation` with `records`, `metrics` and `partial`.
`commands.infer(config)` returns a `Dump` with `root`, `keys` and `gt_assisted`.

## Reference

### Config keys {#config-keys}

| Key | Meaning |
|---|---|
| `data.train`, `data.val`, `data.test` | `dataset`, `batch_size`, `num_workers`, `shuffle`, `drop_last`. `batch_size` is per process. Training shuffles unless `shuffle: false`. Prediction does not shuffle. |
| `optimizer`, `scheduler` | A `torch.optim` optimizer and scheduler as `{type: ..., ...}` |
| `train.epochs` | Number of epochs |
| `train.amp` | Mixed precision in the training forward pass. The config check accepts it for a detector class with `amp_ready = True`. The shipped detectors do not set it. |
| `train.accumulate` | Number of batches whose gradients are summed before one optimizer step |
| `train.grad_clip`, `train.grad_clip_mode` | Limit, and `norm` for the global L2 norm or `value` for an element-wise clamp |
| `train.ema` | Decay of the moving average of the weights. `null` disables it. |
| `train.sync_bn` | Synchronized batch normalization across processes |
| `train.scheduler_unit` | `epoch` (default) or `iteration`: the interval of scheduler steps |
| `evaluation.interval` | Evaluation on `data.val` every N epochs and after the last epoch. `0` disables it. |
| `evaluation.evaluator` | The evaluator |
| `evaluation.variants` | Named post-processing chains, each evaluated separately. A variant with an empty chain holds the predictions of the model. |
| `evaluation.save_best` | `<variant>/<metric>` that selects `best.pth`. Higher values are better. |
| `evaluation.split` | The `data` section that `test` and `infer` read. The default is `test`. |
| `evaluation.weights` | `model` or `ema` |
| `evaluation.num_workers` | Number of evaluator processes. The default is `0`. |
| `runtime.work_dir`, `runtime.run_id` | Location of the run directory |
| `runtime.device` | `auto`, `cpu`, `cuda`, `cuda:N` |
| `runtime.gpu_memory_fraction` | Share of the GPU memory that the process may allocate. `null` sets no limit. |
| `runtime.seed`, `runtime.deterministic`, `runtime.tf32` | [Reproducibility](#reproducibility) |
| `runtime.resume`, `runtime.allow_config_mismatch` | [Resuming a run](#resuming-a-run) |
| `runtime.load_from`, `runtime.allow_weight_mismatch` | [Weight loading](#weight-loading) |
| `runtime.checkpoint` | `interval` and `keep_last`. The defaults are 1 and 3. |
| `runtime.log` | `interval` and `backends`: `text`, `tensorboard`, `wandb` |
| `hooks` | Additional [hooks](#hooks) |

### Training loop

- `model.loss(observation, supervision)` returns a mapping. Entries with a key that starts
  with `loss/` are summed. The other entries are logged as metrics.
- A non-finite sum stops the run with a `NonFiniteLossError` that names the term, the
  iteration and the frames of the batch.
- The sum divided by `train.accumulate` is back-propagated. After `train.accumulate` batches
  and after the last batch of an epoch, the gradients are clipped, the optimizer steps and
  the weight average is updated.
- `OneCycleLR`, `CosineAnnealingLR` and `PolynomialLR` receive the number of scheduler steps
  of the run if the config omits `total_steps`, `T_max` or `total_iters`.
- `ReduceLROnPlateau` and schedulers that take functions or other schedulers are rejected.
- A detector with a `configure_optimizers(self, optimizer)` method returns parameter groups
  for one optimizer, or a mapping from names to parameters for several optimizers.

### Hooks

`train` adds a logger for each entry of `runtime.log.backends`, the evaluation hook and the
checkpoint hook. A hook listed under `hooks` replaces the default hook of the same class.

```yaml
hooks:
  - {type: BNMomentumHook, initial: 0.5, decay: 0.5, step: 2, minimum: 0.001}
  - {type: StageTimerHook, sync: true}
```

| Hook | Function |
|---|---|
| `TextLoggerHook` | Writes one line every `runtime.log.interval` iterations to the console and `log.txt`: loss terms, metrics, learning rate, data and iteration time, peak GPU memory, remaining time |
| `TensorBoardLoggerHook`, `WandbLoggerHook` | Write the same values to `<run>/tensorboard` or to Weights & Biases. They require the extra `tensorboard` or `wandb`. |
| `EvaluationHook` | Evaluates on `data.val` |
| `CheckpointHook` | Writes `epoch_NNNN.pth` every `interval` epochs and after the last epoch, keeps the latest `keep_last` files, and writes `best.pth` by `evaluation.save_best` |
| `BNMomentumHook` | Sets the momentum of each batch-normalization layer to `max(initial * decay ** (epoch // step), minimum)` before each epoch |
| `StageTimerHook` | Logs the forward time of each stage of the detector as `forward.<stage>`. `sync: true` waits for the GPU around each stage. |

Hooks run in the order of their `priority`: 50 by default, evaluation 70, checkpoint 80,
loggers 90. [Custom components](../advanced_guides/add_component.md#hooks) describes the
registration of a hook.

### Checkpoints

A checkpoint holds the model, the optimizers, the schedulers, the gradient scaler, the
weight average, the random state of each process, epoch, iteration, best metric, config
hash and package version. It is written to a temporary file and renamed. It holds tensors
and plain values and is read with `weights_only=True`.

### Result records

| Field | Content |
|---|---|
| `protocol`, `dataset`, `split`, `cameras` | Evaluation protocol and data |
| `requested`, `scored`, `coverage`, `missing` | Frames of the split, frames with a result, their ratio, and the keys without a prediction |
| `postprocessing` | The chain of the variant with its parameters |
| `gt_assisted` | Inference inputs derived from ground truth, for example `workspace` |
| `evaluator` | Class, config and reported information of the evaluator |
| `config_hash`, `code`, `seed` | Config hash, code version, seed |
| `weights` | Path, SHA-256, `model` or `ema`, epoch, config hash of the training |
| `metrics`, `per_scene` | Metrics as fractions in `[0, 1]`, and the mean precision of each scene |
| `partial`, `partial_metrics` | A record with unscored frames has `partial: true`, `metrics: null` and its aggregates in `partial_metrics` |

A frame without a prediction file is reported as missing. An empty prediction is a valid
result. A partial variant reports no `<variant>/<metric>` and does not select `best.pth`.

### Reproducibility

| Setting | Behavior |
|---|---|
| `runtime.seed` | Seeds Python, NumPy and PyTorch. The order of an epoch depends on the seed and the epoch. The seeds of data-loader workers depend on seed, rank and epoch. |
| Prediction | Runs with the seed `runtime.seed + rank` and restores the random state afterwards. The same weights give the same predictions in the evaluation of a training and in `test` with the same seed, batch size and number of processes. |
| `runtime.deterministic: true` | Selects deterministic kernels where PyTorch provides them and warns elsewhere. The sparse convolutions of GSNet, EconomicGrasp and FineGrasp have no deterministic implementation. |
| `runtime.tf32: false` (default) | CUDA convolutions and matrix products compute in float32 |
| `runtime.tf32: true` | CUDA convolutions and matrix products round to TF32. Results then depend on the GPU model and the cuDNN version. Sparse convolutions are not affected. |

`runtime.tf32` is part of the config hash, and `env.json` of a run records the precision.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | The command completed |
| 1 | The run failed. The reason is printed to stderr. |
| 2 | The config is invalid. No run was started. |
