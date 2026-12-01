# Configs

```
configs/
├── _base_/              base files: datasets/, models/, schedules/, default_runtime.yaml
├── <method>/            one folder per library method
│   ├── README.md        results, weights, usage, notes
│   ├── metafile.yaml    weights and results of each config, reported and measured
│   ├── *.yaml           runnable configs
│   ├── records/         result records of the measured values of the metafile
│   ├── repeats/         result records of repeated trainings of a config
│   ├── variants/        result records of the weights of a config with one option changed
│   └── diagnostics/     records of tools/train_fit.py, tools/hggd_label_fit.py, tools/hggd_label_compare.py
└── experimental/        configs with one component replaced, written by grasppanda compose
```

## Methods

| Method | Venue | Folder |
|---|---|---|
| GraspNet-baseline | CVPR 2020 | [`graspnet_baseline`](graspnet_baseline/) |
| GSNet | ICCV 2021 | [`gsnet`](gsnet/) |
| Scale-Balanced-Grasp | CoRL 2022 | [`scale_balanced_grasp`](scale_balanced_grasp/) |
| EconomicGrasp | ECCV 2024 | [`economicgrasp`](economicgrasp/) |
| FineGrasp | arXiv 2025 | [`finegrasp`](finegrasp/) |
| HGGD | RA-L 2023 | [`hggd`](hggd/) |

The [model zoo](../docs/model_zoo.md) lists the results of all methods. The retrained weights
are not released. Each method folder links the released weights of the official implementation
and gives the conversion command.

## Config names

Runnable configs are named `<method>_<backbone>_<dataset>-<camera>_<schedule>.yaml`. A command
takes a config by its path under `configs/` without the extension:

```bash
grasppanda print-config gsnet/gsnet_sunet14_g1b-realsense_10e
```

| Part | Example | Meaning |
|---|---|---|
| Dataset | `g1b`, `gc6d` | GraspNet-1Billion, GraspClutter6D |
| Camera | `realsense`, `kinect`, `d435` | Camera of the frames |
| Transfer | `g1b-realsense-to-gc6d-d435` | Trained on GraspNet-1Billion RealSense, evaluated on GraspClutter6D RealSense D435 |
| Schedule | `10e` | Number of training epochs |

[Configuration](../docs/user_guides/config.md) describes inheritance with `_base_`, overrides
and the config check.

## Results

A measured value in a metafile names its result record under `records/`.
`python -m tools.record_result` checks a `grasppanda test` run of the complete test split, copies
its records to that folder and prints the rows for the metafile
([Recording a result](../docs/model_zoo.md#recording-a-result)).
