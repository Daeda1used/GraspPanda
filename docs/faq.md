# FAQ

## Installation

### Which platforms are supported?

GraspPanda runs on Linux with Python 3.10 or later and PyTorch 2.1 or later. The test workflow
runs on Python 3.10 with PyTorch 2.1 and on Python 3.12 with the latest PyTorch 2 release.

### Is a GPU required?

No. The library methods and the unit tests run on a CPU, and `runtime.device: auto` selects a
CUDA GPU if one is visible.

### Which CUDA versions do the sparse-convolution builds cover?

The `spconv-*` extras cover PyTorch builds for CUDA 11.8, 12.1, 12.4 and 12.6 and CPU builds.
GSNet, EconomicGrasp and FineGrasp require one of them, and GraspNet-baseline,
Scale-Balanced-Grasp and HGGD require no extra
([Installation](get_started/installation.md#sparse-convolution)).

### Does sparse convolution run without a GPU?

Yes, with the `spconv-cpu` extra or with a CUDA build of spconv. With `spconv-cpu`, sparse
convolutions of CPU tensors run on one thread.

## Datasets

### Where does GraspPanda read a dataset from?

GraspNet-1Billion is read from `GRASPPANDA_GRASPNET1B_ROOT`, then from
`$GRASPPANDA_DATA/graspnet1b`, then from `./data/graspnet1b`. GraspClutter6D is read from
`GRASPPANDA_GRASPCLUTTER6D_ROOT`, then from `$GRASPPANDA_DATA/graspclutter6d`, then from
`./data/graspclutter6d`.

### Which folder layout does a dataset require?

Each dataset is read in the layout of its official download, and no file is written to the
dataset folder. [Datasets](user_guides/datasets.md) lists the folders, and
`grasppanda prepare graspnet1b --check` reports missing files.

### Where are the generated label assets stored?

`grasppanda prepare` writes them to the folder of `GRASPPANDA_CACHE`. The default is
`~/.cache/grasppanda`.

## Weights and licenses

### Does GraspPanda host weights?

No. Each method page links the released weights of its method and gives the command that
converts them to a GraspPanda checkpoint
([Inference with released weights](get_started/run_a_method.md)).

### Which license does GraspPanda have?

GraspPanda is released under the Apache License 2.0.
[THIRD_PARTY_NOTICES.md](https://github.com/Daeda1used/GraspPanda/blob/main/THIRD_PARTY_NOTICES.md)
gives the license of each adapted file and of each repository that a reproduction clones.

### Which licenses do the datasets and the released weights have?

GraspNet-1Billion is licensed under CC BY-NC-SA 4.0 and GraspClutter6D under CC BY-SA 4.0. Each
method page states the license of its released weights.

### Which gripper and coordinate frame do predicted grasps use?

The library predicts 6-DoF grasps of a parallel-jaw gripper in the camera frame.

## Results

### Which format do predicted grasps have?

`demo`, `test` and `infer` write `(G, 17)` float32 arrays in the layout of `graspnetAPI`. The
grasps are in the camera frame, in meters.

### Does the evaluator agree with `graspnetAPI`?

The GraspNet-1Billion evaluator returns the same result as `graspnetAPI` on 1,592 recorded
frames
([test](https://github.com/Daeda1used/GraspPanda/blob/main/tests/integration/test_eval_parity.py)).

### Which settings control the reproducibility of a run?

`runtime.seed` seeds Python, NumPy and PyTorch, and `runtime.deterministic: true` selects
deterministic kernels. `runtime.tf32` is `false` by default, so CUDA convolutions run in
float32 ([Training and evaluation](user_guides/train_test.md#reproducibility)).

## Troubleshooting

### Why is `num_workers` refused with a long `TMPDIR`?

Data-loader workers use Unix sockets in the temporary directory, and a socket path is limited
to 107 bytes on Linux. Set `TMPDIR` to a shorter path, for example `TMPDIR=/tmp`, or set
`data.train.num_workers=0`.

### Why does an override remove keys of a component?

An override of `type` replaces the node, and the keys of the former component are removed.
The command prints the removed keys ([Configuration](user_guides/config.md#merge-rules)).

### How is a bug reported?

Open an [issue](https://github.com/Daeda1used/GraspPanda/issues) with the output of
`grasppanda env`. For a config error, add the output of
`grasppanda print-config <config> --check`.
