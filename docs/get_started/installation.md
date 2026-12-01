# Installation

GraspPanda is installed from a clone of the repository.

## Requirements

<div class="gp-keys" markdown>

| Component | Requirement |
|---|---|
| Operating system | Linux |
| Python | 3.10 or later |
| PyTorch | 2.1 or later |
| GPU | Optional. A CUDA build of PyTorch uses the visible GPUs. |
| C++ compiler and `ninja` | Optional. Required for the [compiled operators](#compiled-operators). |

</div>

## Installation from source

```bash
conda create -n grasppanda python=3.12 -y
conda activate grasppanda
pip install torch --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/Daeda1used/GraspPanda.git
cd GraspPanda
pip install -e .
```

The index URL selects the CUDA version of the PyTorch build.
[pytorch.org](https://pytorch.org/get-started/locally/) lists the index of each CUDA version and
of the CPU build.

## Sparse convolution

GSNet, EconomicGrasp and FineGrasp require sparse convolution, which the `spconv-*` extras
install. GraspNet-baseline, Scale-Balanced-Grasp and HGGD require no extra.

```bash
python -c "import torch; print(torch.version.cuda)"    # 12.6 selects spconv-cu126
pip install -e ".[spconv-cu126]"
```

| CUDA version of the PyTorch build | Extra |
|---|---|
| 11.8 | `spconv-cu118` |
| 12.1 | `spconv-cu121` |
| 12.4 | `spconv-cu124` |
| 12.6 | `spconv-cu126` |
| `None`, a CPU build | `spconv-cpu` |

With `spconv-cpu`, sparse convolutions of CPU tensors run on one thread.

## Optional extras

| Extra | Installs | Required for |
|---|---|---|
| `spconv-cu118`, `spconv-cu121`, `spconv-cu124`, `spconv-cu126`, `spconv-cpu` | spconv | GSNet, EconomicGrasp, FineGrasp and the scene encoders with sparse convolution |
| `timm`, `transformers`, `torchvision` | Model libraries | Image encoders. The Uni3D scene encoder also requires `timm`. |
| `kornia` | Kornia | Losses of `kornia.losses` |
| `torch_geometric` | PyTorch Geometric | `PyGPointEncoder` and `PyGConvGroup` |
| `trimesh` | trimesh | `GripperMeshCollisionFilter` and `IcosphereViewStage` |
| `roma`, `healpix` | Geometry libraries | View stages with rotation mappings or a HEALPix lattice |
| `ocnn` | ocnn | OctFormer scene encoder |
| `mamba-ssm` | mamba-ssm, CUDA only | PointMamba scene encoder |
| `optim` | timm, pytorch_optimizer, schedulefree | Optimizers and schedules outside `torch.optim` |
| `fpsample`, `torch-cluster` | Sampling libraries | Seed samplers of these libraries |
| `vis` | Open3D | Interactive window of `grasppanda demo --show` |
| `tensorboard`, `wandb` | Logging clients | `runtime.log.backends` with `tensorboard` or `wandb` |
| `dev` | pytest, ruff, codespell, pre-commit, build | Tests and code checks |
| `docs` | MkDocs, Material for MkDocs, mkdocstrings | Build of the documentation |

One command installs several extras: `pip install -e ".[spconv-cu126,timm]"`. A component
with a missing extra stops with the `pip` command that installs it.

## Verification

```bash
grasppanda env
grasppanda train projects/example_project/configs/toy_train.yaml
```

`env` prints the versions of Python and PyTorch, the visible GPUs and the optional backends.
`train` trains a toy detector on synthetic scenes for 5 epochs on the CPU and requires no
dataset. The run directory `work_dirs/toy_train/<start time>/` holds the log, the checkpoints
and the result records.

## Compiled operators

Furthest point sampling, ball query, cylinder query and k-nearest neighbors have compiled CPU
and CUDA kernels. The kernels are built at first use and require a C++ compiler and `ninja`.
The CUDA kernels also require a CUDA toolkit of the major version of the PyTorch build.

Without these tools, the PyTorch implementation of each operator runs.
[Operators and backends](../advanced_guides/operators.md) describes the build and the cache.

## Further pages

<div class="gp-keys" markdown>

| Page | Content |
|---|---|
| [Quick start](index.md) | Commands for inference, training, evaluation and component replacement |
| [Inference with released weights](run_a_method.md) | Released weights of each library method |
| [Datasets](../user_guides/datasets.md) | Folder layout of GraspNet-1Billion and GraspClutter6D |

</div>
