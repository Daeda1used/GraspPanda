# Projects

A project is a folder that uses GraspPanda as a package. It registers its components with the
public registries, loads them through `custom_imports`, and holds its configs, sweep files and
result records. A project requires no change to the library.

## Support levels

The first line of the README of a project states its support level.

| Level | Meaning |
|---|---|
| `example` | Teaching material. Its results are not grasp detection results. |
| `experimental` | Runs with the configs and the evaluator of the library. Not part of the model zoo. |
| `community` | Maintained by its contributor. Its results are stated by the contributor. |
| `verified` | Retrained and evaluated with GraspPanda on the complete test split. Candidate for a folder under `configs/`. |

## Projects

| Project | Level | Content |
|---|---|---|
| [`example_project/`](example_project/) | `example` | Toy detector on synthetic scenes: component registration, slot contracts, configs, training, evaluation and inference on the CPU. |
| [`encoder_comparison/`](encoder_comparison/) | `experimental` | GSNet with the scene encoders `sunet14`, `spunet`, `ptv3` and `litept` under two recipes, PTv3 under EconomicGrasp, the sparse U-Net under GraspNet-baseline. |
| [`finegrasp_ablation/`](finegrasp_ablation/) | `experimental` | The three changes of FineGrasp, alone and combined, under the recipe of EconomicGrasp. |
| [`hggd_labels/`](hggd_labels/) | `experimental` | HGGD retrained on per-view grasp labels of several suppression settings and on the released label files. |

`encoder_comparison`, `finegrasp_ablation` and `hggd_labels` hold sweep files and result records
and no code. Start a new project from [`example_project/`](example_project/).
