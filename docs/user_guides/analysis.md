# Result analysis

`grasppanda analyze` reads the result records of an evaluation. It reports precision per
friction threshold, split, scene and object, the grasp counts after each post-processing
step, and the coverage of the split.

## Prerequisites

A run directory of `grasppanda test` ([Training and evaluation](train_test.md)) or a record
file. `analyze` requires no dataset, no weights and no prediction files.

## Example evaluation

The example evaluates the released weights of GraspNet-baseline on every 64th frame of test
seen, 120 frames.

```bash
grasppanda test graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
    --weights baseline_realsense.pth \
    --opts data.test.dataset.split=test_seen data.test.dataset.frame_step=64 \
    runtime.work_dir=work_dirs/baseline runtime.run_id=test_seen_step64 evaluation.num_workers=4
```

`test` writes one result record per post-processing variant to `<run directory>/results/`.

## Report

```bash
grasppanda analyze work_dirs/baseline --variant cd --objects 5 --plot work_dirs/baseline_cd.png
```

<div class="gp-keys" markdown>

| Part of the report | Content |
|---|---|
| Header | Protocol, dataset, split, camera, coverage, ground-truth-assisted inputs, post-processing chain, weights, code version, seed and metrics |
| `extent` | The frames of the record compared with the frames of its split. A record of a part of a split is marked as a subset. |
| Friction thresholds | The mean of each column of the precision table. AP is the mean over the six friction thresholds μ. |
| Outcomes | The share of the AP of each frame by outcome of its ranks: earned, or lost to one of 4 causes. The columns sum to 1. |
| By split, by scene | Mean precision of each split, and of the scenes with the lowest and the highest values |
| By object | Percentage points of AP earned and lost by the grasps on each object. `success` is the earned share of an object. |
| Grasps | The number of grasps after each step of the post-processing chain |

</div>

The AP of a frame is a weighted sum over its 50 ranks. Rank 1 holds about 9 % of the weight,
and rank 50 holds 0.04 %.

<div class="gp-keys" markdown>

| Outcome of a rank | Condition |
|---|---|
| `earned` | The grasp is collision-free and force-closed at the friction threshold |
| `lost: collision` | The gripper collides with the ground-truth models of the scene |
| `lost: empty` | Too few points lie between the fingers |
| `lost: no force closure` | The grasp is collision-free and not force-closed at the friction threshold |
| `lost: unfilled ranks` | The frame has fewer than 50 grasps |

</div>

`grasppanda test` stores the outcomes and the grasp counts in the fields `breakdown` and
`grasp_counts` of a record.

??? example "Output"

    ```text
    work_dirs/baseline/test_seen_step64 · cd
      protocol        graspnet1b-sv-v1 · dataset graspnet1b · split test_seen · camera realsense
      coverage        120 of 120 frames scored (100.0 %), 0 missing
      extent          a SUBSET of split 'test_seen': 120 of its 7,680 frames (4 of 256 frames per scene, 30 of 30 scenes). Not a benchmark number.
      inputs          ground-truth-assisted: workspace
      post-processing ModelFreeCollisionFilter
      provenance      weights sha256 f24ba97fcf30 · code <commit> · seed 0 · <created>
      metrics         AP 0.4867 · AP0.4 0.4178 · AP0.8 0.5764   (fraction in [0, 1]; multiply by 100 for the figures papers print)

    Precision by friction threshold
    friction threshold  μ≤0.2   μ≤0.4   μ≤0.6   μ≤0.8   μ≤1     μ≤1.2   mean
    ──────────────────  ──────  ──────  ──────  ──────  ──────  ──────  ──────
    mean precision      0.1788  0.4178  0.5299  0.5764  0.6005  0.6166  0.4867

    Share of every frame's AP by outcome of the rank that owns it (earned = the precision above):
    outcome                 μ≤0.2   μ≤0.4   μ≤0.6   μ≤0.8   μ≤1     μ≤1.2   mean
    ──────────────────────  ──────  ──────  ──────  ──────  ──────  ──────  ──────
    earned                  0.1788  0.4178  0.5299  0.5764  0.6005  0.6166  0.4867
    lost: no force closure  0.5214  0.2824  0.1703  0.1238  0.0997  0.0836  0.2135
    lost: collision         0.2931  0.2931  0.2931  0.2931  0.2931  0.2931  0.2931
    lost: empty             0.0067  0.0067  0.0067  0.0067  0.0067  0.0067  0.0067
    lost: unfilled ranks    0.0001  0.0001  0.0001  0.0001  0.0001  0.0001  0.0001
    sum                     1.0000  1.0000  1.0000  1.0000  1.0000  1.0000  1.0000

    By split
    split      scenes  frames  mean    μ≤0.2   μ≤0.4   μ≤0.6   μ≤0.8   μ≤1     μ≤1.2
    ─────────  ──────  ──────  ──────  ──────  ──────  ──────  ──────  ──────  ──────
    test_seen  30/30   120     0.4867  0.1788  0.4178  0.5299  0.5764  0.6005  0.6166

    By scene (the 5 lowest and the 5 highest of 30; --scenes 0 lists all)
    scene                 frames  mean precision  AP0.8   AP0.4   grasps/frame
    ────────────────────  ──────  ──────────────  ──────  ──────  ────────────
    realsense/scene_0122  4       0.1866          0.2482  0.0967  155.0
    realsense/scene_0124  4       0.3077          0.3535  0.2674  163.2
    realsense/scene_0111  4       0.3347          0.3861  0.2471  147.0
    realsense/scene_0100  4       0.3417          0.4168  0.2924  132.0
    realsense/scene_0101  4       0.3905          0.4546  0.3111  125.5
    …
    realsense/scene_0121  4       0.6018          0.6721  0.5533  195.8
    realsense/scene_0113  4       0.6135          0.7400  0.4962  204.2
    realsense/scene_0116  4       0.6322          0.7470  0.6038  193.5
    realsense/scene_0119  4       0.6798          0.7911  0.6571  173.8
    realsense/scene_0114  4       0.6934          0.8047  0.7022  177.0

    By object (the 5 that lose most of 28; percentage points of AP, mean over the friction thresholds)
    object  frames  ranked/frame  earned  no closure  collision  empty  success
    ──────  ──────  ────────────  ──────  ──────────  ─────────  ─────  ───────
    0       40      8.5           3.07    1.01        4.99       0.13   0.334
    7       40      8.8           3.29    1.95        2.65       0.00   0.417
    58      40      9.8           7.78    1.88        2.53       0.18   0.629
    66      40      9.6           4.51    2.08        2.16       0.00   0.515
    8       40      8.9           2.09    1.69        1.67       0.04   0.381
      earned sums to the AP over all objects; success = earned / (earned + lost), rank-weighted

    Grasps
      stage                           grasps  per frame  removed by this step  left of the predicted
      ──────────────────────────────  ──────  ─────────  ────────────────────  ─────────────────────
      predicted                       47,812  398.4
      after ModelFreeCollisionFilter  19,235  160.3      59.8 %                40.2 %
      frames with an empty prediction: 0

    wrote work_dirs/baseline_cd.png
    ```

## Comparison of two results

```bash
grasppanda analyze --compare work_dirs/baseline:cd work_dirs/sbg:cd --scenes 5 \
    --plot work_dirs/baseline_vs_sbg.png
```

`--compare A B` reports B − A per scene. The two records share protocol and dataset. The
line `differs` lists the other differences between the records: split, cameras,
ground-truth-assisted inputs, post-processing, weights and code. The paired summary gives a
bootstrap interval of the mean difference and a sign test, with one scene as one
observation.

??? example "Output for GraspNet-baseline and Scale-Balanced-Grasp on the 120 frames"

    ```text
    A  work_dirs/baseline/test_seen_step64 · cd
    B  work_dirs/sbg/test_seen_step64 · cd
       protocol graspnet1b-sv-v1 · dataset graspnet1b · 30 paired scenes
       differs: weights: A f24ba97fcf30 · B e6696a21baf5

    Paired summary over scenes (mean precision of a scene; B − A)
      mean A 0.4867 · mean B 0.6284 · mean difference +0.1417 · median +0.1371 · standard deviation 0.0788
      95 % interval of the mean difference +0.1154 to +0.1698 (bootstrap over the 30 scenes, 10 000 resamples, seed 0)
      B higher in 30 scenes, A higher in 0, equal in 0 · two-sided sign test p = 1.86e-09

    Per scene, largest difference first (the 5 largest of 30; --scenes 0 lists all)
    scene                 A       B       B − A
    ────────────────────  ──────  ──────  ───────
    realsense/scene_0122  0.1866  0.5417  +0.3551
    realsense/scene_0124  0.3077  0.6321  +0.3244
    realsense/scene_0118  0.4546  0.6887  +0.2342
    realsense/scene_0101  0.3905  0.6088  +0.2183
    realsense/scene_0111  0.3347  0.5298  +0.1951
    ```

## Committed records {#6-read-a-record-of-this-repository}

The result record of each measured value of the [model zoo](../model_zoo.md) is a file in
`configs/<method>/records/`. `analyze` reads a record file directly.

```bash
grasppanda analyze \
    configs/gsnet/records/gsnet_sunet14_g1b-realsense_10e_reproduced_test_cd.json
```

```text
By split
split         scenes  frames  mean    μ≤0.2   μ≤0.4   μ≤0.6   μ≤0.8   μ≤1     μ≤1.2
────────────  ──────  ──────  ──────  ──────  ──────  ──────  ──────  ──────  ──────
test_seen     30/30   7680    0.7123  0.2862  0.6492  0.7894  0.8353  0.8526  0.8610
test_similar  30/30   7680    0.6229  0.1832  0.5245  0.6980  0.7585  0.7810  0.7922
test_novel    30/30   7680    0.2642  0.0365  0.1403  0.2451  0.3311  0.3940  0.4383
test          90/90   23040   0.5331  0.1686  0.4380  0.5775  0.6416  0.6759  0.6972
```

The column `mean` is the AP of the model zoo as a fraction. The columns μ≤0.8 and μ≤0.4 are
AP0.8 and AP0.4. `--compare` accepts two record files.

## Reference

<div class="gp-keys" markdown>

| Argument | Effect |
|---|---|
| `RUN` | Run directory, `results` directory or record file. `RUN:<variant>` selects a variant, as in `work_dirs/baseline:cd`. |
| `--compare A B` | Reports B − A per scene with a paired summary |
| `--variant NAME` | Reads this post-processing variant |
| `--scenes N` | Number of scenes listed at each end. `0` lists all scenes. |
| `--objects N` | Number of objects listed. The default is 10, and `0` lists all objects. |
| `--plot FILE` | Writes a `.png` chart with Pillow. For one record: precision per friction threshold, earned and lost shares, and each scene. For a comparison: the difference of each scene. |

</div>

Precisions are fractions in `[0, 1]`. Papers print them multiplied by 100.
