# HGGD's labels

**Support level: experimental.** One training run per label density, one seed.

HGGD is trained on grasp labels that a converter thins first: of the grasps annotated in a
frame, its released converter keeps one per 2 cm and 60°. Trained here on those labels,
HGGD ends 7 to 10 AP below its authors' checkpoint on seen scenes, and the checkpoint does
not fit them: its training loss falls on denser labels
([HGGD's README](../../configs/hggd/README.md#results-on-graspnet-1billion)). This project
trains HGGD on labels of three densities and changes nothing else: model, recipe,
evaluator and seed are those of the model zoo's row. No code is written for it: the sweep
file is the experiment. What it found is why HGGD's config sets 1 cm and 30°.

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --view-grasps --camera realsense \
    --config hggd/hggd_r34w8_g1b-realsense_15e \
    --opts data.train.dataset.view_grasps.nms_distance=0.02 \
           data.train.dataset.view_grasps.nms_angle=60.0          # the labels of `converter`
grasppanda sweep projects/hggd_labels/labels.yaml --dry-run       # two runs, each config checked
grasppanda sweep projects/hggd_labels/labels.yaml --gpus 0,1 \
    --opts evaluation.num_workers=8                               # one run per GPU
```

A run reads labels of its own, and `prepare` builds them from the overrides of the run:
the two `--opts` above are the two lines of `converter` in [`labels.yaml`](labels.yaml).
Every run writes into `work_dirs/labels/<labels>/seed0/`.

| Name | Suppression of the labels | Labels a frame | Asset, 100 scenes |
|---|---|---|---|
| `converter` | 2 cm, 60°: the released converter | 131 | 0.2 GB |
| none: the model zoo's row | 1 cm, 30°: a line the converter has commented out | 419 | 0.5 GB |
| `unsuppressed` | none | 4611 | 4.8 GB |

## Results

AP on the whole GraspNet-1Billion test split (RealSense, 23,040 frames) as seen / similar /
novel. *On* is HGGD's collision filter, then its NMS: what the released test script dumps.

| Labels | Collision filter off | On |
|---|---|---|
| `converter` | 48.01 / 41.42 / 18.88 | 55.30 / 48.60 / 21.70 |
| 1 cm, 30°: HGGD in the model zoo | 57.83 / 48.53 / 22.71 | 63.61 / 54.31 / 24.95 |
| `unsuppressed` | 62.40 / 49.54 / 21.55 | 67.14 / 54.01 / 23.72 |
| the authors' checkpoint | 58.36 / 47.95 / 22.08 | 63.72 / 52.91 / 24.16 |

**On 1 cm and 30° HGGD lands on its authors' checkpoint.** It ends
−0.53 / +0.58 / +0.63 AP from it without the collision filter and −0.11 / +1.40 / +0.79
with it, where the converter's labels leave it −10.35 / −6.53 / −3.20 and
−8.42 / −4.31 / −2.46. Nothing but the two label options differs between the two
trainings: +9.82 AP on seen scenes without the filter comes from the labels alone.

**It is inside the model zoo's gate against the repository's numbers.** HGGD's repository
lists 64.45 / 53.59 / 24.59; with the filter the model zoo's row is
−0.84 / +0.72 / +0.36 AP from that, where the gate is 1 AP on each split. The paper's
numbers, 59.36 / 51.20 / 22.17, do not state the filter either; without it the model is
−1.53 / −2.67 / +0.54 from them.

**Without suppression it ends above the checkpoint on seen scenes, not on novel.** On all
4,611 labels a frame HGGD ends +4.04 / +1.59 / −0.53 AP from the checkpoint without the
collision filter and +3.42 / +1.10 / −0.44 with it; with the filter that is
+2.69 / +0.42 / −0.87 from the repository's numbers, outside the gate on seen scenes.
Against the model zoo's row it is +4.57 / +1.01 / −1.16 AP without the filter: on seen
scenes far beyond the 1.75 AP by which training again moved EconomicGrasp, on novel inside
it. Of the three densities 1 cm and 30° is the one on the checkpoint; the checkpoint's loss
does not tell the two denser ones apart: 1.85 on 1 cm and 30°, 1.67 on the unsuppressed
labels.

**The gap opens in the first epochs.** On 160 frames of the training scenes the model zoo's
row is at 48.57 AP after four epochs and 52.18 after the fifteenth, the one on the
unsuppressed labels at 49.62 and 58.04; on the converter's labels it is at 32.65 and 43.76
([`validation.json`](records/validation.json)).

**What it does not say.** One training per row: HGGD has not been trained twice from one
config here, and two other methods moved by 1.12 and 1.75 AP when they were. Whether 1 cm
and 30° are the labels the checkpoint was trained on is not known either; they take the
values of a line the released converter has commented out, and the checkpoint fits them
better than the converter's. And the density of the config was chosen with the
whole-test-split numbers of this page known: the model zoo's row is not blind to the test
split.

## On Kinect

The same under HGGD's Kinect config, trained and scored on the Kinect frames of the test
split:

```bash
grasppanda prepare graspnet1b --view-grasps --camera kinect \
    --config hggd/hggd_r34w8_g1b-kinect_15e --opts <the two overrides of `converter`>
grasppanda train hggd/hggd_r34w8_g1b-kinect_15e --opts <the same two>
```

| Labels | Collision filter off | On |
|---|---|---|
| `converter` | 49.73 / 40.52 / 17.41 | 54.46 / 44.57 / 18.83 |
| 1 cm, 30°: HGGD in the model zoo | 59.08 / 46.05 / 17.13 | 62.77 / 49.45 / 18.28 |
| the authors' checkpoint | 56.98 / 43.97 / 18.56 | 60.30 / 46.85 / 19.22 |

**On Kinect the converter's labels leave HGGD below the checkpoint as on RealSense**:
−7.25 / −3.45 / −1.15 AP without the collision filter and −5.84 / −2.28 / −0.39 with it.
1 cm and 30° gain +9.35 / +5.53 / −0.28 and +8.31 / +4.88 / −0.55 over them: on seen
scenes about as much as on RealSense (+9.82), on novel nothing, where RealSense gained
+3.83.

**The denser labels end above the checkpoint on seen and similar scenes, and below it on
novel**: +2.10 / +2.08 / −1.43 AP without the filter and +2.47 / +2.60 / −0.94 with it.
Against the repository's Kinect numbers, 61.17 / 47.02 / 19.37, that is
+1.60 / +2.43 / −1.09 AP with the filter: outside the zoo's gate on every split. On this
camera neither label set lands on the checkpoint.

## On GraspClutter6D

The RealSense models on the whole GraspClutter6D test split (235 scenes, 3,055 frames of
the RealSense D435), as AP / AP0.8 / AP0.4:

| Labels | Collision filter off | On |
|---|---|---|
| `converter` | 12.95 / 16.00 / 8.16 | 14.49 / 17.88 / 8.95 |
| 1 cm, 30°: HGGD in the model zoo | 14.19 / 17.57 / 9.56 | 14.18 / 17.56 / 9.37 |
| the authors' checkpoint | 14.24 / 17.40 / 9.24 | 14.56 / 17.75 / 9.38 |

**On another dataset the labels matter far less.** 1 cm and 30° gain +1.24 AP over the
converter's labels without the collision filter and −0.31 with it, and both trainings end
within 1.29 AP of the checkpoint.

## The label files the authors publish

HGGD's authors publish per-view label files for both cameras in the folder of the
checkpoints ([metafile](../../configs/hggd/metafile.yaml)): one file per frame of all 190
scenes, 48,640 per camera, dated December 2022 inside the archives. The released converter
was published in September 2025.

| Archive | Bytes | SHA-256 | Digest of the label files |
|---|---|---|---|
| `dataset_realsense.7z` | 1,208,634,206 | `c311dde51510d448041af06e92a82ae6f5cade873287a95fbd23bd7d1d5c90ae` | `03c9e9a1d2b36f49ee1ed96308c70b31b4ff838a6b659ea39f8dd8a7606901c9` |
| `dataset_kinect.7z` | 1,293,546,275 | `8f82b44367c14f9e6a7a4d011745ba5842dd537008861a3fd8ca3876c0614772` | `568c57e0dcb721cd195700f5dfa9e2e5fd9abca5e9e1e28e431510e685ce8743` |

Sizes and SHA-256 are those of a download on 2026-11-29, every member extracted; the
folder states no checksum. The digest is what names a release in a config: the SHA-256
over the SHA-256 of every label file, scene by scene and frame by frame
(`grasppanda.datasets.view_grasps.released_tree_digest`).

**Compared grasp by grasp.** On 160 frames of ten training scenes
(`python -m tools.hggd_label_compare`,
[record](../../configs/hggd/diagnostics/released_labels.json); Kinect:
[record](../../configs/hggd/diagnostics/released_labels_kinect.json)). A per-view label is
recognised as the annotated grasp that has its angles on its object and whose closing
line passes through its centre. All but 8 of the 77,089 released labels are such grasps,
their centres on the line to 3e-16 m, and each passes the converter's filters.

| | Released files | Generated: `converter` | Generated: the model zoo's row |
|---|---|---|---|
| Labels a frame, on the 160 frames | 482 | 131 | 419 |
| Labels a frame, on the training split | 457 | 127 | 410 |
| Width of the annotated grasps | 4.0 to 10.0 cm | 3.0 to 15.0 cm | 3.0 to 15.0 cm |
| Labels whose stored width is the annotated one | 21 % | 100 % | 100 % |
| Nearest two labels rotated by less than 60°, annotated points | 1.00 cm | 0 | 0 |
| Nearest two labels rotated by less than 60°, stored centres | 0.05 mm | 2.00 cm | 0.01 mm |
| Nearest two labels rotated by less than 30°, stored centres | 0.05 mm | 2.00 cm | 1.00 cm |
| Grasps shared with the released files, a frame | | 23 | 50 |
| Grasps shared with the same labels of another seed, a frame | | 15 | 62 |

**The released files are not what the released converter writes.**

- *Which grasps.* Only grasps annotated 4 to 10 cm wide, where the converter takes 3 to
  15 cm.
- *Width.* The stored width is the annotated width less twice the shift of the centre
  along the closing axis, for 99.99 % of the labels: 2.1 cm from the annotated width at the
  median, 4.0 cm at the 95th percentile, 4.9 cm at most, narrower or wider by the
  direction of the shift. The converter computes a refined width and stores the annotated
  one.
- *Suppression.* No two released labels within 1 cm of each other on the annotated points
  are rotated by less than 60°, and on the stored centres labels lie 0.05 mm apart: they
  were suppressed at 1 cm and 60° before the centres were refined. The converter
  suppresses the refined centres at 2 cm and 60°; a line it has commented out suppresses
  before the refinement, at 1 cm and 30°. The model zoo's labels take the values of that
  line and apply them after it.
- *Centre.* For one grasp, the released centre and the centre generated here are 0.11 mm
  apart at the median and 4.0 mm at the 95th percentile, where two generations with
  another draw of model points are 0.08 and 0.69 mm apart.

**Neither density generated here reproduces them.** The labels of the model zoo's row
share 50 grasps a frame with the released files, and 62 with themselves when generated
with another seed: the suppression visits equal scores in random order, so which grasps
survive does not tell two label sets apart. The width window, the stored width and the
suppression do. On Kinect the same holds: 519 released labels a frame against 140 and
450, the same widths and the same suppression.

**The authors' checkpoint fits them best.** On the same 160 frames, with the weights
frozen (`python -m tools.hggd_label_fit --released <digest>`,
[record](../../configs/hggd/diagnostics/label_fit_released.json)):

| Labels | Labels a frame | Positives a frame | Loss, authors' checkpoint | Loss, the model zoo's row |
|---|---|---|---|---|
| `converter` | 131 | 7 | 4.15 | 3.29 |
| 1 cm, 30°: the model zoo's row | 419 | 66 | 1.85 | 1.54 |
| the released files | 482 | 96 | 1.46 | 1.67 |

Every term of the checkpoint's loss is lowest on the released files, the offsets that
hold the width among them (0.148, against 0.178 on the model zoo's labels).

**Whether the authors' checkpoint was trained on them is still not proven.** The released
training script reads `--dataset-path '/data/realsense'`, the folder name the converter
writes to; the test script reads `/data/6dto2drefine_realsense`, the folder name inside
the archive.

**Training on them.** The files are imported once, and a config names them by their
digest in place of the generator's parameters; no dense labels are needed:

```bash
LABELS='data.train.dataset.view_grasps={_delete_: true, source: legacy_import, reference_sha256: 03c9e9a1d2b36f49ee1ed96308c70b31b4ff838a6b659ea39f8dd8a7606901c9}'
grasppanda prepare graspnet1b --view-grasps --import-legacy \
    --view-grasps-dir <the folder 6dto2drefine_realsense of the archive> \
    --config hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS"
grasppanda train hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS"
```

The import checks the digest over every scene and refuses other files; the asset is marked
`legacy-import`, its generator unknown.

Records: [`records/`](records/), and HGGD's
[records](../../configs/hggd/records/) for the authors' checkpoint and the model zoo's row.
Unit tests hold the tables and these sentences to them.
