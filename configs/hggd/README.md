# HGGD

> [Efficient Heatmap-Guided 6-DoF Grasp Detection in Cluttered Scenes](https://arxiv.org/abs/2403.18546)
> (RA-L 2023). Reference code: [THU-VCLab/HGGD](https://github.com/THU-VCLab/HGGD) at
> `69580ff` (MIT).

HGGD reads an RGB-D **image**, not only a cloud. A small encoder-decoder predicts a heat-map
of grasp centres together with the in-plane angle, width and depth offset at each centre.
Up to 48 peaks become *partial grasps*; each is lifted to 3-D, a ball of scene points is cut
around it, and a PointNet completes the grasp by classifying 7 × 7 learned rotation anchors
with a centre offset per anchor. It is a detector family of its own: none of the
seed-based slots, the outer contracts (inputs, grasps, datasets, trainer, post-processing,
evaluator) of the other five methods.

**Run it in five minutes:** [the method page](https://daeda1used.github.io/GraspPanda/methods/hggd/#run-in-five-minutes): the weights, grasps on the example scene, the same from Python and in the browser, and a first number on the benchmark, each with what it printed when it was measured.

## Configs

| Config | Trains on | Tests on |
|---|---|---|
| [hggd_r34w8_g1b-realsense_15e](hggd_r34w8_g1b-realsense_15e.yaml) | GraspNet-1Billion, RealSense | GraspNet-1Billion, RealSense |
| [hggd_r34w8_g1b-kinect_15e](hggd_r34w8_g1b-kinect_15e.yaml) | GraspNet-1Billion, Kinect | GraspNet-1Billion, Kinect |
| [hggd_r34w8_g1b-realsense-to-gc6d-d435_15e](hggd_r34w8_g1b-realsense-to-gc6d-d435_15e.yaml) | GraspNet-1Billion, RealSense | GraspClutter6D, RealSense D435 |

The options of every slot, with what was measured for each:
[the method page](https://daeda1used.github.io/GraspPanda/methods/hggd/#the-slots), or in a terminal
`grasppanda compose hggd/hggd_r34w8_g1b-realsense_15e --list` (one slot:
`--list image_encoder`).

## Results on GraspNet-1Billion

AP on seen / similar / novel over the whole test split (90 scenes, 23,040 frames per
camera), protocol `graspnet1b-sv-v1`. Nothing in HGGD's input is derived from
ground truth.

| Config | Camera | Provenance | Collision filter | Seen | Similar | Novel |
|---|---|---|:---:|---:|---:|---:|
| [hggd_r34w8_g1b-realsense_15e](hggd_r34w8_g1b-realsense_15e.yaml) | RealSense | `reported` (paper; README row "In paper") | not stated | 59.36 | 51.20 | 22.17 |
| | | `reported` (README row "In repo") | not stated | 64.45 | 53.59 | 24.59 |
| | | `author-ckpt` ([record](records/hggd_r34w8_g1b-realsense_15e_author-ckpt_test_raw.json)) | off | 58.36 | 47.95 | 22.08 |
| | | `author-ckpt` ([record](records/hggd_r34w8_g1b-realsense_15e_author-ckpt_test_cd.json)) | on, then NMS | 63.72 | 52.91 | 24.16 |
| | | `reproduced` ([record](records/hggd_r34w8_g1b-realsense_15e_reproduced_test_raw.json)) | off | 57.83 | 48.53 | 22.71 |
| | | `reproduced` ([record](records/hggd_r34w8_g1b-realsense_15e_reproduced_test_cd.json)) | on, then NMS | 63.61 | 54.31 | 24.95 |
| [hggd_r34w8_g1b-kinect_15e](hggd_r34w8_g1b-kinect_15e.yaml) | Kinect | `reported` (paper; README row "In paper") | not stated | 60.26 | 48.59 | 18.43 |
| | | `reported` (README row "In repo") | not stated | 61.17 | 47.02 | 19.37 |
| | | `author-ckpt` ([record](records/hggd_r34w8_g1b-kinect_15e_author-ckpt_test_raw.json)) | off | 56.98 | 43.97 | 18.56 |
| | | `author-ckpt` ([record](records/hggd_r34w8_g1b-kinect_15e_author-ckpt_test_cd.json)) | on, then NMS | 60.30 | 46.85 | 19.22 |
| | | `reproduced` ([record](records/hggd_r34w8_g1b-kinect_15e_reproduced_test_raw.json)) | off | 59.08 | 46.05 | 17.13 |
| | | `reproduced` ([record](records/hggd_r34w8_g1b-kinect_15e_reproduced_test_cd.json)) | on, then NMS | 62.77 | 49.45 | 18.28 |

`author-ckpt` is the authors' checkpoint of each camera, converted and scored with
seed 0. `off` is every decoded grasp (variant `raw`);
`on, then NMS` is what the released test script dumps (variant `cd`). Neither source
states the collision filter; the closest pair is `cd` with "In repo", within 0.87 AP on
every split and below it on all six.

`reproduced`, trained from scratch with the config as shipped, **lands on the authors'
checkpoint on RealSense**: −0.53 / +0.58 / +0.63 AP without the filter,
−0.11 / +1.40 / +0.79 with it. On Kinect it ends above it on seen and similar, below on
novel. Both train on labels suppressed at 1 cm and 30°; on the released converter's 2 cm
and 60° HGGD ends 7 to 10 AP lower on seen
([`projects/hggd_labels`](../../projects/hggd_labels/)).

<details markdown="1"><summary>Why the config sets denser labels than the released converter</summary>

**The training.** `grasppanda train hggd/hggd_r34w8_g1b-realsense_15e` at commit `7f22915`
with the two label options the config now sets, the same config hash: 15 epochs, batches
of 4 with two per optimizer step, seed 0, float32, about 19 hours in two parts on one
RTX 3090 shared with other jobs. Kinect: the same at commit `5eaaaa6`, 11.6 hours. The
checkpoints of epoch 15 (SHA-256 `71b91709aaed…` and `62e8841991d5…`) were scored at those
commits. One run, one seed each.

**What was found.** Trained first on the labels of the released converter, HGGD ended
−10.35 / −6.53 / −3.20 AP from the checkpoint on RealSense without the filter, and
−7.25 / −3.45 / −1.15 on Kinect. The training step is not why: on a recorded batch its loss
terms and gradients equal the reference's (*Equivalence with the reference code*, below).
The labels were those the released `convert_grasp.py` writes, grasp by grasp
(`tests/integration/test_hggd_labels.py`). The converter thins the grasps of a frame by a
suppression at 2 cm and 60°, and a cell of the heat-map is a positive of an angle class
only from two labels on: these labels leave 7 positives a frame. The authors' checkpoint
does not fit them. Its training loss on them is 4.15, where the model trained on them
reaches 2.15 and scores 10 AP less. On denser labels the checkpoint's loss falls and the
other model's does not:

| Suppression of the labels | Labels a frame | Positives a frame | Loss, authors' checkpoint | Loss, trained here |
|---|---|---|---|---|
| 2 cm, 60°: the released converter | 131 | 7 | 4.15 | 2.15 |
| 1 cm, 30°: a line the converter has commented out | 419 | 66 | 1.85 | 2.10 |
| none | 4611 | 513 | 1.67 | 2.25 |

Training loss on 160 frames of ten training scenes, the weights frozen:
`python -m tools.hggd_label_fit`, [record](diagnostics/label_fit.json) with every setting
tried. So the checkpoint was trained on denser labels than the released converter writes.
The authors publish label files, denser as well (*The label files the authors publish*,
below); that the checkpoint was trained on them is not proven. The reference loader's cap
on the labels of an image, `--grasp-count`, defaults to 5000, where the released converter
leaves about 130.

**What confirmed it.** With nothing changed but the suppression, 1 cm and 30° gains
+9.82 and +8.31 AP on seen scenes on RealSense, without the filter and with it, and
+9.35 and +8.31 on Kinect; on RealSense it lands on the checkpoint. Without any suppression
HGGD ends +4.04 AP from the checkpoint on seen scenes and −0.53 on novel, without the
filter. So the config sets 1 cm and 30°: a choice made with these test-split scores
known. To train on the converter's labels as released:
`--opts data.train.dataset.view_grasps.nms_distance=0.02 data.train.dataset.view_grasps.nms_angle=60.0`.
[`projects/hggd_labels`](../../projects/hggd_labels/) holds every training, its sweep file
and the records.

</details>

<details markdown="1"><summary>The label files the authors publish</summary>

The authors publish per-view label files beside the checkpoints (`dataset_realsense.7z`,
`dataset_kinect.7z`), one per frame of all 190 scenes. On 160 frames of ten training
scenes they were compared with the labels generated here, grasp by grasp:
`python -m tools.hggd_label_compare`, [record](diagnostics/released_labels.json); the table
is in
[`projects/hggd_labels`](../../projects/hggd_labels/README.md#the-label-files-the-authors-publish).

- **Density.** 457 labels a frame over the training split, against 127 at the converter's
  2 cm and 60° and 410 at this config's 1 cm and 30°.
- **Width.** They hold grasps annotated 4 to 10 cm wide, where the converter takes 3 to
  15 cm, and store the annotated width less twice the shift of the centre along the
  closing axis: 2.1 cm from the annotated width at the median, 4.9 cm at most.
- **Suppression.** At 1 cm and 60° on the annotated points, before the centres are
  refined; afterwards two labels lie as close as 0.05 mm. The converter suppresses the
  refined centres.
- **Not what the released converter writes**, at any setting, and neither density
  generated here reproduces them. All but 8 of 77,089 released labels are annotated
  grasps that pass the converter's filters.
- **The checkpoint fits them best, which is no proof that it was trained on them.** Its
  training loss on them is 1.46, against 1.85 on this config's labels
  ([record](diagnostics/label_fit_released.json)); the released training script reads a
  folder named like the converter's output, not like the archive's.

Import them once and replace the label section; the project's README has the digests:

```bash
LABELS='data.train.dataset.view_grasps={_delete_: true, source: legacy_import, reference_sha256: <digest>}'
grasppanda prepare graspnet1b --view-grasps --import-legacy \
    --view-grasps-dir <the folder with 6d_dataset> \
    --config hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS"
grasppanda train hggd/hggd_r34w8_g1b-realsense_15e --opts "$LABELS"
```

</details>

<details markdown="1"><summary>Against the reported rows, and a 20-frame check with the reference code</summary>

The checkpoints were scored at commit `7f22915` in float32 on an RTX 3090. Measured minus
reported, on seen / similar / novel:

| Camera | Measured | minus "In paper" | minus "In repo" |
|---|---|---|---|
| RealSense | `cd` | +4.36 / +1.71 / +1.99 | −0.73 / −0.68 / −0.43 |
| RealSense | `raw` | −1.00 / −3.25 / −0.09 | −6.09 / −5.64 / −2.51 |
| Kinect | `cd` | +0.04 / −1.74 / +0.79 | −0.87 / −0.17 / −0.15 |
| Kinect | `raw` | −3.28 / −4.62 / +0.13 | −4.19 / −3.05 / −0.81 |

That fits a test script that dumps filtered grasps, but it does not establish how the
"In repo" row was produced. Why `cd` lies below it was not investigated. The network draws
random numbers at inference; the spread over seeds was measured on 20 frames only (0.4 to
0.7 AP standard deviation), not on a split.

**Is the released checkpoint healthy?** Yes. A partial check, *not* a headline number: 20
frames per row (every 64th frame of five scenes). "Reference" is the pristine upstream
test path (`tools/oracle/hggd_reference.py`); "here" is this implementation from the
dataset reader to the evaluator, with the converted checkpoint; both are scored by
`GraspNet1BEvaluator`. Where several runs were made, mean ± standard deviation over them.

| Checkpoint | Scenes | Variant | Reference | Here |
|---|---|---|---:|---:|
| RealSense | 100–104 (seen) | `cd` (the script's dump) | 66.26 ± 0.41 (5 runs) | 66.68 ± 0.64 (6 runs) |
| | | `raw` | 60.72 ± 0.62 (5 runs) | 61.40 ± 0.69 (6 runs) |
| | 130–134 (similar) | `cd` | 48.00 | 48.74 |
| | | `raw` | 43.48 | 44.50 |
| | 160–164 (novel) | `cd` | 21.96 | 22.67 |
| | | `raw` | 19.10 | 19.17 |
| Kinect | 100–104 (seen) | `cd` | 59.50 | 60.17 |
| | | `raw` | 55.38 | 55.53 |

On 20 frames a difference of half an AP point is within the spread of the draws; the two
implementations are compared rigorously stage by stage instead (*Equivalence with the
reference code*). With the reference's random draws replayed, predictions made here score
what the reference's own dump scores on the six recorded frames (35.56 against 35.48 `raw`
and 41.91 against 41.83 `cd` on four RealSense frames; 31.00 against 31.00 and 35.36
against 35.25 on two Kinect frames; `tests/integration/test_hggd_data.py`).

</details>

## Results on GraspClutter6D

The RealSense weights on the whole GraspClutter6D test split (235 scenes, 3,055 frames
of the RealSense D435), protocol `graspclutter6d-sv-v1`, config
[hggd_r34w8_g1b-realsense-to-gc6d-d435_15e](hggd_r34w8_g1b-realsense-to-gc6d-d435_15e.yaml). Percent.

| Collision filter | AP | AP0.8 | AP0.4 | Provenance |
|---|---|---|---|---|
| off | 14.24 | 17.40 | 9.24 | author-ckpt ([record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_author-ckpt_test_raw.json)) |
| on, then NMS | 14.56 | 17.75 | 9.38 | author-ckpt ([record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_author-ckpt_test_cd.json)) |
| off | 14.19 | 17.57 | 9.56 | reproduced ([record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_reproduced_test_raw.json)) |
| on, then NMS | 14.18 | 17.56 | 9.37 | reproduced ([record](records/hggd_r34w8_g1b-realsense-to-gc6d-d435_15e_reproduced_test_cd.json)) |

HGGD has no published number on this dataset. The model trained here is 0.05 AP below
the checkpoint without the filter and 0.38 with it.

<details markdown="1"><summary>The input on this dataset</summary>

One run with seed 0. As on GraspNet-1Billion, nothing in the input is derived from ground
truth, whereas the seed-based methods are scored on this dataset with the workspace
cropped around the ground-truth segmentation: rows of the two kinds are not like-for-like.
What changes with the dataset is described in `docs/user_guides/cross_dataset.md`.

</details>

## Weights

GraspPanda publishes no weights for this method yet; for those trained here that is not
decided (the training data is CC BY-NC-SA 4.0). Download `HGGD_realsense_checkpoint` and
`HGGD_kinect_checkpoint` from the authors' folder (link and SHA-256 in the
[metafile](metafile.yaml)) and convert them once:

```bash
python -m tools.convert_checkpoint HGGD_realsense_checkpoint hggd_realsense.pth \
    --source-format hggd --camera realsense
python -m tools.convert_checkpoint HGGD_kinect_checkpoint hggd_kinect.pth \
    --source-format hggd --camera kinect
```

## Train and test

```bash
# Per-view grasp labels (a derived asset; nothing is written into the dataset).
grasppanda prepare graspnet1b --view-grasps --camera realsense \
    --config _base_/datasets/graspnet1b_realsense_hggd.yaml
grasppanda train hggd/hggd_r34w8_g1b-realsense_15e
grasppanda test  hggd/hggd_r34w8_g1b-realsense_15e --weights hggd_realsense.pth
grasppanda test  hggd/hggd_r34w8_g1b-kinect_15e --weights hggd_kinect.pth
```

Every run reports both variants; `cd` also drops grasps with at most two points between
the fingers.

## Notes

<details markdown="1"><summary>How it is built</summary>

In `grasppanda/models/detectors/hggd/`; there is no scene encoder, no graspness, no view
template and no approach-aligned crop.

| Stage | Module | Config section |
|---|---|---|
| network input `[depth, R, G, B]` at 640 × 360 | `image.py` | `model.image` |
| image network (ResNet-34 block layout at base width 8, from scratch) | `ImageNet` | `model.encoder` |
| heat-map → partial grasps, dense 2-D targets | `HeatmapStage` | `model.proposal` |
| lifting, image features on points, ball regions | `RegionStage` | `model.region` |
| region network (PointNet + partial-grasp info) | `LocalNet` | `model.local` |
| rotation anchors, decoding, matching, anchor shift | `AnchorHead` | `model.anchors` |

The image network is the slot `image_encoder`; which method ships what in each slot:
[Methods](https://daeda1used.github.io/GraspPanda/methods/#what-each-method-ships).

</details>

<details markdown="1"><summary>Equivalence with the reference code</summary>

`tools/make_hggd_fixtures.py` records every stage of the reference with the authors'
checkpoints (four RealSense and two Kinect test frames, one training batch per camera);
`tests/integration/test_hggd_parity.py` compares stage by stage and writes
`parity_report_<camera>.json` next to the fixtures.

| Stage | Result on the recorded frames (both cameras together) |
|---|---|
| Checkpoint conversion | strict and complete: 375 tensors; 1,618,921 + 1,806,669 parameters, as the reference; anchors included |
| Network input from the dataset reader | colour identical, depth within 5e-7 |
| Image network, blurred heat-map | within 2e-6 of the largest value |
| Candidate pixels, partial grasps | identical pixels (2,880 of 2,880 candidates, 288 of 288 grasps); angle, width and offsets within 2e-6 |
| Image features on points, lifted centres | features identical for all but 20 of 153,600 points (a near-tie for the 8th neighbour); centres within 1e-7 m, including 13 on pixels without depth |
| Regions, with the reference's random draws replayed | the same points in 1,294 of 1,295 regions, the same sample order in 1,292 |
| Region network | within 1e-6 of the largest value |
| Decoding; anchor shift | within 1e-15 and 3e-16 in double precision |
| Collision filter, NMS, final dump | 32,680 of 32,681 voxels identical after half-float rounding; 2,603 of 2,603 decisions, the NMS and the dump identical |
| Training targets | heat-map, label counts and width offsets identical; angle, depth and anchor targets within 4e-6; the same 2,957 matches and positive anchors |
| Loss terms and gradients of both networks | terms within 2e-7, total within 4e-6; six gradient tensors within 8e-3 of each one's largest entry |

Not reproducible bit for bit, by construction: the reference draws random numbers *at
inference* (scene sub-sampling, a 0.5 mm jitter of region points, the start point of the
region sampling). Here they come from PyTorch's generators and are reproducible under a
seed; for comparisons the recorded draws are replayed.

</details>

<details markdown="1"><summary>Reference behaviours kept as named options</summary>

Each default is the reference value; the alternative is a controlled variant.

| Option | Reference behaviour |
|---|---|
| `image.resize: pil_bicubic` | Pillow's resize, which rounds colour to 8 bits after each of its two passes. |
| `encoder.detach_features: true` | The region loss does not reach the image network ("joint training" sums two losses). |
| `proposal.train_score_threshold: 0.0` | No heat threshold while training; 128 centres instead of 48. |
| `proposal.positive_count_threshold: 0.5` | A cell with a single label is a *negative* of its angle class, yet its offsets are supervised. |
| `region.jitter: 0.0005` | Region points are jittered at inference too. |
| `region.zero_depth_centres: append` | Centres of pixels without depth move to the end of the centre list while the grasp attributes keep their order. |
| `anchors.frame: pixel_keypoints` | The in-plane axes are orthogonal only up to `\|fx² − fy²\| / (fx² + fy²)` (2e-4 RealSense, 5e-4 Kinect). |
| `anchors.max_gamma: 60` | With the released RealSense anchors the steepest `gamma` anchor (−61°) is never decoded. |
| collision filter `precision: float16`, `cloud: points` | The filter works in half floats on the 25,600 sampled points, voxelised with cupoch's single-precision arithmetic. |

Also as in the reference: the last row and column of the heat-map are never searched for
a centre; the width offset is clamped to ±0.5 in the loss and to ±1 in the decoder; the
bin mean of the anchor update divides by the count plus one.

**The shell script and the argument defaults disagree.** The reference's
`train_graspnet.sh` / `test_graspnet.sh` and the defaults of its argument parser differ;
the configs follow the scripts: learning rate 1e-2 (default 3e-3); batch size ×
accumulation 4 × 2 (default 8 × 1); regression weight `proposal.offset_weight` 5 (default
1); offset weight `anchors.offset_weight` 1 (default 5); anchors decoded per region
`anchors.top_k` 10 (default 3).

</details>

<details markdown="1"><summary>How this port differs from the reference</summary>

- One model instance trains and predicts; the mode selects the proposal budget.
- Camera intrinsics come from the frame, not from per-camera constants rounded to two
  decimals.
- A frame without proposals, or whose regions all lack support, yields an explicit empty
  group (the reference writes no file, or fails). A training batch without regions still
  trains the image network (the reference skips the step).
- Gradient accumulation averages the two batches where the reference sums them, so the
  value clip is 0.5 instead of 1 (AdamW is invariant to the scale). The reference's first
  step of an epoch spans three batches and it drops the gradient of the last batch;
  neither is reproduced.
- In-training evaluation uses the `val_dev` scenes, not test scene 100.
- The anchor label pool is per process: under `torchrun` each process moves its own copy
  of the anchors. Train the reference recipe on one GPU.

</details>

## Citation

<details markdown="1"><summary>BibTeX</summary>

```bibtex
@article{chen2023efficient,
  title   = {Efficient Heatmap-Guided 6-Dof Grasp Detection in Cluttered Scenes},
  author  = {Chen, Siang and Tang, Wei and Xie, Pengwei and Yang, Wenming and Wang, Guijin},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2023}
}
```

</details>
