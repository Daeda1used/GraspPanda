# FineGrasp

[FineGrasp: Towards Robust Grasping for Delicate Objects](https://arxiv.org/abs/2507.05978)
(arXiv 2025) · [official implementation](https://github.com/HorizonRobotics/robo_orchard_lab) at `221ec0e`
(`projects/finegrasp_graspnet1b`) · Apache-2.0

FineGrasp predicts 6-DoF parallel-jaw grasps from a single-view point cloud with surface
normals. It extends EconomicGrasp with graspness normalized within each object, crops at four
radii fused by attention, and surface normals as input features. This folder records the
reported results of the released RealSense weights on the RealSense test split of
GraspNet-1Billion and has no `run.sh`.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 71.67 | unavailable |
| test similar, collision filter off | AP (%) | 62.83 | unavailable |
| test novel, collision filter off | AP (%) | 27.40 | unavailable |
| test seen, collision filter on | AP (%) | 73.71 | unavailable |
| test similar, collision filter on | AP (%) | 64.56 | unavailable |
| test novel, collision filter on | AP (%) | 28.14 | unavailable |

Requires the per-frame normal maps read by the dataset loader of the official implementation, which are not released.

<!-- results:end -->

Reported values: Table I of the paper, rows "FineGrasp" and "FineGrasp + CD".

## Usage

The released weights run with the library method
[FineGrasp](../../../configs/finegrasp/README.md), which computes the normal maps with the
estimator of the paper (equation 5). The commands run from the repository root.

```bash
D=${GRASPPANDA_REPRO:-work_dirs/reproductions}/finegrasp
curl -fL --create-dirs -o "$D/finegrasp_pipeline/model.safetensors" \
    https://huggingface.co/HorizonRobotics/FineGrasp/resolve/main/finegrasp_pipeline/model.safetensors
echo "30c1f335567dcd726c11fb60249da65e26cc92c2f82928a4e4123ac235b38f79  $D/finegrasp_pipeline/model.safetensors" | sha256sum -c -
python -m tools.convert_checkpoint "$D/finegrasp_pipeline/model.safetensors" \
    "$D/finegrasp_realsense.pth" --source-format finegrasp --camera realsense
grasppanda test finegrasp/finegrasp_sunet14_g1b-realsense_10e --weights "$D/finegrasp_realsense.pth"
```

`grasppanda test` evaluates the test split with the variants `raw` (collision filter off) and
`cd` (collision filter on).

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  or in `$GRASPPANDA_GRASPNET1B_ROOT`, in the layout of the official download
  ([dataset guide](../../../docs/user_guides/datasets.md)).
- GraspPanda: installed in the active environment. Run `pip install -e .` from the repository
  root ([installation](../../../docs/get_started/installation.md)).

## Notes

- License: Apache-2.0. The [FineGrasp metafile](../../../configs/finegrasp/metafile.yaml) of the
  library records that the FineGrasp sources derive from EconomicGrasp and GraspNet-baseline.
  The license of GraspNet-baseline permits non-commercial research use only.
- The dataset loader of the official implementation
  (`robo_orchard_lab/dataset/graspnet1b/ecograsp1b_dataset.py`) reads one normal map per frame
  from `normal/<frame>.npy`.
- The [model zoo](https://daeda1used.github.io/GraspPanda/model_zoo/) lists the results of the
  released weights with the library method.

## Citation

```bibtex
@misc{du2025finegrasp,
  title         = {FineGrasp: Towards Robust Grasping for Delicate Objects},
  author        = {Du, Yun and Zhao, Mengao and Lin, Tianwei and Jin, Yiwei and
                   Huang, Chaodong and Su, Zhizhong},
  year          = {2025},
  eprint        = {2507.05978},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
