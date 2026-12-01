"""GSNet: Graspness Discovery in Clutters for Fast and Accurate Grasp Detection (ICCV 2021).

The method as a configuration of registered stages:

=============  ==========================  ==============================================
slot           reference component         what it does
=============  ==========================  ==============================================
``backbone``   ``SparseUNet14``            per-point features from a sparse U-Net
``proposal``   ``GraspnessFPS``            objectness + graspness → 1024 seeds by FPS
``view``       ``TemplateViewStage``       300 view scores, one approach per seed
``assigner``   ``NearestLabelAssigner``    labels and crop frame at the chosen view
``grouper``    ``CylinderGroup``           approach-aligned cylinder among the seeds
``head``       ``SWADHead``                score and width over 12 angles × 4 depths
=============  ==========================  ==============================================

``configs/_base_/models/gsnet.yaml`` is the full model. The implementation follows the
paper and ``graspnet/graspness_unofficial`` at commit ``b5abf5a``.
``tests/integration/test_gsnet_parity.py`` compares it stage by stage with activations
recorded from that implementation, with the released weights converted by
``tools/convert_checkpoint.py``.

Settings of ``graspness_unofficial`` that change results are options whose defaults
match it: the training view is sampled (``view.train_selection``), label matching has no
distance limit (``assigner.max_match_distance``), score targets are normalized with
per-batch extrema (``head.score_target``), widths are widened in the decoder only
(``head.width_decode_gain``), and the sampling kernel skips points next to the origin
(``proposal.fps_skip_near_origin``).

Differences from ``graspness_unofficial``:

* One model instance trains and predicts; the mode follows ``model.train()`` /
  ``model.eval()``.
* A frame with fewer graspable candidates than seeds yields fewer grasps, not repeats of
  its first grasp; a frame with none yields an empty group (that implementation reads
  out of bounds there).
* Losses over an empty selection are zero, not NaN, and a seed with constant view scores
  is sampled uniformly without an error.
"""

from __future__ import annotations

from grasppanda.registry import DETECTORS

from .seed_based import SeedGraspDetector

__all__ = ["GSNet"]


@DETECTORS.register()
class GSNet(SeedGraspDetector):
    """Predicts 6-DoF grasps from a scene point cloud at seeds sampled among the points of
    high predicted graspness."""

    status = "tested"
    source = "GSNet (Wang et al., ICCV 2021)"
