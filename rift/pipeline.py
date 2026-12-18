"""Measurement anchoring: our label-free post-process of one window's prediction.

A feed-forward model's camera positions follow its prior; in turbid water that prior is off. They are
therefore measured from the images, and the rest is left to the model:

    camera positions and per-frame depth scales       anchor.calibrate     (parallax of feature matches; rotations kept)

Features are taken on every pixel with a depth. Restricting them to veil-measurable pixels (medium.measurable,
the 11-26 definition, `masked=True`) or even to the dataset's visible pixels changes nothing in turbid water
and loses windows in clear water (evidence/水体识别定位_20261203): water has no stable matches and the epipolar
test rejects the screen-space particles.

An optional third step, refine.sweep, re-measures the depth of textured pixels by multi-view patch
agreement. It is accurate where it fires (median error under 1 cm with reference cameras) but covers
6% to 14% of the object pixels and moved Hit@5 by −1.1 to +5.0 points on two windows, so it is off.

Needs the calibrated intrinsics, the images, and the model's depth and rotations. No label, no training.
"""
from __future__ import annotations

import numpy as np

import anchor
import medium
import refine

SIGMA = 5.0        # a pixel is measurable when it deviates from the veil by more than this many robust deviations


def measure(rgb, K, pred, sweep=False, masked=False):
    """The prediction with measured camera positions, frame scales and depth; None when it cannot be anchored.

    `pred` holds z (frames, H, W) and c2w (frames, 4, 4). A window without enough matched features in
    every frame returns None and the caller keeps the model's own output.
    """
    if pred.get("c2w") is None:
        return None
    z = np.asarray(pred["z"], dtype=np.float64)
    keep = np.isfinite(z) & (z > 0)
    if masked or sweep:
        veil, reference = medium.veil_colour(rgb)
        keep &= medium.measurable(medium.deviation(rgb, veil), reference, SIGMA)[0]
    poses = np.asarray(pred["c2w"], dtype=np.float64)
    poses = np.linalg.inv(poses[0])[None] @ poses
    found = anchor.calibrate(rgb, z, K, keep, poses[:, :3, :3], shape=False)
    if found is None:
        return None
    poses[:, :3, 3] = found["centres"]
    depth, measured = found["depth"], np.zeros(z.shape, bool)
    if sweep:
        fixed, measured = refine.sweep(rgb, depth, K, poses, keep)
        depth = refine.propagate(depth, fixed, measured)
    return dict(pred, z=np.where(np.isfinite(depth), depth, 0.0), centers=found["centres"], c2w=poses, measured=measured)
