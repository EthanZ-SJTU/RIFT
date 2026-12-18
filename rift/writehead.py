"""Write head: does a ray carry a measurable surface? Several cues, one learned fusion.

Cues, one value per pixel, none of which needs a label at inference:

C  confidence   log(confidence − 1) of the backbone (all seven report 1 + a positive number)
V  veil         how far the colour is from the veil colour of the window, in units of the veil's own spread
T  texture      log of the local contrast (standard deviation of gray in 7×7 pixels)
A  acoustic     +1 where an ultrasonic echo confirms the predicted point, −1 where it rules it out, else 0

The fusion is a logistic regression on a chosen subset of the cues: at most five numbers, fitted on
pixels of other scenes with the dataset's visibility as label. Semantics (backbone features) would
need the GPU and are not part of this head yet.
"""
from __future__ import annotations

import cv2
import numpy as np

import medium

CUES = ("C", "V", "T", "A")
NAMES = {"C": "置信度", "V": "水幕色", "T": "纹理", "A": "声学"}
SIGMA = 5.0        # label-free measurability: more than this many veil spreads away from the veil colour


def cues(rgb, conf, falsified=None, verified=None):
    """The cue maps of a window, each (frames, H, W) float64, and the label-free measurability mask."""
    veil, reference = medium.veil_colour(rgb)
    score = medium.deviation(rgb, veil)
    base = score[reference]
    centre = np.median(base)
    spread = 1.4826 * np.median(np.abs(base - centre)) + 1e-6
    gray = np.asarray(rgb, dtype=np.float32).mean(-1)
    mean = np.stack([cv2.blur(g, (7, 7)) for g in gray])
    contrast = np.sqrt(np.maximum(np.stack([cv2.blur(g * g, (7, 7)) for g in gray]) - mean ** 2, 0))
    out = dict(C=np.log(np.maximum(np.asarray(conf, dtype=np.float64) - 1.0, 0.0) + 1e-6),
               V=np.arcsinh((score - centre) / spread), T=np.log1p(contrast.astype(np.float64)),
               A=np.zeros(score.shape))
    if verified is not None:
        out["A"] = verified.astype(np.float64) - falsified.astype(np.float64)
    return out, (score - centre) / spread > SIGMA


def fit(X, y, l2=1e-3, steps=40):
    """Logistic regression by Newton steps on standardised cues. Returns (mean, deviation, weights, bias)."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mean, deviation = X.mean(0), X.std(0) + 1e-9
    A = np.concatenate([(X - mean) / deviation, np.ones((len(X), 1))], 1)
    w = np.zeros(A.shape[1])
    ridge = l2 * np.diag([1.0] * (A.shape[1] - 1) + [0.0])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        step = np.linalg.solve((A.T * (p * (1 - p))) @ A / len(A) + ridge + 1e-9 * np.eye(len(w)), A.T @ (p - y) / len(A) + ridge @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return dict(mean=mean, deviation=deviation, weights=w[:-1], bias=float(w[-1]))


def logit(model, columns):
    """Fused score of pixels; `columns` are the cue arrays in the order the model was fitted with."""
    total = np.full(columns[0].shape, model["bias"])
    for x, m, d, w in zip(columns, model["mean"], model["deviation"], model["weights"]):
        total += w * (x - m) / d
    return total


def selftest():
    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.5).astype(float)
    informative = y * 2.0 + rng.normal(0, 1.0, n)
    noise = rng.normal(0, 1.0, n)
    model = fit(np.stack([informative, noise], 1), y)
    assert model["weights"][0] > 5 * abs(model["weights"][1])                  # the informative cue carries the weight
    score = logit(model, [informative, noise])
    accuracy = np.mean((score > 0) == (y > 0.5))
    assert 0.80 < accuracy < 0.88                                              # two unit Gaussians two apart: 84.1% at best
    # Cue maps of a window: a textured half that differs from the veil, a flat half that is the veil.
    rgb = np.full((2, 60, 80, 3), 90, np.uint8)
    rgb[:, :, :40] = rng.integers(0, 256, (2, 60, 40, 3), dtype=np.uint8)
    conf = np.ones((2, 60, 80))
    conf[:, :, :40] = 3.0
    maps, measurable = cues(rgb, conf)
    left, right = (slice(None), slice(None), slice(4, 36)), (slice(None), slice(None), slice(44, 76))
    for key in ("C", "V", "T"):
        assert maps[key][left].min() > maps[key][right].max(), key
    assert measurable[left].all() and not measurable[right].any() and not maps["A"].any()
    print("writehead: known-answer checks passed")


if __name__ == "__main__":
    selftest()
