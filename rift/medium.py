"""The water medium as a measurement: veil colour, measurability, a photometric ruler and restoration.

Image formation in the simulator and, to first order, in real water:

    I = J·T + B·(1 − T),   T = exp(−a·(range + b))      hence      I − B = (J − B)·T

The deviation of a pixel from the veil colour B is the scene's contrast against the veil, attenuated
by the transmittance T. Three uses follow, none of which needs a label or a network:

measurable   a pixel that deviates from the veil by more than open water does carries a surface;
ruler        over many pixels, log|I − B| falls linearly with the true range, so a depth map whose
             far end is stretched or whose frames disagree in scale shows up as a bent or split line;
restore      multiplying the deviation by 1/T gives back the scene as seen through no water.
"""
from __future__ import annotations

import cv2
import numpy as np

POWERS = np.round(np.arange(0.50, 1.61, 0.025), 3)      # candidate exponents of the ruler
BINS = 40


def _blur(frames, k=7):
    return np.stack([cv2.blur(f, (k, k)) for f in frames])


def veil_colour(rgb):
    """Veil colour of a window and the pixels it was read from: the fifth with the lowest local contrast."""
    image = np.asarray(rgb, dtype=np.float32)
    gray = image.mean(-1)
    mean = _blur(gray)
    contrast = np.sqrt(np.maximum(_blur(gray * gray) - mean ** 2, 0))
    reference = contrast <= np.quantile(contrast, 0.2)
    return np.median(image[reference], axis=0).astype(np.float64), reference


def deviation(rgb, veil):
    """Summed absolute colour difference to the veil, averaged over 7×7 pixels; gray levels."""
    return _blur(np.abs(np.asarray(rgb, dtype=np.float32) - veil.astype(np.float32)).sum(-1)).astype(np.float64)


def measurable(score, reference, k=5.0):
    """Pixels whose deviation exceeds what the veil itself shows: median + k robust standard deviations.

    The threshold is read from the image, so it follows the sensor noise and needs no label.
    """
    base = score[reference]
    centre = np.median(base)
    tau = centre + k * 1.4826 * np.median(np.abs(base - centre))
    return score > tau, float(tau)


def ranges(z, K):
    """Distance along the viewing ray for camera-axis depths of shape (frames, H, W)."""
    h, w = z.shape[1:]
    ys, xs = np.mgrid[0:h, 0:w]
    pixels = np.stack([xs, ys, np.ones_like(xs)], -1).astype(np.float64)
    norm = np.stack([np.linalg.norm(pixels @ np.linalg.inv(k).T, axis=-1) for k in K])
    return z * norm, norm


def _binned(score, r, mask):
    """Per frame: medians of range and log deviation in equal-count range bins. Medians tame albedo."""
    rows = []
    for f in range(len(r)):
        m = mask[f]
        if m.sum() < 50 * BINS:
            continue
        x, y = r[f][m], np.log(score[f][m])
        order = np.argsort(x)
        for part in np.array_split(order, BINS):
            rows.append((f, np.median(x[part]), np.median(y[part])))
    return np.array(rows)


def fit_ruler(score, r, mask, powers=POWERS, per_frame=True):
    """Fit  log deviation = c − A_f · range^p  to the measurable pixels of a window.

    p is one exponent for the window, c one intercept, A_f one slope per frame (or one for all).
    If the depth were right up to one scale, p would be 1 and all A_f equal. Returns None when the
    window has too little signal to say anything.
    """
    rows = _binned(score, r, mask)
    if len(rows) < 3 * BINS:
        return None
    frames = np.unique(rows[:, 0]).astype(int)
    f, x, y = rows[:, 0].astype(int), rows[:, 1], rows[:, 2]
    best = None
    for p in powers:
        xp = x ** p
        if per_frame:
            design = np.concatenate([np.ones((len(x), 1)), -xp[:, None] * (f[:, None] == frames[None])], 1)
        else:
            design = np.stack([np.ones(len(x)), -xp], 1)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        sse = float(np.sum((y - design @ coef) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(p), coef)
    sse, p, coef = best
    slopes = np.full(len(r), np.nan)
    slopes[frames] = coef[1:] if per_frame else coef[1]
    lo, hi = np.quantile(x, [0.05, 0.95])
    span = float(np.nanmedian(slopes) * (hi ** p - lo ** p))        # optical depth covered by the window
    return dict(p=p, c=float(coef[0]), slopes=slopes, span=span,
                r2=1 - sse / float(np.sum((y - y.mean()) ** 2)), edge=bool(p in (powers[0], powers[-1])))


def recalibrate(r, fit, shape=True, frames=True):
    """Range re-read on the ruler: A_f · r^p is the optical depth, which is linear in the true range.

    `shape` applies the exponent, `frames` the per-frame slopes. Frames without a slope keep the median.
    """
    p = fit["p"] if shape else 1.0
    slopes = np.where(np.isfinite(fit["slopes"]) & (fit["slopes"] > 0), fit["slopes"], np.nan)
    slopes = np.where(np.isfinite(slopes), slopes, np.nanmedian(slopes)) if frames else np.ones(len(r))
    return slopes[:, None, None] * r ** p


def restore(rgb, veil, optical_depth, keep, max_gain=8.0):
    """Undo the attenuation on measurable pixels: I' = B + (I − B)·min(exp(optical depth), max_gain).

    Pixels that are not measurable keep their veil appearance; nothing the water hides is invented.
    The gain is capped because 8-bit noise is amplified with it.
    """
    gain = np.where(keep, np.minimum(np.exp(np.clip(optical_depth, 0, 50)), max_gain), 1.0)
    image = veil + (np.asarray(rgb, dtype=np.float64) - veil) * gain[..., None]
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)
