"""The metrics used throughout the paper. One implementation for every method and every stage.

Scope. An object pixel is a pixel where the dataset stores a finite positive depth for the water
setting being evaluated; every other pixel is water. A water pixel is certified when the clear render
of the same pose has a surface behind it, so a predicted point in front of that surface lies in open water.

Alignment. Monocular geometry has no absolute scale. Depth and map use one scale per window, the median
of reference / prediction over the object pixels. Cameras are aligned once per window: by a similarity
for ATE (the usual protocol), and rigidly at the depth scale for ATE-D, which asks whether the cameras
agree with the depth they are fused with. Nothing is aligned per frame.

    python paper_metrics.py        known-answer checks
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

TOL = 0.05          # metres; tolerance of Hit@5, of a phantom endpoint and of the map scores
KEEP = 0.95         # share of object pixels a confidence threshold must keep
MIN_PIXELS = 100


def valid(depth):
    return np.isfinite(depth) & (depth > 0)


def window_scale(z, g, m):
    return float(np.median(g[m] / z[m]))


def _frames(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def depth_metrics(z, g, objects, prefix=""):
    """AbsRel, δ<1.25 and Hit@5 of an aligned depth on object pixels: per frame, then the mean over frames.

    AbsRel and δ use the object pixels that have a prediction, as is usual. Hit@5 keeps every object
    pixel in the denominator, so a missing prediction counts as a miss.
    """
    ok, rows = valid(z), []
    for f in range(len(g)):
        v, b = objects[f], objects[f] & ok[f]
        if v.sum() < MIN_PIXELS:
            continue
        row = dict(hit5=0.0, absrel=None, delta125=None)
        if b.any():
            e = np.abs(z[f][b] - g[f][b])
            row.update(hit5=np.count_nonzero(e <= TOL) / v.sum(), absrel=float(np.mean(e / g[f][b])),
                       delta125=float(np.mean(np.maximum(z[f][b] / g[f][b], g[f][b] / z[f][b]) < 1.25)))
        rows.append(row)
    return {prefix + k: _frames(rows, k) for k in ("absrel", "delta125", "hit5")}


def umeyama(source, target, with_scale=True):
    """s, R, t minimising |s R source + t - target|. Without scale it is the rigid (Kabsch) fit."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source - mu_s, target - mu_t
    U, D, Vt = np.linalg.svd(b.T @ a / len(source))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    spread = (a ** 2).sum() / len(source)
    s = float(np.trace(np.diag(D) @ S) / spread) if with_scale and spread > 1e-18 else (0.0 if with_scale else 1.0)
    return s, R, mu_t - s * R @ mu_s


def ate_cm(centres, reference, depth_scale=None):
    """Root mean square camera-position error in cm after one alignment of the whole window.

    depth_scale None: similarity alignment (ATE). Otherwise the centres are first multiplied by the
    scale that aligns the depth and then aligned rigidly (ATE-D).
    """
    centres = np.asarray(centres, dtype=np.float64) * (1.0 if depth_scale is None else depth_scale)
    s, R, t = umeyama(centres, reference, with_scale=depth_scale is None)
    return float(100 * np.sqrt(np.mean(np.sum((s * centres @ R.T + t - reference) ** 2, axis=1))))


def _angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def relative_pose(c2w, reference, thresholds=(5, 15, 30)):
    """Pairwise relative-pose accuracy as in VGGT, π3 and DA3. Needs full camera-to-world poses.

    For every pair of views: the angle between predicted and true relative rotation, and between the
    predicted and true relative translation directions. RRA@τ and RTA@τ are the shares of pairs under τ
    degrees; AUC@30 is the area under the accuracy curve of the larger of the two errors up to 30 degrees.
    No alignment is involved.
    """
    n = len(c2w)
    i, j = np.triu_indices(n, 1)
    rel_p = np.linalg.inv(c2w[i]) @ c2w[j]
    rel_t = np.linalg.inv(reference[i]) @ reference[j]
    rot = _angle(np.swapaxes(rel_t[:, :3, :3], 1, 2) @ rel_p[:, :3, :3])
    a, b = rel_p[:, :3, 3], rel_t[:, :3, 3]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    moving = nb > 1e-6
    cos = np.where(moving & (na > 1e-12), (a * b).sum(1) / np.where(na * nb > 0, na * nb, 1), -1.0)
    trans = np.where(moving, np.degrees(np.arccos(np.clip(cos, -1, 1))), 0.0)
    worst = np.maximum(rot, trans)
    out = {f"rra{t}": float(np.mean(rot < t)) for t in thresholds}
    out.update({f"rta{t}": float(np.mean(trans < t)) for t in thresholds})
    out["auc30"] = float(np.mean([np.mean(worst < t) for t in range(1, 31)]))
    out.update(rot_err_deg=float(rot.mean()), trans_err_deg=float(trans.mean()))
    return out


def auroc(score, positive, negative):
    """Probability that a positive pixel scores above a negative one; ties count one half."""
    n1, n0 = int(positive.sum()), int(negative.sum())
    if not n1 or not n0:
        return None
    ranks = rankdata(np.concatenate([score[positive], score[negative]]))
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def keep_mask(score, objects, keep=KEEP):
    """Pixels at or above the threshold that keeps `keep` of the object pixels."""
    ranked = np.sort(score[objects])
    return score >= ranked[min(len(ranked) - 1, int(np.floor((1 - keep) * len(ranked))))]


def water_metrics(z, g, clear, score=None):
    """What a method puts into open water. `z` is the aligned depth, `score` its per-pixel confidence.

    phantom: of the certified water rays, the share whose endpoint is more than 5 cm in front of the
    clear-water surface. write: of all water rays, the share that receives a point. The dense columns
    write every prediction; the @95 columns write only above the confidence threshold that keeps 95%
    of the object pixels. auroc: how well the confidence separates object from water pixels.
    """
    ok, objects = valid(z), valid(g)
    water = ~objects
    certified = water & valid(clear)
    early = certified & ok
    early[early] = z[early] < clear[early] - TOL
    out = dict(n_water=int(water.sum()), n_certified=int(certified.sum()),
               phantom=early.sum() / certified.sum() if certified.any() else None,
               write=(water & ok).sum() / water.sum() if water.any() else None)
    if score is not None and (objects & ok).sum() >= MIN_PIXELS:
        kept = ok & keep_mask(score, objects & ok)
        out.update(auroc=auroc(score, objects & ok, water & ok),
                   object_kept=float((objects & kept).sum() / objects.sum()),
                   phantom95=(early & kept).sum() / certified.sum() if certified.any() else None,
                   write95=(water & kept).sum() / water.sum() if water.any() else None)
    return {k: (float(v) if v is not None else None) for k, v in out.items()}


def map_metrics(points, truth, tree=None):
    """Accuracy and completeness (mean distances, cm), their mean (Chamfer), and precision, recall, F at 5 cm.

    Accuracy is the distance from every written point to the true visible surface; a point written into
    open water is far from it. Completeness is the distance from the true visible surface to the map.
    """
    if not len(truth):
        return {}
    if not len(points):
        return dict(acc_cm=None, comp_cm=None, chamfer_cm=None, precision5=0.0, recall5=0.0, fscore5=0.0, n_points=0)
    a = (tree or cKDTree(truth)).query(points, workers=-1)[0]
    b = cKDTree(points).query(truth, workers=-1)[0]
    p, r = float(np.mean(a <= TOL)), float(np.mean(b <= TOL))
    return dict(acc_cm=float(100 * a.mean()), comp_cm=float(100 * b.mean()), chamfer_cm=float(50 * (a.mean() + b.mean())),
                precision5=p, recall5=r, fscore5=2 * p * r / max(p + r, 1e-12), n_points=int(len(points)))


def consistency(z_raw, g, objects, centres=None, reference=None):
    """Three diagnostics of how water distorts the geometry.

    gamma: slope of log prediction against log reference; above 1 means far surfaces are pushed farther.
    spread: standard deviation over frames of the log of each frame's own scale.
    motion: predicted camera path at the depth scale over the true path; below 1 means too little motion.
    """
    m = objects & valid(z_raw)
    out = dict(gamma=float(np.polyfit(np.log(g[m]), np.log(z_raw[m]), 1)[0]))
    own = [np.log(np.median(g[f][m[f]] / z_raw[f][m[f]])) for f in range(len(g)) if m[f].sum() >= MIN_PIXELS]
    out["spread"] = float(np.std(own)) if len(own) > 1 else None
    if centres is not None:
        path = lambda c: float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
        true = path(reference)
        out["motion"] = window_scale(z_raw, g, m) * path(np.asarray(centres, dtype=np.float64)) / true if true > 1e-6 else None
    return out


def selftest():
    rng = np.random.default_rng(0)
    near = lambda a, b, tol=1e-9: a is not None and abs(a - b) <= tol
    f, h, w = 8, 40, 60
    g = rng.uniform(1.0, 2.0, (f, h, w))
    objects = np.ones_like(g, bool)
    d = depth_metrics(g * 1.1, g, objects)
    assert near(d["absrel"], 0.1) and near(d["delta125"], 1.0) and near(d["hit5"], 0.0)
    d = depth_metrics(np.where(np.arange(w) < 30, g, np.nan), g, objects)       # half of the pixels unpredicted
    assert near(d["absrel"], 0.0) and near(d["hit5"], 0.5)

    true = rng.normal(size=(8, 3))
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    moved = 0.4 * true @ Q.T + np.array([1.0, -2.0, 0.5])
    assert near(ate_cm(moved, true), 0.0, 1e-6)                                 # a similarity is free
    assert near(ate_cm(moved, true, depth_scale=2.5), 0.0, 1e-6)                # the depth scale restores the motion
    half = ate_cm(moved, true, depth_scale=1.25)                                # cameras move half as far as the depth says
    assert near(half, 100 * np.sqrt(np.mean(np.sum((0.5 * (true - true.mean(0))) ** 2, 1))), 1e-6)
    assert near(ate_cm(np.zeros((8, 3)), true), 100 * np.sqrt(np.mean(np.sum((true - true.mean(0)) ** 2, 1))), 1e-6)

    def pose(R, c):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, c
        return T
    ref = np.stack([pose(np.eye(3), [0.1 * i, 0, 0]) for i in range(6)])
    world = pose(Q, [3.0, 1.0, -2.0])
    r = relative_pose(world[None] @ ref, ref)                                   # a change of world frame is free
    assert near(r["auc30"], 1.0) and near(r["rra5"], 1.0) and near(r["rot_err_deg"], 0.0, 1e-5)
    tilt = np.array([[np.cos(.2), -np.sin(.2), 0], [np.sin(.2), np.cos(.2), 0], [0, 0, 1]])
    bad = ref.copy()
    bad[1:, :3, :3] = tilt                                                      # 11.46 degrees on five of six views
    r = relative_pose(bad, ref)
    assert near(r["rra5"], 10 / 15) and near(r["rra15"], 1.0)

    gt = g.copy()
    gt[:, :, 30:] = np.nan                                                      # right half is water
    clear = np.where(np.isnan(gt), 3.0, gt)
    z = np.where(np.isnan(gt), 1.5, g)                                          # endpoints 1.5 m in front of a 3 m surface
    conf = np.where(np.isnan(gt), 0.0, 1.0) + rng.uniform(0, .1, g.shape)
    m = water_metrics(z, gt, clear, conf)
    assert near(m["phantom"], 1.0) and near(m["write"], 1.0) and near(m["auroc"], 1.0)
    assert near(m["phantom95"], 0.0) and near(m["write95"], 0.0) and abs(m["object_kept"] - 0.95) < 1e-3
    m = water_metrics(np.where(np.isnan(gt), 3.5, g), gt, clear, np.ones_like(g))  # behind the surface is not early
    assert near(m["phantom"], 0.0) and near(m["auroc"], 0.5) and near(m["write95"], 1.0)

    truth = np.stack(np.meshgrid(np.arange(20) * .01, np.arange(20) * .01, [0.0]), -1).reshape(-1, 3)
    s = map_metrics(np.concatenate([truth, truth + [0, 0, 1.0]]), truth)        # half of the map floats 1 m away
    assert near(s["precision5"], 0.5) and near(s["recall5"], 1.0) and near(s["acc_cm"], 50.0) and near(s["comp_cm"], 0.0)
    assert near(s["chamfer_cm"], 25.0) and near(s["fscore5"], 2 / 3)

    refc = np.stack([[0.1 * i, 0, 0] for i in range(f)])
    c = consistency(0.5 * g ** 1.2, g, objects, 0.8 * refc / np.median(g ** -0.2 / 0.5), refc)
    assert near(c["gamma"], 1.2) and near(c["motion"], 0.8) and c["spread"] < 0.01
    print("paper metrics: known-answer checks passed")


if __name__ == "__main__":
    selftest()
