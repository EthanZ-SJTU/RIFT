"""Cameras measured from the images instead of predicted: feature matches on measurable pixels + the model's depth.

A feed-forward model reports cameras that agree with its own depth prior (DA3's per-patch camera-centre
votes are copies of one global estimate), so excluding water from its pose solver changes nothing.
Here the cameras are re-solved from an independent measurement: SIFT matches between frames, taken
only on pixels that carry a surface, are lifted to 3-D with the predicted depth of an anchor frame,
and the other frame's pose follows by PnP with RANSAC. Water and particles cannot vote, and the
translations come out in the units of the depth by construction.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_INLIERS = 15


def features(rgb, keep):
    """SIFT keypoints (N, 2) and descriptors of one frame on its kept pixels, after local contrast equalisation."""
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01, edgeThreshold=12)
    points, descriptors = sift.detectAndCompute(gray, keep.astype(np.uint8) * 255)
    return np.float64([p.pt for p in points]).reshape(-1, 2), descriptors


def matches(a, b, ratio=0.8):
    """Index pairs that pass the ratio test in both directions."""
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2) if m.distance < ratio * n.distance}
    backward = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(b, a, k=2) if m.distance < ratio * n.distance}
    pairs = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    return np.array([p[0] for p in pairs], int), np.array([p[1] for p in pairs], int)


def relative(points_a, depth_a, K_a, points_b, K_b):
    """Pose of camera b in the frame of camera a, from matched pixels and the depth of a.

    Returns (4×4 transform, inliers) or None. The translation is in the units of depth_a.
    """
    h, w = depth_a.shape
    u = np.clip(np.rint(points_a[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.rint(points_a[:, 1]).astype(int), 0, h - 1)
    z = depth_a[v, u]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < MIN_INLIERS:
        return None
    rays = np.concatenate([points_a[ok], np.ones((int(ok.sum()), 1))], 1) @ np.linalg.inv(K_a).T
    space, image = rays * z[ok, None], points_b[ok]
    found, rvec, tvec, inliers = cv2.solvePnPRansac(space, image, K_b, None, iterationsCount=500, reprojectionError=2.0,
                                                    confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not found or inliers is None or len(inliers) < MIN_INLIERS:
        return None
    inliers = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(space[inliers], image[inliers], K_b, None, rvec, tvec)
    b_from_a = np.eye(4)
    b_from_a[:3, :3], b_from_a[:3, 3] = cv2.Rodrigues(rvec)[0], tvec[:, 0]
    return np.linalg.inv(b_from_a), len(inliers)


def solve(rgb, depth, K, keep):
    """Camera-to-first-camera transforms of every frame, or None for a frame that cannot be anchored.

    A frame is anchored on frame 0 when enough matches survive, otherwise on the nearest earlier
    solved frame. Returns (poses, notes); a note is (frame, anchor, inliers, matches).
    """
    n = len(rgb)
    found = [features(rgb[f], keep[f] & np.isfinite(depth[f]) & (depth[f] > 0)) for f in range(n)]
    poses, notes = [np.eye(4)] + [None] * (n - 1), []
    for f in range(1, n):
        for a in [0, *range(f - 1, 0, -1)]:
            if poses[a] is None:
                continue
            ia, ib = matches(found[a][1], found[f][1])
            if len(ia) < MIN_INLIERS:
                continue
            result = relative(found[a][0][ia], depth[a], K[a], found[f][0][ib], K[f])
            if result is not None:
                poses[f] = poses[a] @ result[0]
                notes.append((f, a, result[1], len(ia)))
                break
    return poses, notes


# ---- Rotation from the model, everything else from measured parallax --------------------------------

def _direction(normals, threshold, iterations=400):
    """Unit vector orthogonal to as many of the given vectors as possible: RANSAC on pairs, then a refit."""
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(normals), size=(iterations, 2))
    candidates = np.cross(normals[picks[:, 0]], normals[picks[:, 1]])
    length = np.linalg.norm(candidates, axis=1)
    candidates = candidates[length > 1e-12] / length[length > 1e-12, None]
    if not len(candidates):
        return None
    t = candidates[(np.abs(candidates @ normals.T) < threshold).sum(1).argmax()]
    for _ in range(2):
        inliers = np.abs(normals @ t) < threshold
        if inliers.sum() < 3:
            return None
        t = np.linalg.eigh(normals[inliers].T @ normals[inliers])[1][:, 0]
    return t


def pair_geometry(points_i, points_j, K_i, K_j, rotation_ji, pixel=1.5, least=1.0):
    """Translation direction between two views with a known relative rotation, and per-match parallax factors.

    With X_j = R·X_i + λ·t (t a unit vector), a match with rays a' = R·a and b obeys t·(a' × b) = 0, and
    the true depths satisfy  z_i·π_i = z_j·π_j = λ.  So π is the inverse depth in units of the unknown
    baseline: no depth enters here, only pixels and the rotation.
    """
    focal = float(K_i[0, 0])
    a = np.concatenate([points_i, np.ones((len(points_i), 1))], 1) @ np.linalg.inv(K_i).T @ rotation_ji.T
    b = np.concatenate([points_j, np.ones((len(points_j), 1))], 1) @ np.linalg.inv(K_j).T
    n = np.cross(a, b)
    unit = n / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))[:, None]
    parallax = focal * np.linalg.norm(unit, axis=1)                 # pixels
    strong = parallax > least
    if strong.sum() < MIN_INLIERS:
        return None
    t = _direction(unit[strong], pixel / focal)
    if t is None:
        return None
    tb, ta = np.cross(t, b), np.cross(t, a)
    pi_i = -(n * tb).sum(1) / np.maximum((tb ** 2).sum(1), 1e-18)
    pi_j = -(n * ta).sum(1) / np.maximum((ta ** 2).sum(1), 1e-18)
    inliers = np.abs(unit @ t) < pixel / focal
    if np.median(pi_i[inliers & strong]) < 0:
        t, pi_i, pi_j = -t, -pi_i, -pi_j
    return dict(t=t, good=inliers & strong & (pi_i > 0) & (pi_j > 0), pi_i=pi_i, pi_j=pi_j, parallax=parallax)


def _lookup(depth, points):
    h, w = depth.shape
    return depth[np.clip(np.rint(points[:, 1]).astype(int), 0, h - 1), np.clip(np.rint(points[:, 0]).astype(int), 0, w - 1)]


def calibrate(rgb, depth, K, keep, rotations, shape=True, pairs_given=None):
    """Re-read a window on measured parallax, keeping only the model's rotations and dense depth.

    Feature matches on measurable pixels give, for every pair of frames, the translation direction and
    the inverse depth of each match in baseline units. From these, in turn:
      scales    one factor per frame so that all frames explain the same parallax;
      power     one exponent q so that corrected depth = median·(depth/median)^q follows the measured depth;
      centres   camera positions by least squares over all pairs, in the units of the corrected depth.
    `pairs_given` maps (i, j) to matched pixel arrays (xi, xj) from another matcher; SIFT is used otherwise.
    Returns None when the window has too few usable pairs.
    """
    n = len(rgb)
    ok = np.isfinite(depth) & (depth > 0)
    found = [features(rgb[f], keep[f] & ok[f]) for f in range(n)] if pairs_given is None else None
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if pairs_given is None:
                ia, ib = matches(found[i][1], found[j][1])
                xi, xj = found[i][0][ia], found[j][0][ib]
            else:
                xi, xj = pairs_given.get((i, j), (np.zeros((0, 2)), np.zeros((0, 2))))
                inside = (_lookup(keep[i], xi) > 0) & (_lookup(keep[j], xj) > 0)
                xi, xj = xi[inside], xj[inside]
            if len(xi) < MIN_INLIERS:
                continue
            geo = pair_geometry(xi, xj, K[i], K[j], rotations[j].T @ rotations[i])
            if geo is None or geo["good"].sum() < MIN_INLIERS:
                continue
            g = geo["good"] & (_lookup(ok[i], xi) > 0) & (_lookup(ok[j], xj) > 0)       # both ends have a depth
            if g.sum() < MIN_INLIERS:
                continue
            pairs.append(dict(i=i, j=j, t=geo["t"], xi=xi[g], xj=xj[g], pi_i=geo["pi_i"][g], pi_j=geo["pi_j"][g],
                              weight=np.minimum(geo["parallax"][g] / 5.0, 1.0) ** 2))
    seen = np.zeros(n, bool)
    for p in pairs:
        seen[[p["i"], p["j"]]] = True
    if not seen.all():
        return None

    def lengths(d):
        """Baseline of every pair as read from each of its two depth maps."""
        return np.array([[np.median(_lookup(d[p["i"]], p["xi"]) * p["pi_i"]),
                          np.median(_lookup(d[p["j"]], p["xj"]) * p["pi_j"])] for p in pairs])

    # 1. Frame scales: s_i·λ_i = s_j·λ_j for every pair, mean log scale zero.
    lam = lengths(depth)
    rows, rhs = [], []
    for p, (li, lj) in zip(pairs, lam):
        row = np.zeros(n)
        row[p["i"]], row[p["j"]] = 1.0, -1.0
        w = np.sqrt(len(p["xi"]))
        rows.append(w * row)
        rhs.append(w * np.log(lj / li))
    rows.append(np.full(n, 1e3))
    rhs.append(0.0)
    scales = np.exp(np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0])
    fixed = depth * scales[:, None, None]

    # 2. Depth shape: measured log depth (−log π, up to a constant per pair and side) against predicted log depth.
    #    The measured side carries the noise, so it is the dependent variable; within-group centring removes constants.
    power, points = 1.0, 0
    if shape:
        xs, ys, ws = [], [], []
        for p in pairs:
            for side, key in (("i", "xi"), ("j", "xj")):
                y = np.log(_lookup(fixed[p[side]], p[key]))
                x = -np.log(p["pi_" + side])
                w = p["weight"]
                xs.append(x - np.average(x, weights=w))
                ys.append(y - np.average(y, weights=w))
                ws.append(w)
        x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
        for _ in range(4):                                              # trimmed, weighted slope of x on y
            q = float((w * x * y).sum() / max((w * y * y).sum(), 1e-12))
            resid = x - q * y
            w = np.where(np.abs(resid) <= 2.5 * 1.4826 * np.median(np.abs(resid)) + 1e-9, w, 0.0)
        points = int((w > 0).sum())
        if points >= 300 and np.sqrt(np.average(y ** 2, weights=np.maximum(w, 1e-12))) >= 0.1:
            power = float(np.clip(q, 0.6, 1.5))
    middle = np.median(fixed[ok & keep]) if (ok & keep).any() else np.median(fixed[ok])
    with np.errstate(invalid="ignore", divide="ignore"):
        corrected = np.where(ok, middle * (fixed / middle) ** power, np.nan)

    # 3. Camera centres from all pairs, baselines read from the corrected depth.
    lam = np.sqrt(np.prod(lengths(np.where(ok, corrected, 1.0)), axis=1))
    A, b, wt = [], [], []
    for p, length in zip(pairs, lam):
        step = -rotations[p["j"]] @ p["t"] * length                          # C_j − C_i in the frame of camera 0
        for axis in range(3):
            row = np.zeros(3 * n)
            row[3 * p["j"] + axis], row[3 * p["i"] + axis] = 1.0, -1.0
            A.append(row)
            b.append(step[axis])
            wt.append(np.sqrt(len(p["xi"])))
    A, b, wt = np.array(A)[:, 3:], np.array(b), np.array(wt)                 # frame 0 sits at the origin
    weight = wt.copy()
    for _ in range(4):                                                    # Huber re-weighting on the pair residual
        solution = np.linalg.lstsq(A * weight[:, None], b * weight, rcond=None)[0]
        resid = np.linalg.norm((A @ solution - b).reshape(-1, 3), axis=1)
        bound = 1.5 * np.median(resid) + 1e-12
        weight = wt * np.repeat(np.minimum(1.0, bound / np.maximum(resid, 1e-12)), 3)
    centres = np.concatenate([np.zeros((1, 3)), solution.reshape(-1, 3)])
    return dict(scales=scales, power=power, depth=corrected, centres=centres, pairs=len(pairs),
                points=points, matches=int(np.median([len(p["xi"]) for p in pairs])))
