"""Three single-beam ultrasonic readings as measurements for one window of predicted depth.

A reading is not the depth of a pixel. It is the 1st percentile of the sensor-to-surface distances
inside a 12-degree cone whose apex sits 0.11 to 0.27 m beside the camera (sonar.py), so even the set of
pixels it covers depends on how far the surface is. A reading is therefore used as a constraint on a set:

scale      the factor that turns the model's depth into metres is the one under which the readings
           predicted from the depth (same cone, same percentile) match the measured ones. One factor
           per window, from up to 24 readings. Three things keep this honest:
           - pixels interpolated across a depth discontinuity may or may not be surface, so the predicted
             reading is an interval (with and without them) and an echo inside it costs nothing;
           - cones that returned nothing only break ties between scales that explain the echoes equally
             well, and only solid pixels can contradict them;
           - the fit reports when another, clearly different scale does about as well (`ambiguous`).
evidence   under that scale, a predicted point inside a cone and clearly nearer than the echo cannot be
           there (falsified); the layer at the echo is confirmed (verified), but only when the reading
           agrees with the scale fitted to the other readings; farther points are unknown. A cone
           without an echo falsifies every predicted point within range.

No label enters. Needs the calibrated intrinsics and the sensor positions.
"""
from __future__ import annotations

import numpy as np

import sonar

PERCENTILE = 1.0            # the sensor's rule
MIN_PIXELS = 5              # an echo often comes from a thin strip of an object's edge; fewer pixels predict nothing
CUT = 0.3                   # log residuals beyond this count the same (truncated quadratic)
MODEL_NOISE = 0.03          # relative depth noise assumed for the model when weighting readings
TIE = 0.1                   # echo costs this close (as a fraction of explaining no echo at all) count as equally good
JUMP = 0.05                 # neighbouring depths that differ by more than this fraction form a depth ramp
RIVAL = 0.15                # a scale further away than this (in log) that does as well makes the fit ambiguous
PRIOR_FACTOR = 3.0          # with a rough scale given, the search stays within this factor of it
SHELL = sonar.SHELL         # metres; thickness of the layer an echo confirms


def noise(r):
    """Standard deviation of a reading at range r, metres."""
    return sonar.NOISE[0] + sonar.NOISE[1] * np.asarray(r, dtype=np.float64)


def rays(K, shape):
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    return np.stack([xs, ys, np.ones_like(xs)], -1).astype(np.float64) @ np.linalg.inv(K).T


def _inside(points, sensor, half_angle=None):
    """Distance of points to the sensor and whether they lie inside its cone (angle and minimum range only)."""
    offset = points - np.asarray(sensor["center_m"], dtype=np.float64)
    distance = np.linalg.norm(offset, axis=-1)
    limit = np.cos(np.radians(sensor["theta_half_angle_deg"] if half_angle is None else half_angle))
    return distance, (offset @ np.asarray(sensor["axis"], dtype=np.float64) >= limit * distance) & (distance >= sensor["min_range_m"])


_REACH = {}


def _reachable(K, shape, sensor):
    """Viewing rays, and the pixels whose ray enters a slightly wider cone anywhere between 0.05 and 8 m of depth."""
    key = (np.asarray(K, dtype=np.float64).tobytes(), tuple(shape), sensor["sensor_id"], tuple(sensor["center_m"]))
    if key not in _REACH:
        if len(_REACH) > 64:
            _REACH.clear()
        ray = rays(K, shape)
        hit = np.zeros(shape, bool)
        for depth in np.geomspace(0.05, 8.0, 40):
            hit |= _inside(ray * depth, sensor, sensor["theta_half_angle_deg"] + 1.5)[1]
        _REACH[key] = (ray, hit)
    return _REACH[key]


def readings_of(records):
    """[(frame index, sensor dict, measured range or None)] for the frames of a window, in order."""
    return [(f, s, s["d_noisy_m"] if s["valid"] else None) for f, record in enumerate(records) for s in record["sensors"]]


def ramps(z, jump=JUMP):
    """Pixels inside a depth ramp: along a row or a column the depth rises (or falls) by more than `jump` on both sides.

    A depth map bridges foreground and background with a few interpolated values. They may lie on no
    surface, yet they are exactly the pixels that end up inside a cone that passes just beside an
    object. The last foreground pixel and the first background pixel are not marked.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        log = np.log(np.where(np.isfinite(z) & (z > 0), z, np.nan))
    out = np.zeros(z.shape, bool)
    for axis in (-2, -1):
        step = np.diff(log, axis=axis)
        before, after = [slice(None)] * z.ndim, [slice(None)] * z.ndim
        before[axis], after[axis] = slice(None, -1), slice(1, None)
        a, b = step[tuple(before)], step[tuple(after)]                        # nan compares false
        inner = [slice(None)] * z.ndim
        inner[axis] = slice(1, -1)
        out[tuple(inner)] |= ((a > jump) & (b > jump)) | ((a < -jump) & (b < -jump))
    return out


def predict(z, K, keep, readings, scales, solid=None):
    """What every cone would hold if scale × z were the true depth. Three arrays (readings, scales).

    near     the range the sensor would report if every kept pixel were surface: the percentile of the
             in-cone distances within its range; nan with fewer than MIN_PIXELS such pixels.
    far      the same from the `solid` pixels only; equal to `near` where too few of them are in the cone.
             The reading to expect lies between the two.
    blocked  at least MIN_PIXELS solid pixels stand inside the cone clearly within range, which a cone
             that returned nothing forbids.
    `solid` defaults to every kept pixel.
    """
    near = np.full((len(readings), len(scales)), np.nan)
    far = near.copy()
    blocked = np.zeros(near.shape, bool)
    cache = {}
    for i, (f, sensor, _) in enumerate(readings):
        key = (f, sensor["sensor_id"])
        if key not in cache:
            ray, reach = _reachable(K[f], z[f].shape, sensor)
            use = keep[f] & np.isfinite(z[f]) & (z[f] > 0) & reach
            cache[key] = (ray[use] * z[f][use][:, None], np.ones(int(use.sum()), bool) if solid is None else solid[f][use])
        points, firm = cache[key]
        if len(points) < MIN_PIXELS:
            continue
        limit = sensor["max_range_m"]
        clear = limit - 3 * noise(limit) - SHELL
        for j, s in enumerate(scales):
            distance, inside = _inside(points * s, sensor)
            inside &= distance <= limit
            if inside.sum() < MIN_PIXELS:
                continue
            near[i, j] = far[i, j] = np.percentile(distance[inside], PERCENTILE)
            inside &= firm
            if inside.sum() >= MIN_PIXELS:
                far[i, j] = np.percentile(distance[inside], PERCENTILE)
                blocked[i, j] = (inside & (distance < clear)).sum() >= MIN_PIXELS
    return near, far, blocked


def _echo_cost(near, far, measured):
    """Per echo and scale: weighted truncated quadratic of the log distance from the echo to the predicted interval.

    Zero inside [near, far]. A cone that predicts nothing costs the cut. The rows are scaled so that
    their sum is 0 when every echo is matched and 1 when none is explained. Also returns the signed
    log residual (predicted minus measured, 0 inside the interval).
    """
    weight = 1.0 / ((noise(measured) / measured) ** 2 + MODEL_NOISE ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        low, high, r = np.log(near), np.log(far), np.log(measured)[:, None]
    residual = np.where(r < low, low - r, np.where(r > high, high - r, 0.0))
    residual = np.where(np.isfinite(low), residual, np.nan)
    cost = weight[:, None] * np.where(np.isfinite(residual), np.minimum(residual ** 2, CUT ** 2), CUT ** 2)
    return cost / (weight.sum() * CUT ** 2), residual


def _choose(cost, violations):
    """Index of the chosen scale: echoes first, silence second.

    Among the scales that explain the echoes about as well as the best one (within TIE), take the one
    that puts solid surface into the fewest silent cones, then the lowest echo cost. Silence only breaks
    ties: a model that paints surfaces into open water violates silent cones at the true scale too, and
    a scale under which nothing is inside any cone violates none.
    """
    return int(np.where(cost <= cost.min() + TIE, violations + cost, np.inf).argmin())


def axis_scale(z, K, keep, readings):
    """Baseline: every echo is taken as the range of the pixel on the beam axis. Median over the echoes, or None."""
    ratios = []
    for f, sensor, r in readings:
        if r is None:
            continue
        point = np.asarray(sensor["center_m"], dtype=np.float64) + r * np.asarray(sensor["axis"], dtype=np.float64)
        u, v = (K[f] @ point)[:2] / point[2]
        col, row = int(round(u)), int(round(v))
        if 0 <= row < z.shape[1] and 0 <= col < z.shape[2] and keep[f, row, col] and np.isfinite(z[f, row, col]) and z[f, row, col] > 0:
            ratios.append(point[2] / z[f, row, col])
    return float(np.median(ratios)) if ratios else None


def footprint_scale(z, K, keep, readings):
    """Baseline: every echo is taken as the median range of the beam's footprint at the measured range."""
    ratios = []
    for f, sensor, r in readings:
        if r is None:
            continue
        point = np.asarray(sensor["center_m"], dtype=np.float64) + r * np.asarray(sensor["axis"], dtype=np.float64)
        _, inside = _inside(rays(K[f], z[f].shape) * point[2], sensor)
        inside &= keep[f] & np.isfinite(z[f]) & (z[f] > 0)
        if inside.sum() >= MIN_PIXELS:
            ratios.append(point[2] / np.median(z[f][inside]))
    return float(np.median(ratios)) if ratios else None


def calibrate(z, K, keep, records, silence=True, interval=True, prior=None):
    """Metric scale of a window from its ultrasonic records, or None when no echo can be used.

    `z` is the model's depth (frames, H, W) in its own unit, already consistent across frames; `keep` marks
    the pixels that may explain an echo. With `silence` the cones that returned nothing break ties
    between scales. With `interval` the pixels inside depth ramps are treated as uncertain: they widen
    the predicted reading to an interval and cannot contradict a silent cone. `prior` is an optional
    rough scale (the previous window of a stream, a metric model, a stereo rig); the search then stays
    within PRIOR_FACTOR of it.

    Returns the scale, how many echoes it explains, for every reading whether it agrees with the scale
    fitted to the other readings, and `ambiguous`: another scale more than RIVAL away explains the echoes
    about as well (`margin` <= TIE) without violating more silent cones.

    The search covers every scale under which some kept pixel could sit at a measured range. It cannot
    start from the beam-axis pixel: that pixel is often open water with an arbitrary depth.
    """
    readings = readings_of(records)
    echoes = [i for i, (_, _, r) in enumerate(readings) if r is not None]
    usable = keep & np.isfinite(z) & (z > 0)
    if not echoes or usable.sum() < 20:
        return None
    measured = np.array([readings[i][2] for i in echoes])
    silent = [i for i, (_, _, r) in enumerate(readings) if r is None] if silence else []
    solid = ~ramps(z) if interval else None

    def tables(grid):
        near, far, blocked = predict(z, K, keep, readings, grid, solid)
        cost, residual = _echo_cost(near[echoes], far[echoes], measured)
        return cost, residual, blocked[silent].sum(0)

    near, far = z[usable].min(), z[usable].max()
    low, high = np.log(measured.min() / far / 1.5), np.log(measured.max() / near * 1.5)
    low = max(low, high - 9.0)                                                            # at most 450 steps
    if prior is not None:
        low, high = max(low, np.log(prior / PRIOR_FACTOR)), min(high, np.log(prior * PRIOR_FACTOR))
        if high <= low:
            return None
    scales = np.exp(np.linspace(low, high, int(np.ceil((high - low) / 0.02)) + 1))        # 2% steps
    cost, residual, violations = tables(scales)
    total = cost.sum(0)
    chosen = _choose(total, violations)
    best = float(scales[chosen])
    rival = (np.abs(np.log(scales / best)) > RIVAL) & (violations <= violations[chosen])
    margin = float(total[rival].min() - total[chosen]) if rival.any() else 1.0
    for span, steps in ((0.03, 31), (0.003, 13)):                                         # refine, in log scale
        fine = best * np.exp(np.linspace(-span, span, steps))
        fine_cost, _, fine_violations = tables(fine)
        allowed = fine_violations <= violations[chosen]
        fine_total = np.where(allowed if allowed.any() else True, fine_cost.sum(0), np.inf)
        flat = np.flatnonzero(fine_total <= fine_total.min() + 1e-12)                     # an interval leaves a flat bottom: take its middle
        best = float(fine[flat[len(flat) // 2]])
    agrees = np.zeros(len(readings), bool)
    left_out = np.full(len(readings), np.nan)
    for n, i in enumerate(echoes):
        if len(echoes) < 3:
            break
        j = _choose(total - cost[n], violations)                               # scale without this reading
        left_out[i] = residual[n, j]
        r = readings[i][2]
        tolerance = 3 * noise(r) / r + SHELL / r + 0.02                        # + one coarse step
        agrees[i] = np.isfinite(residual[n, j]) and abs(residual[n, j]) <= tolerance
    error = tables(np.array([best]))[1][:, 0]
    return dict(scale=best, echoes=len(echoes), used=int(np.sum(np.abs(error) < CUT)), agrees=agrees, left_out=left_out,
                ambiguous=margin <= TIE, margin=margin, silent=len(silent), violated=int(violations[chosen]),
                spread=float(measured.max() / measured.min()),
                residual=float(np.median(np.abs(error[np.isfinite(error)]))) if np.isfinite(error).any() else float("nan"))


def profile(z, K, keep, records, scales, interval=True):
    """Diagnostic for plots: per scale, the echo cost (0 to 1) and how many silent cones hold solid surface."""
    readings = readings_of(records)
    echoes = [i for i, (_, _, r) in enumerate(readings) if r is not None]
    silent = [i for i, (_, _, r) in enumerate(readings) if r is None]
    near, far, blocked = predict(z, K, keep, readings, scales, ~ramps(z) if interval else None)
    cost, _ = _echo_cost(near[echoes], far[echoes], np.array([readings[i][2] for i in echoes]))
    return cost.sum(0), blocked[silent].sum(0)


def evidence(depth, K, records, agrees=None):
    """Per pixel: falsified and verified by the readings, for a depth already in metres.

    falsified  the predicted point lies inside a cone, nearer than the echo by more than the tolerance,
               or within range of a cone that returned nothing.
    verified   the predicted point lies inside a cone within the tolerance of an echo that `agrees`.
    """
    falsified, verified = np.zeros(depth.shape, bool), np.zeros(depth.shape, bool)
    readings = readings_of(records)
    for i, (f, sensor, r) in enumerate(readings):
        ok = np.isfinite(depth[f]) & (depth[f] > 0)
        ray, reach = _reachable(K[f], depth[f].shape, sensor)
        distance, inside = np.full(ok.shape, np.inf), np.zeros(ok.shape, bool)
        use = ok & reach
        distance[use], inside[use] = _inside(ray[use] * depth[f][use][:, None], sensor)
        if r is None:
            falsified[f] |= inside & (distance < sensor["max_range_m"] - 3 * noise(sensor["max_range_m"]) - SHELL)
            continue
        tolerance = 3 * noise(r) + SHELL
        falsified[f] |= inside & (distance < r - tolerance)
        if agrees is None or agrees[i]:
            verified[f] |= inside & (np.abs(distance - r) <= tolerance)
    return falsified, verified & ~falsified


def selftest():
    h, w = 280, 504
    K = np.tile(np.array([[176.0, 0, 252], [0, 176.0, 140], [0, 0, 1]]), (3, 1, 1))
    ray = rays(K[0], (h, w))
    # A floor 0.5 m below the camera seen at three pitch angles, plus a wall 2.6 m ahead: slanted surfaces in every cone.
    truth = []
    for pitch in (0.25, 0.4, 0.55):
        down = ray[..., 1] * np.cos(pitch) + np.sin(pitch)                    # how fast each ray drops per metre of depth
        floor = np.where(down > 1e-3, 0.5 / np.maximum(down, 1e-3), np.inf)
        truth.append(np.minimum(floor, 2.6))
    truth = np.stack(truth)
    sensors = sonar.sensors(0.103)
    records = [dict(sensors=[sonar.reading(truth[f].astype(np.float32), K[f], s, noise=0.0) for s in sensors]) for f in range(3)]
    assert all(s["valid"] for r in records for s in r["sensors"])
    model = truth / 2.5
    keep = np.ones(truth.shape, bool)
    fit = calibrate(model, K, keep, records)
    naive = axis_scale(model, K, keep, readings_of(records))
    assert abs(fit["scale"] / 2.5 - 1) < 0.004, fit["scale"]
    assert abs(naive / 2.5 - 1) > 0.03 and abs(fit["scale"] / 2.5 - 1) < abs(naive / 2.5 - 1), naive   # the axis pixel is farther than the echo
    assert fit["echoes"] == 9 and fit["agrees"].all()
    # Open water on the beam axes with an arbitrary far depth: the search must not be led there, and with the
    # water pixels marked as not measurable the scale stays right.
    hazy, seen = model.copy(), keep.copy()
    for f, sensor, r in readings_of(records):
        point = np.asarray(sensor["center_m"]) + r * np.asarray(sensor["axis"])
        u, v = ((K[f] @ point)[:2] / point[2]).round().astype(int)
        hazy[f, v - 3:v + 4, u - 3:u + 4], seen[f, v - 3:v + 4, u - 3:u + 4] = 40.0, False
    assert abs(calibrate(hazy, K, seen, records)["scale"] / 2.5 - 1) < 0.01 and axis_scale(hazy, K, seen, readings_of(records)) is None
    # One reading from a different surface: it must not move the scale and must not be trusted.
    wrong = [dict(sensors=[dict(s) for s in r["sensors"]]) for r in records]
    wrong[1]["sensors"][0]["d_noisy_m"] *= 0.6
    odd = calibrate(model, K, keep, wrong)
    assert abs(odd["scale"] / 2.5 - 1) < 0.01 and not odd["agrees"][3] and odd["agrees"].sum() == 8
    # Evidence: a phantom blob 0.4 m ahead inside the middle cone is falsified; the surface at the echo is verified.
    metric = truth.copy()
    falsified, verified = evidence(metric, K, records)
    assert not falsified.any() and verified.any()
    # At 0.4 m the middle sensor (5 cm right of and 10 cm above the camera) looks at pixel (275, 96).
    phantom = metric.copy()
    phantom[0, 90:102, 269:281] = 0.4
    falsified, _ = evidence(phantom, K, records)
    assert records[0]["sensors"][1]["d_noisy_m"] > 0.7 and falsified[0, 90:102, 269:281].all() and not falsified[1:].any()
    assert falsified[0].sum() == 144
    # A cone without an echo falsifies everything predicted within range, and no scale can be fitted without echoes.
    silent = [dict(sensors=[dict(s, valid=False, d_noisy_m=None) for s in r["sensors"]]) for r in records]
    falsified, verified = evidence(np.full(truth.shape, 1.5), K, silent)
    assert falsified.any() and not verified.any() and calibrate(model, K, keep, silent) is None
    # A wall painted into open water. Half of the cones heard nothing; the depth map shows a wall at 6 units
    # there, and the same wall behind a small object in the cones that did hear something. Echoes alone
    # are explained perfectly by bringing the wall to the echo range; the silent cones rule that out.
    wall = np.full((2, h, w), 6.0)
    scene = [dict(sensors=[]) for _ in range(2)]
    for f in range(2):
        for s in sensors:
            echo = s["sensor_id"] != 2
            if echo:                                                            # a small object 0.9 m away, depth 0.75 units
                point = np.asarray(s["center_m"]) + 0.9 * np.asarray(s["axis"])
                u, v = ((K[f] @ point)[:2] / point[2]).round().astype(int)
                wall[f, v - 2:v + 3, u - 2:u + 3] = 0.75
            scene[f]["sensors"].append(dict(s, valid=echo, d_noisy_m=0.9 if echo else None))
    everything = np.ones(wall.shape, bool)
    alone = calibrate(wall, K, everything, scene, silence=False)
    assert abs(alone["scale"] / (0.9 / 6.0) - 1) < 0.05 and alone["ambiguous"]                             # locked onto the wall, and says so
    both = calibrate(wall, K, everything, scene)
    assert abs(both["scale"] / 1.2 - 1) < 0.05 and not both["ambiguous"] and both["violated"] == 0          # the object, 0.9 / 0.75
    # With a rough scale the search stays near it even without the silent cones.
    assert abs(calibrate(wall, K, everything, scene, silence=False, prior=1.0)["scale"] / 1.2 - 1) < 0.05
    # Depth ramps: the interpolated pixels between an object and the background are marked, the object's
    # last pixel and the background's first are not.
    ramp = np.full((1, h, w), 6.0)
    ramp[0, 100:140, 200:240] = 0.75
    ramp[0, 100:140, 240:243] = np.array([1.2, 2.0, 3.5])
    marked = ramps(ramp)
    assert marked[0, 110, 240:243].all() and not marked[0, 110, 239] and not marked[0, 110, 243] and not marked[0, 110, 220]
    # Interpolated pixels just above an object, inside a cone whose real target is a wall behind: read as
    # surface they pull the predicted reading forward; as uncertain pixels they only widen it to an
    # interval that still contains the echo.
    flat = np.full((1, h, w), 2.0)
    s = sensors[1]
    echo = sonar.reading(flat[0].astype(np.float32), K[0], s, noise=0.0)
    u, v = ((K[0] @ (np.asarray(s["center_m"]) + 2.0 * np.asarray(s["axis"])))[:2] / 2.0).round().astype(int)
    stray = flat.copy()
    stray[0, v + 14:v + 60, u - 30:u + 30] = 0.5                               # an object below the beam
    stray[0, v + 10:v + 14, u - 30:u + 30] = np.array([1.6, 1.2, 0.9, 0.65])[:, None]   # the ramp reaches into the cone
    record = [dict(sensors=[echo])]
    near, far, _ = predict(stray, K[:1], np.ones(stray.shape, bool), readings_of(record), np.array([1.0]), ~ramps(stray))
    assert near[0, 0] < 0.85 * echo["d_noisy_m"] and abs(far[0, 0] / echo["d_noisy_m"] - 1) < 0.01
    cost, residual = _echo_cost(near, far, np.array([echo["d_noisy_m"]]))
    assert cost[0, 0] < 1e-3 and abs(residual[0, 0]) < 0.01
    # Echoes alone, no silent cone at all: the fit must not drift to a scale that explains nothing.
    assert calibrate(model, K, keep, records, silence=False)["used"] == 9
    print("acoustic: known-answer checks passed")


if __name__ == "__main__":
    selftest()
