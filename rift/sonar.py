"""Three forward-looking single-beam ultrasonic rangers, as simulated in the oceansim_stereo capture.

The generator of that capture is lost. Its rule was recovered from the 654 Pool_2 frames, which store
both the depth map and the readings (ultrasonic/README.md has the check):

cone      a pixel belongs to a sensor when the surface point it shows lies within 6 degrees of the
          sensor axis and between 0.02 m and 3 m from the sensor. Computed in single precision.
hard min  the smallest sensor-to-surface distance among those pixels.
clean     the 1st percentile of those distances (linear interpolation). An object that fills less
          than 1% of the cone's pixels is therefore not what the sensor reports.
noisy     clean + Gaussian noise with standard deviation 0.01 m + 0.5% of the clean range.
hit       the pixel whose distance is closest to the clean reading.
no echo   no pixel in the cone within 3 m.

Sound does not attenuate with turbidity, so one record serves every water setting of a pose.
Sensor positions are in the left camera frame (x right, y down, z forward), metres.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPACING, HEIGHT, FORWARD = 0.2, -0.1, 0.0        # sensors 0.2 m apart, 0.1 m above the cameras, in their plane
OPENING, MIN_RANGE, MAX_RANGE, SHELL = 12.0, 0.02, 3.0, 0.05
NOISE = (0.01, 0.005)                            # metres, and share of the range
SEED = 20260522
CLASSES = {"0": "invalid_invisible", "1": "valid_visible"}


def sensors(baseline):
    """The three sensors of the rig: centred between the two cameras, same fields as rig_config.json."""
    return [dict(sensor_id=i + 1, center_m=[float(baseline / 2 + (i - 1) * SPACING), HEIGHT, FORWARD], axis=[0.0, 0.0, 1.0],
                 opening_angle_deg=OPENING, theta_half_angle_deg=OPENING / 2, min_range_m=MIN_RANGE, max_range_m=MAX_RANGE)
            for i in range(3)]


def rig(baseline):
    return dict(random_seed=SEED, sensor_spacing_m=SPACING, sensor_y_m=HEIGHT, sensor_z_m=FORWARD, shell_delta_m=SHELL,
                sensors=sensors(baseline))


def cone(depth, K, sensor):
    """Pixels inside one sensor's cone and the sensor-to-surface distance of every pixel (single precision)."""
    h, w = depth.shape
    K = np.asarray(K, dtype=np.float32)
    z = np.asarray(depth, dtype=np.float32)
    seen = np.isfinite(z) & (z > 0)
    z = np.where(seen, z, np.float32(1))
    ys, xs = np.mgrid[0:h, 0:w]
    points = np.stack([(xs.astype(np.float32) - K[0, 2]) / K[0, 0] * z, (ys.astype(np.float32) - K[1, 2]) / K[1, 1] * z, z], -1)
    offset = points - np.asarray(sensor["center_m"], dtype=np.float32)
    distance = np.linalg.norm(offset, axis=-1)
    along = offset @ np.asarray(sensor["axis"], dtype=np.float32)
    limit = np.float32(np.cos(np.radians(sensor["theta_half_angle_deg"])))
    with np.errstate(invalid="ignore", divide="ignore"):
        inside = seen & (along / distance >= limit) & (distance >= sensor["min_range_m"]) & (distance <= sensor["max_range_m"])
    return inside, distance, points


def reading(depth, K, sensor, visible=None, noise=None):
    """One sensor's record for one frame, with the fields of the capture's ultrasonic.json.

    `visible` marks the optically visible pixels (default: every pixel with a depth); `noise` is a
    standard normal draw, or None for a noise-free record.
    """
    inside, distance, points = cone(depth, K, sensor)
    count = int(inside.sum())
    out = dict(sensor, d_hard_min_m=None, d_clean_m=None, d_noisy_m=None, hit_point_leftcam_m=None, hit_pixel_uv=None,
               hit_semantic_class=None, hit_semantic_name=None, hit_count=0, cone_pixel_count=0, valid_other_pixel_count=0,
               invalid_water_pixel_count=0, omega=0.0, valid=False)
    if not count:
        return out
    values = distance[inside]
    clean = float(np.percentile(values.astype(np.float64), 1))
    rows, cols = np.nonzero(inside)
    nearest = int(np.abs(values.astype(np.float64) - clean).argmin())
    v, u = int(rows[nearest]), int(cols[nearest])
    seen = np.ones_like(inside) if visible is None else np.asarray(visible, dtype=bool)
    lit = int((inside & seen).sum())
    kind = int(seen[v, u])
    out.update(d_hard_min_m=float(values.min()), d_clean_m=clean,
               d_noisy_m=None if noise is None else clean + float(noise) * (NOISE[0] + NOISE[1] * clean),
               hit_point_leftcam_m=[float(x) for x in points[v, u]], hit_pixel_uv=[u, v], hit_semantic_class=kind,
               hit_semantic_name=CLASSES[str(kind)], hit_count=count, cone_pixel_count=count, valid_other_pixel_count=lit,
               invalid_water_pixel_count=count - lit, omega=lit / count, valid=True)
    return out


def simulate(depth, K, baseline, frame_id, key=(), visible=None):
    """The record of one frame. `key` (integers) makes the noise of every frame reproducible and distinct."""
    draws = np.random.default_rng([SEED, *key]).standard_normal(3)
    return dict(frame_id=frame_id, coordinate_system="opencv_left_camera", unit="meter", semantic_classes=CLASSES,
                sensors=[reading(depth, K, s, visible, n) for s, n in zip(sensors(baseline), draws)])


def load(folder, pool, traj):
    """{frame_id: record} of one trajectory from <folder>/<pool>/<traj>.jsonl."""
    lines = (Path(folder) / pool / f"{traj}.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["frame_id"]: r for r in map(json.loads, lines)}


def selftest():
    K = np.array([[180.0, 0, 256], [0, 180.0, 144], [0, 0, 1]])
    wall = np.full((288, 512), 2.0, np.float32)
    s = sensors(0.1)
    assert [round(x["center_m"][0], 3) for x in s] == [-0.15, 0.05, 0.25]
    r = reading(wall, K, s[1], noise=0.0)
    # A wall facing the sensor: the nearest point is straight ahead; the far rim of the cone is 2 / cos(6°) away.
    assert r["valid"] and abs(r["d_hard_min_m"] - 2.0) < 1e-3 and 2.0 <= r["d_clean_m"] < 2.0 / np.cos(np.radians(6)) and r["omega"] == 1.0
    centre = np.array(r["hit_point_leftcam_m"]) - s[1]["center_m"]
    assert abs(np.linalg.norm(centre) - r["d_clean_m"]) < 2e-3 and r["d_noisy_m"] == r["d_clean_m"]
    # A thin near object that fills less than 1% of the cone moves the hard minimum but not the reading.
    inside, _, _ = cone(wall, K, s[1])
    rows, cols = np.nonzero(inside)
    thin = wall.copy()
    thin[rows[:3], cols[:3]] = 1.0
    t = reading(thin, K, s[1], noise=0.0)
    assert t["d_hard_min_m"] < 1.1 and abs(t["d_clean_m"] - r["d_clean_m"]) < 0.01 and int(inside.sum()) > 300
    # One standard deviation of noise at 2 m is 2 cm.
    assert abs(reading(wall, K, s[1], noise=1.0)["d_noisy_m"] - r["d_clean_m"] - (0.01 + 0.005 * r["d_clean_m"])) < 1e-9
    # Nothing within 3 m, or no surface at all: no echo.
    assert not reading(np.full((288, 512), 3.5, np.float32), K, s[1])["valid"]
    assert not reading(np.full((288, 512), np.nan, np.float32), K, s[1])["valid"]
    # Optically invisible pixels still return an echo and are counted.
    hidden = reading(wall, K, s[1], visible=np.zeros((288, 512), bool))
    assert hidden["valid"] and hidden["omega"] == 0.0 and hidden["hit_semantic_class"] == 0
    a, b = simulate(wall, K, 0.1, "f", key=(1, 2)), simulate(wall, K, 0.1, "f", key=(1, 2))
    assert a == b and a != simulate(wall, K, 0.1, "f", key=(1, 3))
    print("sonar: known-answer checks passed")


if __name__ == "__main__":
    selftest()
