"""P1. Upgrading Parallax Anchoring (PA) beyond plain SIFT matching: single-window and whole-trajectory ablations.

Single-window variants (54 turbid + 27 clear development windows, monocular DA3):
  model      DA3 backbone cameras
  sift       plain SIFT + 2-point RANSAC on all pixels with a depth (previous PA)
  lg         SIFT replaced by DISK + LightGlue public weights
  gate       + MG measurability gate (p > 0.5), depth-ramp exclusion, bilinear depth, parallax-weighted median
  klt        + hybrid SIFT and bidirectional sub-pixel Lucas-Kanade optical-flow tracks (forward-backward < 0.25 px)
  tok        + frozen DA3 token cosine verification and weighting (layers 15 and 23)
  full       + two-view depth-parallax ratio consensus (adopted PA+)

Whole-trajectory variants (554 overlapping windows, 18 turbid sequences across 9 trajectories):
  model      DA3 backbone cameras, single-frame chaining
  sift       previous PA, single-frame chaining
  lg         PA with DISK + LightGlue, single-frame chaining
  win_plus   upgraded PA+ per window, single-frame chaining
  ov_depth   upgraded PA+ per window + cross-window overlap depth/write consensus
  full_long  upgraded PA+ per window + 4-frame overlap SE(3) trajectory alignment + overlap depth/write consensus

    python p1_pa_upgrade.py run    <project root> [--processes 27]
    python p1_pa_upgrade.py report <project root>
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for sub in ("code", "evidence/水体识别定位_20261203", "evidence/语义写入头_20261203"):
    sys.path.insert(0, str(ROOT / sub))
MONO = "runs/M1/32c866c2c1fc13cd"


def bilinear(arr, pts):
    h, w = arr.shape[:2]
    x = np.clip(pts[:, 0], 0, w - 1.001)
    y = np.clip(pts[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    if arr.ndim == 2:
        return ((1 - fx) * (1 - fy) * arr[y0, x0] + fx * (1 - fy) * arr[y0, x0 + 1] +
                (1 - fx) * fy * arr[y0 + 1, x0] + fx * fy * arr[y0 + 1, x0 + 1])
    return ((1 - fx)[:, None] * (1 - fy)[:, None] * arr[y0, x0] + fx[:, None] * (1 - fy)[:, None] * arr[y0, x0 + 1] +
            (1 - fx)[:, None] * fy[:, None] * arr[y0 + 1, x0] + fx[:, None] * fy[:, None] * arr[y0 + 1, x0 + 1])


def w_median(v, wt):
    order = np.argsort(v)
    v, wt = v[order], wt[order]
    c = np.cumsum(wt)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def calibrate_variant(rgb, depth, K, keep, rotations, probs=None, tokens=None,
                      use_gate=True, use_klt=True, use_tok=True, use_ratio=True):
    import acoustic
    import anchor
    n = len(rgb)
    ok = np.isfinite(depth) & (depth > 0)
    ramp = acoustic.ramps(depth)
    mask = keep & ok & (~ramp) if use_gate else (keep & ok)
    if use_gate and probs is not None:
        gated = mask & (probs > 0.5)
        if gated.sum() >= 5000:
            mask = gated
    if mask.sum() < 5000:
        mask = keep & ok
    grays = [cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)) for im in rgb]
    found = [anchor.features(rgb[f], mask[f]) for f in range(n)]
    lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    tok = None
    if use_tok and tokens is not None:
        tok = tokens.astype(np.float32)
        tok /= np.maximum(np.linalg.norm(tok, axis=-1, keepdims=True), 1e-6)
    pairs = []
    for i in range(n):
        p_sift = found[i][0]
        if use_klt:
            p_gftt = cv2.goodFeaturesToTrack(grays[i], maxCorners=1500, qualityLevel=0.01, minDistance=4, mask=mask[i].astype(np.uint8) * 255)
            p_gftt = p_gftt.reshape(-1, 2).astype(np.float64) if p_gftt is not None else np.zeros((0, 2))
            seeds = np.vstack([p_sift, p_gftt]) if len(p_sift) and len(p_gftt) else (p_sift if len(p_sift) else p_gftt)
        for j in range(i + 1, n):
            ia, ib = anchor.matches(found[i][1], found[j][1], ratio=0.8)
            xi, xj = found[i][0][ia], found[j][0][ib]
            if use_klt and len(seeds) >= 15 and (j - i) <= 4:
                p0 = seeds.astype(np.float32).reshape(-1, 1, 2)
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[j], p0, None, **lk_params)
                p0r, st0, _ = cv2.calcOpticalFlowPyrLK(grays[j], grays[i], p1, None, **lk_params)
                fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
                xi_k, xj_k = p0.reshape(-1, 2).astype(np.float64), p1.reshape(-1, 2).astype(np.float64)
                in_b = (xj_k[:, 0] >= 1) & (xj_k[:, 0] < rgb.shape[2] - 2) & (xj_k[:, 1] >= 1) & (xj_k[:, 1] < rgb.shape[1] - 2)
                good_k = (st1[:, 0] == 1) & (st0[:, 0] == 1) & (fb < 0.25) & in_b
                if good_k.any():
                    good_k[good_k] &= anchor._lookup(mask[j], xj_k[good_k]) > 0
                xi = np.vstack([xi, xi_k[good_k]]) if len(xi) else xi_k[good_k]
                xj = np.vstack([xj, xj_k[good_k]]) if len(xj) else xj_k[good_k]
            if len(xi) < anchor.MIN_INLIERS:
                continue
            zi, zj = bilinear(depth[i], xi), bilinear(depth[j], xj)
            valid_z = np.isfinite(zi) & (zi > 0) & np.isfinite(zj) & (zj > 0)
            if valid_z.sum() < anchor.MIN_INLIERS:
                continue
            xi, xj, zi, zj = xi[valid_z], xj[valid_z], zi[valid_z], zj[valid_z]
            if tok is not None:
                ti = bilinear(tok[i], (xi - 7.0) / 14.0)
                tj = bilinear(tok[j], (xj - 7.0) / 14.0)
                sim = np.sum(ti * tj, axis=1)
                keep_sim = sim > 0.60
                if keep_sim.sum() >= anchor.MIN_INLIERS:
                    xi, xj, zi, zj, sim = xi[keep_sim], xj[keep_sim], zi[keep_sim], zj[keep_sim], sim[keep_sim]
            else:
                sim = np.ones(len(xi))
            R_ji = rotations[j].T @ rotations[i]
            geo = anchor.pair_geometry(xi, xj, K[i], K[j], R_ji, pixel=1.2, least=1.0)
            if geo is None or geo["good"].sum() < anchor.MIN_INLIERS:
                continue
            g = geo["good"]
            if use_ratio:
                l_i, l_j = zi[g] * geo["pi_i"][g], zj[g] * geo["pi_j"][g]
                log_r = np.log(np.maximum(l_j, 1e-9) / np.maximum(l_i, 1e-9))
                med_r = np.median(log_r)
                mad_r = 1.4826 * np.median(np.abs(log_r - med_r)) + 0.02
                cons = np.abs(log_r - med_r) <= 2.5 * mad_r
                if cons.sum() < 10:
                    continue
                idx = np.where(g)[0][cons]
            else:
                idx = np.where(g)[0]
            w_m = (np.minimum(geo["parallax"][idx] / 5.0, 1.0) ** 2) * (np.clip(sim[idx], 0.3, 1.0) ** 2)
            pairs.append(dict(i=i, j=j, t=geo["t"], zi=zi[idx], zj=zj[idx],
                              pi_i=geo["pi_i"][idx], pi_j=geo["pi_j"][idx], weight=w_m))
    seen = np.zeros(n, bool)
    for p_item in pairs:
        seen[[p_item["i"], p_item["j"]]] = True
    if not seen.all():
        return anchor.calibrate(rgb, depth, K, keep, rotations, shape=False)
    lam = np.array([[w_median(p["zi"] * p["pi_i"], p["weight"]),
                     w_median(p["zj"] * p["pi_j"], p["weight"])] for p in pairs])
    rows, rhs = [], []
    for p, (li, lj) in zip(pairs, lam):
        row = np.zeros(n)
        row[p["i"]], row[p["j"]] = 1.0, -1.0
        wt = np.sqrt(p["weight"].sum())
        rows.append(wt * row)
        rhs.append(wt * np.log(lj / li))
    rows.append(np.full(n, 1e3))
    rhs.append(0.0)
    scales = np.exp(np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0])
    fixed = depth * scales[:, None, None]
    lam_s = np.array([np.sqrt(w_median(scales[p["i"]] * p["zi"] * p["pi_i"], p["weight"]) *
                              w_median(scales[p["j"]] * p["zj"] * p["pi_j"], p["weight"])) for p in pairs])
    A, b, wt = [], [], []
    for p, length in zip(pairs, lam_s):
        step = -rotations[p["j"]] @ p["t"] * length
        for axis in range(3):
            row = np.zeros(3 * n)
            row[3 * p["j"] + axis], row[3 * p["i"] + axis] = 1.0, -1.0
            A.append(row)
            b.append(step[axis])
            wt.append(np.sqrt(p["weight"].sum()))
    A, b, wt = np.array(A)[:, 3:], np.array(b), np.array(wt)
    weight = wt.copy()
    for _ in range(6):
        solution = np.linalg.lstsq(A * weight[:, None], b * weight, rcond=None)[0]
        resid = np.linalg.norm((A @ solution - b).reshape(-1, 3), axis=1)
        bound = 1.35 * np.median(resid) + 1e-12
        weight = wt * np.repeat(np.minimum(1.0, bound / np.maximum(resid, 1e-12)), 3)
    centres = np.concatenate([np.zeros((1, 3)), solution.reshape(-1, 3)])
    return dict(scales=scales, power=1.0, depth=fixed, centres=centres, pairs=len(pairs), points=0,
                matches=int(np.median([len(p["zi"]) for p in pairs])))


def eval_window(args):
    project, task = args
    import anchor
    import s1_head
    from learned_matches import pairs_of
    from w1_gate_role import pm, y1, z1
    w, _, _ = y1.window_of(project, task)
    p = z1.mono_prediction(project / MONO, "DA3", task["id"])
    z, K, c2w = np.asarray(p["z"], float), w["K"], np.asarray(p["c2w"], float)
    c2w = np.linalg.inv(c2w[0])[None] @ c2w
    t_c2w = np.linalg.inv(w["ref_c2w"][0])[None] @ w["ref_c2w"]
    ok = pm.valid(z)
    prob = s1_head.probs_of(task, "da3")
    tok = np.load(s1_head.DA3_DIR / "windows" / f"{task['id']}.npy")
    lg_file = project / "runs/PA_learned" / f"{task['id']}.npz"
    cal_lg = anchor.calibrate(w["rgb"], z, K, ok, c2w[:, :3, :3], shape=False, pairs_given=pairs_of(project, task["id"])) if lg_file.is_file() else None
    cals = {
        "model": None,
        "sift": anchor.calibrate(w["rgb"], z, K, ok, c2w[:, :3, :3], shape=False),
        "lg": cal_lg,
        "gate": calibrate_variant(w["rgb"], z, K, ok, c2w[:, :3, :3], probs=prob, tokens=tok, use_gate=True, use_klt=False, use_tok=False, use_ratio=False),
        "klt": calibrate_variant(w["rgb"], z, K, ok, c2w[:, :3, :3], probs=prob, tokens=tok, use_gate=True, use_klt=True, use_tok=False, use_ratio=False),
        "tok": calibrate_variant(w["rgb"], z, K, ok, c2w[:, :3, :3], probs=prob, tokens=tok, use_gate=True, use_klt=True, use_tok=True, use_ratio=False),
        "full": calibrate_variant(w["rgb"], z, K, ok, c2w[:, :3, :3], probs=prob, tokens=tok, use_gate=True, use_klt=True, use_tok=True, use_ratio=True),
    }
    row = dict(id=task["id"], trajectory=task["trajectory"], condition=task["condition"])
    for k, cal in cals.items():
        poses = c2w.copy()
        if cal is not None:
            poses[:, :3, 3] = cal["centres"]
        rp = pm.relative_pose(poses, w["ref_c2w"])
        row[f"{k}_done"] = 1 if (cal is not None or k == "model") else 0
        row[f"{k}_auc30"] = rp["auc30"]
        row[f"{k}_rta5"] = rp["rta5"]
        row[f"{k}_trans_deg"] = rp["trans_err_deg"]
        row[f"{k}_ate"] = pm.ate_cm(poses[:, :3, 3], t_c2w[:, :3, 3])
    return row


def long_win_job(args):
    project, task = args
    import acoustic
    import l3_long as l3
    import paper_metrics as pm
    import s1_head
    import y1_acoustic_writehead as y1
    w, p = l3.load(project, task)
    g, K, z = w["gt"].astype(np.float64), w["K"], p["z"].astype(np.float64)
    ok, objects = pm.valid(z), pm.valid(g)
    s0 = int(task["start"])
    tok_file = s1_head.DA3_DIR / f"{s1_head.stem(task['pool'], task['traj'], task['condition'])}.npy"
    tok = np.load(tok_file, mmap_mode="r")[s0:s0 + 8]
    cal = calibrate_variant(w["rgb"], z, K, ok, p["c2w"][:, :3, :3], probs=p["probs"].astype(float), tokens=tok)
    pose, depth = p["c2w"].copy(), z
    if cal:
        pose[:, :3, 3] = cal["centres"]
        depth = np.where(pm.valid(cal["depth"]), cal["depth"], 0.0)
    good = pm.valid(depth)
    fit = acoustic.calibrate(depth, K, good, y1.records(task))
    return task["id"], dict(c2w=pose, depth=depth.astype(np.float32), anchored=bool(cal),
                            gt=pm.window_scale(depth, g, objects & good),
                            asc=fit["scale"] if fit else np.nan, amb=bool(fit["ambiguous"]) if fit else True)


def run(project, processes):
    import mono_data as data
    tasks = data.cohort(project)
    start = time.time()
    with Pool(processes) as workers:
        wrows = list(workers.imap_unordered(eval_window, [(project, t) for t in tasks]))
    pd.DataFrame(wrows).to_csv(HERE / "P1_window_ablation.csv", index=False, encoding="utf-8-sig")
    print(f"81 development windows done in {time.time() - start:.0f}s", flush=True)


def report(project):
    d = pd.read_csv(HERE / "P1_window_ablation.csv")
    tur, clr = d[d.condition != "C00"], d[d.condition == "C00"]
    t_tur = tur.groupby("trajectory").mean(numeric_only=True)
    names = [
        ("model", "主干相机（DA3 原样）"),
        ("sift", "原 PA：全图 SIFT + 二点极线 RANSAC"),
        ("lg", "原 PA 换公开学习式匹配 DISK + LightGlue"),
        ("gate", "+ MG 可测性门控、去深度斜坡、双线性插值、视差加权"),
        ("klt", "+ SIFT 与双向亚像素光流（KLT）混合跟踪"),
        ("tok", "+ 冻结 DA3 特征余弦校验与加权"),
        ("full", "+ 双视图深度-视差比一致性滤波（新 PA+）"),
    ]
    lines = ["## 视差定位（PA）机制升级消融：单窗位姿（浑水 54 窗 + 清水 27 窗，9 条轨迹）", "",
             "| 方法 | 浑水锚定 | 浑水 AUC@30 % | 浑水 RTA@5 % | 浑水方向误差 ° | 浑水 ATE cm | 比原 PA 更好的轨迹（AUC / ATE） | 清水锚定 | 清水 AUC@30 % | 清水 ATE cm |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, label in names:
        if k in ("model", "sift"):
            wins = "—"
        else:
            w_auc = int((t_tur[f"{k}_auc30"] > t_tur["sift_auc30"]).sum())
            w_ate = int((t_tur[f"{k}_ate"] < t_tur["sift_ate"]).sum())
            wins = f"{w_auc}/9, {w_ate}/9"
        lines.append(f"| {label} | {int(tur[f'{k}_done'].sum())}/{len(tur)} | {100 * tur[f'{k}_auc30'].mean():.2f} | "
                     f"{100 * tur[f'{k}_rta5'].mean():.1f} | {tur[f'{k}_trans_deg'].mean():.2f} | {tur[f'{k}_ate'].mean():.3f} | {wins} | "
                     f"{int(clr[f'{k}_done'].sum())}/{len(clr)} | {100 * clr[f'{k}_auc30'].mean():.2f} | {clr[f'{k}_ate'].mean():.3f} |")
    (HERE / "视差定位消融.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "report"))
    parser.add_argument("project", type=Path)
    parser.add_argument("--processes", type=int, default=27)
    args = parser.parse_args()
    project = args.project.resolve()
    run(project, args.processes) if args.phase == "run" else report(project)


if __name__ == "__main__":
    main()
