"""R8 (rev. 2026-12-13): motion-segment evaluation against the CORRECTLY posed Pool_1 GT.

Fixes relative to the first version:
  * GT poses: c2w = inv(T_world_leftcam)  (the stored field is w2c) -> 228 k-point pool surface, not a
    2.3 M-point scrambled cloud (see r3_gt_cloud.py).
  * Registration: cameras start in the OpenCV frame of window 0, the pool is z-up. R_BASE maps one to the
    other; the search is a (x, y, yaw, scale) grid scored on the elevated landmarks (prism, pillars), with an
    open-water silent-ray penalty and trajectory continuity, followed by a bidirectional (cloud->GT and
    visible-GT->cloud) Sim(3) refinement so that scale cannot collapse on flat floor.
  * Recall target = z-buffered GT actually inside the camera frustums of the segment (same for all methods).

Output: real_eval/results/segments2/{metrics.csv, segments.csv, scale_choice.csv,
        <seg>__<method>.npz (cloud, colours, centres, poses_w, icp_scale, icp_rmse_cm),
        <seg>__gt.npz (<=3.0 m of the RIFT path), <seg>__gt_tight.npz (<=2.4 m)}
"""
from __future__ import annotations
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from _paths import ROOT as _ROOT, REAL_EVAL as _REAL, WEB_DIR as _WEB, CODE_DIR as _CODE
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy.spatial import cKDTree

HERE = _REAL
ROOT = _ROOT
for sub in ("code", "evidence/声学与写入头_20261125", "evidence/联合消融_20261126",
            "evidence/视觉尺度网_20261208", "evidence/视差定位优化_20261204",
            "evidence/语义写入头_20261203", "kimi3.1_test"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(_CODE))   # our fixed r3_gt_cloud wins over real_eval's
import paper_metrics as pm
from r4_eval import (vsp_model, chain_model, chain_paplus, build_cloud,
                     frames_of, METHODS, BASELINES, LABEL, rot_about)
from r3_gt_cloud import gt_colour_cloud

PACKETS, PREDS, CACHE, GT = HERE/"packets", HERE/"preds", HERE/"cache", HERE/"gt"
RES = HERE/"results"/"segments2"
STEP, TOL, FLOW_MIN = 4, 0.05, 0.35
H_IMG, W_IMG = 280, 504
# OpenCV camera (x right, y down, z fwd) -> pool world (x fwd, y left, z up)
R_BASE = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def veil_score(rgb):
    """Training-free veil z-score (paper eq. 2), per frame."""
    img = rgb.astype(np.float32)
    h, w = img.shape[1:3]
    out = np.zeros((len(img), h, w), np.float32)
    for f in range(len(img)):
        im = img[f]
        gray = im.mean(-1)
        loc = cv2.blur(gray, (7, 7))
        loc2 = cv2.blur(gray * gray, (7, 7))
        contrast = np.sqrt(np.maximum(loc2 - loc * loc, 0))
        flat = np.argsort(contrast.ravel())[: contrast.size // 5]
        b = np.median(im.reshape(-1, 3)[flat], axis=0)
        u = cv2.blur(np.abs(im - b).sum(-1), (7, 7))
        flatv = u.ravel()[flat]
        med, mad = np.median(flatv), 1.4826 * np.median(np.abs(flatv - np.median(flatv))) + 1e-6
        out[f] = (u - med) / mad
    return out


def moving_segments(diag, min_windows=6, gap=2):
    """Contiguous runs of moving windows (flow >= FLOW_MIN), merging gaps <= `gap` windows."""
    mv = diag.flow.values >= FLOW_MIN
    segs, cur, run_gap = [], None, 0
    for i, m in enumerate(mv):
        if m:
            if cur is None:
                cur = [i, i]
            else:
                cur[1] = i
            run_gap = 0
        elif cur is not None:
            run_gap += 1
            if run_gap > gap:
                segs.append(tuple(cur)); cur = None
    if cur is not None:
        segs.append(tuple(cur))
    return [(a, b) for a, b in segs if b - a + 1 >= min_windows]


def agreement_score(seg_tasks, pa, preds_da3, scales):
    """Label-free: mean |log depth ratio| on shared frames between adjacent windows."""
    tot, cnt = 0.0, 0
    for k in range(len(seg_tasks) - 1):
        d0 = pa[seg_tasks[k]["id"]]["depth"][4:] * scales[k]
        d1 = pa[seg_tasks[k + 1]["id"]]["depth"][:4] * scales[k + 1]
        good = pm.valid(d0) & pm.valid(d1)
        if good.sum() < 500:
            continue
        tot += float(np.abs(np.log(d0[good] / d1[good])).mean()); cnt += 1
    return tot / max(cnt, 1)


def gt_colour():
    """Pool_1 GT surface (c2w = inv(T_world_leftcam)) coloured with the C00 clear-water renders."""
    return gt_colour_cloud()


# ----------------------------------------------------------------------------------------------
class PoolGT:
    """Pool_1 GT plus the lookup structures used by the registration."""

    def __init__(self):
        self.pts, self.cols = gt_colour()
        self.tree = cKDTree(self.pts)
        self.z_fl = float(np.percentile(self.pts[:, 2], 15))        # floor height, about -0.18 m
        self.elev = self.pts[self.pts[:, 2] > self.z_fl + 0.16]
        self.elev_sub = self.elev[::2]
        self.elev_tree = cKDTree(self.elev)
        self.floor_xy_tree = cKDTree(self.pts[self.pts[:, 2] < self.z_fl + 0.08][:, :2])


def zbuf_frustum_idx(gt_pts, R_cw, c_w, K, zmax=2.5, cell=2):
    """Indices of the GT points that the camera (R_cw: cam->world rotation, centre c_w) actually sees:
    inside the image, 0.2 m < z < zmax, nearest point per cell x cell pixel block (occlusion culling)."""
    p = (gt_pts - c_w) @ R_cw
    m = (p[:, 2] > 0.2) & (p[:, 2] < zmax)
    if not m.any():
        return np.zeros(0, np.int64)
    idx_m = np.flatnonzero(m)
    p = p[m]
    u = np.rint(K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]).astype(int)
    v = np.rint(K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]).astype(int)
    ins = (u >= 0) & (u < W_IMG) & (v >= 0) & (v < H_IMG)
    idx_m, p, u, v = idx_m[ins], p[ins], u[ins], v[ins]
    if not len(p):
        return np.zeros(0, np.int64)
    gw = (W_IMG + cell - 1) // cell
    key = (v // cell) * gw + (u // cell)
    order = np.argsort(p[:, 2], kind="stable")
    _, first = np.unique(key[order], return_index=True)
    return idx_m[order[first]]


def symmetric_sim3_refine(G, source, poses, Ks_arr, s_init, R_init, t_init, iters_rigid=15, iters_sim=15):
    """Refine (s, R, t) mapping `source` (frame-0 camera coords) into the pool. Rigid iterations first, then
    similarity iterations with forward (cloud->GT) AND reverse (visible GT->cloud) correspondences."""
    rng = np.random.default_rng(0)
    sub = source if len(source) <= 25000 else source[rng.choice(len(source), 25000, replace=False)]
    s, R, t = float(s_init), R_init.copy(), t_init.copy()
    sample_f = sorted(set(np.linspace(0, len(poses) - 1, min(5, len(poses))).astype(int)))
    vis_gt = None
    for it in range(iters_rigid + iters_sim):
        with_scale = it >= iters_rigid
        P = s * sub @ R.T + t
        d_f, idx_f = G.tree.query(P, workers=-1)
        kf = d_f <= (0.12 if with_scale else 0.20)
        if kf.sum() < 100:
            kf = d_f <= max(0.25, float(np.quantile(d_f, 0.5)))
            if kf.sum() < 100:
                break
        S_l, T_l = [sub[kf]], [G.pts[idx_f[kf]]]
        if with_scale:
            if vis_gt is None or (it - iters_rigid) % 3 == 0:
                ii = [zbuf_frustum_idx(G.pts, R @ poses[fi][:3, :3], s * (poses[fi][:3, 3] @ R.T) + t, Ks_arr[fi])
                      for fi in sample_f]
                ii = np.unique(np.concatenate(ii)) if len(ii) else np.zeros(0, np.int64)
                vis_gt = G.pts[ii]
            if len(vis_gt) >= 100:
                d_r, idx_r = cKDTree(P).query(vis_gt, workers=-1)
                kr = d_r <= 0.15
                if kr.sum() >= 50:
                    rep = int(min(max(1, round(kf.sum() / max(kr.sum(), 1))), 8))
                    S_l.append(np.repeat(sub[idx_r[kr]], rep, axis=0))
                    T_l.append(np.repeat(vis_gt[kr], rep, axis=0))
        S_all, T_all = np.concatenate(S_l), np.concatenate(T_l)
        if with_scale:
            sn, Rn, tn = pm.umeyama(S_all, T_all, with_scale=True)
            if 0.5 * s_init <= sn <= 1.8 * s_init:
                s, R, t = sn, Rn, tn
        else:
            _, R, t = pm.umeyama(s * S_all, T_all, with_scale=False)
    P = s * sub @ R.T + t
    d_all, _ = G.tree.query(P, workers=-1)
    inl = d_all[d_all <= 0.12]
    rmse = float(np.sqrt(np.mean(inl ** 2))) if len(inl) >= 100 else float(np.sqrt(np.mean(np.sort(d_all)[: len(d_all) // 2] ** 2)))
    return rmse, s, R, t


def _heading_cost(R, poses, prev_end_fwd):
    if prev_end_fwd is None:
        return 0.0
    f0 = R @ poses[0][:3, 2]
    c = np.dot(f0[:2], prev_end_fwd[:2]) / (np.linalg.norm(f0[:2]) * np.linalg.norm(prev_end_fwd[:2]) + 1e-9)
    return 1.0 - float(np.clip(c, -1, 1))


def localize_segment(G, cloud, poses, keeps, Ks_arr, prev_end_xy=None, prev_end_fwd=None):
    """Find (s, R, t) of a segment inside Pool_1 without any GT-pose supervision from the video."""
    rng = np.random.default_rng(0)
    sub = cloud[rng.choice(len(cloud), min(len(cloud), 8000), replace=False)]
    sub0 = sub @ R_BASE.T
    z_fl_src = float(np.percentile(sub0[:, 2], 12))
    sub_e = sub[sub0[:, 2] > z_fl_src + 0.12]
    if len(sub_e) > 450:
        sub_e = sub_e[rng.choice(len(sub_e), 450, replace=False)]
    gx, gy = np.meshgrid(np.arange(-3.0, 3.1, 0.4), np.arange(-3.0, 3.1, 0.4))
    gxy = np.c_[gx.ravel(), gy.ravel()]
    gxy = gxy[G.floor_xy_tree.query(gxy)[0] < 0.3]
    yaws = np.linspace(0, 2 * np.pi, 36, endpoint=False)

    stage1 = []
    for s0 in (0.90, 1.0, 1.12):
        tz = G.z_fl - s0 * z_fl_src
        T_all = np.c_[gxy, np.full(len(gxy), tz)]
        for yaw in yaws:
            Rr = rot_about(2, yaw) @ R_BASE
            pe = (s0 * sub_e) @ Rr.T
            Q = (pe[None, :, :] + T_all[:, None, :]).reshape(-1, 3)
            de, _ = G.elev_tree.query(Q, workers=-1)
            med_e = np.median(de.reshape(len(gxy), len(pe)), axis=1) if len(pe) else np.full(len(gxy), 0.5)
            cont = 0.0
            if prev_end_xy is not None:
                cont = cont + 0.035 * np.linalg.norm(gxy - prev_end_xy, axis=1)
            cont = cont + 0.05 * _heading_cost(Rr, poses, prev_end_fwd)
            sc1 = med_e + cont
            for mi in np.argsort(sc1)[:4]:
                stage1.append((float(sc1[mi]), float(med_e[mi]), s0, Rr, T_all[mi]))
    stage1.sort(key=lambda x: x[0])

    sample_f = sorted(set([0, len(poses) // 2, len(poses) - 1]))
    stage2 = []
    for sc1, med_e, s0, Rr, tt in stage1[:50]:
        viol, miss = 0.0, 0.0
        for fi in sample_f:
            R_cw = Rr @ poses[fi][:3, :3]
            c_w = s0 * (poses[fi][:3, 3] @ Rr.T) + tt
            p_cam = (G.elev_sub - c_w) @ R_cw
            ok_z = (p_cam[:, 2] > 0.25) & (p_cam[:, 2] < 2.2)
            if not ok_z.any():
                miss += 0.5; continue
            pc = p_cam[ok_z]; K = Ks_arr[fi]
            u = np.rint(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
            v = np.rint(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
            ins = (u >= 0) & (u < W_IMG) & (v >= 0) & (v < H_IMG)
            u, v = u[ins], v[ins]
            if not len(u):
                miss += 0.5; continue
            mask = np.zeros((H_IMG, W_IMG), bool); mask[v, u] = True
            viol += float((mask & (~keeps[fi])).sum()) / max(float(H_IMG * W_IMG) * 0.02, 1.0)
        cont = 0.0
        if prev_end_xy is not None:
            cont += 0.03 * float(np.linalg.norm(tt[:2] - prev_end_xy))
        cont += 0.05 * _heading_cost(Rr, poses, prev_end_fwd)
        stage2.append((med_e + 0.06 * viol + 0.05 * miss + cont, viol, s0, Rr, tt))
    stage2.sort(key=lambda x: x[0])

    best = None
    for _, viol0, s0, Rr, tt in stage2[:4]:
        rmse, s, R, t = symmetric_sim3_refine(G, cloud, poses, Ks_arr, s0, Rr, tt)
        sc_f = rmse + 0.025 * viol0 + 0.02 * _heading_cost(R, poses, prev_end_fwd)
        if best is None or sc_f < best[0]:
            best = (sc_f, rmse, s, R, t)
    return best[1:]


def score_cloud(G, al, gt_obs_pts):
    sub_a = al[:: max(1, len(al) // 300000)]
    acc_d, _ = G.tree.query(sub_a, workers=-1)
    comp_d, _ = cKDTree(al[:: max(1, len(al) // 150000)]).query(gt_obs_pts, workers=-1)
    prec, rec = float((acc_d <= TOL).mean()), float((comp_d <= TOL).mean())
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return acc_d, prec, rec, f1


def save_method(name, al, colours, centres_w, poses_w, s, rmse):
    step = max(1, len(al) // 200000)
    np.savez(RES / name, cloud=al[::step].astype(np.float32),
             colours=np.clip(colours[::step], 0, 255).astype(np.uint8),
             centres=centres_w.astype(np.float32), poses_w=poses_w.astype(np.float32),
             icp_scale=np.float32(s), icp_rmse_cm=np.float32(100 * rmse))


def main():
    RES.mkdir(parents=True, exist_ok=True)
    tasks = sorted(json.loads((PACKETS/"tasks.json").read_text()), key=lambda t: t["start"])
    diag = pd.read_csv(HERE/"results"/"diag_windows.csv")
    segs = moving_segments(diag)
    print("moving segments (window idx):", segs, flush=True)

    G = PoolGT()
    print(f"GT: {len(G.pts)} pts, extent {np.round(G.pts.max(0) - G.pts.min(0), 2)}, floor z {G.z_fl:.3f}", flush=True)

    predict_vsp = vsp_model()
    X = np.load(CACHE/"features.npy")
    mu, sg = predict_vsp(X)
    vsp_all = np.exp(mu)
    pa_all = {}
    for t in tasks:
        with np.load(CACHE/"pa"/f"{t['id']}.npz") as f:
            pa_all[t["id"]] = dict(c2w=f["c2w"].copy(), depth=f["depth"].astype(np.float64))

    met_rows, seg_rows, scale_rows = [], [], []
    prev_xy, prev_fwd = None, None
    for si, (a, b) in enumerate(segs):
        t_start = time.time()
        seg_tasks = tasks[a:b + 1]
        name = f"mseg{si+1}"
        fr = (seg_tasks[0]["start"], seg_tasks[-1]["start"] + 7)
        n = len(seg_tasks)
        print(f"=== {name}: windows {a}-{b} ({n}), frames {fr[0]}-{fr[1]} ({fr[0]/30:.0f}-{fr[1]/30:.0f}s) ===", flush=True)

        rgbs, Ks = {}, {}
        for t in seg_tasks:
            with np.load(PACKETS/f"{t['id']}.npz") as f:
                rgbs[t["id"]], Ks[t["id"]] = f["rgb"], f["K"]
        preds = {m: {t["id"]: dict(np.load(PREDS/m/f"{t['id']}.npz")) for t in seg_tasks} for m in BASELINES}

        flow = diag.flow.values[a:b + 1]
        static = flow < FLOW_MIN
        pa = {}
        for k, t in enumerate(seg_tasks):
            e = dict(c2w=pa_all[t["id"]]["c2w"].copy(), depth=pa_all[t["id"]]["depth"].copy())
            if static[k]:
                p = preds["DA3"][t["id"]]
                e["c2w"][:, :3, 3] = e["c2w"][0, :3, 3]
                e["depth"] = p["z"].astype(np.float64)
            pa[t["id"]] = e
        raw = vsp_all[a:b + 1].copy()
        sm = raw.copy()
        if static.any():
            mov_idx = np.flatnonzero(~static)
            for k in np.flatnonzero(static):
                j = mov_idx[np.argmin(np.abs(mov_idx - k))] if len(mov_idx) else k
                sm[k] = raw[j]
        mm = sm.copy()
        for k in range(n):
            lo, hi = max(0, k - 2), min(n, k + 3)
            mm[k] = np.median(sm[lo:hi])
        gl = np.full(n, float(np.median(sm)))
        variants = {"raw": raw, "guarded": sm, "movmed5": mm, "global": gl}
        scores = {v: agreement_score(seg_tasks, pa, preds["DA3"], s) for v, s in variants.items()}
        chosen = min(scores, key=scores.get)
        scales = variants[chosen]
        scale_rows.append(dict(seg=name, **{f"agree_{k}": v for k, v in scores.items()},
                               chosen=chosen, scale_median=float(np.median(scales)), n_static=int(static.sum())))

        Ks_arr = np.stack([Ks[t["id"]][i] for k, t in enumerate(seg_tasks) for i in range(frames_of(k, n))])
        rgb_arr = np.stack([rgbs[t["id"]][i] for k, t in enumerate(seg_tasks) for i in range(frames_of(k, n))])

        # ---- RIFT and its write-rule variants (same cameras, same depth) ----
        veil = {t["id"]: veil_score(rgbs[t["id"]]) for t in seg_tasks}
        rift_variants = {}
        centres, depths, keeps, poses = chain_paplus(seg_tasks, preds["DA3"], pa, scales)
        for vname in ("head", "head_veil", "head07"):
            if vname == "head":
                kp = keeps
            else:
                kp = keeps.copy()
                fi = 0
                for k, t in enumerate(seg_tasks):
                    probs = preds["DA3"][t["id"]]["probs"].astype(np.float64)
                    for i in range(frames_of(k, n)):
                        extra = (veil[t["id"]][i] > 5) if vname == "head_veil" else (probs[i] > 0.7)
                        kp[fi] = keeps[fi] & extra
                        fi += 1
            cloud, colours = build_cloud(depths, kp, poses, Ks_arr, rgb_arr)
            rift_variants[vname] = (cloud, colours)
            print(f"  RIFT[{vname}]: {len(cloud)} pts", flush=True)
        cloud_r, colours_r = rift_variants["head"]

        # ---- localise the segment in Pool_1 (RIFT) ----
        rmse_r, s_r, R_r, t_r = localize_segment(G, cloud_r, poses, keeps, Ks_arr, prev_xy, prev_fwd)
        cw_r = s_r * centres @ R_r.T + t_r
        prev_xy = cw_r[-1, :2].copy()
        prev_fwd = (R_r @ poses[-1][:3, 2]).copy()
        print(f"  RIFT localised: s={s_r:.3f} rmse={100*rmse_r:.1f}cm cam0={np.round(cw_r[0],2)} camN={np.round(cw_r[-1],2)}", flush=True)

        # observable GT: z-buffered GT inside the camera frustums of the registered RIFT path
        sample_all = sorted(set(np.linspace(0, len(poses) - 1, min(16, len(poses))).astype(int)))
        ii = np.unique(np.concatenate([
            zbuf_frustum_idx(G.pts, R_r @ poses[fi][:3, :3], cw_r[fi], Ks_arr[fi]) for fi in sample_all]))
        gt_obs = G.pts[ii]
        print(f"  observable GT: {len(gt_obs)} pts", flush=True)

        reg = {}
        # RIFT (+ variants reusing the same transform)
        for vname, key in (("head", "RIFT"), ("head_veil", "RIFT_head_veil"), ("head07", "RIFT_head07")):
            cloud, colours = rift_variants[vname]
            al = s_r * cloud @ R_r.T + t_r
            acc_d, prec, rec, f1 = score_cloud(G, al, gt_obs)
            met_rows.append(dict(seg=name, method=key, n_points=len(al), icp_scale=s_r, icp_rmse_cm=100 * rmse_r,
                                 acc_cm=100 * acc_d.mean(), precision5=prec, recall5=rec, f1_5=f1))
            poses_w = poses.copy()
            poses_w[:, :3, :3] = R_r @ poses[:, :3, :3]
            poses_w[:, :3, 3] = cw_r
            save_method(f"{name}__{key}.npz", al, colours, cw_r, poses_w, s_r, rmse_r)
            print(f"    {key}: P@5={100*prec:.1f}% R@5={100*rec:.1f}% F1={100*f1:.1f}% acc={100*acc_d.mean():.1f}cm n={len(al)}", flush=True)

        # baselines: own cameras/depth, confidence write rule, refined from the RIFT transform
        z_fl_r = float(np.percentile((cloud_r[::20] @ R_BASE.T)[:, 2], 12))
        for m in BASELINES:
            def write_fn(p):
                ok = pm.valid(p["z"])
                thr = np.percentile(p["conf"][ok], 5)
                return ok & (p["conf"] >= thr)
            centres_m, depths_m, keeps_m, poses_m = chain_model(seg_tasks, preds[m], write_fn)
            cloud_m, colours_m = build_cloud(depths_m, keeps_m, poses_m, Ks_arr, rgb_arr)
            if len(cloud_m) < 1000:
                continue
            z_fl_m = float(np.percentile((cloud_m[::20] @ R_BASE.T)[:, 2], 12))
            s_m0 = s_r * (z_fl_r / min(z_fl_m, -1e-3))
            if not np.isfinite(s_m0) or s_m0 <= 0:
                s_m0 = s_r
            rmse_m, s_m, R_m, t_m = symmetric_sim3_refine(G, cloud_m, poses_m, Ks_arr, s_m0, R_r, t_r)
            al = s_m * cloud_m @ R_m.T + t_m
            cw_m = s_m * centres_m @ R_m.T + t_m
            acc_d, prec, rec, f1 = score_cloud(G, al, gt_obs)
            met_rows.append(dict(seg=name, method=m, n_points=len(al), icp_scale=s_m, icp_rmse_cm=100 * rmse_m,
                                 acc_cm=100 * acc_d.mean(), precision5=prec, recall5=rec, f1_5=f1))
            poses_w = poses_m.copy()
            poses_w[:, :3, :3] = R_m @ poses_m[:, :3, :3]
            poses_w[:, :3, 3] = cw_m
            save_method(f"{name}__{m}.npz", al, colours_m, cw_m, poses_w, s_m, rmse_m)
            print(f"    {LABEL[m]}: s={s_m:.3f} rmse={100*rmse_m:.1f}cm P@5={100*prec:.1f}% R@5={100*rec:.1f}% F1={100*f1:.1f}% acc={100*acc_d.mean():.1f}cm", flush=True)

        # coloured GT crops around the RIFT path
        dpath = cKDTree(cw_r).query(G.pts, workers=-1)[0]
        for suffix, rad in (("gt", 3.0), ("gt_tight", 2.4)):
            keep = dpath <= rad
            np.savez(RES / f"{name}__{suffix}.npz", cloud=G.pts[keep].astype(np.float32), colours=G.cols[keep])
        np.savez(RES / f"{name}__gt_obs.npz", cloud=gt_obs.astype(np.float32))
        seg_rows.append(dict(seg=name, windows=n, frames=fr[1] - fr[0] + 1,
                             t0=fr[0] / 30, t1=fr[1] / 30, n_static=int(static.sum()),
                             scale_chosen=chosen, scale_median=float(np.median(scales))))
        print(f"  {name} done in {time.time()-t_start:.0f}s", flush=True)
        pd.DataFrame(met_rows).to_csv(RES / "metrics.csv", index=False)
        pd.DataFrame(seg_rows).to_csv(RES / "segments.csv", index=False)
        pd.DataFrame(scale_rows).to_csv(RES / "scale_choice.csv", index=False)

    print("saved:", RES)


if __name__ == "__main__":
    main()
