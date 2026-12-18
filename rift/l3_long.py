"""Stage 3c/3d. Whole-trajectory maps from overlapping eight-frame windows (L3: cameras; K2: chained metric scale).

windows  (CPU)  Per long window (data/long + runs/L3/da3): the backbone cameras and depth, the parallax-anchored cameras
                and depth (PA, every pixel with a depth may carry features), the ground-truth median scale of each, and the
                sonar scale of each (ASC alone, and ASC with the previous window's scale as prior). runs/L3/windows/<id>.npz
chain    (CPU)  Per trajectory and water setting: windows are chained through the frame they share (frame STEP of window k is
                frame 0 of window k+1). Each window contributes its first STEP frames (the last window all of them), written
                where the write head says p > 0.5. The map is compared with the true visible surface of all frames in the
                frame of the first camera, with no alignment of any kind; camera positions likewise (drift), and after one
                similarity alignment of the whole trajectory (ATE). Variants: cameras {model, pa} x scale {gt, asc, asc_chain}.
report          L3_长序列.md

    python code/l3_long.py windows <project root> [--processes 27]
    python code/l3_long.py chain   <project root> [--processes 18]
    python code/l3_long.py report  <project root>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evidence" / "联合消融_20261126"))
sys.path.insert(0, str(HERE.parent / "evidence" / "声学与写入头_20261125"))
STEP = 4
OUT = "runs/L3"


def load(project, task):
    with np.load(project / "data/long" / f"{task['id']}.npz") as f:
        w = {k: f[k] for k in f.files}
    with np.load(project / OUT / "da3" / f"{task['id']}.npz") as f:
        p = {k: f[k] for k in f.files}
    p["c2w"] = np.linalg.inv(p["c2w"][0])[None] @ p["c2w"]
    return w, p


def window_job(args):
    project, task = args
    import acoustic
    import anchor
    import paper_metrics as pm
    import y1_acoustic_writehead as y1
    dest = project / OUT / "windows" / f"{task['id']}.npz"
    if dest.is_file():
        return task["id"]
    w, p = load(project, task)
    g, K, z = w["gt"].astype(np.float64), w["K"], p["z"].astype(np.float64)
    ok, objects = pm.valid(z), pm.valid(g)
    recs = y1.records(task)
    out = dict(c2w_model=p["c2w"], anchored=False)
    cal = anchor.calibrate(w["rgb"], z, K, ok, p["c2w"][:, :3, :3], shape=False)
    pa = p["c2w"].copy()
    depth_pa = z
    if cal:
        pa[:, :3, 3] = cal["centres"]
        depth_pa = np.where(pm.valid(cal["depth"]), cal["depth"], 0.0)
        out["anchored"] = True
    out.update(c2w_pa=pa, depth_pa=depth_pa.astype(np.float32))
    for name, depth in (("model", z), ("pa", depth_pa)):
        good = pm.valid(depth)
        out[f"gt_{name}"] = pm.window_scale(depth, g, objects & good)
        fit = acoustic.calibrate(depth, K, good, recs)
        out[f"asc_{name}"] = fit["scale"] if fit else np.nan
        out[f"amb_{name}"] = bool(fit["ambiguous"]) if fit else True
    np.savez(dest, **out)
    return task["id"]


def learned_job(args):
    """PA with DISK + LightGlue matches (code/learned_matches.py) instead of SIFT: the palg camera variant."""
    project, task = args
    import acoustic
    import anchor
    import paper_metrics as pm
    import y1_acoustic_writehead as y1
    from learned_matches import pairs_of
    dest = project / OUT / "windows_lg" / f"{task['id']}.npz"
    if dest.is_file():
        return task["id"]
    w, p = load(project, task)
    g, K, z = w["gt"].astype(np.float64), w["K"], p["z"].astype(np.float64)
    ok, objects = pm.valid(z), pm.valid(g)
    cal = anchor.calibrate(w["rgb"], z, K, ok, p["c2w"][:, :3, :3], shape=False, pairs_given=pairs_of(project, task["id"]))
    pose, depth = p["c2w"].copy(), z
    if cal:
        pose[:, :3, 3] = cal["centres"]
        depth = np.where(pm.valid(cal["depth"]), cal["depth"], 0.0)
    good = pm.valid(depth)
    fit = acoustic.calibrate(depth, K, good, y1.records(task))
    np.savez(dest, c2w_palg=pose, depth_palg=depth.astype(np.float32), anchored_palg=bool(cal), gt_palg=pm.window_scale(depth, g, objects & good),
             asc_palg=fit["scale"] if fit else np.nan, amb_palg=bool(fit["ambiguous"]) if fit else True)
    return task["id"]


def windows_learned(project, processes):
    (project / OUT / "windows_lg").mkdir(parents=True, exist_ok=True)
    tasks = json.loads((project / "data/long/tasks.json").read_text())
    start = time.time()
    with Pool(processes) as workers:
        for n, _ in enumerate(workers.imap_unordered(learned_job, [(project, t) for t in tasks]), 1):
            if n % 27 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}] {time.time() - start:.0f}s", flush=True)


def summary(project, wid):
    s = dict(np.load(project / OUT / "windows" / f"{wid}.npz"))
    for sub in ("windows_lg", "windows_plus"):
        extra = project / OUT / sub / f"{wid}.npz"
        if extra.is_file():
            s.update(dict(np.load(extra)))
    return s


def plus_job(args):
    """Upgraded PA+ (MG + ramp gating, SIFT + bidirectional sub-pixel KLT, DA3 token verification, depth-parallax ratio consensus)."""
    project, task = args
    import acoustic
    import paper_metrics as pm
    import y1_acoustic_writehead as y1
    sys.path.insert(0, str(project / "evidence" / "语义写入头_20261203"))
    sys.path.insert(0, str(project / "evidence" / "视差定位优化_20261204"))
    import s1_head
    from p1_pa_upgrade import calibrate_variant
    dest = project / OUT / "windows_plus" / f"{task['id']}.npz"
    if dest.is_file():
        return task["id"]
    w, p = load(project, task)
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
    np.savez(dest, c2w_paplus=pose, depth_paplus=depth.astype(np.float32), anchored_paplus=bool(cal),
             gt_paplus=pm.window_scale(depth, g, objects & good),
             asc_paplus=fit["scale"] if fit else np.nan, amb_paplus=bool(fit["ambiguous"]) if fit else True)
    return task["id"]


def windows_plus(project, processes):
    (project / OUT / "windows_plus").mkdir(parents=True, exist_ok=True)
    tasks = json.loads((project / "data/long/tasks.json").read_text())
    start = time.time()
    with Pool(processes) as workers:
        for n, _ in enumerate(workers.imap_unordered(plus_job, [(project, t) for t in tasks]), 1):
            if n % 27 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}] {time.time() - start:.0f}s", flush=True)


def windows(project, processes):
    (project / OUT / "windows").mkdir(parents=True, exist_ok=True)
    tasks = json.loads((project / "data/long/tasks.json").read_text())
    start = time.time()
    with Pool(processes) as workers:
        for n, _ in enumerate(workers.imap_unordered(window_job, [(project, t) for t in tasks]), 1):
            if n % 27 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}] {time.time() - start:.0f}s", flush=True)


def chain_job(args):
    project, key, tasks = args
    import paper_metrics as pm
    import paper_table as pt
    import z1_joint as z1
    from scipy.spatial import cKDTree
    tasks = sorted(tasks, key=lambda t: t["start"])
    loaded = [(t, *load(project, t), summary(project, t["id"])) for t in tasks]
    # Truth: every frame once, true poses relative to the first frame of the trajectory.
    frames, poses, depths, Ks = [], [], [], []
    for k, (t, w, p, s) in enumerate(loaded):
        take = range(FRAMES_OF(k, len(loaded)))
        for i in take:
            frames.append((k, i))
            poses.append(w["ref_c2w"][i])
            depths.append(w["gt"][i].astype(np.float64))
            Ks.append(w["K"][i])
    poses = np.linalg.inv(poses[0])[None] @ np.asarray(poses)
    depths, Ks = np.asarray(depths), np.asarray(Ks)
    truth = pt.thin(pt.world(depths, Ks, pm.valid(depths), poses))
    tree = cKDTree(truth)
    rows, wrows = [], []
    paths = {"truth": poses[:, :3, 3]}
    T = len(poses)
    for cams in [c for c in ("model", "pa", "palg", "paplus") if f"gt_{c}" in loaded[0][3]]:
        factors = window_scales(loaded, cams)
        for k, (t, *_rest, s) in enumerate(loaded):
            wrows.append(dict(id=t["id"], trajectory=t["trajectory"], condition=t["condition"], cams=cams, ambiguous=bool(s[f"amb_{cams}"]),
                              has_fit=bool(np.isfinite(s[f"asc_{cams}"])), **{f"err_{v}": abs(np.log(f[k] / float(s[f"gt_{cams}"]))) for v, f in factors.items()}))
        for scale, f_all in factors.items():
            if cams == "paplus":
                G = np.eye(4)
                p_out = [None] * T
                prev_g = None
                d_stack, p_stack = [[] for _ in range(T)], [[] for _ in range(T)]
                for k, (t, w, p, s) in enumerate(loaded):
                    f = f_all[k]
                    local = s["c2w_paplus"].copy()
                    local[:, :3, 3] *= f
                    depth = s["depth_paplus"].astype(np.float64) * f
                    prob = p["probs"].astype(np.float64)
                    for i in range(8):
                        d_stack[STEP * k + i].append(depth[i])
                        p_stack[STEP * k + i].append(prob[i])
                    if k > 0:
                        dRs = [prev_g[STEP + m, :3, :3] @ local[m, :3, :3].T for m in range(8 - STEP)]
                        U, _, Vt = np.linalg.svd(sum(dRs))
                        R_g = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
                        t_g = np.mean([prev_g[STEP + m, :3, 3] - R_g @ local[m, :3, 3] for m in range(8 - STEP)], axis=0)
                        G = np.eye(4)
                        G[:3, :3], G[:3, 3] = R_g, t_g
                    placed = G[None] @ local
                    for i in range(8):
                        idx = STEP * k + i
                        if p_out[idx] is None:
                            p_out[idx] = placed[i].copy()
                        else:
                            alpha = (i + 1) / float(8 - STEP + 1)
                            c_b = (1 - alpha) * p_out[idx][:3, 3] + alpha * placed[i, :3, 3]
                            U, _, Vt = np.linalg.svd((1 - alpha) * p_out[idx][:3, :3] + alpha * placed[i, :3, :3])
                            p_out[idx] = np.eye(4)
                            p_out[idx][:3, :3] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
                            p_out[idx][:3, 3] = c_b
                    prev_g = placed
                cloud_pose = np.asarray(p_out)
                centres = cloud_pose[:, :3, 3]
                cloud_depth = np.zeros((T, *depths.shape[1:]))
                keep = np.zeros((T, *depths.shape[1:]), bool)
                for idx in range(T):
                    if len(d_stack[idx]) == 1:
                        cloud_depth[idx] = d_stack[idx][0]
                        keep[idx] = (p_stack[idx][0] > 0.5) & pm.valid(cloud_depth[idx])
                    else:
                        d0, d1 = d_stack[idx][0], d_stack[idx][1]
                        p0, p1 = p_stack[idx][0], p_stack[idx][1]
                        both = pm.valid(d0) & pm.valid(d1)
                        agree = both & (np.abs(d0 - d1) <= 0.10 * np.maximum(0.5 * (d0 + d1), 0.2))
                        cloud_depth[idx] = np.where(agree, 0.5 * (d0 + d1), d1)
                        keep[idx] = (0.5 * (p0 + p1) > 0.5) & agree
            else:
                G = np.eye(4)
                centres, cloud_depth, cloud_pose, keep = [], [], [], []
                for k, (t, w, p, s) in enumerate(loaded):
                    f = f_all[k]
                    local = s[f"c2w_{cams}"].copy()
                    local[:, :3, 3] *= f
                    depth = (p["z"].astype(np.float64) if cams == "model" else s[f"depth_{cams}"].astype(np.float64)) * f
                    write = (p["probs"].astype(np.float32) > 0.5) & pm.valid(depth)
                    for i in range(FRAMES_OF(k, len(loaded))):
                        placed = G @ local[i]
                        centres.append(placed[:3, 3])
                        cloud_depth.append(depth[i])
                        cloud_pose.append(placed)
                        keep.append(write[i])
                    G = G @ local[STEP]
                centres = np.asarray(centres)
            paths[f"{cams}_{scale}"] = centres
            cloud = pt.thin(pt.world(np.asarray(cloud_depth), Ks, np.asarray(keep), np.asarray(cloud_pose)))
            true_centres = poses[:, :3, 3]
            drift = 100 * np.linalg.norm(centres - true_centres, axis=1)
            row = dict(pool=tasks[0]["pool"], traj=tasks[0]["traj"], trajectory=tasks[0]["trajectory"], condition=tasks[0]["condition"],
                       cams=cams, scale=scale, windows=len(loaded), frames=len(centres), anchored=int(sum(bool(s.get(f"anchored_{cams}", s["anchored"])) for *_, s in loaded)),
                       drift_mean=float(drift.mean()), drift_end=float(drift[-1]), ate=pm.ate_cm(centres, true_centres),
                       length=float(np.sum(np.linalg.norm(np.diff(true_centres, axis=0), axis=1))))
            row.update(z1.map_scores(cloud, truth, tree, "map_"))
            rows.append(row)
    (project / OUT / "paths").mkdir(parents=True, exist_ok=True)
    np.savez(project / OUT / "paths" / f"{'__'.join(key)}.npz", **paths)
    return key, rows, wrows


def window_scales(loaded, cams, reach=1):
    """Metric factor of every window under each scale variant.

    gt         ground-truth median scale (isolates the cameras)
    asc        the window's own ASC fit; a window without any fit keeps the previous factor
    asc_pool   K2: the overlap frames give the depth ratio of neighbouring windows, so every ASC fit within `reach` windows
               is an estimate of this window's factor; their median. Chained ratios carry about 4% error each, so wider
               reaches and keeping only unambiguous fits were worse on the development windows.
    """
    import paper_metrics as pm
    n = len(loaded)
    depth = [p["z"].astype(np.float64) if cams == "model" else s[f"depth_{cams}"].astype(np.float64) for _, _, p, s in loaded]
    log_unit = np.zeros(n)                                   # log of window k's depth unit relative to window 0
    for k in range(1, n):
        a, b = depth[k - 1][STEP:], depth[k][:8 - STEP]
        good = pm.valid(a) & pm.valid(b)
        log_unit[k] = log_unit[k - 1] + (np.log(np.median(b[good] / a[good])) if good.sum() > 100 else 0.0)
    asc = np.array([float(s[f"asc_{cams}"]) for *_, s in loaded])
    out = {"gt": np.array([float(s[f"gt_{cams}"]) for *_, s in loaded])}
    own, last = np.empty(n), 1.0
    for k in range(n):
        own[k] = last = asc[k] if np.isfinite(asc[k]) else last
    out["asc"] = own
    pooled = np.empty(n)
    for k in range(n):
        near = np.arange(max(0, k - reach), min(n, k + reach + 1))
        use = near[np.isfinite(asc[near])]
        # metric depth = factor_j * z_j and z_j = exp(log_unit_j - log_unit_k) * z_k on the same surface
        pooled[k] = np.exp(np.median(np.log(asc[use]) + log_unit[use] - log_unit[k])) if len(use) else own[k]
    out["asc_pool"] = pooled
    return out


def FRAMES_OF(k, count):
    return 8 if k == count - 1 else STEP


def chain(project, processes):
    tasks = json.loads((project / "data/long/tasks.json").read_text())
    groups = {}
    for t in tasks:
        groups.setdefault((t["pool"], t["traj"], t["condition"]), []).append(t)
    rows, wrows, start = [], [], time.time()
    with Pool(processes) as workers:
        for n, (key, part, wpart) in enumerate(workers.imap_unordered(chain_job, [(project, k, ts) for k, ts in groups.items()]), 1):
            rows += part
            wrows += wpart
            pd.DataFrame(rows).to_csv(project / OUT / "L3_trajectories.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(wrows).to_csv(project / OUT / "L3_window_scales.csv", index=False, encoding="utf-8-sig")
            print(f"[{n}/{len(groups)}] {'/'.join(key)} {time.time() - start:.0f}s", flush=True)


def report(project):
    d = pd.read_csv(project / OUT / "L3_trajectories.csv")
    lines = [f"## 长序列：整条轨迹的地图（DA3，浑水 C04+C03，{d.trajectory.nunique()} 条轨迹 × 2 种浑水；写入头 p>0.5）", "",
             "窗口经共享帧首尾相接；地图与真实可见表面在第一帧相机坐标系里直接比较，不做任何对齐。漂移 = 相机位置与真值的平均距离（同样不对齐）；ATE = 整条轨迹做一次相似对齐后的误差。", "",
             "| 相机 | 尺度 | 地图精度 % | 地图完整度 % | 地图 F@5 % | 地图 F@10 % | 倒角距离 cm | 平均漂移 cm | 终点漂移 cm | ATE cm |", "|" + "---|" * 10]
    names = {"model": "主干相机", "pa": "视差定位（原 PA：SIFT + 单帧串联）", "palg": "视差定位（学习式匹配 DISK + LightGlue）",
             "paplus": "视差定位升级版（PA+：门控+KLT+DA3特征+重叠SE(3)与深度融合）"}
    names = {k: v for k, v in names.items() if (d.cams == k).any()}
    scales = {"gt": "每窗真值尺度（只比相机）", "asc": "每窗超声定尺度", "asc_pool": "超声定尺度，相邻窗口串联汇总（K2）"}
    for scale in scales:
        for cams in names:
            p = d[(d.cams == cams) & (d.scale == scale)]
            lines.append(f"| {names[cams]} | {scales[scale]} | {100 * p.map_p5.mean():.1f} | {100 * p.map_r5.mean():.1f} | {100 * p.map_f5.mean():.1f} | "
                         f"{100 * p.map_f10.mean():.1f} | {p.map_chamfer.mean():.1f} | {p.drift_mean.mean():.1f} | {p.drift_end.mean():.1f} | {p.ate.mean():.2f} |")
    lines.append("")
    for scale in scales:
        pairs = [("model", c) for c in names if c != "model"] + ([("pa", "palg")] if "palg" in names else []) + ([("pa", "paplus")] if "paplus" in names else [])
        for a_cam, b_cam in pairs:
            a = d[(d.cams == a_cam) & (d.scale == scale)].set_index(["trajectory", "condition"])
            b = d[(d.cams == b_cam) & (d.scale == scale)].set_index(["trajectory", "condition"])
            for col, text, sign in (("map_f5", "地图 F@5", 1), ("drift_mean", "平均漂移", -1), ("ate", "ATE", -1)):
                delta = sign * (b[col] - a[col])
                by = delta.groupby(level=0).mean()
                lines.append(f"{scales[scale]}：{names[b_cam]} 对 {names[a_cam]}，{text} 平均 {sign * (100 if col == 'map_f5' else 1) * delta.mean():+.2f}，"
                             f"更好 {int((delta > 0).sum())}/{len(delta)} 条序列、{int((by > 0).sum())}/{len(by)} 条轨迹。")
        lines.append("")
    s = pd.read_csv(project / OUT / "L3_window_scales.csv")
    lines += ["### 每窗米制尺度（K2）", "", f"{s.id.nunique()} 个重叠窗口。尺度误差 = |log(估计尺度 / 真值中值尺度)|。单窗定不出或自检判为歧义的窗口："
              f"主干深度 {int((s[s.cams == 'model'].ambiguous).sum())} 个，PA 深度 {int((s[s.cams == 'pa'].ambiguous).sum())} 个。", "",
              "| 深度 | 尺度来源 | 平均误差 % | 中位误差 % | 超过 30% 的窗口 | 歧义窗口上的平均误差 % | 平均误差低于 10% 的轨迹 |", "|---|---|---|---|---|---|---|"]
    for cams in names:
        for v in ("asc", "asc_pool"):
            p = s[s.cams == cams]
            e = p[f"err_{v}"]
            by = e.groupby(p.trajectory).mean()
            lines.append(f"| {names[cams]} | {scales[v]} | {100 * e.mean():.1f} | {100 * e.median():.1f} | {int((e > np.log(1.3)).sum())}/{len(e)} | "
                         f"{100 * e[p.ambiguous].mean():.1f} | {int((by < np.log(1.1)).sum())}/{len(by)} |")
    lines.append("")
    (project / OUT / "L3_长序列.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("windows", "learned", "plus", "chain", "report"))
    parser.add_argument("project", type=Path)
    parser.add_argument("--processes", type=int, default=27)
    args = parser.parse_args()
    project = args.project.resolve()
    if args.phase == "windows":
        windows(project, args.processes)
    elif args.phase == "learned":
        windows_learned(project, args.processes)
    elif args.phase == "plus":
        windows_plus(project, args.processes)
    elif args.phase == "chain":
        chain(project, min(args.processes, 18))
    else:
        report(project)


if __name__ == "__main__":
    main()
