"""S3. Pixel-level visual metric distance & global scale head on frozen DA3 tokens + physical veil cues.

Tests the unified Mechanism-3 design:
  - When ultrasonic readings are absent (0 beams): the visual pixel network predicts per-pixel metric
    log-depth l_hat(x) and uncertainty s(x), pooling against DA3's relative depth z(x) on MG-measurable
    pixels to calibrate the global metric scale alpha_vis while 100% preserving DA3's 3D relative shape.
  - When ultrasonic readings are present (full 24 beams or degraded 1 beam): unified MAP objective combines
    ASC's cone set cost with a quadratic log-prior gamma * (log s - log alpha_vis)^2 (degenerating smoothly
    to alpha_vis when echoes = 0).

Compares TWO direct supervision signals (zero pseudo-labels):
  1. gt_sup     Direct dense pixel ground-truth depth g(x) from simulation.
  2. sonar_sup  Direct sparse ultrasonic hardware range readings rho_{t,k} ONLY (no dense depth GT touched):
                exact ray-sphere intersection ||d * r(u,v) - c_k|| = rho_{t,k} on the foreground 6-deg cone
                pixels + silent-cone hinge penalty + within-frame scale consistency.

Evaluated under TWO generalization splits across all 54 turbid development windows (C04, C03):
  1. LOSO       Leave-One-Scene-Out (3 folds: train on 2 pools, zero-shot test on the unseen 3rd pool).
  2. LOTO       Leave-One-Trajectory-Out (9 folds: hold out all conditions of test trajectory).

Usage:
  python evidence/视觉尺度网_20261208/s3_visual_scale.py train  . [--epochs 8]
  python evidence/视觉尺度网_20261208/s3_visual_scale.py eval   . [--processes 27]
  python evidence/视觉尺度网_20261208/s3_visual_scale.py report .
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
ROOT = HERE.parent.parent
for sub in (
    "code",
    "evidence/水体识别定位_20261203",
    "evidence/语义写入头_20261203",
    "evidence/深度形状_20261204",
    "evidence/视差定位优化_20261204",
):
    sys.path.insert(0, str(ROOT / sub))

import s1_head as s1  # noqa: E402

DEPTH_DIR = ROOT / "evidence/深度形状_20261204/depth"
PRED_DIR = HERE / "preds"
WEIGHT_DIR = HERE / "weights"
MONO = "runs/M1/32c866c2c1fc13cd"
K_CAM = np.array(
    [[176.05870413780212, 0.0, 229.55451774597168],
     [0.0, 173.8851398891873, 144.1350860595703],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def build_sonar_targets(project: Path, pool: str, traj: str, frames: np.ndarray,
                        geo_rel: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build per-frame sparse metric depth targets (N, H, W) and silent-cone masks (N, H, W)
    purely from the 3 ultrasonic beam readings rho_{t,k} and camera intrinsics K (zero dense GT!).
    Uses exact 3D camera-to-sensor parallax set calibration (`acoustic.calibrate` + `acoustic.evidence`)
    on 8-frame chunks, keeping ONLY unambiguous echoes so side-lobe / multi-minimum readings never corrupt training."""
    import acoustic
    import sonar

    recs_all = sonar.load(project / "ultrasonic", pool, traj)
    ray = acoustic.rays(K_CAM, s1.HW)
    n = len(frames)
    target = np.zeros((n, *s1.HW), dtype=np.float32)
    silent = np.zeros((n, *s1.HW), dtype=bool)
    cos6 = float(np.cos(np.radians(6.0)))

    # Pass 1: gather unambiguous chunk scales across this sequence to disambiguate partial-echo chunks
    unamb_scales = []
    for s0 in range(0, n, 8):
        sl = slice(s0, min(s0 + 8, n))
        z_rel = np.exp(geo_rel[sl])
        K_cur = np.broadcast_to(K_CAM, (len(z_rel), 3, 3))
        ok = np.isfinite(z_rel) & (z_rel > 0)
        recs = [recs_all[str(fn)] for fn in frames[sl]]
        fit = acoustic.calibrate(z_rel, K_cur, ok, recs)
        if fit and (not fit["ambiguous"]) and fit["used"] >= 3:
            unamb_scales.append(fit["scale"])
    seq_prior = float(np.median(unamb_scales)) if unamb_scales else None

    # Pass 2: assign metric distances on unambiguous chunks (verified echo shells + solid measurable surface)
    for s0 in range(0, n, 8):
        sl = slice(s0, min(s0 + 8, n))
        z_rel = np.exp(geo_rel[sl])
        K_cur = np.broadcast_to(K_CAM, (len(z_rel), 3, 3))
        ok = np.isfinite(z_rel) & (z_rel > 0)
        recs = [recs_all[str(fn)] for fn in frames[sl]]
        fit = acoustic.calibrate(z_rel, K_cur, ok, recs, prior=seq_prior) if seq_prior else acoustic.calibrate(z_rel, K_cur, ok, recs)
        if fit and (not fit["ambiguous"]) and fit["used"] >= 2:
            d_son = (fit["scale"] * z_rel).astype(np.float32)
            ver, _ = acoustic.evidence(d_son.astype(np.float64), K_cur, recs, fit["agrees"])
            meas = (probs[sl] > 0.5) & ok & (~acoustic.ramps(z_rel))
            sup_mask = (ver & (probs[sl] > 0.3)) | meas
            target[sl] = np.where(sup_mask, d_son, 0.0)

    for i, fn in enumerate(frames):
        meas_i = probs[i] > 0.5
        for sen in recs_all[str(fn)]["sensors"]:
            if not sen["valid"]:
                c = np.asarray(sen["center_m"], dtype=np.float64)
                axis = np.asarray(sen["axis"], dtype=np.float64)
                off_mid = 1.5 * ray - c
                nrm = np.linalg.norm(off_mid, axis=-1)
                silent[i] |= ((off_mid @ axis) >= cos6 * nrm) & meas_i
    return target, silent


def _cache_sonar_one(job):
    project, k, pool, traj = job
    cache_dir = HERE / "sonar_targets"
    st_path = cache_dir / f"{k}.npz"
    if not st_path.is_file():
        frames = np.load(s1.FRAMES_DIR / f"{k}.npz")["frames"]
        geo = np.load(s1.DA3_DIR / f"geo_{k}.npy")[:, 0].astype(np.float64)
        probs = np.load(s1.PROBS_DIR / "da3" / f"{k}.npy").astype(np.float64)
        s_tgt, s_sil = build_sonar_targets(project, pool, traj, frames, geo, probs)
        np.savez_compressed(st_path, target=s_tgt, silent=s_sil)
    return k


def load_all_stems(project: Path) -> dict[str, dict]:
    """Load all 27 (pool, traj, cond) development stems with RGB, DA3 tokens, scale-free geo,
    MG probs, dense GT depth, and sparse ultrasonic targets."""
    cache_dir = HERE / "sonar_targets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (project, s1.stem(pool, traj, cond), pool, traj)
        for pool, trajs in s1.DEV.items()
        for traj in trajs
        for cond in s1.CONDITIONS
        if not (cache_dir / f"{s1.stem(pool, traj, cond)}.npz").is_file()
    ]
    if jobs:
        t0 = time.time()
        with Pool(min(27, len(jobs))) as workers:
            list(workers.imap_unordered(_cache_sonar_one, jobs))
        print(f"Built {len(jobs)} 3D-sonar target caches in {time.time()-t0:.1f}s", flush=True)
    stems = {}
    for pool, trajs in s1.DEV.items():
        for traj in trajs:
            for cond in s1.CONDITIONS:
                k = s1.stem(pool, traj, cond)
                f_npz = np.load(s1.FRAMES_DIR / f"{k}.npz")
                rgb = f_npz["rgb"]
                frames = f_npz["frames"]
                tok = np.load(s1.DA3_DIR / f"{k}.npy")
                geo = np.load(s1.DA3_DIR / f"geo_{k}.npy")[:, :1]      # scale-free log(z / median(z))
                probs = np.load(s1.PROBS_DIR / "da3" / f"{k}.npy")
                gt = np.load(DEPTH_DIR / f"{k}.npy")
                z_st = np.load(cache_dir / f"{k}.npz")
                stems[k] = dict(
                    pool=pool, traj=traj, trajectory=f"{pool}/{traj}", cond=cond,
                    frames=list(frames), rgb=rgb, tok=tok, geo=geo, probs=probs,
                    gt=gt, sonar_tgt=z_st["target"], sonar_sil=z_st["silent"],
                )
    return stems


def make_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ys, xs = np.mgrid[0:s1.HW[0], 0:s1.HW[1]].astype(np.float32)
    ray_uv = np.stack([(xs - K_CAM[0, 2]) / K_CAM[0, 0], (ys - K_CAM[1, 2]) / K_CAM[1, 1]], axis=0)  # (2, H, W)
    ray_norm = np.sqrt(ray_uv[0] ** 2 + ray_uv[1] ** 2 + 1.0)                                         # ||r(u,v)||

    class VisualScaleNet(nn.Module):
        """Lightweight ~1.43M-parameter pixel metric distance & uncertainty head on frozen DA3 tokens + turbidity context."""
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.register_buffer("ray_uv", torch.from_numpy(ray_uv)[None])       # (1, 2, H, W)
            self.register_buffer("ray_norm", torch.from_numpy(ray_norm)[None])   # (1, H, W)
            self.tokens = nn.Sequential(
                nn.Conv2d(2048, 256, 1), nn.GELU(),
                nn.Conv2d(256, 256, 3, padding=1), nn.GELU(),
            )
            # 11 physical pixel channels: norm_rgb(3) + veil_residual(3) + log_contrast9x9(1) + ray_uv(2) + geo_rel(1) + mg_prob(1)
            self.rgb_branch = nn.Sequential(
                nn.Conv2d(11, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
            )
            # Global turbidity & scene context: global token pool (2048) + [mg_mean, mg_std, con_mean, con_std, veil_B(3)] (7) -> 64
            self.global_ctx = nn.Sequential(
                nn.Linear(2048 + 7, 64), nn.GELU(),
                nn.Linear(64, 64), nn.GELU(),
            )
            self.fuse_in = nn.Sequential(nn.Conv2d(288, 64, 3, padding=1), nn.GELU())
            self.fuse_out = nn.Conv2d(64, 2, 1)
            nn.init.zeros_(self.fuse_out.weight)
            nn.init.constant_(self.fuse_out.bias, -0.2)

        def physical_cues(self, rgb_01, geo_rel, probs_map, flip=False):
            b, _, h, w = rgb_01.shape
            norm_rgb = (rgb_01 - self.mean) / self.std
            gray = rgb_01.mean(dim=1, keepdim=True)
            mu = F.avg_pool2d(gray, 9, stride=1, padding=4)
            var = (F.avg_pool2d(gray * gray, 9, stride=1, padding=4) - mu * mu).clamp(min=0.0)
            std9 = torch.sqrt(var + 1e-6)
            log_con = (torch.log(std9 + 1e-3) + 3.5) / 2.0
            flat_std = F.avg_pool2d(std9, 4, stride=4).flatten(1)
            q20 = torch.quantile(flat_std, 0.20, dim=1, keepdim=True)[..., None, None]
            smooth = (std9 <= q20).float()
            veil_B = (rgb_01 * smooth).sum((2, 3), keepdim=True) / smooth.sum((2, 3), keepdim=True).clamp(min=1.0)
            veil_res = (rgb_01 - veil_B) * 4.0
            ruv = self.ray_uv.expand(b, -1, -1, -1)
            if flip:
                ruv = ruv.flip(-1).clone()
                ruv[:, 0] = -ruv[:, 0]
            p_ch = probs_map[:, None]
            g_stats = torch.cat([
                p_ch.mean((2, 3)), p_ch.std((2, 3)),
                log_con.mean((2, 3)), log_con.std((2, 3)),
                veil_B[:, :, 0, 0],
            ], dim=1)                                                            # (b, 7)
            return torch.cat([norm_rgb, veil_res, log_con, ruv, geo_rel, p_ch], dim=1), g_stats

        def forward(self, rgb_u8, tok, geo_rel, probs_map, flip=False):
            b, h, w, _ = rgb_u8.shape
            rgb_01 = rgb_u8.permute(0, 3, 1, 2).float() / 255.0
            t = tok.permute(0, 3, 1, 2).float()
            p_map = probs_map.float()
            if flip:
                rgb_01 = rgb_01.flip(-1)
                t = t.flip(-1)
                geo_rel = geo_rel.flip(-1)
                p_map = p_map.flip(-1)
            cues, g_stats = self.physical_cues(rgb_01, geo_rel.float(), p_map, flip=flip)
            ctx = self.global_ctx(torch.cat([t.mean((2, 3)), g_stats], dim=1))[:, :, None, None]
            ft = F.interpolate(self.tokens(t), size=(h, w), mode="bilinear", align_corners=False)
            h_map = self.fuse_in(torch.cat([ft, self.rgb_branch(cues)], dim=1)) + ctx
            out = self.fuse_out(h_map).float()
            log_d = out[:, 0].clamp(-2.3, 2.7)                                   # 0.10 m .. 14.9 m
            log_s = out[:, 1].clamp(-2.5, 2.5)                                   # uncertainty log-sigma
            return log_d, log_s

    return VisualScaleNet()


def fit_fold(train_items: list[dict], mode: str, dev: str, epochs: int = 6, batch: int = 32, seed: int = 0):
    import torch

    with torch.cuda.device(dev):
        torch.manual_seed(seed)
        rgb = torch.cat([x["gpu"][dev]["rgb"] for x in train_items], dim=0)
        tok = torch.cat([x["gpu"][dev]["tok"] for x in train_items], dim=0)
        geo = torch.cat([x["gpu"][dev]["geo"] for x in train_items], dim=0)
        probs = torch.cat([x["gpu"][dev]["probs"] for x in train_items], dim=0)
        if mode == "gt":
            gt = torch.cat([x["gpu"][dev]["gt"] for x in train_items], dim=0)
        else:
            s_tgt = torch.cat([x["gpu"][dev]["sonar_tgt"] for x in train_items], dim=0)
            s_sil = torch.cat([x["gpu"][dev]["sonar_sil"] for x in train_items], dim=0)

        model = make_model().to(dev)
        n_total = int(rgb.shape[0])
        steps = max(epochs * (n_total // batch), 200)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.2e-3, total_steps=steps)
        gen = torch.Generator(device=dev).manual_seed(seed)

        model.train()
        for step in range(steps):
            idx = torch.randint(0, n_total, (batch,), generator=gen, device=dev)
            flip = (step & 1) == 1
            b_rgb = rgb.index_select(0, idx)
            b_tok = tok.index_select(0, idx)
            b_geo = geo.index_select(0, idx).float()
            b_prb = probs.index_select(0, idx).float()
            rel = b_geo[:, 0].flip(-1) if flip else b_geo[:, 0]
            meas = (b_prb.flip(-1) if flip else b_prb) > 0.5

            with torch.autocast("cuda", dtype=torch.bfloat16):
                log_d, log_s = model(b_rgb, b_tok, b_geo, b_prb, flip=flip)

            w = torch.exp(-log_s)
            w_meas = w * meas.float()
            alpha_pred = (w_meas * (log_d - rel)).sum((1, 2)) / w_meas.sum((1, 2)).clamp(min=1e-6)
            cons_num = (meas.float() * torch.abs(log_d - (rel + alpha_pred[:, None, None]))).sum((1, 2))
            cons_loss = (cons_num / meas.sum((1, 2)).clamp(min=1)).mean()

            if mode == "gt":
                b_gt = gt.index_select(0, idx).float()
                if flip:
                    b_gt = b_gt.flip(-1)
                vis = torch.isfinite(b_gt) & (b_gt > 0.05)
                log_g = torch.log(torch.where(vis, b_gt, torch.ones_like(b_gt)))
                nll = (torch.abs(log_d - log_g) * w + log_s) * vis.float()
                v_cnt = vis.sum((1, 2))
                has_v = (v_cnt > 50).float()
                pix_loss = ((nll.sum((1, 2)) / v_cnt.clamp(min=1)) * has_v).sum() / has_v.sum().clamp(min=1.0)
                alpha_gt = ((log_g - rel) * vis.float()).sum((1, 2)) / v_cnt.clamp(min=1)
                win_loss = (torch.abs(alpha_pred - alpha_gt) * has_v).sum() / has_v.sum().clamp(min=1.0)
                loss = pix_loss + 0.5 * win_loss + 0.2 * cons_loss + 0.01 * (log_s ** 2).mean()
            else:
                b_tgt = s_tgt.index_select(0, idx).float()
                b_sil = s_sil.index_select(0, idx)
                if flip:
                    b_tgt = b_tgt.flip(-1)
                    b_sil = b_sil.flip(-1)
                hit = b_tgt > 0.02
                log_t = torch.log(torch.where(hit, b_tgt, torch.ones_like(b_tgt)))
                nll = (torch.abs(log_d - log_t) * w + log_s) * hit.float()
                h_cnt = hit.sum((1, 2))
                has_hit = (h_cnt >= 5).float()
                pix_loss = ((nll.sum((1, 2)) / h_cnt.clamp(min=1)) * has_hit).sum() / has_hit.sum().clamp(min=1.0)
                alpha_son = ((log_t - rel) * hit.float()).sum((1, 2)) / h_cnt.clamp(min=1)
                win_loss = (torch.abs(alpha_pred - alpha_son) * has_hit).sum() / has_hit.sum().clamp(min=1.0)
                r_nrm = model.ray_norm.flip(-1) if flip else model.ray_norm
                pred_range = torch.exp(log_d) * r_nrm
                sil_hinge = torch.relu(float(np.log(3.0)) - torch.log(pred_range.clamp(min=1e-3))) * b_sil.float()
                s_cnt = b_sil.sum((1, 2))
                has_sil = (s_cnt > 0).float()
                sil_loss = ((sil_hinge.sum((1, 2)) / s_cnt.clamp(min=1)) * has_sil).sum() / has_sil.sum().clamp(min=1.0)
                loss = pix_loss + 0.5 * win_loss + 0.35 * cons_loss + 0.2 * sil_loss + 0.02 * (log_s ** 2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        model.eval()
        return model


def predict_windows(model, tasks: list[dict], stems: dict[str, dict], tag: str, dev: str):
    import torch

    out_dir = PRED_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.cuda.device(dev), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for task in tasks:
            k = s1.stem(task["pool"], task["traj"], task["condition"])
            st = stems[k]
            index = [st["frames"].index(f) for f in task["frames"]]
            b_rgb = torch.as_tensor(st["rgb"][index], device=dev)
            b_tok = torch.as_tensor(np.load(s1.DA3_DIR / "windows" / f"{task['id']}.npy"), device=dev)
            b_geo = torch.as_tensor(np.load(s1.DA3_DIR / "windows_geo" / f"{task['id']}.npy")[:, :1], device=dev)
            b_prb = torch.as_tensor(s1.probs_of(task, "da3"), device=dev)
            log_d, log_s = model(b_rgb, b_tok, b_geo, b_prb, flip=False)
            np.savez_compressed(
                out_dir / f"{task['id']}.npz",
                log_d=log_d.float().cpu().numpy().astype(np.float16),
                log_s=log_s.float().cpu().numpy().astype(np.float16),
            )


def train_all(project: Path, epochs: int, only_tag: str | None = None):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import queue
    import torch
    import mono_data as data

    n_gpu = torch.cuda.device_count()
    devs = [f"cuda:{i}" for i in range(n_gpu)]
    print(f"Using {n_gpu} GPUs: {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}", flush=True)
    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    stems = load_all_stems(project)
    for v in stems.values():
        v["gpu"] = {}
        for dev in devs:
            v["gpu"][dev] = dict(
                rgb=torch.as_tensor(v["rgb"], device=dev),
                tok=torch.as_tensor(v["tok"], device=dev),
                geo=torch.as_tensor(v["geo"], device=dev),
                probs=torch.as_tensor(v["probs"], device=dev),
                gt=torch.as_tensor(v["gt"], device=dev),
                sonar_tgt=torch.as_tensor(v["sonar_tgt"].astype(np.float16), device=dev),
                sonar_sil=torch.as_tensor(v["sonar_sil"], device=dev),
            )
    all_tasks = data.cohort(project)
    n_params = sum(p.numel() for p in make_model().parameters())
    print(f"Loaded {len(stems)} stems onto {n_gpu} GPUs in {time.time()-t_load:.1f}s; params={n_params:,}", flush=True)

    folds = []
    trajectories = sorted({v["trajectory"] for v in stems.values()})
    for mode in ("gt", "sonar"):
        tag_loso = f"loso_{mode}"
        if only_tag in (None, tag_loso):
            for scene in s1.DEV:
                folds.append((
                    tag_loso, mode, f"{tag_loso}__{scene}.pt",
                    [v for v in stems.values() if v["pool"] != scene],
                    [t for t in all_tasks if t["pool"] == scene],
                ))
        tag_loto = f"loto_{mode}"
        if only_tag in (None, tag_loto):
            for tr_key in trajectories:
                safe = tr_key.replace("/", "__")
                folds.append((
                    tag_loto, mode, f"{tag_loto}__{safe}.pt",
                    [v for v in stems.values() if v["trajectory"] != tr_key],
                    [t for t in all_tasks if t["trajectory"] == tr_key],
                ))

    dev_q: queue.Queue[str] = queue.Queue()
    for dev in devs:
        dev_q.put(dev)

    t0 = time.time()

    def run_one(item):
        tag, mode, w_name, tr_items, te_tasks = item
        dev = dev_q.get()
        try:
            w_path = WEIGHT_DIR / w_name
            if w_path.is_file():
                model = make_model().to(dev).eval()
                model.load_state_dict(torch.load(w_path, map_location=dev))
            else:
                model = fit_fold(tr_items, mode=mode, dev=dev, epochs=epochs, seed=0)
                torch.save(model.state_dict(), w_path)
            predict_windows(model, te_tasks, stems, tag, dev)
            del model
            torch.cuda.empty_cache()
            return f"{w_name} on {dev} ({time.time()-t0:.1f}s)"
        finally:
            dev_q.put(dev)

    with ThreadPoolExecutor(max_workers=n_gpu) as pool:
        futs = [pool.submit(run_one, f) for f in folds]
        for idx_done, fut in enumerate(as_completed(futs), 1):
            print(f"[{idx_done}/{len(folds)}] {fut.result()}", flush=True)

    dev0 = devs[0]
    model = make_model().to(dev0).eval()
    sample = next(iter(stems.values()))["gpu"][dev0]
    b_rgb, b_tok, b_geo, b_prb = sample["rgb"][:8], sample["tok"][:8], sample["geo"][:8], sample["probs"][:8]
    with torch.cuda.device(dev0), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model(b_rgb, b_tok, b_geo, b_prb)
        torch.cuda.synchronize(dev0)
        ts = time.perf_counter()
        for _ in range(100):
            model(b_rgb, b_tok, b_geo, b_prb)
        torch.cuda.synchronize(dev0)
        ms = (time.perf_counter() - ts) * 1000.0 / 100.0
    (HERE / "model_meta.json").write_text(json.dumps(dict(params=n_params, ms_per_window_8f=round(ms, 3)), indent=2))
    print(f"Latency: {ms:.2f} ms / 8-frame window ({n_params:,} params)", flush=True)


def asc_with_soft_prior(z, K, keep, records, alpha_vis: float, gamma: float = 0.015, max_factor: float = 2.5):
    """Unified MAP Mechanism 3:
    Minimizes sum_echo cost_i(s) + gamma * (log s - log alpha_vis)^2 subject to minimal silent-cone violations,
    searching within [alpha_vis / max_factor, alpha_vis * max_factor].
    - When echoes = 0: returns alpha_vis directly.
    - When echoes = 1..2 or ambiguous (flat cost trough): the gentle quadratic log-prior breaks ties toward alpha_vis.
    - When echoes = 24 (sharp multi-echo trough): acoustic measurements dominate without distortion."""
    import acoustic

    readings = acoustic.readings_of(records)
    echoes = [i for i, (_, _, r) in enumerate(readings) if r is not None]
    usable = keep & np.isfinite(z) & (z > 0)
    if not echoes or usable.sum() < 20:
        return float(alpha_vis)
    measured = np.array([readings[i][2] for i in echoes])
    silent = [i for i, (_, _, r) in enumerate(readings) if r is None]
    solid = ~acoustic.ramps(z)

    def tables(grid):
        near, far, blocked = acoustic.predict(z, K, keep, readings, grid, solid)
        cost, _ = acoustic._echo_cost(near[echoes], far[echoes], measured)
        prior_pen = gamma * ((np.log(grid) - np.log(alpha_vis)) ** 2)
        return cost.sum(0) + prior_pen, blocked[silent].sum(0)

    near_z, far_z = z[usable].min(), z[usable].max()
    low = max(np.log(measured.min() / far_z / 1.5), np.log(alpha_vis / max_factor))
    high = min(np.log(measured.max() / near_z * 1.5), np.log(alpha_vis * max_factor))
    if high <= low:
        return float(alpha_vis)
    scales = np.exp(np.linspace(low, high, int(np.ceil((high - low) / 0.015)) + 1))
    total, violations = tables(scales)
    chosen = acoustic._choose(total, violations)
    best = float(scales[chosen])
    for span, steps in ((0.03, 31), (0.003, 13)):
        fine = best * np.exp(np.linspace(-span, span, steps))
        ftot, fvio = tables(fine)
        allowed = fvio <= violations[chosen]
        ftot = np.where(allowed if allowed.any() else True, ftot, np.inf)
        flat = np.flatnonzero(ftot <= ftot.min() + 1e-12)
        best = float(fine[flat[len(flat) // 2]])
    return best


def pool_visual_scale(pred_npz: Path, z: np.ndarray, solid_keep: np.ndarray) -> float:
    d = np.load(pred_npz)
    log_d = d["log_d"].astype(np.float64)
    log_s = d["log_s"].astype(np.float64)
    m = solid_keep & np.isfinite(z) & (z > 1e-6)
    if m.sum() < 20:
        m = np.isfinite(z) & (z > 1e-6)
    w = np.exp(-np.clip(log_s[m], -2.5, 2.5))
    ratio = log_d[m] - np.log(z[m])
    # Trimmed confidence-weighted log mean (rejecting extreme 5% tails)
    lo, hi = np.percentile(ratio, [5, 95])
    inlier = (ratio >= lo) & (ratio <= hi)
    if inlier.any():
        return float(np.exp(np.sum(w[inlier] * ratio[inlier]) / np.maximum(np.sum(w[inlier]), 1e-9)))
    return float(np.exp(np.median(ratio)))


def single_beam_records(records: list[dict]) -> list[dict]:
    """Simulate extreme sparse sonar dropout: keep ONLY 1 valid reading in the entire 8-frame window (frame 0 sensor 2, or first valid)."""
    import copy
    out = copy.deepcopy(records)
    kept_one = False
    for r in out:
        for s in r["sensors"]:
            if s["valid"] and not kept_one:
                kept_one = True
            else:
                s["valid"] = False
    return out


def eval_window(args):
    project, task = args
    import acoustic
    import p1_pa_upgrade as p1
    from scipy.spatial import cKDTree
    from w1_gate_role import pm, pt, y1, z1

    w, _, _ = y1.window_of(project, task)
    pred = z1.mono_prediction(project / MONO, "DA3", task["id"])
    g, K, clear = w["gt"], w["K"], w["clear"]
    visible = pm.valid(g)
    real = pm.valid(clear)
    truth = pt.truth_of(w)
    clear_pts = pt.thin(pt.world(clear, K, real, truth["poses"]))
    clear_tree = cKDTree(clear_pts)

    z = np.asarray(pred["z"], dtype=np.float64)
    ok = pm.valid(z)
    probs = s1.probs_of(task, "da3")
    keep = (probs > 0.5) & ok
    solid_keep = keep & (~acoustic.ramps(z))

    # Upgraded PA+ unit-free camera poses
    tok = np.load(s1.DA3_DIR / "windows" / f"{task['id']}.npy")
    cal_pa = p1.calibrate_variant(w["rgb"], z, K, ok, pred["c2w"][:, :3, :3], probs=probs, tokens=tok)
    pa_poses = pred["c2w"].copy()
    z_pa = z.copy()
    if cal_pa is not None:
        pa_poses[:, :3, 3] = cal_pa["centres"]
        z_pa = np.where(pm.valid(cal_pa["depth"]), cal_pa["depth"], z)
    ok_pa = pm.valid(z_pa)
    keep_pa = (probs > 0.5) & ok_pa
    solid_pa = keep_pa & (~acoustic.ramps(z_pa))

    alpha_gt = pm.window_scale(z_pa, g, visible & ok_pa)
    recs = y1.records(task)
    recs_1 = single_beam_records(recs)

    fit_asc = acoustic.calibrate(z_pa, K, ok_pa, recs)
    alpha_asc = fit_asc["scale"] if fit_asc else 1.0
    fit_asc1 = acoustic.calibrate(z_pa, K, ok_pa, recs_1)
    alpha_asc1 = fit_asc1["scale"] if fit_asc1 else 1.0

    vis_scales = {}
    for tag in ("loso_gt", "loso_sonar", "loto_gt", "loto_sonar"):
        vis_scales[tag] = pool_visual_scale(PRED_DIR / tag / f"{task['id']}.npz", z_pa, solid_pa)

    scales = {
        "native": 1.0,
        "vis_loso_gt": vis_scales["loso_gt"],
        "vis_loso_sonar": vis_scales["loso_sonar"],
        "vis_loto_gt": vis_scales["loto_gt"],
        "vis_loto_sonar": vis_scales["loto_sonar"],
        "asc_1beam": alpha_asc1,
        "asc1_loso_sonar": asc_with_soft_prior(z_pa, K, ok_pa, recs_1, vis_scales["loso_sonar"]),
        "asc1_loto_sonar": asc_with_soft_prior(z_pa, K, ok_pa, recs_1, vis_scales["loto_sonar"]),
        "asc": alpha_asc,
        "asc_loso_gt": asc_with_soft_prior(z_pa, K, ok_pa, recs, vis_scales["loso_gt"]),
        "asc_loso_sonar": asc_with_soft_prior(z_pa, K, ok_pa, recs, vis_scales["loso_sonar"]),
        "asc_loto_gt": asc_with_soft_prior(z_pa, K, ok_pa, recs, vis_scales["loto_gt"]),
        "asc_loto_sonar": asc_with_soft_prior(z_pa, K, ok_pa, recs, vis_scales["loto_sonar"]),
        "oracle_scale": alpha_gt,
    }

    row = dict(
        id=task["id"], pool=task["pool"], traj=task["traj"],
        trajectory=task["trajectory"], condition=task["condition"],
        alpha_gt=alpha_gt, asc_ambiguous=bool(fit_asc["ambiguous"]) if fit_asc else True,
    )
    water = ~visible
    for name, s in scales.items():
        d = s * z_pa
        scale_err = abs(np.log(max(s, 1e-9) / alpha_gt))
        m_vis = visible & ok_pa
        hit5 = float(np.mean(np.abs(d[m_vis] - g[m_vis]) <= pm.TOL))

        # Global parameter-free iAE (1/m) across ALL pixels (penalizing water & wrong scale)
        agrees = water & keep_pa & real & (np.abs(d - np.nan_to_num(clear)) <= 0.10 * np.where(real, clear, 1.0))
        wrong = water & keep_pa & ~agrees
        inv = np.zeros(d.shape, dtype=np.float64)
        vw, vm = visible & keep_pa, visible & ~keep_pa
        inv[vw] = np.abs(1.0 / d[vw] - 1.0 / g[vw])
        inv[vm] = 1.0 / g[vm]
        inv[agrees] = np.abs(1.0 / d[agrees] - 1.0 / clear[agrees])
        inv[wrong] = 1.0 / d[wrong]
        iae = float(inv.mean())

        # Alignment-free 3D map with MG + PA+ + Scale
        placed = pa_poses.copy()
        placed[:, :3, 3] *= s
        # Align frame-0 pose to world frame-0 pose (standard single-window world frame convention)
        placed_w = truth["poses"][0] @ np.linalg.inv(placed[0]) @ placed
        cloud = pt.thin(pt.world(d, K, keep_pa, placed_w))
        ms = z1.map_scores(cloud, truth["cloud"], truth["tree"], "")
        f5_old = float(ms["f5"])
        cd = float(ms["chamfer"])
        if len(cloud):
            p_new = float(np.mean(clear_tree.query(cloud, workers=1)[0] <= 0.05))
            r_old = float(ms["r5"])
            f5_new = float(2 * p_new * r_old / max(p_new + r_old, 1e-12))
        else:
            f5_new = 0.0

        row.update({
            f"{name}_scale": s,
            f"{name}_err": scale_err,
            f"{name}_hit5": hit5,
            f"{name}_iae": iae,
            f"{name}_f5": f5_old,
            f"{name}_f5_star": f5_new,
            f"{name}_cd": cd,
        })
    return row


def run_eval(project: Path, processes: int):
    import mono_data as data

    tasks = [t for t in data.cohort(project) if t["condition"] in ("C04", "C03")]
    t0 = time.time()
    rows = []
    with Pool(processes) as workers:
        for i, r in enumerate(workers.imap_unordered(eval_window, [(project, t) for t in tasks]), 1):
            rows.append(r)
            if i % 9 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] evaluated in {time.time()-t0:.1f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["pool", "traj", "condition"]).reset_index(drop=True)
    df.to_csv(HERE / "S3_visual_scale.csv", index=False, encoding="utf-8-sig")
    print(f"Saved S3_visual_scale.csv ({len(df)} windows)", flush=True)


def make_report(project: Path):
    df = pd.read_csv(HERE / "S3_visual_scale.csv")
    meta = json.loads((HERE / "model_meta.json").read_text()) if (HERE / "model_meta.json").is_file() else {}
    methods = [
        ("native", "无超声：DA3 原生输出（s=1）"),
        ("vis_loso_gt", "无超声：视觉像素网（跨水池零样本，密集真值监督）"),
        ("vis_loso_sonar", "无超声：视觉像素网（跨水池零样本，仅稀疏超声监督）"),
        ("vis_loto_gt", "无超声：视觉像素网（同水池跨轨迹，密集真值监督）"),
        ("vis_loto_sonar", "无超声：视觉像素网（同水池跨轨迹，仅稀疏超声监督）"),
        ("asc_1beam", "极稀疏超声（整窗仅 1 束回波）：纯 ASC"),
        ("asc1_loso_sonar", "极稀疏超声（整窗仅 1 束回波）：ASC + 视觉先验（跨水池超声训）"),
        ("asc1_loto_sonar", "极稀疏超声（整窗仅 1 束回波）：ASC + 视觉先验（同水池超声训）"),
        ("asc", "完整超声（3 传感器×8 帧）：当前机制三 ASC（免训练）"),
        ("asc_loso_gt", "完整超声：ASC + 视觉先验（跨水池密集真值训）"),
        ("asc_loso_sonar", "完整超声：ASC + 视觉先验（跨水池稀疏超声训）"),
        ("asc_loto_gt", "完整超声：ASC + 视觉先验（同水池密集真值训）"),
        ("asc_loto_sonar", "完整超声：ASC + 视觉先验（同水池稀疏超声训）"),
        ("oracle_scale", "真值全局尺度（单尺度上限）"),
    ]
    lines = [
        f"## 机制三视觉像素定尺度网络实验（单目 DA3 + MG + PA+，浑水 {len(df)} 窗）",
        "",
        f"- 网络规模：`{meta.get('params', 0):,}` 参数（复用冻结 DA3 第 15/23 层特征 + 水幕衰减残差与局部对比度分支），"
        f"8 帧窗口额外推理耗时 `{meta.get('ms_per_window_8f', 0):.2f} ms`。",
        "- 核心设计：逐像素预测物理米制对数距离 $\\log \\hat{d}_{\\text{vis}}(x)$ 与不确定度权重 $w(x)$，"
        "在 MG 可测表面上与 DA3 相对深度求置信加权对数比得到全局尺度 $\\hat{\\alpha}_{\\text{vis}}$，**100% 保持 DA3 三维几何形状不变**。",
        "",
        "| 模式与监督设定 | 尺度误差均值 % ↓ | 尺度误差中位 % ↓ | >30% 失真窗数 ↓ | 米制 Hit@5 % ↑ | 全局 iAE 1/m ↓ | 免对齐地图 F@5 % ↑ | 倒角距离 CD cm ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in methods:
        err = df[f"{key}_err"].values
        bad = int(np.sum(err > 0.30))
        lines.append(
            f"| {label} | {100*err.mean():.1f} | {100*np.median(err):.1f} | {bad}/{len(df)} | "
            f"{100*df[f'{key}_hit5'].mean():.1f} | {df[f'{key}_iae'].mean():.3f} | "
            f"{100*df[f'{key}_f5'].mean():.1f} | {df[f'{key}_cd'].mean():.1f} |"
        )

    # Per-pool breakdown for key sonar-free and hybrid methods
    lines += ["", "### 分水池尺度误差均值（%）", "", "| 水池 | DA3 原生 | 跨池-真值训 | 跨池-超声训 | 同池跨轨-真值训 | 同池跨轨-超声训 | 纯 ASC | ASC+跨池超声先验 | ASC+同池超声先验 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pool, grp in df.groupby("pool"):
        lines.append(
            f"| {pool} ({len(grp)} 窗) | "
            + " | ".join(
                f"{100*grp[f'{m}_err'].mean():.1f}"
                for m in ("native", "vis_loso_gt", "vis_loso_sonar", "vis_loto_gt", "vis_loto_sonar", "asc", "asc_loso_sonar", "asc_loto_sonar")
            )
            + " |"
        )
    report_txt = "\n".join(lines) + "\n"
    (HERE / "视觉尺度网实验报告.md").write_text(report_txt, encoding="utf-8")
    print(report_txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("train", "eval", "report", "all"))
    ap.add_argument("project", type=Path)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--processes", type=int, default=27)
    ap.add_argument("--only-tag", type=str, default=None)
    args = ap.parse_args()
    project = args.project.resolve()
    if args.phase in ("train", "all"):
        train_all(project, args.epochs, only_tag=args.only_tag)
    if args.phase in ("eval", "all"):
        run_eval(project, args.processes)
    if args.phase in ("report", "all"):
        make_report(project)


if __name__ == "__main__":
    main()
