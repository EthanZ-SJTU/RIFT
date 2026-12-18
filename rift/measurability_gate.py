"""S1. A trained water/surface segmentation head as the write cue, fine-tuned on the simulated development data.

cache    (CPU)  Every frame of the nine development trajectories under C00, C04 and C03, read exactly like data/prepared
                (280 x 504), with its validity label: frames/<pool>__<traj>__<cond>.npz (rgb uint8, packed labels, names).
train    (GPU)  Leave one scene out: three folds, each trained on the two other scenes (all three water settings) and used
                to predict every frame of its held-out scene. Variants
                  frozen    DINOv2 ViT-L/14 (registers) frozen, decoder on the patch tokens plus a full-resolution RGB branch
                  finetune  the same, with the last four transformer blocks and the final norm trained
                  da3       no encoder of its own: the same decoder on tokens of layers 15 and 23 of the frozen DA3 encoder
                            (eight-frame chunks for training; each evaluation window's own DA3 pass for its prediction)
                Probabilities: probs/<variant>/<pool>__<traj>__<cond>.npy (float16, one map per frame, same order as cache),
                and for da3 also probs/da3/windows/<window id>.npy.
da3feat  (GPU)  DA3 tokens for the da3 variant: da3_features/.

    python s1_head.py cache   <project root> [--processes 27]
    python s1_head.py train   <project root> --variant finetune [--epochs 6]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_GUESS = HERE.parent.parent
sys.path.insert(0, str(ROOT_GUESS / "code"))

FRAMES_DIR, PROBS_DIR, WEIGHTS_DIR = HERE / "frames", HERE / "probs", HERE / "weights"
RAW = "data/oceansim_vggt_v4_5groups"
LOADERS = "baselines/RIFT_Map_逐阶段验证_2026-11-13"
HUB = "baselines/comparison_checkpoints/torch_hub"
DEV = {"Pool_1": ("traj_01", "traj_02", "traj_03", "traj_04", "traj_05"), "Pool_2": ("traj_01", "traj_02"), "MHL_Pool_Default": ("traj_01", "traj_02")}
CONDITIONS = ("C00", "C04", "C03")
HW = (280, 504)
VARIANTS = {"frozen": 0, "finetune": 4, "da3": 0, "da3geo": 0}
GEO = 3                                              # da3geo: log relative depth, log confidence, multi-view depth agreement
DA3_LAYERS = (15, 23)                                  # intermediate tokens of the frozen DA3 encoder, 1024 channels each
DA3_DIR = HERE / "da3_features"
M1 = "runs/M1/32c866c2c1fc13cd"


def stem(pool, traj, condition):
    return f"{pool}__{traj}__{condition}"


def folder_of(project, pool, traj, condition):
    for batch in sorted((project / RAW).iterdir()):
        if (batch / pool / traj / condition).is_dir():
            return batch / pool / traj / condition
    raise FileNotFoundError(f"{pool}/{traj}/{condition}")


def cache_one(job):
    project, pool, traj, condition = job
    dest = FRAMES_DIR / f"{stem(pool, traj, condition)}.npz"
    if dest.is_file():
        return dest.name
    sys.path.insert(0, str(project / LOADERS))
    from rift_map.data import load_gt, load_rgb
    folder = folder_of(project, pool, traj, condition)
    frames = sorted(p for p in folder.iterdir() if p.is_dir())
    rgb = np.stack([load_rgb(f / "left_rgb.png", HW) for f in frames])
    labels = np.stack([np.packbits(np.isfinite(g) & (g > 0), axis=-1) for g in (load_gt(f, HW)[0] for f in frames)])
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, rgb=rgb, labels=labels, frames=np.array([f.name for f in frames]))
    tmp.replace(dest)
    return dest.name


def cache(project, processes):
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(project, p, t, c) for p, ts in DEV.items() for t in ts for c in CONDITIONS]
    start = time.time()
    with Pool(processes) as workers:
        for n, name in enumerate(workers.imap_unordered(cache_one, jobs), 1):
            print(f"[{n}/{len(jobs)}] {name} {time.time() - start:.0f}s", flush=True)


def build_model(project, tune, extra=0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    if tune is None:                                   # decoder on stored DA3 tokens: no encoder of its own
        encoder, channels = None, 1024 * len(DA3_LAYERS)
    else:
        hub = project / HUB
        encoder = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), "dinov2_vitl14_reg", source="local", pretrained=False)
        encoder.load_state_dict(torch.load(hub / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth", map_location="cpu"))
        channels = 1024
        for p in encoder.parameters():
            p.requires_grad = False
        if tune:
            for block in list(encoder.blocks)[-tune:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in encoder.norm.parameters():
                p.requires_grad = True

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.tokens = nn.Sequential(nn.Conv2d(channels, 256, 1), nn.GELU(), nn.Conv2d(256, 256, 3, padding=1), nn.GELU())
            self.rgb = nn.Sequential(nn.Conv2d(3 + extra, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU())
            self.fuse = nn.Sequential(nn.Conv2d(288, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))

        def forward(self, x, tokens=None, geo=None):
            b, _, h, w = x.shape
            if tokens is not None:
                t = tokens.permute(0, 3, 1, 2).float()
            else:
                if tune:
                    t = self.encoder.forward_features(x)["x_norm_patchtokens"]
                else:
                    with torch.no_grad():
                        t = self.encoder.forward_features(x)["x_norm_patchtokens"]
                t = t.transpose(1, 2).reshape(b, -1, h // 14, w // 14).float()
            t = F.interpolate(self.tokens(t), size=(h, w), mode="bilinear", align_corners=False)
            return self.fuse(torch.cat([t, self.rgb(x if geo is None else torch.cat([x, geo.float()], 1))], 1))[:, 0]

    return Head()


def geo_maps(z, conf, c2w, K):
    """Per-pixel geometric cues of one DA3 pass, all scale-free: log depth over the window median, log confidence, and the
    share of the other frames whose own depth agrees within 5% where the pixel's point projects."""
    import paper_metrics as pm
    sys.path.insert(0, str(HERE.parent / "语义写入头_20261203"))
    from s2_false_writes import support
    ok = pm.valid(z)
    rel = np.where(ok, np.log(np.maximum(z, 1e-6) / np.median(z[ok])), 0.0)
    agree = support(z, K, c2w, ok) / max(len(z) - 1, 1)
    return np.stack([rel, np.log(np.maximum(conf, 1e-6)), agree], 1).astype(np.float16)


def load_da3(project):
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_model
    sys.path.insert(0, str(project / "baselines/comparison_methods/repos/depth-anything-3/src"))
    from depth_anything_3.cfg import create_object
    weight = project / "baselines/comparison_checkpoints/depth-anything-3/model.safetensors"
    wrapper = torch.nn.Module()
    wrapper.model = create_object(OmegaConf.create(json.loads((weight.parent / "config.json").read_text(encoding="utf8"))["config"]))
    load_model(wrapper, str(weight), strict=True)
    return wrapper.model.cuda().eval().requires_grad_(False)


def da3_tokens(net, rgb):
    """Intermediate tokens of DA3 run on these frames as one multi-view input, exactly as in the mapping pass."""
    import torch
    x = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255
    mean, sd = x.new_tensor([.485, .456, .406])[None, :, None, None], x.new_tensor([.229, .224, .225])[None, :, None, None]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(((x - mean) / sd)[None], export_feat_layers=list(DA3_LAYERS), use_ray_pose=True, ref_view_strategy="first")
    return np.concatenate([out.aux[f"feat_layer_{k}"][0].float().cpu().numpy() for k in DA3_LAYERS], -1).astype(np.float16)


def da3_features(project):
    """Training tokens: consecutive eight-frame chunks of every trajectory. Evaluation tokens: each development window itself."""
    import mono_common
    import mono_data as data
    mono_common.dedicated_runtime()
    print("GPU", mono_common.pick_gpu(), flush=True)
    net = load_da3(project)
    (DA3_DIR / "windows").mkdir(parents=True, exist_ok=True)
    start = time.time()
    for pool, trajs in DEV.items():
        for traj in trajs:
            for condition in CONDITIONS:
                dest = DA3_DIR / f"{stem(pool, traj, condition)}.npy"
                if dest.is_file():
                    continue
                rgb = np.load(FRAMES_DIR / f"{stem(pool, traj, condition)}.npz")["rgb"]
                starts = list(range(0, len(rgb) - 7, 8))
                if starts[-1] + 8 < len(rgb):
                    starts.append(len(rgb) - 8)
                tokens = np.zeros((len(rgb), HW[0] // 14, HW[1] // 14, 1024 * len(DA3_LAYERS)), np.float16)
                for s in starts:
                    tokens[s:s + 8] = da3_tokens(net, rgb[s:s + 8])
                np.save(dest, tokens)
                print(f"{dest.name}: {len(rgb)} frames, {time.time() - start:.0f}s", flush=True)
    for task in data.cohort(project):
        dest = DA3_DIR / "windows" / f"{task['id']}.npy"
        if not dest.is_file():
            np.save(dest, da3_tokens(net, data.load_window(project, task)["rgb"]))
    print(f"windows done, {time.time() - start:.0f}s", flush=True)


def da3_geo(project):
    """Geometric cues of the da3geo variant: chunks of eight frames for training, each development window for evaluation."""
    import torch
    import mono_common
    import mono_data as data
    from mono_infer import camera_to_world
    from mono_common import read_json
    mono_common.dedicated_runtime()
    print("GPU", mono_common.pick_gpu(), flush=True)
    net = load_da3(project)
    (DA3_DIR / "windows_geo").mkdir(parents=True, exist_ok=True)
    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    start = time.time()
    for pool, trajs in DEV.items():
        for traj in trajs:
            K = np.load(project / "data/long" / f"{pool}__{traj}__C04__000000.npz")["K"][0]
            for condition in CONDITIONS:
                dest = DA3_DIR / f"geo_{stem(pool, traj, condition)}.npy"
                if dest.is_file():
                    continue
                rgb = np.load(FRAMES_DIR / f"{stem(pool, traj, condition)}.npz")["rgb"]
                starts = list(range(0, len(rgb) - 7, 8))
                if starts[-1] + 8 < len(rgb):
                    starts.append(len(rgb) - 8)
                geo = np.zeros((len(rgb), GEO, *HW), np.float16)
                for s in starts:
                    torch.manual_seed(0)
                    with torch.inference_mode():
                        x = torch.as_tensor(rgb[s:s + 8], device="cuda").permute(0, 3, 1, 2).float() / 255
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = net(((x - mean) / sd)[None], export_feat_layers=[], use_ray_pose=True, ref_view_strategy="first")
                    c2w = camera_to_world(out["extrinsics"][0].float().cpu().numpy())
                    geo[s:s + 8] = geo_maps(out["depth"].reshape(8, *HW).float().cpu().numpy().astype(np.float64),
                                            out["depth_conf"].reshape(8, *HW).float().cpu().numpy().astype(np.float64), c2w, np.repeat(K[None], 8, 0))
                np.save(dest, geo)
                print(f"{dest.name}: {len(rgb)} frames, {time.time() - start:.0f}s", flush=True)
    signature = read_json(project / M1 / "DA3" / "active.json")["signature"]
    for task in data.cohort(project):
        dest = DA3_DIR / "windows_geo" / f"{task['id']}.npy"
        if not dest.is_file():
            with np.load(project / M1 / "DA3" / signature / task["id"] / "pred.npz") as f:
                z, conf, c2w = f["z"].astype(np.float64), f["conf"].astype(np.float64), f["c2w"].astype(np.float64)
            np.save(dest, geo_maps(z, conf, c2w, data.load_window(project, task)["K"]))
    print(f"windows done, {time.time() - start:.0f}s", flush=True)


def load_scene(scene, conditions=CONDITIONS):
    stores = [np.load(FRAMES_DIR / f"{stem(scene, t, c)}.npz") for t in DEV[scene] for c in conditions]
    rgb = np.concatenate([s["rgb"] for s in stores])
    labels = np.concatenate([np.unpackbits(s["labels"], axis=-1)[..., :HW[1]] for s in stores])
    return rgb, labels


def train(project, variant, epochs, batch=8, final=False):
    import torch
    import torch.nn.functional as F
    import mono_common
    mono_common.dedicated_runtime()
    print("GPU", mono_common.pick_gpu(), flush=True)
    tune = VARIANTS[variant]
    da3 = variant in ("da3", "da3geo")
    geo = variant == "da3geo"
    (PROBS_DIR / variant / "windows").mkdir(parents=True, exist_ok=True)
    (WEIGHTS_DIR / variant).mkdir(parents=True, exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    prepare = lambda rgb: (torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255 - mean) / std
    lift = lambda tokens: torch.as_tensor(np.ascontiguousarray(tokens), device="cuda") if tokens is not None else None
    import mono_data as data
    tasks = data.cohort(project)
    for scene in ([None] if final else DEV):
        done = PROBS_DIR / variant / ("done_final" if final else f"done_{scene}")
        if done.is_file():
            continue
        torch.manual_seed(0)
        start = time.time()
        weights = WEIGHTS_DIR / variant / ("final.pt" if final else f"heldout_{scene}.pt")
        model = build_model(project, None if da3 else tune, GEO if geo else 0).cuda()
        if weights.is_file():
            model.load_state_dict(torch.load(weights, map_location="cuda"))
        else:
            others = [s for s in DEV if s != scene]
            parts = [load_scene(s) for s in others]
            rgb, labels = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
            tok = np.concatenate([np.load(DA3_DIR / f"{stem(s, t, c)}.npy") for s in others for t in DEV[s] for c in CONDITIONS]) if da3 else None
            gmaps = np.concatenate([np.load(DA3_DIR / f"geo_{stem(s, t, c)}.npy") for s in others for t in DEV[s] for c in CONDITIONS]) if geo else None
            groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder")], "lr": 2e-5},
                      {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder")], "lr": 1e-3}]
            optimiser = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=1e-2)
            steps = epochs * (len(rgb) // batch)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [g["lr"] for g in groups if g["params"]], total_steps=steps)
            rng = np.random.default_rng(0)
            model.train()
            for step in range(steps):
                pick = np.sort(rng.choice(len(rgb), batch, replace=False))
                x, y = prepare(rgb[pick]), torch.as_tensor(labels[pick], device="cuda").float()
                t = lift(tok[pick]) if da3 else None
                gm = lift(gmaps[pick]) if geo else None
                if rng.random() < 0.5:
                    x, y = x.flip(-1), y.flip(-1)
                    t = t.flip(2) if da3 else None
                    gm = gm.flip(-1) if geo else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = model(x, t, gm)
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                schedule.step()
                if step % 200 == 0 or step == steps - 1:
                    print(f"{variant} | {scene} held out | step {step}/{steps} | loss {loss.item():.4f} | {time.time() - start:.0f}s", flush=True)
            torch.save({k: v for k, v in model.state_dict().items()}, weights)
            (weights.with_suffix(".json")).write_text(json.dumps(dict(variant=variant, tuned_blocks=tune, held_out=scene, frames=int(len(rgb)),
                                                                    steps=steps, batch=batch, final_loss=float(loss.item()))), encoding="utf-8")
            del rgb, labels, tok, gmaps
        if final:
            model.eval()
            x = prepare(np.load(FRAMES_DIR / f"{stem('Pool_1', 'traj_01', 'C04')}.npz")["rgb"][:8])
            t = lift(np.load(DA3_DIR / f"{stem('Pool_1', 'traj_01', 'C04')}.npy")[:8]) if da3 else None
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    model(x, t)
                torch.cuda.synchronize()
                tick = time.time()
                for _ in range(50):
                    model(x, t)
                torch.cuda.synchronize()
            ms = 1000 * (time.time() - tick) / 50
            (WEIGHTS_DIR / variant / "final_timing.json").write_text(json.dumps(dict(frames=8, ms_per_window=ms, gpu=torch.cuda.get_device_name())), encoding="utf-8")
            print(f"{variant} final: {ms:.1f} ms per eight-frame window on {torch.cuda.get_device_name()}", flush=True)
            done.write_text("ok")
            continue
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for traj in DEV[scene]:
                for condition in CONDITIONS:
                    dest = PROBS_DIR / variant / f"{stem(scene, traj, condition)}.npy"
                    if dest.is_file():
                        continue
                    rgb = np.load(FRAMES_DIR / f"{stem(scene, traj, condition)}.npz")["rgb"]
                    tok = np.load(DA3_DIR / f"{stem(scene, traj, condition)}.npy", mmap_mode="r") if da3 else None
                    gm = np.load(DA3_DIR / f"geo_{stem(scene, traj, condition)}.npy", mmap_mode="r") if geo else None
                    probs = np.concatenate([torch.sigmoid(model(prepare(rgb[i:i + 16]), lift(tok[i:i + 16]) if da3 else None,
                                                                lift(gm[i:i + 16]) if geo else None).float()).cpu().numpy().astype(np.float16)
                                            for i in range(0, len(rgb), 16)])
                    tmp = dest.with_suffix(".tmp.npy")
                    np.save(tmp, probs)
                    tmp.replace(dest)
            if da3:                                     # evaluation windows use the tokens of their own DA3 pass
                for task in tasks:
                    if task["pool"] == scene:
                        rgb = np.load(FRAMES_DIR / f"{stem(scene, task['traj'], task['condition'])}.npz")
                        index = [list(rgb["frames"]).index(f) for f in task["frames"]]
                        t = lift(np.load(DA3_DIR / "windows" / f"{task['id']}.npy"))
                        gm = lift(np.load(DA3_DIR / "windows_geo" / f"{task['id']}.npy")) if geo else None
                        p = torch.sigmoid(model(prepare(rgb["rgb"][index]), t, gm).float()).cpu().numpy().astype(np.float16)
                        np.save(PROBS_DIR / variant / "windows" / f"{task['id']}.npy", p)
        done.write_text("ok")
        print(f"{variant} | {scene}: predicted, {time.time() - start:.0f}s", flush=True)


def probs_of(task, variant, cache={}):
    """Probability maps of the eight frames of a window, from the fold that never saw its scene."""
    window = PROBS_DIR / variant / "windows" / f"{task['id']}.npy"
    if window.is_file():
        return np.load(window).astype(np.float64)
    key = (variant, task["pool"], task["traj"], task["condition"])
    if key not in cache:
        names = list(np.load(FRAMES_DIR / f"{stem(*key[1:])}.npz")["frames"])
        cache[key] = (np.load(PROBS_DIR / variant / f"{stem(*key[1:])}.npy", mmap_mode="r"), {n: i for i, n in enumerate(names)})
    probs, index = cache[key]
    return np.asarray(probs[[index[f] for f in task["frames"]]], dtype=np.float64)


def report():
    """Ablation of the write head: encoder (none / frozen DINOv2 / fine-tuned DINOv2 / frozen DA3 tokens), with or without the veil."""
    import pandas as pd
    sources = {"patch": (HERE.parent / "边界与声呐_20261203" / "W8_semantic_windows.csv", "公开 DINOv2 冻结，只用补丁特征"),
               "frozen": (HERE / "S1_frozen_windows.csv", "公开 DINOv2 冻结 + 全分辨率图像支路"),
               "finetune": (HERE / "S1_finetune_windows.csv", "公开 DINOv2 微调最后 4 层 + 全分辨率图像支路"),
               "da3": (HERE / "S1_da3_windows.csv", "复用 DA3 第 15、23 层特征（不另跑编码器）+ 全分辨率图像支路"),
               "da3geo": (HERE / "S1_da3geo_windows.csv", "同上 + DA3 自身的几何线索（相对深度、置信度、多视角深度一致性）")}
    frames = {k: pd.read_csv(p).set_index("id") for k, (p, _) in sources.items() if p.is_file()}
    ref = frames["da3"] if "da3" in frames else next(iter(frames.values()))
    cols = [("water", "水体误写率 %", -1), ("lost", "物体丢失率 %", -1), ("near", "分界 10 像素内水体误写率 %", -1),
            ("p5", "地图精度 %", 1), ("r5", "地图完整度 %", 1), ("f5", "地图 F@5 %", 1), ("chamfer", "倒角距离 cm", -1)]

    def cells(d, k):
        return [100 * d[f"{k}_water"].mean(), 100 * (1 - d[f"{k}_kept"].mean()), 100 * d[f"{k}_near_wet"].sum() / d.near_water.sum(),
                100 * d[f"g_{k}_p5"].mean(), 100 * d[f"g_{k}_r5"].mean(), 100 * d[f"g_{k}_f5"].mean(), d[f"g_{k}_chamfer"].mean()]

    def traj(d, a, b):
        out = []
        for col, sign in (("water", -1), ("kept", 1), ("f5", 1)):
            ca, cb = (f"g_{a}_f5", f"g_{b}_f5") if col == "f5" else (f"{a}_{col}", f"{b}_{col}")
            delta = (sign * (d[ca] - d[cb])).dropna()
            by = delta.groupby(d.trajectory.loc[delta.index]).mean()
            out.append(f"{int((by > 1e-9).sum())}/{len(by)}")
        return out

    lines = [f"## 写入头消融：单目 DA3，浑水 C04+C03（{len(ref)} 窗，{ref.trajectory.nunique()} 条轨迹；学习式写入头按场景留一训练）", "",
             "地图用真值尺度和主干自己的相机（论文表 II 的口径）。“对照”三列：该行比原方法免标签规则（水幕色 + Otsu 阈值）更好的轨迹数，依次为水体误写率、物体丢失率、地图 F@5。", ""]
    for title, rules, base in (("### 不用标签（部署方式）", (("s50", "写入头概率 > 0.5"), ("sv_budget", "写入头 + 水幕色，写入数量取概率 > 0.5 的像素数")), "budget_otsu"),
                               ("### 用标签把物体保留定在 95%（只用于公平比较排序能力）", (("s95", "写入头"), ("sv95", "写入头 + 水幕色")), "gate95")):
        lines += [title, "", "| 写入方式 | 编码器 | 区分 AUROC | " + " | ".join(t for _, t, _ in cols) + " | 对照：水体 | 物体 | 地图 |", "|" + "---|" * (len(cols) + 6)]
        name = "原方法：水幕色 + Otsu 阈值" if base == "budget_otsu" else "原方法：水幕色 + 置信度"
        lines.append(f"| {name} | 无（免训练） | {ref.auroc_v.mean():.3f} | " + " | ".join(f"{v:.1f}" for v in cells(ref, base)) + " | — | — | — |")
        for key, text in rules:
            for variant, d in frames.items():
                lines.append(f"| {text} | {sources[variant][1]} | {d.auroc_s.mean() if key.startswith('s') and 'v' not in key else d.auroc_sv.mean():.3f} | "
                             + " | ".join(f"{v:.1f}" for v in cells(d, key)) + " | " + " | ".join(traj(d, key, base)) + " |")
        lines.append("| 真值掩码（上限） | — | 1.000 | " + " | ".join(f"{v:.1f}" for v in cells(ref, "oracle")) + " | — | — | — |")
        lines.append("")
    (HERE / "写入头消融.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("cache", "da3feat", "da3geo", "train", "report"))
    parser.add_argument("project", type=Path)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="finetune")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--final", action="store_true", help="train once on all development scenes (for held-out trajectories), and time the head")
    parser.add_argument("--processes", type=int, default=27)
    args = parser.parse_args()
    project = args.project.resolve()
    if args.phase == "cache":
        cache(project, args.processes)
    elif args.phase == "da3feat":
        da3_features(project)
    elif args.phase == "da3geo":
        da3_geo(project)
    elif args.phase == "report":
        report()
    else:
        train(project, args.variant, args.epochs, final=args.final)


if __name__ == "__main__":
    main()
