"""M1. Does turbid water stretch monocular depth and shrink the predicted camera motion, and why?

Per geometric window and model: the eight left frames under C00, C04 and C03; the clear frames with
±1 gray level of noise; the clear frames with everything the turbid render cannot see replaced by
the turbid render; four consecutive frames and four frames twice as far apart, clear and turbid.
DA3 additionally exports its ray field and is run once more with the true cameras as conditioning.
Predictions and scores are stored per window and reused after an interruption.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import m1_score as score
import mono_data as data
import mono_infer as infer
from mono_common import (HERE, LOADERS, Progress, clock, dedicated_runtime, digest, file_sha, pick_gpu, read_json, save_json,
                         save_npz, stamp, stream)

STAGE = "M1-prior-versus-parallax-v1"
OUTPUT = HERE.parent / "runs" / "M1"
SPACING = {"near": score.NEAR, "wide": score.WIDE}
HALF = 0.5                               # water halfway between the C00 and C04 coefficients
FULL, LIGHT = np.float32, np.float16     # raw depth of the main arms keeps single precision


def run_folder(project, tasks, output):
    base = data.prepared(project)
    return Path(output) / digest(dict(
        stage=STAGE, protocol=infer.PROTOCOL, half=HALF, storage="depth f32 or f16, confidence f32",
        windows=[[t["id"], file_sha(base / (t["id"] + ".json"))] for t in tasks],
        data=file_sha(data.__file__), inference=file_sha(infer.__file__)))


def score_version():
    return file_sha(score.__file__)[:16]


def stored_prediction(path, make, depth=LIGHT, slim=False):
    """Predict once, then always score the arrays that are on disk. `slim` keeps depth and cameras only."""
    seconds = None
    if not path.is_file():
        start = time.time()
        pred = make()
        seconds = time.time() - start
        # Confidence stays in single precision: most water pixels differ only in the fifth decimal, and
        # half precision would turn them into ties and change every ranking-based score.
        kinds = dict(z=depth, conf=np.float32, aux=np.float32, centers=np.float64, c2w=np.float64,
                     ray_origin=np.float32, ray_conf=np.float32)
        keep = ("z", "centers", "c2w") if slim else tuple(kinds)
        limit = float(np.finfo(LIGHT).max)
        save_npz(path, **{k: (np.clip(pred[k], -limit, limit) if kinds[k] is LIGHT else np.asarray(pred[k])).astype(kinds[k])
                          for k in keep if k in pred})
    with np.load(path, allow_pickle=False) as f:
        pred = {k: f[k] for k in f.files}
    if pred["z"].shape[1:] != (data.HEIGHT, data.WIDTH) or pred["centers"].shape != (len(pred["z"]), 3):
        raise ValueError(f"Stored prediction has the wrong layout: {path}")
    return pred, seconds


def window_ready(folder, task, sig, version):
    try:
        r = read_json(folder / "score.json")
        return (r["id"] == task["id"] and r["signature"] == sig and r["score_version"] == version
                and (folder / "pred.npz").stat().st_size == r["pred_bytes"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def group_ready(dest, geo, by, sig, version):
    try:
        r = read_json(dest / "pairs" / (geo + ".json"))
        return (r["geo"] == geo and r["signature"] == sig and r["score_version"] == version
                and all(window_ready(dest / t["id"], t, sig, version) for t in by.values()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def worker(args, run, tasks):
    from filelock import FileLock
    name = args.backbone
    da3 = name in ("DA3", infer.SELFTEST)
    folder = run / name
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "worker.lock"), timeout=0), Progress(infer.LABEL[name]) as bar:
        bar.at("核对权重与运行环境")
        ident = infer.identity(args.project, name, args.device)
        sig, version = digest(ident), score_version()
        dest = folder / sig
        save_json(dest / "identity.json", ident)
        save_json(folder / "active.json", dict(signature=sig))
        sys.path.append(str(args.project / LOADERS))
        from rift_map import geometry
        groups = data.groups(tasks)
        natives = getattr(args, "natives", False)        # only the three unmodified inputs: predictions, no receipts

        def done(g, by):
            if natives:
                return all((dest / t["id"] / "pred.npz").is_file() for t in by.values())
            return group_ready(dest, g, by, sig, version)

        pending = [g for g, by in groups.items() if not done(g, by)]
        bar.say(f"{infer.LABEL[name]} | 签名 {sig} | 设备 {ident['engine']} | 几何窗口 {len(groups)} 个，"
                f"已复用 {len(groups) - len(pending)} 个，待处理 {len(pending)} 个 | 输出 {dest}")
        model = []

        def net():
            if not model:
                bar.at("加载模型权重")
                bar.say(f"{infer.LABEL[name]} | 开始加载模型")
                model.append(infer.Runner(args.project, name, device=args.device))
                bar.say(f"{infer.LABEL[name]} | 模型就绪")
            return model[0]

        for index, geo in enumerate(pending, 1):
            by, start, fresh = groups[geo], time.time(), [0]
            try:
                windows = {c: data.load_window(args.project, by[c]) for c in data.CONDITIONS}
                home = {c: dest / by[c]["id"] for c in data.CONDITIONS}

                def arm(step, path, make, depth=LIGHT, slim=True):
                    bar.at(f"{geo} {step}")
                    pred, seconds = stored_prediction(path, make, depth, slim)
                    fresh[0] += seconds is not None
                    return pred, seconds

                preds, taken = {}, {}
                for c in data.CONDITIONS:
                    preds[c], taken[c] = arm(f"{c} 原图前向", home[c] / "pred.npz",
                                             lambda c=c: net().predict(windows[c], rays=da3), FULL, slim=False)
                if natives:
                    bar.say(f"[{index}/{len(pending)}] {geo} | 本窗 {time.time() - start:.0f}s | 新前向 {fresh[0]} 次"
                            f" | 只存原图预测 | 累计 {clock(time.time() - bar.start)}")
                    continue
                clear, turbid = windows["C00"], windows["C04"]
                chain = dict(clear=preds["C00"], turbid=preds["C04"], dense=preds["C03"])
                chain["noise"], _ = arm("C00 噪声对照", home["C00"] / "noise.npz",
                                        lambda: net().predict(clear, rgb=data.noisy(clear)), FULL)
                chain["truncated"], _ = arm("截断输入", home["C04"] / "truncated.npz",
                                            lambda: net().predict(turbid, rgb=data.truncated(clear, turbid)))
                chain["half"], _ = arm("半浓度重渲染", home["C04"] / "half.npz",
                                       lambda: net().predict(turbid, rgb=data.rerendered(clear, turbid, HALF)))
                spaced = {}
                for setting, c in (("clear", "C00"), ("turbid", "C04")):
                    for spacing, frames in SPACING.items():
                        spaced[setting, spacing], _ = arm(f"{c} 四帧 {spacing}", home[c] / f"{spacing}4.npz",
                                                          lambda c=c, frames=frames: net().predict(windows[c], frames=frames))
                    if da3:
                        chain[f"{setting}_given"], _ = arm(f"{c} 给定相机", home[c] / "given.npz",
                                                           lambda c=c: net().predict(windows[c], condition_on_reference=True))
                bar.at(f"{geo} 评分")
                gammas = {}
                for c in data.CONDITIONS:
                    t = by[c]
                    result = score.window_scores(windows[c], preds[c], geometry)
                    gammas[c] = result.get("gamma")
                    save_json(home[c] / "score.json", dict(
                        id=t["id"], geo=geo, pool=t["pool"], trajectory=t["trajectory"], start=t["start"],
                        condition=c, method=name, signature=sig, score_version=version, forward_seconds=taken[c],
                        pred_bytes=(home[c] / "pred.npz").stat().st_size, window=result))
                save_json(dest / "pairs" / (geo + ".json"), dict(
                    geo=geo, pool=by["C00"]["pool"], trajectory=by["C00"]["trajectory"], start=by["C00"]["start"],
                    method=name, signature=sig, score_version=version,
                    rerender_psnr_db=data.rerender_psnr(clear, turbid),
                    chain=score.chain_scores(windows, chain),
                    parallax=score.parallax_scores(clear, turbid, spaced),
                    rays={c: score.ray_scores(windows[c], preds[c]) for c in data.CONDITIONS if "ray_origin" in preds[c]}))
            except Exception as exc:
                raise RuntimeError(f"{name} | {geo} | 已保存的预测在 {dest}") from exc
            shown = " ".join(f"{c} {v:.3f}" if v is not None else f"{c} 无" for c, v in gammas.items())
            bar.say(f"[{index}/{len(pending)}] {geo} | 本窗 {time.time() - start:.0f}s | 新前向 {fresh[0]} 次"
                    f" | 深度指数 γ {shown} | 累计 {clock(time.time() - bar.start)}")
        missing = [g for g, by in groups.items() if not done(g, by)]
        if missing:
            raise RuntimeError(f"{name}: 仍有 {len(missing)} 个几何窗口缺少有效回执")
        if natives:
            bar.say(f"{infer.LABEL[name]} | {len(tasks)} 窗的原图预测已存盘")
            return
        save_json(dest / "complete.json", dict(windows=len(tasks), groups=len(groups), score_version=version))
        bar.say(f"{infer.LABEL[name]} | 全部 {len(tasks)} 窗、{len(groups)} 个几何窗口的回执已核对")


def complete(run, name, tasks, natives=False):
    try:
        sig = read_json(run / name / "active.json")["signature"]
    except (OSError, ValueError, KeyError):
        return False
    if natives:
        return all((run / name / sig / t["id"] / "pred.npz").is_file() for t in tasks)
    version = score_version()
    return all(group_ready(run / name / sig, g, by, sig, version) for g, by in data.groups(tasks).items())


def forwards(name, groups):
    return groups * (12 if name in ("DA3", infer.SELFTEST) else 10)


def run_all(project, backbones=None, output=OUTPUT, device="cuda", limit=None, natives=False):
    """Driver. Call it from the notebook; every model runs in its own child process."""
    from filelock import FileLock
    import m1_report
    project = Path(project).resolve()
    names = list(backbones or infer.BACKBONES)
    if names != [infer.SELFTEST]:
        dedicated_runtime()
        if device == "cuda":
            print(f"使用 GPU {pick_gpu()}（CUDA_VISIBLE_DEVICES）", flush=True)
    tasks = data.cohort(project, limit)
    run = run_folder(project, tasks, output)
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run / "driver.lock"), timeout=0):
        save_json(run / "manifest.json", dict(
            stage=STAGE, protocol=infer.PROTOCOL, limit=limit, ids=[t["id"] for t in tasks],
            groups=list(data.groups(tasks)), input="left images only, time order, 280x504",
            visibility="dataset depth validity of each water setting",
            scale="one median ratio per prediction on the compared pixels; evaluation only",
            score_version=score_version()))
        save_json(Path(output) / ("latest_smoke.json" if limit else "latest.json"), dict(run=run.name))
        groups = len(data.groups(tasks))
        if natives:
            print(f"M1（只存原图预测）| 运行目录 {run}\n计划：{groups} 个几何窗口，每个 3 次前向（C00、C04、C03 原图），"
                  f"每个模型 {3 * groups} 次；设备 {device}", flush=True)
        else:
            print(f"M1 | 运行目录 {run}\n计划：{groups} 个几何窗口；每个几何窗口 10 次前向（3 次原图、1 次噪声对照、1 次截断输入、"
                  f"1 次半浓度重渲染、4 次四帧输入），DA3 另加 2 次给定相机；"
                  + "，".join(f"{infer.LABEL[n]} {forwards(n, groups)} 次" for n in names) + f"；设备 {device}", flush=True)
        failures = {}
        for name in names:
            folder = run / name
            folder.mkdir(exist_ok=True)
            log = folder / f"run_{stamp()}.log"
            print(f"\n=== {infer.LABEL[name]} | 持久日志 {log}", flush=True)
            try:
                if complete(run, name, tasks, natives):
                    print(f"{infer.LABEL[name]}：{groups}/{groups} 个几何窗口已齐，直接复用。", flush=True)
                    continue
                if name == infer.SELFTEST:
                    python, env = sys.executable, dict(os.environ)
                else:
                    with Progress(f"{infer.LABEL[name]} 依赖检查", period=15.0):
                        python, env = infer.stage10(project).prepare_runtime(infer.baselines(project), name, folder)
                command = [python, "-u", HERE / "m1_run.py", "worker", "--project", project, "--output", output,
                           "--backbone", name, "--device", device] + (["--limit", limit] if limit else []) + (
                               ["--natives"] if natives else [])
                stream(command, env, log, infer.LABEL[name])
                save_json(folder / "last_attempt.json", dict(ok=True, log=log.name))
            except Exception as exc:
                trace = traceback.format_exc()
                with log.open("a", encoding="utf-8") as f:
                    f.write(trace)
                print(trace, flush=True)
                failures[name] = str(exc).splitlines()[0]
                save_json(folder / "last_attempt.json", dict(ok=False, error=failures[name], log=log.name))
        result = dict(run=run) if natives else m1_report.build(run, tasks, names)
    if failures:
        raise RuntimeError(f"失败模型：{failures}。其余模型的回执和各自日志已保存在 {run}")
    return result


def report(project, backbones=None, output=OUTPUT, limit=None):
    import m1_report
    project = Path(project).resolve()
    tasks = data.cohort(project, limit)
    return m1_report.build(run_folder(project, tasks, output), tasks, list(backbones or infer.BACKBONES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["all", "worker", "report"])
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--backbone", choices=(*infer.BACKBONES, infer.SELFTEST), action="append")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--limit", type=int, help="冒烟：只取前几条轨迹各一个几何窗口，结果写入独立目录")
    parser.add_argument("--natives", action="store_true", help="只存三种水质原图的预测，不做其余输入和回执")
    args = parser.parse_args()
    args.project = args.project.resolve()
    if args.phase == "worker":
        if not args.backbone or len(args.backbone) != 1:
            parser.error("worker requires exactly one --backbone")
        args.backbone = args.backbone[0]
        tasks = data.cohort(args.project, args.limit)
        worker(args, run_folder(args.project, tasks, args.output), tasks)
    elif args.phase == "report":
        report(args.project, args.backbone, args.output, args.limit)
    else:
        run_all(args.project, args.backbone, args.output, args.device, args.limit, args.natives)


if __name__ == "__main__":
    main()
