"""Stage 3a. Overlapping eight-frame windows over whole development trajectories, left camera only.

Built from the raw frames exactly like data/prepared (rift_map.data: bicubic RGB, nearest depth, scaled intrinsics,
reference pose inv(T_world_leftcam)). Windows start every STEP frames, so neighbours share 8 - STEP frames.

    python code/long_packets.py build  <project root> [--processes 18]
    python code/long_packets.py verify <project root>    # start-0 windows against data/prepared, must be identical

Output: data/long/<pool>__<traj>__<condition>__<start>.npz (rgb, gt, clear_gt, K, ref_c2w; eight frames, left only)
with a .json sidecar (task, frame_metadata) and data/long/tasks.json. Trajectories already done are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = "data/oceansim_vggt_v4_5groups"
LOADERS = "baselines/RIFT_Map_逐阶段验证_2026-11-13"
OUT = "data/long"
DEV = {"Pool_1": ("traj_01", "traj_02", "traj_03", "traj_04", "traj_05"), "Pool_2": ("traj_01", "traj_02"), "MHL_Pool_Default": ("traj_01", "traj_02")}
TURBID = ("C04", "C03")
FRAMES, STEP, HW = 8, 4, (280, 504)


def folder_of(project, pool, traj, condition):
    for batch in sorted((project / RAW).iterdir()):
        if (batch / pool / traj / condition).is_dir():
            return batch / pool / traj / condition
    raise FileNotFoundError(f"{pool}/{traj}/{condition}")


def frame(project, folder, clear):
    sys.path.insert(0, str(project / LOADERS))
    from rift_map.data import load_gt, load_rgb, reference_c2w, scale_K
    meta = json.loads((folder / "frame.json").read_text())
    old_hw = tuple(reversed(meta["image_size"]))
    c2w = reference_c2w(meta, "left", "w2c")
    if not np.allclose(c2w, reference_c2w(json.loads((clear / "frame.json").read_text()), "left", "w2c"), atol=1e-5):
        raise ValueError(f"C00 and {folder} differ in pose")
    return dict(rgb=load_rgb(folder / "left_rgb.png", HW), gt=load_gt(folder, HW)[0], clear_gt=load_gt(clear, HW)[0],
                K=scale_K(meta["K_left"], old_hw, HW), ref_c2w=c2w,
                meta={"frame_id": meta["frame_id"], "water_config": meta.get("water_config"), "particles": meta.get("particles")})


def build_one(job):
    project, pool, traj, condition = job
    out = project / OUT
    folder, clear_folder = folder_of(project, pool, traj, condition), folder_of(project, pool, traj, "C00")
    names = sorted(p.name for p in folder.iterdir() if p.is_dir())
    if names != sorted(p.name for p in clear_folder.iterdir() if p.is_dir()):
        raise ValueError(f"{pool}/{traj}: {condition} and C00 frames differ")
    starts = list(range(0, len(names) - FRAMES + 1, STEP))
    ids = [f"{pool}__{traj}__{condition}__{s:06d}" for s in starts]
    tasks = [dict(id=i, pool=pool, traj=traj, trajectory=f"{pool}/{traj}", condition=condition, start=s, geo=f"{pool}__{traj}__{s:06d}",
                  frames=names[s:s + FRAMES]) for i, s in zip(ids, starts)]
    if all((out / f"{i}.json").is_file() for i in ids):
        return tasks
    start = time.time()
    frames = [frame(project, folder / n, clear_folder / n) for n in names]
    for task, s in zip(tasks, starts):
        if (out / f"{task['id']}.json").is_file():
            continue
        chunk = frames[s:s + FRAMES]
        arrays = {k: np.stack([f[k] for f in chunk]) for k in ("rgb", "gt", "clear_gt", "K", "ref_c2w")}
        tmp = out / f"{task['id']}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, out / f"{task['id']}.npz")
        (out / f"{task['id']}.json").write_text(json.dumps(dict(task=task, frame_metadata=[f["meta"] for f in chunk])), encoding="utf-8")
    print(f"{pool}/{traj}/{condition}: {len(names)} frames, {len(tasks)} windows, {time.time() - start:.0f}s", flush=True)
    return tasks


def build(project, processes):
    (project / OUT).mkdir(parents=True, exist_ok=True)
    jobs = [(project, pool, traj, c) for pool, trajs in DEV.items() for traj in trajs for c in TURBID]
    with Pool(processes) as workers:
        tasks = [t for part in workers.imap(build_one, jobs) for t in part]
    (project / OUT / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    print(f"{len(tasks)} windows in {project / OUT}", flush=True)


def verify(project):
    """Every prepared turbid window that starts on the long grid must equal the long packet, array by array."""
    prepared = json.loads((project / "data/prepared/tasks.json").read_text())
    checked = 0
    for t in prepared:
        if t["condition"] not in TURBID or int(t["start"]) % STEP:
            continue
        mine = project / OUT / f"{t['id']}.npz"
        if not mine.is_file():
            continue
        with np.load(project / "data/prepared" / f"{t['id']}.npz") as a, np.load(mine) as b:
            for key in ("rgb", "gt", "clear_gt", "K", "ref_c2w"):
                if not np.array_equal(a[key][:, 0], b[key], equal_nan=key not in ("rgb",)):
                    raise SystemExit(f"MISMATCH {t['id']} {key}")
        checked += 1
    print(f"identical: {checked} prepared windows", flush=True)
    if not checked:
        raise SystemExit("nothing to compare")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("build", "verify"))
    parser.add_argument("project", type=Path)
    parser.add_argument("--processes", type=int, default=18)
    args = parser.parse_args()
    project = args.project.resolve()
    build(project, args.processes) if args.phase == "build" else verify(project)


if __name__ == "__main__":
    main()
