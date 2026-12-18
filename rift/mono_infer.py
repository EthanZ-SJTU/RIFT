"""Monocular forward passes of the public front ends. Loading reuses the Stage 10 verified adapters.

Each call receives left images of one window in time order. No depth label, visibility label or right
image enters inference. Reference poses enter only when `condition_on_reference` is requested, a DA3
diagnostic that hands the true camera motion to the model's own camera-conditioning input.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from mono_common import ADAPTER, BASELINES
from mono_data import FRAMES, HEIGHT, WIDTH, load_window, visible

BACKBONES = ("DA3", "VGGT", "VGGT_Omega", "MapAnything", "Wat3R_Ren", "WaterVGGT_public", "CUT3R")
SELFTEST = "selftest"
LABEL = {"DA3": "DA3", "VGGT": "VGGT", "VGGT_Omega": "VGGT-Ω", "MapAnything": "MapAnything",
         "Wat3R_Ren": "Wat3R", "WaterVGGT_public": "Water-VGGT", "CUT3R": "CUT3R", SELFTEST: "自测回放"}
PROTOCOL = "mono-left-280x504-v3"
EVERY = tuple(range(FRAMES))
RAY_GRID = (160, 288)           # resolution of DA3's ray field for a 280×504 input


def baselines(project):
    """The folder the adapter treats as its project root: backbone sources, weights and loader modules."""
    return Path(project) / BASELINES


def stage10(project):
    folder = Path(project) / ADAPTER
    if not (folder / "inference10.py").is_file():
        raise FileNotFoundError(f"找不到对比主干的推理适配：{folder}")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import inference10
    return inference10


def engine(device):
    import torch
    info = dict(torch=str(torch.__version__), device=device)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请选择 GPU 运行时后重新运行本阶段。")
        info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    bf16_supported=bool(torch.cuda.is_bf16_supported()))
    return info


def identity(project, backbone, device):
    if backbone == SELFTEST:
        return dict(model="replay of the archived 16-view DA3 output; pipeline check only", engine="numpy",
                    protocol=PROTOCOL)
    return dict(model=stage10(project).provenance(baselines(project), backbone), engine=engine(device), protocol=PROTOCOL)


def centres_of(world_to_camera):
    """Camera centres of N world-to-camera transforms given as (N, 3 or 4, 4)."""
    R, t = world_to_camera[:, :3, :3], world_to_camera[:, :3, 3:4]
    return -(np.swapaxes(R, 1, 2) @ t)[..., 0]


def camera_to_world(world_to_camera):
    """Camera-to-world transforms (N, 4, 4) of N world-to-camera transforms given as (N, 3 or 4, 4)."""
    c2w = np.tile(np.eye(4), (len(world_to_camera), 1, 1))
    c2w[:, :3, :3] = np.swapaxes(world_to_camera[:, :3, :3], 1, 2)
    c2w[:, :3, 3] = centres_of(world_to_camera)
    return c2w


def poses_from(quaternions, centres):
    """Camera-to-world transforms from camera-to-world quaternions with the real part last, and camera centres."""
    q = np.asarray(quaternions, dtype=np.float64)
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    c2w = np.tile(np.eye(4), (len(q), 1, 1))
    c2w[:, :3, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                               2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                               2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    c2w[:, :3, 3] = centres
    return c2w


def normalised_reference(c2w):
    """World-to-camera transforms relative to the first view, translations in units of the median
    camera distance (at least 0.1). Mirrors DepthAnything3._normalize_extrinsics."""
    w2c = np.linalg.inv(c2w)
    w2c = w2c @ np.linalg.inv(w2c[0])
    scale = max(float(np.median(np.linalg.norm(np.linalg.inv(w2c)[:, :3, 3], axis=1))), 0.1)
    w2c[:, :3, 3] /= scale
    return w2c


def _native(net, backbone, x):
    """VGGT, VGGT-Ω, Water-VGGT, MapAnything and Wat3R on N views; mirrors the Stage 05 call for sixteen views."""
    import torch
    from torch.nn import functional as F
    n, hw = len(x), tuple(x.shape[-2:])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if backbone == "VGGT_Omega":
        patch = net.model.aggregator.patch_size
        if not isinstance(patch, int):
            patch = patch[0]
        x = F.interpolate(x, size=tuple(round(v / patch) * patch for v in hw), mode="bilinear", align_corners=False)
    aux = c2w = None
    with torch.autocast("cuda", dtype=dtype):
        if backbone == "Wat3R_Ren":
            from wat3r.utils.pose_enc import pose_encoding_to_extri_intri
            out = net(x, need_point=False)
            ext, _ = pose_encoding_to_extri_intri(out["pose_enc"].detach().float(), hw)
            z, conf = out["depth"][0, ..., 0], out["depth_conf"][0]
            c2w = camera_to_world(ext[0].float().cpu().numpy().astype(np.float64))
            centres = c2w[:, :3, 3].copy()
        else:
            norm = "dinov2" if backbone == "MapAnything" else "identity"
            if norm == "dinov2":
                x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor(
                    [.229, .224, .225])[None, :, None, None]
            batch = [dict(img=im[None], idx=i, instance=str(i), true_shape=np.int32([x.shape[-2:]]),
                          data_norm_type=[norm]) for i, im in enumerate(x)]
            if backbone == "MapAnything":
                from mapanything.utils.inference import (preprocess_input_views_for_inference,
                                                         validate_input_views_for_inference)
                batch = preprocess_input_views_for_inference(validate_input_views_for_inference(batch))
                out = net(batch, memory_efficient_inference=True, minibatch_size=1)
            else:
                out = net(batch)
            z = torch.stack([out[i]["pts3d_cam"][0, ..., 2] for i in range(n)])
            conf = torch.stack([out[i]["conf"].reshape(z.shape[-2:]) for i in range(n)])
            centres = torch.stack([row["cam_trans"].reshape(3) for row in out]).float().cpu().numpy()
            if all("cam_quats" in row for row in out):
                # These adapters report camera-to-world rotations as quaternions with the real part last.
                c2w = poses_from(torch.stack([row["cam_quats"].reshape(4) for row in out]).float().cpu().numpy(), centres)
            if all("non_ambiguous_mask_logits" in row for row in out):
                aux = torch.stack([out[i]["non_ambiguous_mask_logits"].reshape(z.shape[-2:]) for i in range(n)])
    maps = [z, conf] + ([aux] if aux is not None else [])
    if z.shape[-2:] != hw:
        maps = [F.interpolate(m[:, None].float(), size=hw, mode="nearest-exact")[:, 0] for m in maps]
    result = dict(z=maps[0].float().cpu().numpy(), conf=maps[1].float().cpu().numpy(), centers=centres)
    if c2w is not None and np.isfinite(c2w).all():
        result["c2w"] = c2w
    if aux is not None:
        result["aux"] = maps[2].float().cpu().numpy()
    return result


def _stream(net, rgb):
    """CUT3R on N views in time order; mirrors the Stage 05 recurrent rollout."""
    import torch
    import stream05
    from src.dust3r.utils.camera import pose_encoding_to_camera
    device = next(net.parameters()).device
    net.config.model_update_type = "cut3r"
    net._alpha_ema = None
    out, _ = net.forward_recurrent_lighter(stream05.views(rgb), device=device, ret_state=False)
    if len(out) != len(rgb):
        raise ValueError("Incomplete recurrent rollout")
    crop = lambda key: torch.stack([row[key][0, 4:-4, 4:-4] for row in out]).float()   # undo the 4-pixel padding
    z = crop("pts3d_in_self_view")[..., 2]
    conf = crop("conf_self").reshape(z.shape)
    c2w = np.tile(np.eye(4), (len(out), 1, 1))
    for i, row in enumerate(out):
        c2w[i, :3] = pose_encoding_to_camera(row["camera_pose"].detach())[0, :3, :4].float().cpu().numpy()
    z = torch.where(torch.isfinite(z) & (z > 0), z, torch.zeros_like(z))
    return dict(z=z.cpu().numpy(), conf=conf.cpu().numpy(), centers=c2w[:, :3, 3].copy(), c2w=c2w)


def _da3(net, device, x, reference=None, rays=False):
    """DA3 on N views. `reference` is (normalised world-to-camera, intrinsics) for camera conditioning."""
    import torch
    n = len(x)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    sd = x.new_tensor([.229, .224, .225])[None, :, None, None]
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if not cuda or torch.cuda.is_bf16_supported() else torch.float16
    extra, kept = {}, {}
    if reference is not None:
        extra = dict(extrinsics=torch.as_tensor(reference[0], dtype=torch.float32, device=device)[None],
                     intrinsics=torch.as_tensor(reference[1], dtype=torch.float32, device=device)[None])
    if rays:
        solver = net._process_ray_pose_estimation

        def record(output, height, width):
            # The solver deletes the ray field after fitting the cameras; keep it first.
            kept.update(ray=output["ray"], ray_conf=output["ray_conf"])
            return solver(output, height, width)

        net._process_ray_pose_estimation = record
    try:
        with torch.autocast(device.type, dtype=dtype, enabled=cuda):
            out = net(((x - mean) / sd)[None], export_feat_layers=[], use_ray_pose=True, ref_view_strategy="first",
                      **extra)
    finally:
        if rays:
            del net._process_ray_pose_estimation
    w2c = out["extrinsics"][0].float().cpu().numpy()
    c2w = camera_to_world(w2c)
    result = dict(z=out["depth"].reshape(n, HEIGHT, WIDTH).float().cpu().numpy(),
                  conf=out["depth_conf"].reshape(n, HEIGHT, WIDTH).float().cpu().numpy(),
                  centers=c2w[:, :3, 3].copy(), c2w=c2w)
    if rays:
        ray = kept["ray"][0].float().cpu().numpy()
        weight = kept["ray_conf"][0].float().cpu().numpy()
        if weight.ndim == ray.ndim:
            weight = weight[..., 0]
        if ray.ndim != 4 or ray.shape[0] != n or ray.shape[-1] != 6 or weight.shape != ray.shape[:-1]:
            raise ValueError(f"Unexpected DA3 ray field {ray.shape} / {weight.shape}")
        # Channels 3: are the per-cell camera-centre votes that DA3 averages with these weights.
        result.update(ray_origin=np.ascontiguousarray(ray[..., 3:]), ray_conf=weight)
    return result


def _replay(project, window, frames, perturbed, rays):
    """Pipeline check only: the archived 16-view DA3 output of the same window, left frames."""
    stored = load_window(project, window["task"], extra=("raw", "prior", "confidence", "pred_c2w"))
    idx = list(frames)
    z = stored["raw"][idx].astype(np.float32)
    both = np.isfinite(stored["raw"]) & (stored["raw"] > 0) & np.isfinite(stored["prior"]) & (stored["prior"] > 0)
    c2w = stored["pred_c2w"][idx].astype(np.float64)
    # The archived cameras share the units of `prior`; bring them back to the units of `raw`.
    c2w[:, :3, 3] /= float(np.median(stored["prior"][both].astype(np.float64) / stored["raw"][both]))
    if perturbed:
        z = z * (1 + 2e-3 * np.sin(np.arange(z.size, dtype=np.float32).reshape(z.shape)))
    c2w = np.linalg.inv(c2w[0])[None] @ c2w
    result = dict(z=z, conf=stored["confidence"][idx].astype(np.float32), centers=c2w[:, :3, 3].copy(), c2w=c2w)
    if rays:
        # Synthetic votes on DA3's 160×288 ray grid: every cell repeats the camera centre; cells without
        # any visible surface report 20% less motion.
        import cv2
        h, w = RAY_GRID
        seen = np.stack([cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) for v in visible(window)[idx]])
        origin = np.broadcast_to(c2w[:, None, None, :3, 3], (len(idx), h, w, 3)) * np.where(seen > 0, 1.0, 0.8)[..., None]
        result.update(ray_origin=origin.astype(np.float32), ray_conf=np.ones((len(idx), h, w), np.float32))
    return result


class Runner:
    def __init__(self, project, backbone, device="cuda"):
        self.project, self.backbone = Path(project), backbone
        if backbone == SELFTEST:
            self.inner = None
        elif backbone in BACKBONES:
            self.inner = stage10(project).ModelRunner(baselines(project), backbone, device=device)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

    def predict(self, window, rgb=None, frames=EVERY, condition_on_reference=False, rays=False):
        """Raw camera-axis depth, confidence and camera centres for the chosen left frames.

        Depth and camera centres share one arbitrary scale. `rgb` replaces the eight images of the window.
        """
        perturbed = rgb is not None
        rgb = np.asarray(window["rgb"] if rgb is None else rgb)
        if rgb.shape != (FRAMES, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("Supply eight chronological left images of uint8 RGB at 280×504")
        frames = tuple(frames)
        if len(frames) < 2 or list(frames) != sorted(set(frames)) or frames[0] < 0 or frames[-1] >= FRAMES:
            raise ValueError(f"Frames must be at least two increasing indices below {FRAMES}: {frames}")
        if (condition_on_reference or rays) and self.backbone not in ("DA3", SELFTEST):
            raise ValueError("Camera conditioning and ray export are DA3 diagnostics")
        if self.backbone == SELFTEST:
            result = _replay(self.project, window, frames, perturbed or condition_on_reference, rays)
        else:
            import torch
            net, device = self.inner.net, self.inner.device
            torch.manual_seed(0)
            with torch.inference_mode():
                if self.backbone == "CUT3R":
                    result = _stream(net, np.ascontiguousarray(rgb[list(frames)]))
                else:
                    x = torch.as_tensor(np.ascontiguousarray(rgb[list(frames)]), device=device)
                    x = x.permute(0, 3, 1, 2).float() / 255
                    if self.backbone == "DA3":
                        reference = None
                        if condition_on_reference:
                            index = list(frames)
                            reference = (normalised_reference(window["ref_c2w"][index]), window["K"][index])
                        result = _da3(net, device, x, reference, rays)
                    else:
                        result = _native(net, self.backbone, x)
        n = len(frames)
        for key in ("z", "conf", "aux"):
            if key in result and result[key].shape != (n, HEIGHT, WIDTH):
                raise ValueError(f"{self.backbone}: incomplete {key} {result[key].shape}")
        if result["centers"].shape != (n, 3) or not np.isfinite(result["centers"]).all():
            raise ValueError(f"{self.backbone}: invalid camera centres")
        if not np.isfinite(result["conf"]).all():
            raise FloatingPointError(f"{self.backbone}: non-finite confidence")
        return result
