"""Shared, cached top-down ego trajectory for a video segment.

Several metro-dense refinement steps (named-route corridor alignment, unmapped
head/tail extrapolation, highway sign-chain spine, named-endpoint bridging)
each need the clip's top-down trajectory. Re-running frame-to-frame ORB VO in
every step is slow, and ORB VO accumulates heading drift over long or
multi-turn drives. This module computes the trajectory once per
``(video, segment, sampling, backend)``, caches it on disk, and optionally uses
LoopMap (Pan et al. 2026, facebookresearch/loopmap) - a looped VGGT-Omega
feed-forward structure-from-motion model - which reconstructs all keyframes
jointly and therefore has no frame-to-frame drift.

Backend selection (``MONO_OSM_TRAJ_BACKEND``):

* ``orb`` - the package's ORB essential-matrix VO (default, always available);
* ``loopmap`` - LoopMap; requires the ``loopmap`` package and its gated
  checkpoint (``LOOPMAP_CHECKPOINT`` path or the Hugging Face cache). Falls
  back to ORB with a printed reason when unavailable;
* ``auto`` - LoopMap when available, ORB otherwise.

Both backends return ``(xz, timestamps)``: an ``(N, 2)`` top-down path (x
lateral at the first frame, z forward, arbitrary scale) and the video time in
seconds of every row.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

__all__ = ["clip_trajectory", "resolve_backend", "project_cameras_to_ground"]

_LOOPMAP_ALGO_VERSION = 1


def _cache_root() -> Path:
    env = os.environ.get("MONO_OSM_TRAJ_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "monocular_osm" / "trajectories"


def _loopmap_checkpoint() -> str | None:
    env = os.environ.get("LOOPMAP_CHECKPOINT")
    if env and Path(env).is_file():
        return env
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache("facebook/loopmap", "model.safetensors")
        if isinstance(hit, str) and Path(hit).is_file():
            return hit
    except Exception:
        pass
    return None


def resolve_backend(requested: str | None = None) -> tuple[str, str | None]:
    """``(backend, reason)``: the backend that will actually run and why not the requested one."""
    from . import components as _comp

    active = _comp._ACTIVE_COMPONENTS.get().get("trajectory")
    req = (requested or active or os.environ.get("MONO_OSM_TRAJ_BACKEND") or "orb").strip().lower()
    if req == "orb":
        return "orb", None
    if req in {"loopmap", "auto"}:
        import importlib.util

        if importlib.util.find_spec("loopmap") is None:
            return "orb", "loopmap package unavailable"
        if _loopmap_checkpoint() is None:
            return "orb", "loopmap checkpoint unavailable (gated facebook/loopmap not downloaded)"
        try:
            import torch

            if not torch.cuda.is_available():
                return "orb", "loopmap needs CUDA"
        except Exception:
            return "orb", "torch unavailable"
        return "loopmap", None
    if req == "da3":
        import importlib.util

        if importlib.util.find_spec("depth_anything_3") is None:
            return "orb", "depth_anything_3 package unavailable"
        try:
            import torch

            if not torch.cuda.is_available():
                return "orb", "da3 needs CUDA"
        except Exception:
            return "orb", "torch unavailable"
        return "da3", None
    if _comp.has_component("trajectory", req):
        return req, None
    return "orb", f"unknown backend {req!r}"


def project_cameras_to_ground(camera_to_world: np.ndarray) -> np.ndarray:
    """Top-down ``(N, 2)`` path from OpenCV camera-to-world poses.

    The ground normal is the mean camera "up" axis (-Y in OpenCV camera axes),
    so a dashcam's pitch and the reconstruction's arbitrary world frame do not
    tilt the path. x is the first camera's right axis and z its forward axis,
    both projected onto the ground plane - the same convention as
    :func:`monocular_osm.visual_odometry.estimate_trajectory`.
    """
    c2w = np.asarray(camera_to_world, dtype=np.float64)
    centres = c2w[:, :3, 3]
    up = -np.mean(c2w[:, :3, 1], axis=0)
    n_up = float(np.linalg.norm(up))
    up = up / n_up if n_up > 1e-9 else np.array([0.0, -1.0, 0.0])
    right0 = c2w[0, :3, 0] - np.dot(c2w[0, :3, 0], up) * up
    fwd0 = c2w[0, :3, 2] - np.dot(c2w[0, :3, 2], up) * up
    if np.linalg.norm(fwd0) < 1e-9:
        fwd0 = np.cross(up, right0)
    fwd0 = fwd0 / max(np.linalg.norm(fwd0), 1e-12)
    right0 = np.cross(fwd0, up)
    right0 = right0 / max(np.linalg.norm(right0), 1e-12)
    rel = centres - centres[0]
    return np.column_stack([rel @ right0, rel @ fwd0])


def _orb_trajectory(video_path: Path, s0: float, s1: float | None, stride: int, max_width: int):
    from .fast_frame_extract import extract_frames_fast as extract_frames
    from .visual_odometry import estimate_trajectory

    fr = extract_frames(Path(video_path), stride=stride, start_sec=s0, end_sec=s1,
                        max_frames=None, max_width=max_width)
    try:
        if len(fr.frames) < 20:
            return None
        xz = np.asarray(estimate_trajectory(fr.frames).xz, dtype=np.float64)
        ts = np.asarray(fr.timestamps, dtype=np.float64)
    finally:
        fr.close()
    return xz, ts


def _loopmap_trajectory(video_path: Path, s0: float, s1: float | None, *,
                        keyframe_hz: float, max_keyframes: int, speed_mult: float):
    import cv2
    import torch
    from loopmap import LoopMapper, MemoryEfficientInference

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    t_end = float(s1) if s1 is not None else (n_total / fps if fps > 0 else 0.0)
    dur = max(1.0, t_end - float(s0))
    # Hyperlapse clips cover more road per second: sample proportionally denser.
    hz = float(keyframe_hz) * max(1.0, float(speed_mult))
    n_kf = int(np.clip(round(dur * hz) + 1, 24, int(max_keyframes)))
    t_kf = np.linspace(float(s0), float(s0) + dur, n_kf)
    imgs, ts = [], []
    for t in t_kf:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        h, w = bgr.shape[:2]
        scale = 512.0 / max(h, w)
        nh, nw = int(round(h * scale / 16.0)) * 16, int(round(w * scale / 16.0)) * 16
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        imgs.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
        ts.append(float(t))
    cap.release()
    if len(imgs) < 12:
        return None
    images = torch.stack(imgs)
    ckpt = _loopmap_checkpoint()
    mapper = LoopMapper.from_checkpoint(ckpt, device="cuda")
    mapper.model.memory_efficient_inference = MemoryEfficientInference()
    try:
        result = mapper.loop(images.to("cuda")).primary
        c2w = result.camera_to_world.detach().float().cpu().numpy()
    finally:
        del mapper
        torch.cuda.empty_cache()
    return project_cameras_to_ground(c2w), np.asarray(ts, dtype=np.float64)


def _da3_trajectory(video_path: Path, s0: float, s1: float | None, *, max_keyframes: int = 32):
    """Top-down ``(xz, timestamps)`` via Depth Anything 3 multi-view poses."""
    from .da3_reconstruction import reconstruct_da3
    from .fast_frame_extract import extract_frames_fast as extract_frames

    fr = extract_frames(Path(video_path), stride=8, start_sec=s0, end_sec=s1,
                        max_frames=None, max_width=640)
    try:
        n_frames = len(fr.frames)
        if n_frames < 12:
            return None
        n_kf = int(np.clip(max_keyframes, 12, min(64, n_frames)))
        idx = np.linspace(0, n_frames - 1, n_kf).astype(int)
        kf_imgs = [fr.frames[int(i)] for i in idx]
        ts = np.asarray([fr.timestamps[int(i)] for i in idx], dtype=np.float64)
    finally:
        fr.close()
    rec = reconstruct_da3(kf_imgs, max_keyframes=len(kf_imgs))
    extrinsics = getattr(rec, "extrinsics", None)
    if extrinsics is None or len(extrinsics) != len(ts):
        return None
    w2c = np.asarray(extrinsics, dtype=np.float64)
    c2w = np.zeros((len(w2c), 4, 4), dtype=np.float64)
    c2w[:, 3, 3] = 1.0
    for i in range(len(w2c)):
        r = w2c[i, :3, :3]
        t = w2c[i, :3, 3]
        c2w[i, :3, :3] = r.T
        c2w[i, :3, 3] = -r.T @ t
    return project_cameras_to_ground(c2w), ts


def clip_trajectory(
    video_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    *,
    stride: int = 8,
    max_width: int = 640,
    speed_mult: float = 1.0,
    backend: str | None = None,
    keyframe_hz: float = 1.0,
    max_keyframes: int = 320,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Cached ``(xz, timestamps, backend_used)`` for one video segment, or None."""
    video_path = Path(video_path)
    if not video_path.is_file():
        return None
    from . import components as _comp
    from .visual_odometry import VO_ALGO_VERSION

    used, reason = resolve_backend(backend)
    st = video_path.stat()
    if used == "loopmap":
        key = f"loopmap:v{_LOOPMAP_ALGO_VERSION}:{keyframe_hz}:{max_keyframes}:{speed_mult:.2f}"
    elif used == "da3":
        key = f"da3:v1:{min(int(max_keyframes), 64)}"
    elif used == "orb":
        key = f"orb:v{VO_ALGO_VERSION}:{int(stride)}:{int(max_width)}"
    else:
        spec = _comp.get_component("trajectory", used)
        key = f"{used}:v{spec.version}:{int(stride)}:{int(max_width)}:{keyframe_hz}:{max_keyframes}:{speed_mult:.2f}"
    ident = f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{float(start_sec):.2f}|{end_sec}|{key}"
    tag = hashlib.sha256(ident.encode("utf-8")).hexdigest()[:20]
    root = _cache_root()
    path = root / f"traj_{tag}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as d:
                return np.asarray(d["xz"]), np.asarray(d["ts"]), str(d["backend"])
        except Exception:
            pass
    out = None
    if used != "orb":
        try:
            if used == "loopmap":
                out = _loopmap_trajectory(video_path, float(start_sec or 0.0), end_sec,
                                          keyframe_hz=keyframe_hz, max_keyframes=max_keyframes,
                                          speed_mult=speed_mult)
            elif used == "da3":
                out = _da3_trajectory(video_path, float(start_sec or 0.0), end_sec,
                                      max_keyframes=max_keyframes)
            else:
                spec = _comp.get_component("trajectory", used)
                out = _comp.call_with_compatible_kwargs(
                    spec.factory,
                    video_path,
                    float(start_sec or 0.0),
                    end_sec,
                    stride=int(stride),
                    max_width=int(max_width),
                    speed_mult=float(speed_mult),
                    keyframe_hz=float(keyframe_hz),
                    max_keyframes=int(max_keyframes),
                )
        except Exception as exc:
            print(f"      -> [trajectory] {used} failed ({type(exc).__name__}: {exc}); using ORB VO")
            out, used = None, "orb"
            key = f"orb:v{VO_ALGO_VERSION}:{int(stride)}:{int(max_width)}"
            ident = f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{float(start_sec):.2f}|{end_sec}|{key}"
            path = root / f"traj_{hashlib.sha256(ident.encode('utf-8')).hexdigest()[:20]}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as d:
                    return np.asarray(d["xz"]), np.asarray(d["ts"]), "orb"
    elif reason and (backend or _comp._ACTIVE_COMPONENTS.get().get("trajectory") or os.environ.get("MONO_OSM_TRAJ_BACKEND", "orb")) != "orb":
        print(f"      -> [trajectory] {reason}; using ORB VO")
    if out is None:
        out = _orb_trajectory(video_path, float(start_sec or 0.0), end_sec, int(stride), int(max_width))
    if out is None:
        return None
    xz, ts = out
    xz = np.asarray(xz, dtype=np.float64)
    ts = np.asarray(ts, dtype=np.float64)
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, xz=xz, ts=ts, backend=np.array(used), meta=np.array(json.dumps({"ident": ident})))
        os.replace(tmp, path)
    except Exception:
        pass
    return xz, ts, used
