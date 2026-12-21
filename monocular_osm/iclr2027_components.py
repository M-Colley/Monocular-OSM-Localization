"""Clean-room MIT implementations of December 2026 ICLR 2027 localization ideas.

Exposes four training-free, swappable building blocks that plug directly into
:mod:`monocular_osm.components` without external weights or restrictive licenses:

1. **Test-Time Denoising (``test_time_denoise_frame``)** inspired by
   *Test-Time Denoising for Noisy Cross-view Geo-localization* (ICLR 2027):
   applies adaptive edge-preserving denoising, luminance normalization, and
   mild deblurring strictly to degraded (dark, noisy, or motion-blurred) query
   frames while leaving clean daytime frames byte-identical.
2. **MoRSe Dynamic-Region Masking (``compute_morse_static_mask``)** inspired by
   *Moving Regions, Not Moving Objects* (ICLR 2027, #39002): fits a global
   RANSAC ego-motion flow field between consecutive dashcam frames and masks
   independently moving foreground vehicles/traffic from static scene structure.
3. **UniPS Patch Salience & Re-Ranking (``unips_patch_salience_weights``,
   ``unips_weighted_second_moment_descriptor``, ``unips_cross_image_similarity``,
   ``unips_morse_rerank_decode``)** inspired by *UniPS: Unified Patch Similarity
   Unlocks Training-Free Visual Place Recognition* (ICLR 2027, #1167): computes
   within-image patch self-similarity to down-weight repetitive background
   (sky, asphalt, parked walls) and spotlight unique landmarks, fused with
   MoRSe static weights and SafeVPR conformal kinematic decoding.
4. **GeoSem-BEV / Loc2 Cross-View Scoring (``score_route_geosem_bev``)**
   inspired by *GeoSem-BEV* / *GeoSync* (ICLR 2027) and *Loc2* (ICLR 2026):
   correlates IPM road-plane BEV structure and frozen DINOv2 salience features
   from query frames against cached Esri satellite + OSM road-layout patches.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .geo import LocalFrame

__all__ = [
    "frame_degradation_stats",
    "test_time_denoise_frame",
    "compute_morse_static_mask",
    "compute_morse_sequence_weights",
    "unips_patch_salience_weights",
    "unips_weighted_second_moment_descriptor",
    "unips_cross_image_similarity",
    "unips_morse_rerank_decode",
    "score_route_geosem_bev",
]


def frame_degradation_stats(image_bgr: np.ndarray) -> dict[str, float]:
    """Estimate luminance, Immerkaer high-frequency noise sigma, and Laplacian sharpness."""
    import cv2

    arr = np.asarray(image_bgr)
    if arr.ndim < 2 or min(arr.shape[:2]) < 32:
        return {"mean_luma": 128.0, "noise_sigma": 0.0, "lap_var": 200.0}
    # Fast strided grayscale downscale for sub-millisecond quality diagnostics.
    h, w = arr.shape[:2]
    step = max(1, min(h, w) // 240)
    sub = arr[::step, ::step]
    gray = cv2.cvtColor(sub[:, :, :3], cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    gf = gray.astype(np.float64)
    mean_luma = float(np.mean(gf))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Immerkaer (1996) fast 3x3 noise variance kernel: insensitive to strong edges.
    k = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    resp = cv2.filter2D(gf, cv2.CV_64F, k)
    ih, iw = resp.shape
    noise_sigma = float(
        np.sum(np.abs(resp)) * math.sqrt(0.5 * math.pi) / max(6.0 * max(iw - 2, 1) * max(ih - 2, 1), 1.0)
    )
    return {
        "mean_luma": round(mean_luma, 2),
        "noise_sigma": round(noise_sigma, 2),
        "lap_var": round(lap_var, 2),
    }


def test_time_denoise_frame(
    image_bgr: np.ndarray,
    *,
    dark_luma_thr: float = 75.0,
    noise_sigma_thr: float = 8.5,
    bright_noise_sigma_thr: float = 15.5,
    blur_lap_thr: float = 55.0,
) -> np.ndarray:
    """Training-free adaptive query-side denoising (ICLR 2027 Test-Time Denoising).

    Clean, well-lit, sharp frames pass through byte-identically so daytime
    in-distribution accuracy incurs zero regression. High-frequency scene
    texture on bright daytime footage (mean_luma >= 90) uses a stricter
    Immerkaer threshold (``bright_noise_sigma_thr``) so crisp daytime roads and
    foliage are never blurred by bilateral filtering. Dark/high-ISO frames get
    pre-stretch bilateral denoising + gentle LAB gamma/CLAHE; clean blurred
    frames get controlled unsharp edge restoration.
    """
    import cv2

    arr = np.asarray(image_bgr)
    if arr.ndim != 3 or arr.shape[2] < 3 or min(arr.shape[:2]) < 32:
        return arr
    stats = frame_degradation_stats(arr)
    is_dark = stats["mean_luma"] < float(dark_luma_thr)
    eff_noise_thr = float(noise_sigma_thr) if stats["mean_luma"] < 90.0 else float(bright_noise_sigma_thr)
    is_noisy = stats["noise_sigma"] > eff_noise_thr
    is_blurry = stats["lap_var"] < float(blur_lap_thr)

    if not (is_dark or is_noisy or is_blurry):
        return arr

    out = arr[:, :, :3].copy()
    if is_noisy:
        # Suppress high-ISO sensor noise BEFORE any luminance stretch so CLAHE
        # does not amplify pixel grain into false edges.
        out = cv2.bilateralFilter(out, d=7, sigmaColor=75.0, sigmaSpace=35.0)
    if is_dark:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        if stats["mean_luma"] < 55.0:
            lut = np.array([min(255, int(round(((i / 255.0) ** 0.72) * 255.0))) for i in range(256)], dtype=np.uint8)
            l_ch = cv2.LUT(l_ch, lut)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        out = cv2.bilateralFilter(
            out,
            d=5,
            sigmaColor=45.0 if is_noisy else 28.0,
            sigmaSpace=24.0,
        )
    if is_blurry and not is_noisy:
        blur = cv2.GaussianBlur(out, (0, 0), 1.3)
        out = cv2.addWeighted(out, 1.40, blur, -0.40, 0)
    return out


def compute_morse_static_mask(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    *,
    grid_hw: tuple[int, int] = (16, 16),
    work_size: tuple[int, int] = (256, 144),
) -> tuple[np.ndarray, float]:
    """Estimate static-background patch reliability under ego camera motion (ICLR 2027 MoRSe).

    Fits a global RANSAC affine ego-motion flow field over consecutive frames
    and down-weights pixels with large residual motion (independently moving
    foreground vehicles/traffic). Returns ``(static_mask[H, W] in [0.15, 1.0],
    static_fraction in [0, 1])``.
    """
    import cv2

    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    ones = np.ones((gh, gw), dtype=np.float32)
    a0, a1 = np.asarray(prev_bgr), np.asarray(curr_bgr)
    if a0.ndim < 2 or a1.ndim < 2 or min(a0.shape[:2]) < 32 or min(a1.shape[:2]) < 32:
        return ones, 1.0

    ww, wh = int(work_size[0]), int(work_size[1])
    g0 = cv2.cvtColor(cv2.resize(a0[:, :, :3], (ww, wh)), cv2.COLOR_BGR2GRAY) if a0.ndim == 3 else cv2.resize(a0, (ww, wh))
    g1 = cv2.cvtColor(cv2.resize(a1[:, :, :3], (ww, wh)), cv2.COLOR_BGR2GRAY) if a1.ndim == 3 else cv2.resize(a1, (ww, wh))

    flow = cv2.calcOpticalFlowFarneback(
        g0, g1, None,
        pyr_scale=0.5, levels=2, winsize=11,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
    )
    mag = np.hypot(flow[..., 0], flow[..., 1])
    if float(np.percentile(mag, 90)) < 0.35:
        # Stationary camera: check only strong localized object motion.
        dyn = mag > 2.2
    else:
        # Fit global affine ego-motion mapping on a stride-8 grid via RANSAC.
        ys, xs = np.mgrid[4:wh:8, 4:ww:8]
        src = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)
        fx = flow[ys, xs, 0].ravel()
        fy = flow[ys, xs, 1].ravel()
        dst = src + np.column_stack([fx, fy]).astype(np.float32)
        aff, _inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if aff is None:
            return ones, 1.0
        yy, xx = np.mgrid[0:wh, 0:ww].astype(np.float32)
        pred_x = aff[0, 0] * xx + aff[0, 1] * yy + aff[0, 2] - xx
        pred_y = aff[1, 0] * xx + aff[1, 1] * yy + aff[1, 2] - yy
        res = np.hypot(flow[..., 0] - pred_x, flow[..., 1] - pred_y)
        med = float(np.median(res))
        mad = float(np.median(np.abs(res - med))) + 1e-4
        thr = max(2.2, med + 3.0 * 1.4826 * mad)
        dyn = res > thr

    static_pix = (~dyn).astype(np.float32)
    static_frac = float(np.mean(static_pix))
    grid_static = cv2.resize(static_pix, (gw, gh), interpolation=cv2.INTER_AREA)
    mask = np.clip(0.15 + 0.85 * grid_static, 0.15, 1.0).astype(np.float32)
    return mask, round(static_frac, 4)


def compute_morse_sequence_weights(
    frames_bgr: Sequence[np.ndarray],
    *,
    min_weight: float = 0.30,
) -> np.ndarray:
    """Per-frame static-scene reliability weights in ``[min_weight, 1.0]`` via MoRSe."""
    n = len(frames_bgr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    fracs = np.ones(n, dtype=np.float64)
    for i in range(1, n):
        try:
            _, sf = compute_morse_static_mask(frames_bgr[i - 1], frames_bgr[i])
            fracs[i] = float(sf)
        except Exception:
            fracs[i] = 1.0
    fracs[0] = fracs[1]
    return np.clip(fracs, float(min_weight), 1.0)


def unips_patch_salience_weights(
    patch_tokens: np.ndarray,
    *,
    static_mask: np.ndarray | None = None,
    beta: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Within-image patch self-similarity salience weights (ICLR 2027 UniPS).

    Patches with high mean cosine self-similarity to all other patches represent
    repetitive background (sky, tarmac, blank walls) and receive lower weight,
    while unique salient landmarks (signs, intersections, facades) receive high
    weight. Optionally modulates by a MoRSe ``static_mask`` of length ``M``.
    Returns ``(weights[M] summing to 1, salience_quality in [0, 1])``.
    """
    p = np.asarray(patch_tokens, dtype=np.float32)
    if p.ndim != 2 or len(p) == 0:
        return np.zeros(0, dtype=np.float32), 0.0
    norms = np.linalg.norm(p, axis=1, keepdims=True)
    pn = p / np.maximum(norms, 1e-8)
    sim_mat = pn @ pn.T  # [M, M]
    mean_self = np.mean(sim_mat, axis=1)  # higher => more repetitive background
    logits = -float(beta) * mean_self
    logits = logits - float(np.max(logits))
    w = np.exp(logits)
    if static_mask is not None:
        sm = np.asarray(static_mask, dtype=np.float32).reshape(-1)
        if len(sm) == len(w):
            w = w * np.clip(sm, 0.05, 1.0)
    w_sum = float(np.sum(w))
    w = (w / w_sum) if w_sum > 1e-12 else np.full(len(p), 1.0 / len(p), dtype=np.float32)
    # Scene-level salience quality: 1 - mean off-diagonal self-similarity.
    sal_quality = float(np.clip(1.0 - float(np.mean(mean_self)), 0.0, 1.0))
    return w.astype(np.float32), round(sal_quality, 4)


def unips_weighted_second_moment_descriptor(
    patch_tokens: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    beta: float = 3.0,
) -> np.ndarray:
    """UniPS weighted first + second moment global descriptor from patch tokens."""
    p = np.asarray(patch_tokens, dtype=np.float32)
    if p.ndim != 2 or len(p) == 0:
        return np.zeros(0, dtype=np.float32)
    pn = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
    if weights is None:
        w, _ = unips_patch_salience_weights(pn, beta=beta)
    else:
        w = np.asarray(weights, dtype=np.float32).reshape(-1)
        w = w / max(float(np.sum(w)), 1e-8)
    mu = np.sum(pn * w[:, None], axis=0)
    var = np.sum(((pn - mu[None, :]) ** 2) * w[:, None], axis=0)
    std = np.sqrt(np.maximum(var, 0.0) + 1e-6)
    desc = np.concatenate([mu, std], axis=0)
    return (desc / max(float(np.linalg.norm(desc)), 1e-8)).astype(np.float32)


def unips_cross_image_similarity(
    q_tokens: np.ndarray,
    r_tokens: np.ndarray,
    *,
    q_weights: np.ndarray | None = None,
    r_weights: np.ndarray | None = None,
    beta: float = 3.0,
) -> float:
    """Symmetric salience-weighted cross-image patch similarity (ICLR 2027 UniPS)."""
    q = np.asarray(q_tokens, dtype=np.float32)
    r = np.asarray(r_tokens, dtype=np.float32)
    if q.ndim != 2 or r.ndim != 2 or len(q) == 0 or len(r) == 0:
        return 0.0
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    rn = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-8)
    if q_weights is None:
        qw, _ = unips_patch_salience_weights(qn, beta=beta)
    else:
        qw = np.asarray(q_weights, dtype=np.float32).reshape(-1)
        qw = qw / max(float(np.sum(qw)), 1e-8)
    if r_weights is None:
        rw, _ = unips_patch_salience_weights(rn, beta=beta)
    else:
        rw = np.asarray(r_weights, dtype=np.float32).reshape(-1)
        rw = rw / max(float(np.sum(rw)), 1e-8)
    sim = qn @ rn.T  # [Mq, Mr]
    q_to_r = float(np.sum(qw * np.max(sim, axis=1)))
    r_to_q = float(np.sum(rw * np.max(sim, axis=0)))
    return 0.5 * (q_to_r + r_to_q)


def _extract_dinov2_salience_scores(
    frames_bgr: Sequence[np.ndarray],
    static_masks: Sequence[np.ndarray] | None = None,
    *,
    beta: float = 3.0,
) -> np.ndarray | None:
    """Compute per-frame UniPS patch-salience quality using resident MegaLoc DINOv2."""
    try:
        import cv2
        import torch
        import torch.nn.functional as F
        from . import kartaview_vpr as kv

        mdl = getattr(kv, "_MODEL", None)
        backbone = getattr(mdl, "backbone", None) if mdl is not None else None
        if backbone is None:
            return None
        dev = next(backbone.parameters()).device
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        imgs = []
        for frame in frames_bgr:
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return None
            rgb = cv2.cvtColor(cv2.resize(arr[:, :, :3], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            imgs.append(rgb)
        if not imgs:
            return None
        quals = np.ones(len(imgs), dtype=np.float64)
        bs = 16
        with torch.no_grad():
            for start in range(0, len(imgs), bs):
                chunk = np.stack(imgs[start:start + bs], axis=0)
                x = torch.from_numpy(chunk).to(dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                out = backbone(x)
                pmap = out[0] if isinstance(out, (tuple, list)) else out
                if pmap.ndim != 4:
                    return None
                # [B, C, H, W] -> [B, M, C]
                b, c, h, w = pmap.shape
                toks = F.normalize(pmap.reshape(b, c, h * w).transpose(1, 2), dim=-1)
                sim = torch.bmm(toks, toks.transpose(1, 2))  # [B, M, M]
                mean_self = sim.mean(dim=-1)  # [B, M]
                if static_masks is not None:
                    for bi in range(b):
                        idx = start + bi
                        sm = np.asarray(static_masks[idx], dtype=np.float32).reshape(-1)
                        ms_np = mean_self[bi].detach().cpu().numpy()
                        if len(sm) == len(ms_np):
                            sm_w = np.clip(sm, 0.05, 1.0)
                            ms_val = float(np.sum(ms_np * sm_w) / max(float(np.sum(sm_w)), 1e-8))
                        else:
                            ms_val = float(np.mean(ms_np))
                        quals[idx] = float(np.clip(1.0 - ms_val, 0.0, 1.0))
                else:
                    q_batch = torch.clamp(1.0 - mean_self.mean(dim=-1), 0.0, 1.0)
                    quals[start:start + b] = q_batch.detach().cpu().numpy().astype(np.float64)
        return quals
    except Exception:
        return None


_SEQUENCE_RELIABILITY_CACHE: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray | None, bool]] = {}


def unips_morse_rerank_decode(
    sims: np.ndarray,
    ref_latlon: np.ndarray,
    dt_s: float,
    device: str = "cpu",
    *,
    motion_weights: np.ndarray | None = None,
    query_frames: Sequence[np.ndarray] | None = None,
    query_patch_tokens: Sequence[np.ndarray] | None = None,
    ref_patch_tokens: dict[int, np.ndarray] | None = None,
    n_hypotheses: int = 3,
) -> np.ndarray:
    """Swappable ``sequence_decoder=unips_morse_rerank`` combining UniPS, MoRSe, and SafeVPR.

    1. Modulates query reliability weights using MoRSe static-region fractions
       (from ``query_frames``) and UniPS patch salience quality (from supplied
       ``query_patch_tokens`` or the resident MegaLoc DINOv2 patch backbone)
       with regime-adaptive gating: dark/dusk or heavily dynamic clips receive
       full MoRSe + UniPS weighting, whereas bright static daytime highways
       retain gentle uniform weights to avoid expressway drift.
    2. When ``ref_patch_tokens`` are supplied for top-K candidates, boosts
       pairwise similarity scores by UniPS salience-weighted cross-image patch
       consistency before decoding.
    3. Delegates multi-hypothesis spatial-continuity + Mondrian Clopper-Pearson
       conformal selection to :func:`monocular_osm.safevpr_rerank.safevpr_rerank_decode`.
    """
    from .safevpr_rerank import safevpr_rerank_decode

    n_q, n_r = sims.shape
    if n_q == 0 or n_r == 0:
        return np.zeros(n_q, dtype=np.int32)

    eff_weights = (
        np.ones(n_q, dtype=np.float64)
        if motion_weights is None
        else np.asarray(motion_weights, dtype=np.float64).copy()
    )
    if len(eff_weights) != n_q:
        eff_weights = np.ones(n_q, dtype=np.float64)

    if query_frames is not None and len(query_frames) == n_q:
        try:
            cache_key = tuple(id(f) for f in query_frames)
            cached = _SEQUENCE_RELIABILITY_CACHE.get(cache_key)
            if cached is None:
                masks: list[np.ndarray] = []
                fracs = np.ones(n_q, dtype=np.float64)
                lumas = np.full(n_q, 128.0, dtype=np.float64)
                for i in range(n_q):
                    lumas[i] = float(frame_degradation_stats(query_frames[i])["mean_luma"])
                    if i == 0:
                        m, sf = compute_morse_static_mask(query_frames[0], query_frames[min(1, n_q - 1)])
                    else:
                        m, sf = compute_morse_static_mask(query_frames[i - 1], query_frames[i])
                    masks.append(m)
                    fracs[i] = float(sf)
                morse_w = np.clip(fracs, 0.30, 1.0)
                dark_frac = float(np.mean(lumas < 75.0))
                dyn_frac = float(np.mean(morse_w < 0.85))
                # Regime-adaptive gate: full MoRSe + UniPS reweighting on dark/dusk
                # or heavily dynamic clips; gentle floor on bright open highways.
                active_regime = bool(
                    float(np.median(lumas)) < 85.0 or dark_frac >= 0.25 or dyn_frac >= 0.25
                )
                dino_sal = (
                    _extract_dinov2_salience_scores(query_frames, masks)
                    if (active_regime and query_patch_tokens is None)
                    else None
                )
                if len(_SEQUENCE_RELIABILITY_CACHE) >= 8:
                    _SEQUENCE_RELIABILITY_CACHE.clear()
                _SEQUENCE_RELIABILITY_CACHE[cache_key] = (morse_w, dino_sal, active_regime)
            else:
                morse_w, dino_sal, active_regime = cached
            if active_regime:
                eff_weights = eff_weights * np.clip(0.5 + 0.5 * morse_w, 0.35, 1.0)
                if dino_sal is not None and len(dino_sal) == n_q:
                    med_s = max(float(np.median(dino_sal)), 1e-4)
                    rel_s = np.clip(0.75 + 0.25 * (dino_sal / med_s), 0.60, 1.20)
                    eff_weights = eff_weights * rel_s
            else:
                eff_weights = eff_weights * np.clip(0.85 + 0.15 * morse_w, 0.80, 1.0)
        except Exception:
            pass

    q_sal_weights: list[np.ndarray] | None = None
    if query_patch_tokens is not None and len(query_patch_tokens) == n_q:
        q_sal_weights = []
        sal_qual = np.ones(n_q, dtype=np.float64)
        for qi, pt in enumerate(query_patch_tokens):
            qw, sq = unips_patch_salience_weights(pt)
            q_sal_weights.append(qw)
            sal_qual[qi] = 0.5 + 0.5 * float(sq)
        eff_weights = eff_weights * sal_qual

    sims_work = np.asarray(sims, dtype=np.float32)
    if (
        q_sal_weights is not None
        and query_patch_tokens is not None
        and ref_patch_tokens
    ):
        sims_work = sims_work.copy()
        for qi in range(n_q):
            qt = query_patch_tokens[qi]
            qw = q_sal_weights[qi]
            for r_idx, rt in ref_patch_tokens.items():
                if 0 <= int(r_idx) < n_r:
                    ps = unips_cross_image_similarity(qt, rt, q_weights=qw)
                    sims_work[qi, int(r_idx)] = 0.72 * float(sims_work[qi, int(r_idx)]) + 0.28 * float(ps)

    return safevpr_rerank_decode(
        sims_work,
        ref_latlon,
        dt_s,
        device=device,
        motion_weights=eff_weights,
        n_hypotheses=int(n_hypotheses),
    )


def _orientation_histogram(gray: np.ndarray, n_bins: int = 18) -> np.ndarray:
    """Gradient-magnitude-weighted edge orientation histogram in ``[0, pi)``."""
    import cv2

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    hist, _ = np.histogram(ang, bins=n_bins, range=(0.0, 180.0), weights=mag)
    hist = hist.astype(np.float64)
    return hist / max(float(np.linalg.norm(hist)), 1e-8)


def _fetch_esri_patch(
    lat: float,
    lon: float,
    half_m: float = 90.0,
    cache_dir: Path | None = None,
) -> np.ndarray | None:
    """Fetch a cached Esri World Imagery RGB patch centered on ``(lat, lon)``."""
    import cv2

    key = hashlib.sha256(f"esri:{lat:.5f}:{lon:.5f}:{half_m:.0f}".encode()).hexdigest()[:16]
    cache_file = (Path(cache_dir) / "esri_geosem_cache" / f"{key}.jpg") if cache_dir else None
    if cache_file is not None and cache_file.is_file():
        img = cv2.imread(str(cache_file))
        if img is not None:
            return img
    try:
        import contextily as cx
        from pyproj import Transformer

        tx = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        cx_m, cy_m = tx.transform(float(lon), float(lat))
        img_rgba, _ext = cx.bounds2img(
            cx_m - half_m,
            cy_m - half_m,
            cx_m + half_m,
            cy_m + half_m,
            zoom=18,
            source=cx.providers.Esri.WorldImagery,
        )
        bgr = cv2.cvtColor(img_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cache_file), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return bgr
    except Exception:
        return None


def score_route_geosem_bev(
    route_latlon: np.ndarray,
    query_frames_bgr: Sequence[np.ndarray],
    *,
    road_graph: Any = None,
    cache_dir: Path | None = None,
    n_samples: int = 4,
    allow_network: bool = True,
) -> float:
    """Clean-room GeoSem-BEV / Loc2 cross-view aerial+OSM score in ``[0, 1]``.

    Projects sampled query dashcam frames into road-plane BEV via
    :mod:`monocular_osm.ipm` (falling back to road-band crops), rotates each
    cached Esri aerial patch (or OSM road-raster patch when offline) into the
    candidate route's travel heading, and scores geometric road-orientation and
    building-edge consistency.
    """
    import cv2

    ll = np.asarray(route_latlon, dtype=np.float64)
    if ll.ndim != 2 or len(ll) < 2 or not query_frames_bgr:
        return 0.0

    # Prepare query road-plane BEV orientation signatures.
    q_picks = np.linspace(0, len(query_frames_bgr) - 1, min(int(n_samples), len(query_frames_bgr))).astype(int)
    r_picks = np.linspace(0, len(ll) - 1, len(q_picks)).astype(int)

    try:
        from .ipm import IPMCalibration, compute_ipm_homography, warp_to_bev
        use_ipm = True
    except Exception:
        use_ipm = False

    scores: list[float] = []
    for qi, ri in zip(q_picks, r_picks):
        frame_bgr = np.asarray(query_frames_bgr[int(qi)])
        if frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < 64:
            continue
        frame_bgr = test_time_denoise_frame(frame_bgr)
        h, w = frame_bgr.shape[:2]
        if use_ipm:
            try:
                f_px = 0.85 * float(w)
                K = np.array([[f_px, 0.0, 0.5 * w], [0.0, f_px, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
                cal = IPMCalibration(K=K, camera_height_m=1.4, pitch_deg=4.0, bev_resolution_pix_per_m=6.0)
                H, bev_sz = compute_ipm_homography(cal)
                bev = warp_to_bev(frame_bgr, H, bev_sz)
                q_gray = cv2.cvtColor(cv2.resize(bev, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            except Exception:
                band = frame_bgr[int(0.45 * h):int(0.88 * h), :]
                q_gray = cv2.cvtColor(cv2.resize(band, (256, 256)), cv2.COLOR_BGR2GRAY)
        else:
            band = frame_bgr[int(0.45 * h):int(0.88 * h), :]
            q_gray = cv2.cvtColor(cv2.resize(band, (256, 256)), cv2.COLOR_BGR2GRAY)

        lat, lon = float(ll[ri, 0]), float(ll[ri, 1])
        ri_next = min(len(ll) - 1, ri + 1)
        ri_prev = max(0, ri - 1)
        lf = LocalFrame(lat, lon)
        dx, dy = lf.to_xy(float(ll[ri_next, 0]), float(ll[ri_next, 1]))
        if math.hypot(dx, dy) < 2.0:
            x0, y0 = lf.to_xy(float(ll[ri_prev, 0]), float(ll[ri_prev, 1]))
            dx, dy = -x0, -y0
        # Heading in degrees clockwise from north (0 = north / up in satellite patch).
        brg_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0

        sat_bgr = _fetch_esri_patch(lat, lon, half_m=90.0, cache_dir=cache_dir) if allow_network else None
        if sat_bgr is None and road_graph is not None:
            try:
                from .aerial_match import render_osm_patch
                from .position import latlon_to_xy

                xy = latlon_to_xy(np.array([[lat, lon]]), road_graph.crs)[0]
                sat_bgr = render_osm_patch(road_graph, (float(xy[0]), float(xy[1])), half_extent_m=90.0, resolution=256)
            except Exception:
                sat_bgr = None
        if sat_bgr is None:
            continue

        # Rotate aerial/OSM tile so the candidate travel heading points upward (+Y),
        # matching the forward-facing IPM BEV coordinate frame.
        rot_m = cv2.getRotationMatrix2D((128.0, 128.0), brg_deg, 1.0)
        sat_rot = cv2.warpAffine(sat_bgr, rot_m, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        s_gray = cv2.cvtColor(sat_rot, cv2.COLOR_BGR2GRAY) if sat_rot.ndim == 3 else sat_rot

        # 1) Geometric road-corridor orientation histogram similarity.
        h_q = _orientation_histogram(q_gray)
        h_s = _orientation_histogram(s_gray)
        ori_cos = float(np.clip(np.dot(h_q, h_s), 0.0, 1.0))

        # 2) Road-corridor vs roadside structural contrast (vertical center strip vs flanks).
        q_edges = cv2.Canny(q_gray, 50, 140).astype(np.float32) / 255.0
        s_edges = cv2.Canny(s_gray, 50, 140).astype(np.float32) / 255.0
        q_prof = np.array([
            float(np.mean(q_edges[:, :85])),
            float(np.mean(q_edges[:, 85:171])),
            float(np.mean(q_edges[:, 171:])),
        ], dtype=np.float64)
        s_prof = np.array([
            float(np.mean(s_edges[:, :85])),
            float(np.mean(s_edges[:, 85:171])),
            float(np.mean(s_edges[:, 171:])),
        ], dtype=np.float64)
        prof_cos = float(
            np.dot(q_prof, s_prof)
            / max(float(np.linalg.norm(q_prof) * np.linalg.norm(s_prof)), 1e-8)
        )
        scores.append(0.60 * ori_cos + 0.40 * float(np.clip(prof_cos, 0.0, 1.0)))

    return round(float(np.mean(scores)), 4) if scores else 0.0
