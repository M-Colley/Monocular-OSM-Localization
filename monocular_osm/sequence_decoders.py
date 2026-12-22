"""Advanced swappable temporal VPR sequence decoders.

Provides drop-in ``sequence_decoder`` components registered in
:mod:`monocular_osm.components` that address two failure modes of fixed-speed
Viterbi decoding:

1. **Speed-conditioned kinematic Viterbi (``viterbi_kinematic``):** Tightens
   the per-step transition free radius using the clip's empirical progression
   scale and optional visual motion weights, penalizes stationary reference
   collapse across moving frames (parked-frame sink), and trims isolated
   low-cosine excursion spikes bracketed by confident locks.
2. **SafeVPR conformal verification decoder (``safevpr_rerank``):** Delegates
   to :mod:`monocular_osm.safevpr_rerank` for Mondrian-calibrated patch MNN
   and hypothesis-level verification.
"""

from __future__ import annotations

import numpy as np

from .geo import LocalFrame

__all__ = [
    "viterbi_kinematic_decode",
    "trim_low_cosine_excursions",
    "detect_stationary_collapse",
    "select_motion_gated_query_indices",
]


def _estimate_empirical_step_scale_m(
    sims: np.ndarray,
    xy: np.ndarray,
    dt_s: float,
) -> float:
    """Estimate a robust per-step spatial free radius (metres) from top-1 anchors.

    High-confidence consecutive matches (above the 75th percentile of per-frame
    top-1 cosines) reflect the clip's actual driving speed regime (urban crawl
    at 15-35 km/h versus motorway at 100-130 km/h). Clamped to physical urban
    and highway bounds so sparse references never starve valid transitions.
    """
    n_q = len(sims)
    default_free = 30.0 + 40.0 * max(float(dt_s), 0.5)
    if n_q < 6:
        return default_free
    top_idx = np.argmax(sims, axis=1)
    top_val = sims[np.arange(n_q), top_idx]
    thresh = max(0.18, float(np.percentile(top_val, 72)))
    good = np.flatnonzero(top_val >= thresh)
    if len(good) < 4:
        return default_free
    speeds: list[float] = []
    for k in range(len(good) - 1):
        i, j = int(good[k]), int(good[k + 1])
        gap = j - i
        if gap <= 0 or gap > 6:
            continue
        dist = float(np.linalg.norm(xy[top_idx[j]] - xy[top_idx[i]]))
        per_step = dist / float(gap)
        if 2.0 <= per_step <= default_free * 1.1:
            speeds.append(per_step)
    if len(speeds) < 3:
        return default_free
    p80 = float(np.percentile(speeds, 80))
    # Allow generous 2.2x headroom over 80th-percentile step plus 35 m GPS/tile slack,
    # while still preventing 300-600 m low-cosine jumps on slow urban streets.
    min_free = 45.0 + 6.0 * max(float(dt_s), 0.5)
    return float(np.clip(35.0 + 2.2 * p80, min_free, default_free))


def detect_stationary_collapse(
    track_latlon: np.ndarray,
    *,
    motion_weights: np.ndarray | None = None,
    min_span_m: float = 350.0,
    max_zero_step_frac: float = 0.45,
) -> dict[str, float | bool]:
    """Detect whether a decoded track collapsed onto a stationary reference sink.

    Returns diagnostic flags indicating whether a moving drive pinned a large
    fraction of steps onto the same reference location (``step < 5 m``) or
    collapsed below ``min_span_m`` despite active visual motion.
    """
    ll = np.asarray(track_latlon, dtype=np.float64)
    if ll.ndim != 2 or ll.shape[1] < 2:
        return {"collapsed": False, "span_m": 0.0, "zero_step_frac": 0.0, "moving_frac": 1.0}
    finite = np.all(np.isfinite(ll[:, :2]), axis=1)
    ll = ll[finite, :2]
    n = len(ll)
    if n < 6:
        return {"collapsed": False, "span_m": 0.0, "zero_step_frac": 0.0, "moving_frac": 1.0}
    frame = LocalFrame(float(np.mean(ll[:, 0])), float(np.mean(ll[:, 1])))
    xy = np.column_stack(frame.to_xy(ll[:, 0], ll[:, 1]))
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    span_m = float(np.max(np.linalg.norm(xy - xy[0], axis=1)))
    if motion_weights is not None and len(motion_weights) == len(finite):
        mw = np.asarray(motion_weights, dtype=np.float64)[finite]
        mov = mw >= 0.65
        moving_frac = float(np.mean(mov))
        step_mov = mov[:-1] & mov[1:]
        eff_steps = steps[step_mov] if int(np.sum(step_mov)) >= 4 else steps
    else:
        moving_frac = 1.0
        eff_steps = steps
    zero_step_frac = float(np.mean(eff_steps < 5.0)) if len(eff_steps) else 0.0
    collapsed = bool(
        moving_frac >= 0.25
        and (
            (span_m < float(min_span_m) and zero_step_frac >= 0.35)
            or zero_step_frac >= float(max_zero_step_frac)
        )
    )
    return {
        "collapsed": collapsed,
        "span_m": round(span_m, 1),
        "zero_step_frac": round(zero_step_frac, 3),
        "moving_frac": round(moving_frac, 3),
    }


def trim_low_cosine_excursions(
    path: np.ndarray,
    sims: np.ndarray,
    ref_latlon: np.ndarray,
    *,
    strong_sim: float = 0.21,
    weak_sim: float = 0.168,
    max_excursion_m: float = 160.0,
) -> np.ndarray:
    """Snap isolated low-cosine excursion runs back onto the locked corridor.

    Targets tracks that lock cleanly onto the true street (for example high-cosine
    head and tail anchors) while a brief low-similarity run jumps hundreds of
    metres off-route or overshoots past the true endpoint. For every weak span
    whose deviation from the linear bridge between bracketing strong anchors
    exceeds ``max_excursion_m``, picks the best-scoring reference near the
    geodesic bridge. Terminal weak jumps exceeding ``max_excursion_m`` from the
    last strong anchor are similarly pulled back to the local neighbourhood.
    """
    out = np.asarray(path, dtype=np.int32).copy()
    sims = np.asarray(sims, dtype=np.float32)
    ll = np.asarray(ref_latlon, dtype=np.float64)
    n_q, n_r = sims.shape
    if n_q < 8 or n_r < 2:
        return out

    chosen_sims = sims[np.arange(n_q), out].astype(np.float64)
    strong = np.flatnonzero(chosen_sims >= float(strong_sim))
    if len(strong) < 4:
        return out

    frame = LocalFrame(float(np.mean(ll[out, 0])), float(np.mean(ll[out, 1])))
    ref_xy = np.column_stack(frame.to_xy(ll[:, 0], ll[:, 1]))

    # 1) Interior low-cosine excursions between consecutive strong anchors.
    for idx_k in range(len(strong) - 1):
        a, b = int(strong[idx_k]), int(strong[idx_k + 1])
        gap = b - a
        if gap <= 1 or gap > max(18, int(0.35 * n_q)):
            continue
        pa, pb = ref_xy[out[a]], ref_xy[out[b]]
        bridge_len = float(np.linalg.norm(pb - pa))
        if bridge_len > 2500.0:
            continue
        interior = np.arange(a + 1, b)
        if float(np.median(chosen_sims[interior])) >= float(weak_sim):
            continue
        fracs = (interior - a) / float(gap)
        expected_xy = pa[None, :] + fracs[:, None] * (pb - pa)[None, :]
        actual_xy = ref_xy[out[interior]]
        devs = np.linalg.norm(actual_xy - expected_xy, axis=1)
        if float(np.max(devs)) <= float(max_excursion_m):
            continue
        search_r = max(float(max_excursion_m), 0.35 * bridge_len + 80.0)
        for q_i, exp_pt, dev in zip(interior, expected_xy, devs):
            if chosen_sims[q_i] >= float(weak_sim) or dev <= float(max_excursion_m):
                continue
            d_all = np.linalg.norm(ref_xy - exp_pt[None, :], axis=1)
            cand = np.flatnonzero(d_all <= search_r)
            if len(cand):
                # Prefer high cosine near the expected bridge point.
                scores = sims[q_i, cand].astype(np.float64) - 0.00025 * d_all[cand]
                out[q_i] = int(cand[int(np.argmax(scores))])

    # 2) Terminal tail/head low-cosine overshoot jumps past the last/first strong anchor.
    g_first, g_last = int(strong[0]), int(strong[-1])
    if g_last < n_q - 1 and (n_q - 1 - g_last) <= max(12, int(0.20 * n_q)):
        anc_xy = ref_xy[out[g_last]]
        prev_xy = ref_xy[out[max(0, g_last - 2)]]
        step_est = max(25.0, float(np.linalg.norm(anc_xy - prev_xy)) / max(1, g_last - max(0, g_last - 2)))
        for q_i in range(g_last + 1, n_q):
            if chosen_sims[q_i] >= float(weak_sim):
                continue
            allowed = max(float(max_excursion_m), (q_i - g_last) * min(step_est * 2.0, 120.0) + 60.0)
            dist = float(np.linalg.norm(ref_xy[out[q_i]] - anc_xy))
            if dist > allowed:
                d_all = np.linalg.norm(ref_xy - anc_xy[None, :], axis=1)
                cand = np.flatnonzero(d_all <= allowed)
                if len(cand):
                    scores = sims[q_i, cand].astype(np.float64) - 0.00025 * d_all[cand]
                    out[q_i] = int(cand[int(np.argmax(scores))])
    if g_first > 0 and g_first <= max(12, int(0.20 * n_q)):
        anc_xy = ref_xy[out[g_first]]
        next_xy = ref_xy[out[min(n_q - 1, g_first + 2)]]
        step_est = max(25.0, float(np.linalg.norm(next_xy - anc_xy)) / max(1, min(n_q - 1, g_first + 2) - g_first))
        for q_i in range(g_first - 1, -1, -1):
            if chosen_sims[q_i] >= float(weak_sim):
                continue
            allowed = max(float(max_excursion_m), (g_first - q_i) * min(step_est * 2.0, 120.0) + 60.0)
            dist = float(np.linalg.norm(ref_xy[out[q_i]] - anc_xy))
            if dist > allowed:
                d_all = np.linalg.norm(ref_xy - anc_xy[None, :], axis=1)
                cand = np.flatnonzero(d_all <= allowed)
                if len(cand):
                    scores = sims[q_i, cand].astype(np.float64) - 0.00025 * d_all[cand]
                    out[q_i] = int(cand[int(np.argmax(scores))])

    return out


def viterbi_kinematic_decode(
    sims: np.ndarray,
    ref_latlon: np.ndarray,
    dt_s: float,
    *,
    device: str | None = None,
    motion_weights: np.ndarray | None = None,
    stay_penalty: float = 0.008,
    block_size: int = 2048,
) -> np.ndarray:
    """Speed-conditioned Viterbi decoder with anti-stagnation and excursion trimming.

    Adapts the per-step free radius to the clip's empirical driving speed, applies
    a mild stay penalty on moving transitions (``d < 4 m``) so Viterbi cannot
    collapse onto a single generic false photo, and trims low-cosine excursion
    jumps bracketed by strong anchors.
    """
    sims_f = np.asarray(sims, dtype=np.float32)
    n_q, n_r = sims_f.shape
    if n_q < 3 or n_r < 2:
        return sims_f.argmax(axis=1).astype(np.int32)

    ll = np.asarray(ref_latlon, dtype=np.float64)
    frame = LocalFrame(float(np.mean(ll[:, 0])), float(np.mean(ll[:, 1])))
    xy_np = np.column_stack(frame.to_xy(ll[:, 0], ll[:, 1])).astype(np.float32)

    base_free = _estimate_empirical_step_scale_m(sims_f, xy_np, float(dt_s))
    if motion_weights is not None and len(motion_weights) == n_q:
        mw = np.asarray(motion_weights, dtype=np.float32)
    else:
        mw = np.ones(n_q, dtype=np.float32)

    # Per-step free radius scales with visual motion (tighter when slow/stopped).
    step_free = np.array(
        [
            float(base_free) * float(np.clip(0.5 * (mw[q - 1] + mw[q]), 0.35, 1.0))
            for q in range(1, n_q)
        ],
        dtype=np.float32,
    )
    step_stay = np.array(
        [
            float(stay_penalty) if (mw[q - 1] >= 0.70 and mw[q] >= 0.70) else 0.0
            for q in range(1, n_q)
        ],
        dtype=np.float32,
    )

    use_torch = n_r > 4000 or (device is not None and str(device).startswith("cuda"))
    if use_torch:
        try:
            import torch

            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            if str(dev).startswith("cuda") and not torch.cuda.is_available():
                dev = "cpu"
            xy_t = torch.from_numpy(xy_np).to(dev)
            q_sims_t = torch.from_numpy(sims_f).to(dev)
            score = q_sims_t[0].clone()
            back = torch.zeros((n_q, n_r), dtype=torch.int64, device=dev)
            use_full = n_r <= 8192
            if not use_full and str(dev).startswith("cuda") and torch.cuda.is_available() and n_r <= 36000:
                try:
                    free_vram, _ = torch.cuda.mem_get_info(dev)
                    if 3 * n_r * n_r * 4 * 1.3 <= free_vram:
                        use_full = True
                except Exception:
                    pass
            with torch.no_grad():
                if use_full:
                    dist_mat = xy_t[:, None, 0] - xy_t[None, :, 0]
                    dy_m = xy_t[:, None, 1] - xy_t[None, :, 1]
                    dist_mat.mul_(dist_mat).add_(dy_m.mul_(dy_m)).sqrt_()
                    del dy_m
                    stay_mat = (dist_mat < 4.0).to(torch.float32)
                    cand = torch.empty_like(dist_mat)
                    for q in range(1, n_q):
                        fr_q = float(step_free[q - 1])
                        st_q = float(step_stay[q - 1])
                        torch.sub(dist_mat, fr_q, out=cand)
                        cand.clamp_(min=0.0).mul_(-0.025)
                        if st_q > 0.0:
                            cand.sub_(stay_mat, alpha=st_q)
                        cand.add_(score[:, None])
                        best, back[q] = torch.max(cand, dim=0)
                        score = best + q_sims_t[q]
                    del dist_mat, stay_mat, cand
                else:
                    step = max(64, int(block_size))
                    next_score = torch.empty(n_r, dtype=torch.float32, device=dev)
                    for q in range(1, n_q):
                        fr_q = float(step_free[q - 1])
                        st_q = float(step_stay[q - 1])
                        for j0 in range(0, n_r, step):
                            j1 = min(j0 + step, n_r)
                            dx = xy_t[:, None, 0] - xy_t[None, j0:j1, 0]
                            dy = xy_t[:, None, 1] - xy_t[None, j0:j1, 1]
                            dx.mul_(dx).add_(dy.mul_(dy)).sqrt_()
                            del dy
                            stay_mask = (dx < 4.0) if st_q > 0.0 else None
                            dx.sub_(fr_q).clamp_(min=0.0).mul_(-0.025)
                            if stay_mask is not None:
                                dx.sub_(stay_mask.to(torch.float32).mul_(st_q))
                                del stay_mask
                            dx.add_(score[:, None])
                            best, arg = torch.max(dx, dim=0)
                            back[q, j0:j1] = arg
                            next_score[j0:j1] = best + q_sims_t[q, j0:j1]
                            del dx
                        score.copy_(next_score)
                back_np = back.cpu().numpy()
                last = int(torch.argmax(score).item())
            path = np.zeros(n_q, dtype=np.int32)
            path[-1] = last
            for q in range(n_q - 2, -1, -1):
                path[q] = int(back_np[q + 1, path[q + 1]])
            return trim_low_cosine_excursions(path, sims_f, ll)
        except Exception:
            if n_r > 6000:
                raise

    # Pure NumPy exact DP for n_r <= 4000 (or CPU fallback).
    d = np.linalg.norm(xy_np[:, None, :] - xy_np[None, :, :], axis=2)
    stay_mat = (d < 4.0).astype(np.float32)
    score = sims_f[0].copy()
    back = np.zeros((n_q, n_r), dtype=np.int32)
    for q in range(1, n_q):
        fr_q = float(step_free[q - 1])
        st_q = float(step_stay[q - 1])
        trans = -0.025 * np.maximum(0.0, d - fr_q)
        if st_q > 0.0:
            trans = trans - st_q * stay_mat
        cand = score[:, None] + trans
        back[q] = np.argmax(cand, axis=0)
        score = cand[back[q], np.arange(n_r)] + sims_f[q]
    path = np.zeros(n_q, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for q in range(n_q - 2, -1, -1):
        path[q] = int(back[q + 1, path[q + 1]])
    return trim_low_cosine_excursions(path, sims_f, ll)


def select_motion_gated_query_indices(
    frames_bgr,
    n_query: int,
    *,
    probe_count: int = 160,
    min_parked_frac: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Allocate query frames strictly across active moving segments when parked frames dominate.

    Probes up to ``probe_count`` uniformly spaced frames cheaply (downsampled central
    road band), detects stationary intervals (brightness-guarded so dark tunnels at
    highway speed are never flagged as parked), and allocates ``n_query`` indices
    across the active moving spans whenever at least ``min_parked_frac`` of the clip
    is stationary.

    Returns ``(selected_indices, probe_moving_mask, applied_motion_gating)``.
    """
    n_total = len(frames_bgr)
    k_target = min(int(n_query), n_total)
    uniform = np.linspace(0, max(0, n_total - 1), k_target).astype(int)
    if n_total < 24 or k_target < 12:
        return uniform, np.ones(len(uniform), dtype=bool), False
    f0 = np.asarray(frames_bgr[0])
    if f0.ndim < 2 or min(f0.shape[:2]) < 64:
        return uniform, np.ones(len(uniform), dtype=bool), False

    n_probe = min(max(k_target, int(probe_count)), n_total)
    probe_idx = np.linspace(0, n_total - 1, n_probe).astype(int)
    bands = []
    lumas = np.zeros(n_probe, dtype=np.float64)
    for j, fi in enumerate(probe_idx):
        arr = np.asarray(frames_bgr[int(fi)])
        h, w = arr.shape[:2]
        y0, y1 = int(0.35 * h), max(int(0.35 * h) + 8, int(0.78 * h))
        x0, x1 = int(0.10 * w), max(int(0.10 * w) + 8, int(0.90 * w))
        sy = max(1, (y1 - y0) // 36)
        sx = max(1, (x1 - x0) // 64)
        patch = arr[y0:y1:sy, x0:x1:sx]
        if patch.ndim == 3:
            gray = 0.114 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.299 * patch[:, :, 2]
        else:
            gray = patch.astype(np.float64)
        g32 = gray.astype(np.float32)
        bands.append(g32)
        lumas[j] = float(np.mean(g32))

    raw_d = np.zeros(n_probe, dtype=np.float64)
    for j in range(1, n_probe):
        b0, b1 = bands[j - 1], bands[j]
        mh, mw = min(b0.shape[0], b1.shape[0]), min(b0.shape[1], b1.shape[1])
        raw_d[j] = float(np.mean(np.abs(b1[:mh, :mw] - b0[:mh, :mw])))
    raw_d[0] = raw_d[1]
    sm_d = np.array([float(np.median(raw_d[max(0, j - 1):min(n_probe, j + 2)])) for j in range(n_probe)])
    p85 = float(np.percentile(sm_d, 85))
    parked = (sm_d < 0.42 * p85) & (sm_d < 16.5) & (lumas >= 45.0)
    parked_frac = float(np.mean(parked))
    moving = ~parked
    n_mov = int(np.sum(moving))
    if p85 < 18.0 or parked_frac < float(min_parked_frac) or n_mov < max(12, int(0.20 * k_target)):
        return uniform, moving, False

    mov_pool = probe_idx[moving]
    if len(mov_pool) >= k_target:
        picks = np.linspace(0, len(mov_pool) - 1, k_target).astype(int)
        selected = mov_pool[picks]
    else:
        # Interpolate additional frame indices strictly inside contiguous moving spans.
        mov_pos = np.flatnonzero(moving)
        spans: list[tuple[int, int]] = []
        s_start = int(mov_pos[0])
        prev = s_start
        for pos in mov_pos[1:]:
            pos_i = int(pos)
            if pos_i > prev + 1:
                spans.append((int(probe_idx[s_start]), int(probe_idx[prev])))
                s_start = pos_i
            prev = pos_i
        spans.append((int(probe_idx[s_start]), int(probe_idx[prev])))
        lengths = np.array([max(1, b - a + 1) for a, b in spans], dtype=np.float64)
        alloc = np.maximum(1, np.round(k_target * lengths / float(np.sum(lengths))).astype(int))
        while int(np.sum(alloc)) > k_target:
            j_max = int(np.argmax(alloc))
            if alloc[j_max] <= 1:
                break
            alloc[j_max] -= 1
        while int(np.sum(alloc)) < k_target:
            alloc[int(np.argmax(lengths))] += 1
        pts = []
        for (a, b), cnt in zip(spans, alloc):
            pts.append(np.linspace(a, b, int(cnt)).astype(int))
        selected = np.unique(np.concatenate(pts))
        if len(selected) < 12:
            return uniform, moving, False
    return selected, moving, True
