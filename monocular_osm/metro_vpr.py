"""Metro-scale multi-source VPR with spatial pyramid deduplication, multi-hypothesis Pass 2,
corridor frontier extension, boundary drift clamping, and partial-coverage OSM+VO completion.

Addresses the dominant worldwide failure modes measured across ``test1``-``test6``:

1. **Suburban / outer-belt drives (up to 30 km from city centre) & SHA-1 arterial
   dilution:** Pairs the 20 km / 25 m core pool with a 30 km coarse-first spatial
   pyramid backbone so outer suburbs and single-traverse arterials retain unbroken
   stepping stones without losing dense downtown references.
2. **Stationary downtown hub traps & signage corridors:** Evaluates standard
   multi-view Viterbi alongside a gap-tolerant Semi-Markov Horizon Keyframe DAG
   and stamp-filtered scene-text / title place corridors, arbitrating in Pass 2
   by dense sequence quality.
3. **Long highway / commuter corridors (> 5 km):** Automatically extends Pass-2
   (and low-cosine seed-recovery) corridors with additional discs along the track
   tangent whenever head or tail frames pile up on the outer boundary of fetched
   discs, and clamps uncorroborated noise-floor tail/head jumps.
4. **Partially unmapped arterials:** When a low-max-cosine Semi-Markov corridor
   exhibits partial street-view coverage, completes the full road trajectory by
   jointly scoring multi-scale monocular VO walks on the local OSM road graph
   with normalized monotonic along-walk VPR prominence.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import time

import numpy as np

from .geo import LocalFrame, geodesic_distance_m
from . import kartaview_vpr as kv


_CLOCK_NOISE_RE = re.compile(r"\b\d{1,2}[:.]\d{2}(?:[:.]\d{2})?\b|\b20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}\b")
_MAJOR_HIGHWAYS = frozenset({
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
})


def _coord_key(lat: float, lon: float) -> tuple[int, int]:
    """~0.11 m coordinate identity key to deduplicate overlapping pools."""
    return (int(round(float(lat) * 1_000_000)), int(round(float(lon) * 1_000_000)))


def _photon_get_json(
    sess,
    url: str,
    *,
    params: dict,
    timeout: float = 12.0,
    retries: int = 3,
) -> dict | None:
    """Resilient JSON GET for photon.komoot.io with retry/backoff on 429/5xx/timeouts."""
    for attempt in range(max(1, int(retries))):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
            code = int(getattr(resp, "status_code", 200) or 200)
            if code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else None
            if code not in (408, 429, 500, 502, 503, 504):
                return None
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(0.6 * (2 ** attempt))
    return None


def _dedup_pool(embs: list, xys: list[np.ndarray]):
    """Concatenate ``(emb, xy)`` pairs, dropping duplicate reference locations."""
    import torch

    kept_emb = []
    kept_xy = []
    seen: set[tuple[int, int]] = set()
    for emb, xy in zip(embs, xys):
        if emb is None or xy is None or len(xy) == 0:
            continue
        xy_arr = np.asarray(xy, dtype=np.float64)
        mask = []
        for row in range(len(xy_arr)):
            key = _coord_key(xy_arr[row, 0], xy_arr[row, 1])
            if key not in seen:
                seen.add(key)
                mask.append(row)
        if mask:
            idx_t = torch.tensor(mask, dtype=torch.long)
            kept_emb.append(emb.index_select(0, idx_t))
            kept_xy.append(xy_arr[mask])
    if not kept_emb:
        return None, None
    return torch.cat(kept_emb, dim=0), np.vstack(kept_xy)


def _median_smooth_latlon(latlons: np.ndarray, window: int = 5) -> np.ndarray:
    ll = np.asarray(latlons, dtype=np.float64)
    if len(ll) < 3 or window <= 1:
        return ll.copy()
    h = max(int(window) // 2, 0)
    return np.array([
        np.median(ll[max(0, i - h):min(len(ll), i + h + 1)], axis=0)
        for i in range(len(ll))
    ], dtype=np.float64)


def _track_span_m(latlons: np.ndarray) -> float:
    ll = np.asarray(latlons, dtype=np.float64).reshape(-1, 2)
    if len(ll) < 2:
        return 0.0
    sm = _median_smooth_latlon(ll, window=5)
    min_lat, min_lon = np.min(sm, axis=0)
    max_lat, max_lon = np.max(sm, axis=0)
    return float(geodesic_distance_m(min_lat, min_lon, max_lat, max_lon))


def plan_corridor_discs(
    latlons: np.ndarray,
    sims: np.ndarray,
    *,
    radius_m: float = 2500.0,
    max_discs: int = 4,
    min_sep_m: float = 1800.0,
    min_cluster_frames: int = 3,
    cluster_radius_m: float = 1500.0,
) -> list[tuple[float, float]]:
    """Choose up to ``max_discs`` overlapping disc centres covering a Pass-1 track."""
    import math

    ll = np.asarray(latlons, dtype=np.float64).reshape(-1, 2)
    sm_sims = np.asarray(sims, dtype=np.float64).reshape(-1)
    if len(ll) == 0:
        return []
    max_discs = max(1, int(max_discs))
    grid = 0.0001

    def snap(pt: tuple[float, float]) -> tuple[float, float]:
        return (round(float(pt[0]) / grid) * grid, round(float(pt[1]) / grid) * grid)

    c0 = snap(kv._robust_center(ll, sm_sims))
    centres: list[tuple[float, float]] = [c0]
    if max_discs == 1 or len(ll) < min_cluster_frames:
        return centres

    sm = _median_smooth_latlon(ll, window=5)
    coherent_idx: list[int] = []
    for q in range(len(sm)):
        lo, hi = max(0, q - 2), min(len(sm), q + 3)
        d_win = geodesic_distance_m(sm[q, 0], sm[q, 1], sm[lo:hi, 0], sm[lo:hi, 1])
        if int(np.sum(d_win <= cluster_radius_m)) >= min(min_cluster_frames, hi - lo):
            coherent_idx.append(q)
    if not coherent_idx:
        return centres

    cand_pts = sm[coherent_idx]
    eff_max = max_discs
    if max_discs >= 4 and len(cand_pts) >= 2:
        min_lat, min_lon = np.min(cand_pts, axis=0)
        max_lat, max_lon = np.max(cand_pts, axis=0)
        span_m = float(geodesic_distance_m(min_lat, min_lon, max_lat, max_lon))
        if span_m > 7500.0:
            eff_max = min(8, max(max_discs, int(math.ceil(span_m / 2500.0)) + 1))

    while len(centres) < eff_max:
        min_dists = np.min(
            np.column_stack([
                geodesic_distance_m(c[0], c[1], cand_pts[:, 0], cand_pts[:, 1])
                for c in centres
            ]),
            axis=1,
        )
        best_i = int(np.argmax(min_dists))
        if float(min_dists[best_i]) < float(min_sep_m):
            break
        nxt = snap((float(cand_pts[best_i, 0]), float(cand_pts[best_i, 1])))
        if any(geodesic_distance_m(nxt[0], nxt[1], c[0], c[1]) < 0.5 * min_sep_m for c in centres):
            break
        centres.append(nxt)
    return centres


def _plan_frontier_discs(
    track_xy: np.ndarray,
    existing_centres: list[tuple[float, float]],
    disc_radius_m: float,
    track_sims: np.ndarray | None = None,
    *,
    rim_frac: float = 0.58,
    min_rim_frames: int = 3,
    max_new: int = 2,
) -> list[tuple[float, float]]:
    """Detect head/tail boundary pile-up or locked-velocity drop-off and place outward frontier discs."""
    ll = np.asarray(track_xy, dtype=np.float64).reshape(-1, 2)
    if len(ll) < 10 or not existing_centres:
        return []
    sm = _median_smooth_latlon(ll, window=5)
    frame = LocalFrame(float(np.mean(sm[:, 0])), float(np.mean(sm[:, 1])))
    sm_xy = np.column_stack(frame.to_xy(sm[:, 0], sm[:, 1])).astype(np.float64)
    cen_ll = np.asarray(existing_centres, dtype=np.float64)
    cen_xy = np.column_stack(frame.to_xy(cen_ll[:, 0], cen_ll[:, 1])).astype(np.float64)

    win = min(16, max(5, len(sm) // 5))
    mid = len(sm) // 2
    anchor_mid = np.median(sm_xy[max(0, mid - 4):min(len(sm), mid + 5)], axis=0)
    grid = 0.0001
    out: list[tuple[float, float]] = []

    def _try_add(target_xy: np.ndarray) -> bool:
        t_lat, t_lon = frame.to_latlon(float(target_xy[0]), float(target_xy[1]))
        cand = (round(float(t_lat) / grid) * grid, round(float(t_lon) / grid) * grid)
        all_prev = existing_centres + out
        if any(geodesic_distance_m(cand[0], cand[1], c[0], c[1]) < 0.45 * float(disc_radius_m)
               for c in all_prev):
            return False
        out.append(cand)
        return True

    for end_slice in (slice(0, win), slice(len(sm) - win, len(sm))):
        seg = sm_xy[end_slice]
        d_to_cens = np.min(
            np.hypot(seg[:, None, 0] - cen_xy[None, :, 0], seg[:, None, 1] - cen_xy[None, :, 1]),
            axis=1,
        )
        rim_mask = d_to_cens >= float(rim_frac) * float(disc_radius_m)
        if int(np.sum(rim_mask)) < min_rim_frames:
            continue
        rim_pt = np.median(seg[rim_mask], axis=0)
        nearest_i = int(np.argmin(np.hypot(cen_xy[:, 0] - rim_pt[0], cen_xy[:, 1] - rim_pt[1])))
        vec = rim_pt - cen_xy[nearest_i]
        norm = float(np.hypot(vec[0], vec[1]))
        if norm < 200.0:
            vec = rim_pt - anchor_mid
            norm = float(np.hypot(vec[0], vec[1]))
        if norm < 200.0:
            continue
        unit = vec / norm
        # Step 0.72 * disc_radius_m beyond the rim point so discs advance cleanly along highways.
        if _try_add(rim_pt + unit * (0.72 * float(disc_radius_m))) and len(out) >= max_new:
            return out

    # Velocity-extrapolated frontier: when a locked highway progression runs off the
    # edge of fetched discs, Viterbi may fold back inward instead of camping on the rim.
    if track_sims is not None and len(track_sims) == len(sm) and len(sm) >= 24 and len(out) < max_new:
        sims = np.asarray(track_sims, dtype=np.float64)
        med3 = np.array([float(np.median(sims[max(0, i - 1):min(len(sims), i + 2)])) for i in range(len(sims))])
        good = np.flatnonzero(med3 >= 0.19)
        if len(good) >= 10:
            p_start = np.median(sm_xy[good[:min(4, len(good))]], axis=0)
            p_end = np.median(sm_xy[good[-min(4, len(good)):]], axis=0)
            prog = p_end - p_start
            p_norm = float(np.hypot(prog[0], prog[1]))
            good_med = float(np.median(sims[good]))
            if p_norm >= 750.0:
                p_unit = prog / p_norm
                last_g = int(good[-1])
                if len(sm) - 1 - last_g >= 6 and float(np.median(sims[last_g + 1:])) < 0.76 * good_med:
                    if _try_add(p_end + p_unit * (0.72 * float(disc_radius_m))) and len(out) >= max_new:
                        return out
                first_g = int(good[0])
                if first_g >= 6 and float(np.median(sims[:first_g])) < 0.76 * good_med:
                    _try_add(p_start - p_unit * (0.72 * float(disc_radius_m)))
    return out


def _clamp_boundary_noise_excursions(
    track_xy: np.ndarray,
    track_sims: np.ndarray,
    *,
    strong_p85_min: float = 0.205,
    anchor_sim_min: float = 0.185,
    noise_sim_max: float = 0.172,
    max_excursion_frac: float = 0.30,
    jump_m: float = 500.0,
    min_step_teleport_m: float = 550.0,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Clamp discontinuous noise-floor head/tail teleportations on locked tracks."""
    ll = np.asarray(track_xy, dtype=np.float64).copy()
    sims = np.asarray(track_sims, dtype=np.float64).copy()
    n = len(sims)
    if n < 12 or float(np.percentile(sims, 85)) < strong_p85_min:
        return ll, sims, None
    # Use 3-frame median similarity so an isolated 1-frame spike inside a 2 km
    # teleported tail cannot masquerade as a corroborated road segment.
    med3 = np.array([
        float(np.median(sims[max(0, i - 1):min(n, i + 2)]))
        for i in range(n)
    ])
    good_idx = np.flatnonzero(med3 >= anchor_sim_min)
    if len(good_idx) < max(4, int(0.18 * n)):
        return ll, sims, None
    noise_cap = min(noise_sim_max, 0.78 * float(np.median(sims[good_idx])))
    max_len = max(2, int(max_excursion_frac * n))
    clamped_head = 0
    clamped_tail = 0

    first_good = int(good_idx[0])
    d_head_all = (
        geodesic_distance_m(ll[first_good, 0], ll[first_good, 1], ll[:first_good, 0], ll[:first_good, 1])
        if first_good > 0 else np.empty(0)
    )
    head_disp = med3[:first_good][d_head_all >= 150.0] if first_good > 0 else np.empty(0)
    pure_noise_head = (
        len(head_disp) >= 4
        and first_good <= int(0.58 * n)
        and (n - first_good) >= 20
        and float(np.median(head_disp)) <= 0.135
        and bool(np.all(head_disp <= 0.155))
    )
    if pure_noise_head:
        anchor = ll[first_good]
        d_head = geodesic_distance_m(anchor[0], anchor[1], ll[:first_good, 0], ll[:first_good, 1])
        if float(np.max(d_head)) >= jump_m:
            ll[:first_good] = anchor
            clamped_head = first_good
    elif 0 < first_good <= max_len and bool(np.all(med3[:first_good] <= noise_cap)):
        anchor = ll[first_good]
        d_head = geodesic_distance_m(anchor[0], anchor[1], ll[:first_good, 0], ll[:first_good, 1])
        seg_h = ll[:first_good + 1]
        step_h = geodesic_distance_m(seg_h[:-1, 0], seg_h[:-1, 1], seg_h[1:, 0], seg_h[1:, 1])
        if float(np.max(d_head)) >= jump_m and float(np.max(step_h)) >= min_step_teleport_m:
            ll[:first_good] = anchor
            clamped_head = first_good

    main_last = int(good_idx[-1])
    for gi in range(len(good_idx) - 1):
        g_cur, g_nxt = int(good_idx[gi]), int(good_idx[gi + 1])
        gap = g_nxt - g_cur - 1
        tail_after = n - g_nxt
        canyon = med3[g_cur + 1:g_nxt]
        has_deep_canyon = len(canyon) >= 6 and int(np.sum(canyon <= 0.140)) >= 6
        if (
            gap >= 6
            and tail_after <= max(8, int(0.15 * n))
            and (gi + 1) >= int(0.65 * len(good_idx))
            and has_deep_canyon
            and float(np.max(med3[g_cur + 1:])) < 0.192
            and float(geodesic_distance_m(ll[g_cur, 0], ll[g_cur, 1], ll[g_nxt, 0], ll[g_nxt, 1])) >= 1100.0
        ):
            main_last = g_cur
            break

    tail_len = n - 1 - main_last
    d_tail_all = (
        geodesic_distance_m(ll[main_last, 0], ll[main_last, 1], ll[main_last + 1:, 0], ll[main_last + 1:, 1])
        if tail_len > 0 else np.empty(0)
    )
    tail_disp = med3[main_last + 1:][d_tail_all >= 150.0] if tail_len > 0 else np.empty(0)
    pure_noise_tail = (
        len(tail_disp) >= 4
        and main_last >= 20
        and float(np.median(tail_disp)) <= 0.135
        and bool(np.all(tail_disp <= 0.155))
    )
    # Also catch a deep >=6-frame noise canyon immediately after main_last followed by a
    # sub-threshold (< 0.192) outlier tail >= 1.1 km away even when that tail is < anchor_sim_min.
    leading_canyon_tail = (
        tail_len >= 8
        and tail_len <= max(16, int(0.25 * n))
        and main_last >= int(0.65 * n)
        and int(np.sum(med3[main_last + 1:min(n, main_last + 9)] <= 0.140)) >= 6
        and float(np.max(med3[main_last + 1:])) < 0.192
        and float(np.max(geodesic_distance_m(ll[main_last, 0], ll[main_last, 1], ll[main_last + 1:, 0], ll[main_last + 1:, 1]))) >= 1100.0
    )
    canyon_tail = (main_last < int(good_idx[-1])) or leading_canyon_tail
    if canyon_tail or (pure_noise_tail and tail_len <= int(0.58 * n)):
        anchor = ll[main_last]
        d_tail = geodesic_distance_m(anchor[0], anchor[1], ll[main_last + 1:, 0], ll[main_last + 1:, 1])
        if float(np.max(d_tail)) >= jump_m:
            ll[main_last + 1:] = anchor
            clamped_tail = tail_len
    elif 0 < tail_len <= max_len and bool(np.all(med3[main_last + 1:] <= noise_cap)):
        anchor = ll[main_last]
        d_tail = geodesic_distance_m(anchor[0], anchor[1], ll[main_last + 1:, 0], ll[main_last + 1:, 1])
        seg_t = ll[main_last:]
        step_t = geodesic_distance_m(seg_t[:-1, 0], seg_t[:-1, 1], seg_t[1:, 0], seg_t[1:, 1])
        if float(np.max(d_tail)) >= jump_m and float(np.max(step_t)) >= min_step_teleport_m:
            ll[main_last + 1:] = anchor
            clamped_tail = tail_len

    if not clamped_head and not clamped_tail:
        return ll, sims, None
    return ll, sims, {"clamped_head_frames": clamped_head, "clamped_tail_frames": clamped_tail}


def _semimarkov_horizon_hypothesis(
    sims: np.ndarray,
    ref_ll: np.ndarray,
    timestamps: np.ndarray,
    *,
    top_m: int = 32,
    max_skip: int = 30,
    vmax_mps: float = 36.0,
    min_step_m: float = 25.0,
) -> tuple[float, tuple[float, float], np.ndarray] | None:
    """Gap-tolerant Semi-Markov DAG over prominent per-frame candidates.

    Standard 1-step Viterbi penalizes missing reference frames as teleportations
    and rewards camping on a single high-hubness downtown intersection. This DAG
    scores excess prominence over reference hubness, allows skipping unmapped road
    gaps using true elapsed video time ``dt``, and rewards forward spatial motion
    with consistent heading.
    """
    n_q, n_r = sims.shape
    if n_q < 8 or n_r < 30:
        return None
    ref_med = np.median(sims, axis=0, keepdims=True)
    frm_med = np.median(sims, axis=1, keepdims=True)
    prom = sims - 0.75 * ref_med - 0.25 * frm_med
    m = min(int(top_m), n_r)
    cand_r = np.argpartition(prom, -m, axis=1)[:, -m:]
    row_idx = np.arange(n_q)[:, None]
    order = np.argsort(-prom[row_idx, cand_r], axis=1)
    cand_r = cand_r[row_idx, order]
    cand_s = prom[row_idx, cand_r]

    frame = LocalFrame(float(np.mean(ref_ll[:, 0])), float(np.mean(ref_ll[:, 1])))
    all_xy = np.column_stack(frame.to_xy(ref_ll[:, 0], ref_ll[:, 1])).astype(np.float64)
    cand_xy = all_xy[cand_r]

    dp = np.maximum(0.0, cand_s).astype(np.float64)
    prev_q = np.full((n_q, m), -1, dtype=np.int32)
    prev_k = np.full((n_q, m), -1, dtype=np.int32)
    in_dir = np.zeros((n_q, m, 2), dtype=np.float64)

    for q2 in range(1, n_q):
        xy2 = cand_xy[q2]
        for q1 in range(max(0, q2 - int(max_skip)), q2):
            dt = max(float(timestamps[q2] - timestamps[q1]), 1.0)
            max_d = 50.0 + float(vmax_mps) * dt
            diff = xy2[None, :, :] - cand_xy[q1][:, None, :]
            dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
            feasible = dist <= max_d * 1.25
            if not feasible.any():
                continue
            unit_step = diff / np.maximum(dist[:, :, None], 1e-6)
            has_in = (prev_q[q1] >= 0)[:, None] & (dist >= min_step_m)
            cos_hdg = np.sum(in_dir[q1][:, None, :] * unit_step, axis=2)
            cand_dp = (
                dp[q1][:, None]
                - 0.005 * np.maximum(0.0, dist - max_d)
                + np.where(dist >= min_step_m, 0.025, -0.025)
                + np.where(has_in, 0.03 * cos_hdg, 0.0)
                - 0.002 * (q2 - q1 - 1)
                + np.maximum(0.0, cand_s[q2])[None, :]
            )
            cand_dp = np.where(feasible, cand_dp, -1e9)
            best_k1 = np.argmax(cand_dp, axis=0)
            best_val = cand_dp[best_k1, np.arange(m)]
            imp = best_val > dp[q2]
            if imp.any():
                dp[q2, imp] = best_val[imp]
                prev_q[q2, imp] = q1
                prev_k[q2, imp] = best_k1[imp]
                for k2 in np.flatnonzero(imp):
                    k1 = int(best_k1[k2])
                    in_dir[q2, k2] = (
                        unit_step[k1, k2] if dist[k1, k2] >= min_step_m else in_dir[q1, k1]
                    )

    bq, bk = divmod(int(np.argmax(dp)), m)
    bscore = float(dp[bq, bk])
    if bscore <= 0.10:
        return None
    chain_r = []
    cq, ck = bq, bk
    while cq >= 0 and ck >= 0:
        chain_r.append(int(cand_r[cq, ck]))
        cq, ck = int(prev_q[cq, ck]), int(prev_k[cq, ck])
    pts = ref_ll[np.array(chain_r[::-1], dtype=int)]
    if len(pts) < 4:
        return None
    center = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))
    return bscore, center, pts


def _burst_corridor_hypothesis(
    sims: np.ndarray,
    ref_ll: np.ndarray,
    *,
    top_k: int = 8,
    cluster_r_m: float = 1200.0,
    window_q: int = 28,
    min_frames: int = 5,
) -> tuple[float, tuple[float, float], np.ndarray] | None:
    """Detect a spatially coherent sub-segment burst of global top-k visual matches.

    When 70%+ of a drive traverses an unmapped road loop (e.g. turning off a mapped
    arterial onto unmapped suburban streets), 80-frame Viterbi and full-clip Semi-Markov
    are outvoted by noise across the unmapped frames even when the mapped entry/exit
    segment achieves global Rank #1-#5 matches across 6-15 query frames.
    """
    n_q, n_r = sims.shape
    if n_q < 12 or n_r < 30:
        return None
    prom = (
        sims
        - 0.75 * np.median(sims, axis=0, keepdims=True)
        - 0.25 * np.median(sims, axis=1, keepdims=True)
    )
    k = min(int(top_k), n_r)
    top_r = np.argpartition(prom, -k, axis=1)[:, -k:]
    hits: list[tuple[int, int, float]] = []
    for q in range(n_q):
        for r in top_r[q]:
            if float(sims[q, r]) >= 0.175 and float(prom[q, r]) >= 0.055:
                hits.append((q, int(r), float(prom[q, r])))
    if len(hits) < min_frames:
        return None

    best = None
    seen_r: set[int] = set()
    for _, r0, _ in hits:
        if r0 in seen_r:
            continue
        seen_r.add(r0)
        c0 = ref_ll[r0]
        by_q: dict[int, tuple[int, float]] = {}
        for q, r, pv in hits:
            if geodesic_distance_m(c0[0], c0[1], ref_ll[r, 0], ref_ll[r, 1]) <= cluster_r_m:
                if q not in by_q or pv > by_q[q][1]:
                    by_q[q] = (r, pv)
        if len(by_q) < min_frames:
            continue
        qs = sorted(by_q.keys())
        for i in range(len(qs)):
            win_qs = [q for q in qs if qs[i] <= q <= qs[i] + window_q]
            if len(win_qs) < min_frames:
                continue
            tot_prom = sum(by_q[q][1] for q in win_qs)
            pts = ref_ll[np.array([by_q[q][0] for q in win_qs], dtype=int)]
            cen = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))
            if best is None or tot_prom > best[0]:
                best = (tot_prom, cen, pts)
    return best


def _photon_highway_prefix_clues(
    phrases: list[str],
    city_center: tuple[float, float],
    *,
    max_out: int = 3,
) -> list[tuple[str, tuple[float, float], float]]:
    """Prefix-tolerant OSM highway search + multi-sign spatial consensus via Photon."""
    import requests
    from .location_prior import _GENERIC
    from .net import prefer_reachable_host

    clean_queries: list[str] = []
    for raw in phrases[:12]:
        split_cc = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
        q = re.sub(
            r"\b(Salida|Exit|Oriente|Poniente|Norte|Sur|East|West|North|South)\b",
            " ",
            split_cc,
            flags=re.I,
        )
        q = " ".join(q.split()).strip(" -.,/")
        toks = [t for t in q.split() if len(t) >= 3 and t.lower() not in _GENERIC]
        if not toks or sum(c.isalpha() for c in q) < 5:
            continue
        if q.casefold() not in {x.casefold() for x in clean_queries}:
            clean_queries.append(q)
    if not clean_queries:
        return []

    clat, clon = float(city_center[0]), float(city_center[1])
    bbox = f"{clon - 0.24:.4f},{clat - 0.22:.4f},{clon + 0.24:.4f},{clat + 0.22:.4f}"
    hits_by_q: dict[str, list[tuple[float, float, str]]] = {}

    def _photon_get_json_inner(sess, url: str, params: dict, timeout: float = 10.0) -> dict | None:
        return _photon_get_json(sess, url, params=params, timeout=timeout)

    with prefer_reachable_host("https://photon.komoot.io") as addr:
        if addr is None:
            return []
        sess = requests.Session()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for q in clean_queries[:6]:
            q_toks = [t.casefold() for t in q.split() if len(t) >= 4]
            payload = _photon_get_json_inner(
                sess,
                "https://photon.komoot.io/api/",
                {"q": q, "bbox": bbox, "osm_tag": "highway", "limit": 20},
                timeout=10.0,
            )
            if not payload:
                continue
            feats = payload.get("features") or []
            pts: list[tuple[float, float, str]] = []
            for f in feats:
                nm = str((f.get("properties") or {}).get("name") or "").strip()
                if not nm:
                    continue
                nm_words = [w.casefold() for w in re.split(r"\W+", nm) if w]
                if q_toks and not all(any(w.startswith(qt) for w in nm_words) for qt in q_toks):
                    continue
                coords = (f.get("geometry") or {}).get("coordinates") or []
                if len(coords) < 2:
                    continue
                lat, lon = float(coords[1]), float(coords[0])
                if geodesic_distance_m(clat, clon, lat, lon) > 28000.0:
                    continue
                if all(geodesic_distance_m(lat, lon, p[0], p[1]) >= 1500.0 for p in pts):
                    pts.append((lat, lon, nm))
            if pts:
                hits_by_q[q] = pts

    if not hits_by_q:
        return []

    scored: list[tuple[int, int, float, float, str]] = []
    for q1, pts1 in hits_by_q.items():
        for rank_i, (lat1, lon1, nm1) in enumerate(pts1):
            supporters = {q1}
            for q2, pts2 in hits_by_q.items():
                if q2 == q1:
                    continue
                if any(geodesic_distance_m(lat1, lon1, lat2, lon2) <= 2600.0 for lat2, lon2, _ in pts2):
                    supporters.add(q2)
            scored.append((len(supporters), -rank_i, lat1, lon1, nm1))

    scored.sort(key=lambda x: (-x[0], -x[1]))
    out: list[tuple[str, tuple[float, float], float]] = []
    for n_sup, _, lat, lon, nm in scored:
        if n_sup < 2 and len(hits_by_q) >= 2:
            # Prefer multi-sign spatial intersections first; allow top prefix match if still room.
            if len(out) >= 2:
                continue
        if any(geodesic_distance_m(lat, lon, prev[1][0], prev[1][1]) < 2500.0 for prev in out):
            continue
        out.append((f"ocr:{nm}", (lat, lon), 3500.0))
        if len(out) >= max_out:
            break
    return out


def _extract_ocr_corridor_regions(
    city: str,
    city_center: tuple[float, float],
    video_path: Path | None,
    data_dir: Path,
    *,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    ocr_engine: str = "rapidocr",
    max_regions: int = 3,
    suburb_targets: list[tuple[str, tuple[float, float], float]] | None = None,
) -> list[tuple[str, tuple[float, float], float]]:
    """Stamp-filtered high-confidence scene-text corridor seeds (streets, exits, districts)."""
    if video_path is None or not Path(video_path).is_file():
        return []
    try:
        from .location_prior import resolve_retrieval_regions
        from .scene_text import extract_scene_text, is_position_stamp

        dets = extract_scene_text(
            Path(video_path),
            sample_interval_sec=6.0,
            start_sec=float(vo_start_sec or 0.0),
            end_sec=vo_end_sec,
            min_confidence=0.3,
            cache_path=Path(data_dir) / "scene_text_cache.json",
            engine=ocr_engine,
        )
    except Exception as exc:
        print(f"      -> [metro-dense] scene-text seed scan skipped ({exc})")
        return []

    counts: dict[str, tuple[int, float, str]] = {}
    for d in dets:
        if float(getattr(d, "confidence", 0.0)) < 0.82:
            continue
        raw = str(getattr(d, "text", "") or "").strip()
        if not raw or is_position_stamp(raw) or _CLOCK_NOISE_RE.search(raw):
            continue
        alpha = sum(c.isalpha() for c in raw)
        if alpha < 4 or len(raw) > 36:
            continue
        key = raw.casefold()
        prev_n, prev_c, prev_txt = counts.get(key, (0, 0.0, raw))
        counts[key] = (
            prev_n + 1,
            max(prev_c, float(getattr(d, "confidence", 0.0))),
            prev_txt if len(prev_txt) >= len(raw) else raw,
        )

    if not counts:
        return []
    ranked_phrases = [
        item[2]
        for item in sorted(counts.values(), key=lambda x: (-x[0], -x[1]))[:18]
        if item[0] >= 2 or item[1] >= 0.89
    ]
    if not ranked_phrases:
        return []
    out: list[tuple[str, tuple[float, float], float]] = []
    # 0) If a title-named suburb/municipality is present (e.g. 'Mississauga' inside GTA),
    #    resolve scene-text street signs inside that suburb first before metro-wide lookup.
    if suburb_targets:
        for sub_name, sub_rc, sub_r in suburb_targets[:2]:
            if float(sub_r) < 4500.0 or sub_name == "coarse_seed":
                continue
            try:
                sub_city = f"{sub_name}, {city.split(',', 1)[-1].strip()}" if "," in city else f"{sub_name}, {city}"
                s_regs = resolve_retrieval_regions(
                    sub_city,
                    " | ".join(ranked_phrases),
                    None,
                    center=sub_rc,
                    radius_m=3000.0,
                    max_regions=max_regions,
                    max_km_from_city=max(18.0, float(sub_r) / 1000.0 * 2.0),
                )
                for reg in s_regs:
                    if reg.get("origin") == "video_named":
                        rc = tuple(map(float, reg["center"]))
                        if all(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) >= 2000.0 for prev in out):
                            out.append((f"ocr:{reg.get('name', 'clue')}", rc, 3000.0))
                        if len(out) >= max_regions:
                            return out
            except Exception:
                pass
    # 1) Multi-sign / clipped-prefix OSM highway consensus (resolves truncated tokens
    #    like 'LaPortad' -> 'La Portada' and disambiguates duplicate street names).
    try:
        photon_clues = _photon_highway_prefix_clues(
            ranked_phrases, city_center, max_out=max_regions
        )
        out.extend(photon_clues)
    except Exception:
        pass
    # 2) Standard Nominatim place/highway resolver for remaining slots.
    if len(out) < max_regions:
        try:
            regs = resolve_retrieval_regions(
                city,
                " | ".join(ranked_phrases),
                None,
                center=city_center,
                radius_m=3500.0,
                max_regions=max_regions + 2,
                max_km_from_city=45.0,
            )
            for reg in regs:
                if reg.get("origin") == "video_named":
                    rc = tuple(map(float, reg["center"]))
                    if all(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) >= 2000.0 for prev in out):
                        out.append((f"ocr:{reg.get('name', 'clue')}", rc, 3500.0))
                    if len(out) >= max_regions:
                        break
        except Exception:
            pass
    return out


def _score_walk_norm_dp(
    w_xy: np.ndarray,
    ref_xy_m: np.ndarray,
    prom: np.ndarray,
    *,
    corridor_m: float = 45.0,
) -> tuple[float, int]:
    """Normalized monotonic 1D bin-DP of VPR prominence along an OSM candidate walk."""
    seg = np.diff(w_xy, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    keep_seg = seg_len > 1e-3
    if not keep_seg.any():
        return 0.0, 0
    s_nodes = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(s_nodes[-1])
    if total_len < 100.0:
        return 0.0, 0
    xmin, ymin = w_xy.min(axis=0) - corridor_m
    xmax, ymax = w_xy.max(axis=0) + corridor_m
    cand_idx = np.flatnonzero(
        (ref_xy_m[:, 0] >= xmin) & (ref_xy_m[:, 0] <= xmax)
        & (ref_xy_m[:, 1] >= ymin) & (ref_xy_m[:, 1] <= ymax)
    )
    if len(cand_idx) < 5:
        return 0.0, 0
    pts = ref_xy_m[cand_idx]
    best_d2 = np.full(len(pts), 1e18)
    best_s = np.zeros(len(pts))
    for i in np.flatnonzero(keep_seg):
        a, ab, len2 = w_xy[i], seg[i], float(seg_len[i] ** 2)
        t = np.clip(((pts - a) @ ab) / len2, 0.0, 1.0)
        d2 = np.sum((pts - (a + t[:, None] * ab)) ** 2, axis=1)
        upd = d2 < best_d2
        best_d2[upd] = d2[upd]
        best_s[upd] = s_nodes[i] + t[upd] * seg_len[i]
    near = best_d2 <= (corridor_m ** 2)
    if int(near.sum()) < 5:
        return 0.0, 0
    r_idx = cand_idx[near]
    r_s = best_s[near]
    order = np.argsort(r_s)
    sub = prom[:, r_idx[order]]
    r_s = r_s[order]
    n_q = sub.shape[0]
    n_bins = max(12, min(60, int(total_len / 45.0)))
    bin_edges = np.linspace(0.0, total_len + 1e-6, n_bins + 1)
    bin_id = np.clip(np.digitize(r_s, bin_edges) - 1, 0, n_bins - 1)
    bin_prom = np.zeros((n_q, n_bins), dtype=np.float64)
    bin_has = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        mb = bin_id == b
        if mb.any():
            bin_has[b] = True
            bin_prom[:, b] = np.maximum(0.0, sub[:, mb].max(axis=1))
    n_hit = int(bin_has.sum())
    if n_hit < 6:
        return 0.0, n_hit
    dp = np.zeros((n_q, n_bins), dtype=np.float64)
    dp[0] = bin_prom[0]
    for q in range(1, n_q):
        exp_b = (q / max(n_q - 1, 1)) * (n_bins - 1)
        for b in range(n_bins):
            if abs(b - exp_b) > max(5, 0.25 * n_bins):
                dp[q, b] = -1e9
                continue
            best_prev = dp[q - 1, b]
            if b > 0:
                adv = float(np.max(dp[q - 1, max(0, b - 4):b])) + bin_prom[q, b]
                if adv > best_prev:
                    best_prev = adv
            dp[q, b] = best_prev
    raw_dp = float(np.max(dp[-6:]))
    return raw_dp / float(np.sqrt(max(8.0, float(n_hit)))), n_hit


def _kendall_procrustes_error(src_xy: np.ndarray, dst_xy: np.ndarray) -> float:
    """Scale-invariant 2D similarity Procrustes residual (RMS / RMS-radius of dst)."""
    a = np.asarray(src_xy, dtype=np.float64) - np.mean(src_xy, axis=0)
    b = np.asarray(dst_xy, dtype=np.float64) - np.mean(dst_xy, axis=0)
    b_scale = float(np.sqrt(np.mean(np.sum(b ** 2, axis=1))))
    if b_scale < 1e-6 or float(np.sum(a ** 2)) < 1e-9:
        return float("inf")
    u, s, vt = np.linalg.svd(a.T @ b)
    det_sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    rot = vt.T @ np.diag([1.0, det_sign]) @ u.T
    sc = float((s[0] + det_sign * s[1]) / np.sum(a ** 2))
    rms = float(np.sqrt(np.mean(np.sum((sc * (a @ rot.T) - b) ** 2, axis=1))))
    return rms / b_scale


def _bridge_unmapped_named_endpoint(
    track_xy: np.ndarray,
    track_sims: np.ndarray,
    named_places: list[tuple[str, tuple[float, float]]],
    video_path: Path | None,
    *,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
) -> tuple[np.ndarray, dict] | None:
    """Bridge an unmapped rural/suburban head or tail to a corroborated title-named place.

    When half of a drive has strong street-view lock (p85 >= 0.24) while an outer
    entry/exit half has zero street-view coverage (med < 0.165), and an explicit
    title/description place lies 1.2-6.5 km upstream/downstream along the locked
    road tangent, evaluates OSM driving candidates (with dual-carriageway forward
    bearing) and ranks them by scale-invariant VO Procrustes shape residual.
    """
    import math
    import requests
    from .frame_extraction import extract_frames
    from .net import prefer_reachable_host
    from .visual_odometry import estimate_trajectory

    if not named_places or video_path is None or not Path(video_path).is_file():
        return None
    ll = np.asarray(track_xy, dtype=np.float64)
    sims = np.asarray(track_sims, dtype=np.float64)
    n = len(sims)
    if n < 36 or float(np.percentile(sims, 85)) < 0.24:
        return None

    med5 = np.array([float(np.median(sims[max(0, i - 2):min(n, i + 3)])) for i in range(n)])
    good = np.flatnonzero(med5 >= 0.20)
    if len(good) < 20:
        return None

    q_first, q_last = int(good[0]), int(good[-1])
    mode = None
    if q_first >= 20 and float(np.median(sims[:q_first])) < 0.165:
        mode = "head"
    elif (n - 1 - q_last) >= 20 and float(np.median(sims[q_last + 1:])) < 0.165:
        mode = "tail"
    if mode is None:
        return None

    frame = LocalFrame(float(np.mean(ll[good, 0])), float(np.mean(ll[good, 1])))
    good_xy = np.column_stack(frame.to_xy(ll[good, 0], ll[good, 1]))
    p_lo = np.median(good_xy[:min(5, len(good_xy))], axis=0)
    p_hi = np.median(good_xy[-min(5, len(good_xy)):], axis=0)
    tang = p_hi - p_lo
    t_norm = float(np.hypot(tang[0], tang[1]))
    if t_norm < 800.0:
        return None
    t_unit = tang / t_norm

    if mode == "head":
        anc_cands = [min(n - 8, q_first + 4)]
        ref_anc = anc_cands[0]
        anc_xy_ref = np.array(frame.to_xy(float(ll[ref_anc, 0]), float(ll[ref_anc, 1])), dtype=np.float64)
        want_dir = -t_unit
    else:
        anc_cands = [max(7, q_last - 4)]
        ref_anc = anc_cands[0]
        anc_xy_ref = np.array(frame.to_xy(float(ll[ref_anc, 0]), float(ll[ref_anc, 1])), dtype=np.float64)
        want_dir = t_unit

    matched_place = None
    for pname, p_rc in named_places:
        pxy = np.array(frame.to_xy(float(p_rc[0]), float(p_rc[1])), dtype=np.float64)
        v = pxy - anc_xy_ref
        dist_p = float(np.hypot(v[0], v[1]))
        if not (1200.0 <= dist_p <= 6500.0):
            continue
        cos_align = float(np.dot(v / dist_p, want_dir))
        if cos_align >= 0.45:
            matched_place = (pname, p_rc, dist_p)
            break
    if matched_place is None:
        return None

    # Keep VO stride <= 8 (~3.7-7.5 Hz) at 640 px width so highway optical flow
    # retains frame-to-frame feature overlap across 10-minute drives.
    fr_vo = extract_frames(
        Path(video_path),
        stride=8,
        start_sec=float(vo_start_sec or 0.0),
        end_sec=vo_end_sec,
        max_frames=None,
        max_width=640,
    )
    try:
        if len(fr_vo.frames) < 25:
            return None
        vo_xz = estimate_trajectory(fr_vo.frames).xz
    finally:
        fr_vo.close()

    pname, p_rc, dist_p = matched_place
    min_bridge_m = max(800.0, 0.65 * float(dist_p))
    ring_pts = [p_rc] + [
        (
            float(p_rc[0]) + (450.0 / 111320.0) * math.cos(ang),
            float(p_rc[1]) + (450.0 / (111320.0 * max(math.cos(math.radians(float(p_rc[0]))), 0.2))) * math.sin(ang),
        )
        for ang in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    ]

    best_cand = None
    with prefer_reachable_host("https://router.project-osrm.org") as addr:
        if addr is None:
            return None
        sess = requests.Session()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for q_anc in anc_cands:
            anc_ll = ll[q_anc]
            k_anc_vo = int(round(q_anc / max(1.0, float(n - 1)) * (len(vo_xz) - 1)))
            if mode == "head":
                q_ahead = min(n - 1, q_anc + 6)
                dlat = float(ll[q_ahead, 0] - anc_ll[0])
                dlon = float(ll[q_ahead, 1] - anc_ll[1]) * math.cos(math.radians(float(anc_ll[0])))
            else:
                q_behind = max(0, q_anc - 6)
                dlat = float(anc_ll[0] - ll[q_behind, 0])
                dlon = float(anc_ll[1] - ll[q_behind, 1]) * math.cos(math.radians(float(anc_ll[0])))
            anc_brg = int(round((math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0))

            for slat, slon in ring_pts:
                straight_m = float(geodesic_distance_m(slat, slon, float(anc_ll[0]), float(anc_ll[1])))
                if straight_m < 800.0:
                    continue
                if mode == "head":
                    coord_q = f"{slon:.5f},{slat:.5f};{anc_ll[1]:.5f},{anc_ll[0]:.5f}"
                    brg_q = f";{anc_brg},45"
                else:
                    coord_q = f"{anc_ll[1]:.5f},{anc_ll[0]:.5f};{slon:.5f},{slat:.5f}"
                    brg_q = f"{anc_brg},45;"
                routes = []
                for _try in range(2):
                    try:
                        resp = sess.get(
                            f"https://router.project-osrm.org/route/v1/driving/{coord_q}",
                            params={"bearings": brg_q, "alternatives": "2", "overview": "full", "geometries": "geojson"},
                            timeout=12,
                        )
                        if resp.status_code == 200:
                            routes = (resp.json() or {}).get("routes") or []
                        break
                    except Exception:
                        continue
                for rt in routes:
                    coords = ((rt.get("geometry") or {}).get("coordinates")) or []
                    if len(coords) < 4:
                        continue
                    pts_ll = np.asarray(coords, dtype=np.float64)[:, [1, 0]]
                    s_d = np.concatenate([
                        [0.0],
                        np.cumsum(geodesic_distance_m(pts_ll[:-1, 0], pts_ll[:-1, 1], pts_ll[1:, 0], pts_ll[1:, 1])),
                    ])
                    # Reject oncoming-carriageway U-turns (> 2.05x straight-line or early pass < 65 m).
                    d_to_anc = geodesic_distance_m(float(anc_ll[0]), float(anc_ll[1]), pts_ll[:, 0], pts_ll[:, 1])
                    early_pass = s_d < (float(s_d[-1]) - 250.0)
                    if (
                        float(s_d[-1]) < min_bridge_m
                        or float(s_d[-1]) > 2.05 * straight_m
                        or bool(np.any(d_to_anc[early_pass] < 65.0))
                    ):
                        continue
                    if mode == "head":
                        s_grid = np.linspace(0.0, float(s_d[-1]), q_anc + 1)
                        seg_ll = np.column_stack([np.interp(s_grid, s_d, pts_ll[:, 0]), np.interp(s_grid, s_d, pts_ll[:, 1])])
                        cand_ll = np.vstack([seg_ll[:-1], ll[q_anc:]])
                        vo_seg_idx = np.linspace(0, max(1, k_anc_vo), len(seg_ll)).astype(int)
                    else:
                        n_tail = n - q_anc
                        s_grid = np.linspace(0.0, float(s_d[-1]), n_tail)
                        seg_ll = np.column_stack([np.interp(s_grid, s_d, pts_ll[:, 0]), np.interp(s_grid, s_d, pts_ll[:, 1])])
                        cand_ll = np.vstack([ll[:q_anc + 1], seg_ll[1:]])
                        vo_seg_idx = np.linspace(min(len(vo_xz) - 2, k_anc_vo), len(vo_xz) - 1, len(seg_ll)).astype(int)
                    cand_xy = np.column_stack(frame.to_xy(cand_ll[:, 0], cand_ll[:, 1]))
                    seg_xy = np.column_stack(frame.to_xy(seg_ll[:, 0], seg_ll[:, 1]))
                    vo_idx = np.linspace(0, len(vo_xz) - 1, len(cand_xy)).astype(int)
                    k_full = _kendall_procrustes_error(vo_xz[vo_idx], cand_xy)
                    k_seg = _kendall_procrustes_error(vo_xz[vo_seg_idx], seg_xy)
                    if k_full > 0.42 or k_seg > 0.25:
                        continue
                    # Segment-level similarity RMS lets the suburban/rural approach have its own
                    # speed scale relative to a motorway half (unit-step VO lacks speed ratio),
                    # while k_full <= 0.42 enforces global trajectory turn alignment.
                    seg_rad = float(np.sqrt(np.mean(np.sum((seg_xy - np.mean(seg_xy, axis=0)) ** 2, axis=1))))
                    seg_rms_m = k_seg * seg_rad
                    if best_cand is None or seg_rms_m < best_cand[0]:
                        best_cand = (seg_rms_m, k_seg, float(s_d[-1]), int(q_anc), cand_ll)

    if best_cand is None:
        return None
    _, k_err, bridge_len_m, win_anc, out_ll = best_cand
    out_sm = _median_smooth_latlon(out_ll, window=5)
    return out_sm, {
        "mode": mode,
        "place": pname,
        "anchor_query": int(win_anc),
        "bridge_length_m": round(bridge_len_m, 1),
        "kendall_procrustes": round(float(k_err), 4),
    }


def _complete_partial_corridor_with_osm_vo(
    video_path: Path,
    city: str,
    corridor_center: tuple[float, float],
    p2_xy: np.ndarray,
    sims_p2: np.ndarray,
    n_queries: int,
    data_dir: Path,
    *,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    graph_radius_m: float = 3400.0,
) -> tuple[np.ndarray, dict] | None:
    """Complete a partially-unmapped arterial drive via VO + OSM road-graph walk scoring."""
    from .frame_extraction import extract_frames
    from .osm_data import fetch_city_graph
    from .position import latlon_to_xy, xy_to_latlon
    from .stages.length_prior import _auto_estimated_length_m
    from .trajectory_matching import match_trajectory
    from .visual_odometry import estimate_trajectory

    dur_hint = max(60.0, float(vo_end_sec - vo_start_sec)) if vo_end_sec is not None else 240.0
    vo_stride = min(18, max(5, int(round(dur_hint * 30.0 / 900.0))))
    fr_vo = extract_frames(
        Path(video_path),
        stride=vo_stride,
        start_sec=float(vo_start_sec or 0.0),
        end_sec=vo_end_sec,
        max_frames=None,
        max_width=960,
    )
    try:
        if len(fr_vo.frames) < 20:
            return None
        traj = estimate_trajectory(fr_vo.frames)
        dur_s = float(fr_vo.timestamps[-1] - fr_vo.timestamps[0]) if len(fr_vo.timestamps) >= 2 else 120.0
    finally:
        fr_vo.close()

    est_len = _auto_estimated_length_m(max(dur_s, 30.0))
    g_tag = hashlib.sha256(
        f"{corridor_center[0]:.4f}:{corridor_center[1]:.4f}:{graph_radius_m:.0f}".encode()
    ).hexdigest()[:10]
    g_cache = Path(data_dir) / f"metro_partial_osm_{g_tag}.graphml"
    road = fetch_city_graph(
        city,
        cache_path=g_cache,
        network_type="drive",
        around=(float(corridor_center[0]), float(corridor_center[1]), float(graph_radius_m)),
    )
    ref_proj = latlon_to_xy(p2_xy, road.crs)

    # When early frames (< 25% of clip) have strong visual lock (>= 0.25), restrict
    # start nodes to within 350 m of the peak early references (~20x speedup + cleaner pool).
    head_end = max(4, int(0.25 * len(sims_p2)))
    head_ref_max = np.max(sims_p2[:head_end], axis=0)
    h_peak = float(np.max(head_ref_max)) if len(head_ref_max) else 0.0
    seed_nodes: list[int] | None = None
    restrict_starts = False
    if h_peak >= 0.25:
        thresh = max(0.24, 0.78 * h_peak)
        locked_xy = ref_proj[head_ref_max >= thresh]
        if len(locked_xy) >= 2:
            near_nodes = []
            for nid, ndata in road.graph.nodes(data=True):
                if road.graph.degree(nid) < 2:
                    continue
                nx_x, nx_y = float(ndata.get("x", 0.0)), float(ndata.get("y", 0.0))
                if float(np.min(np.hypot(locked_xy[:, 0] - nx_x, locked_xy[:, 1] - nx_y))) <= 350.0:
                    near_nodes.append(nid)
            if len(near_nodes) >= 8:
                seed_nodes = near_nodes
                restrict_starts = True

    s_every = 1 if (restrict_starts or len(road.graph.nodes) <= 1800) else 2
    mults = (1.0, 1.35, 1.70) if restrict_starts else (1.0, 1.35, 1.8, 2.4)
    cands = []
    for mult in mults:
        cands.extend(
            match_trajectory(
                traj.xz,
                road,
                walks_per_node=45,
                bearing_top_k=800,
                final_top_k=120,
                sample_every=s_every,
                estimated_length_m=est_len * mult,
                extra_start_nodes=seed_nodes,
                restrict_to_start_nodes=restrict_starts,
                progress=False,
            )
        )
    if not cands:
        return None

    prom = (
        sims_p2
        - 0.80 * np.median(sims_p2, axis=0, keepdims=True)
        - 0.20 * np.median(sims_p2, axis=1, keepdims=True)
    )
    best_item = None
    for cd in cands:
        w_xy = np.asarray(cd.walk_xy, dtype=np.float64)
        ndp, nhit = _score_walk_norm_dp(w_xy, ref_proj, prom)
        if nhit < 8:
            continue
        tot_l, maj_l = 0.0, 0.0
        for u, v, k in cd.walk:
            ed = road.graph.edges[u, v, k]
            el = float(ed.get("length", 0.0))
            hw = ed.get("highway", "")
            if isinstance(hw, list):
                hw = hw[0] if hw else ""
            tot_l += el
            if hw in _MAJOR_HIGHWAYS:
                maj_l += el
        maj_f = maj_l / max(tot_l, 1.0)
        nsh = float(cd.score) / max(500.0, float(cd.walk_length_m))
        comb = 14.0 * ndp + 3.0 * float(cd.bearing_corr) + 0.8 * maj_f - 12.0 * nsh
        if best_item is None or comb > best_item[0]:
            best_item = (comb, ndp, nhit, float(cd.bearing_corr), maj_f, cd)

    if best_item is None:
        return None
    comb, ndp, nhit, bcorr, maj_f, win_cd = best_item
    low_bcorr_ok = (
        (bcorr >= 0.15 and ndp >= 0.32)
        or (restrict_starts and bcorr >= 0.05 and ndp >= 0.50)
    )
    if ndp < 0.175 or (bcorr < 0.30 and not low_bcorr_ok):
        return None

    w_xy = np.asarray(win_cd.walk_xy, dtype=np.float64)
    s_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w_xy, axis=0), axis=1))])
    s_grid = np.linspace(0.0, float(s_cum[-1]), max(2, int(n_queries)))
    interp_xy = np.column_stack([
        np.interp(s_grid, s_cum, w_xy[:, 0]),
        np.interp(s_grid, s_cum, w_xy[:, 1]),
    ])
    completed_ll = np.asarray(xy_to_latlon(interp_xy, road.crs), dtype=np.float64)
    info = {
        "applied": True,
        "joint_score": round(float(comb), 4),
        "norm_dp": round(float(ndp), 4),
        "mapped_bins": int(nhit),
        "bearing_corr": round(float(bcorr), 4),
        "major_highway_frac": round(float(maj_f), 3),
        "walk_length_m": round(float(win_cd.walk_length_m), 1),
    }
    return completed_ll, info


_ROAD_SUFFIX_WORDS = frozenset({
    "drive", "dr", "road", "rd", "street", "st", "avenue", "ave",
    "boulevard", "blvd", "lane", "ln", "way", "parkway", "pkwy",
    "highway", "hwy", "court", "ct", "place", "pl",
})

_HUD_TRAFFIC_STOPWORDS = frozenset({
    "tsignal", "signal", "traffic", "stop", "yield", "left", "right",
    "lane", "only", "exit", "speed", "limit", "ahead", "north", "south",
    "east", "west", "video", "claim", "claimed", "centre", "cecentre",
    "lept", "keep", "salida", "altura", "maxima", "metros", "delivery",
})


def _is_hud_or_camera_text(raw: str) -> bool:
    low = raw.lower()
    if any(b in low for b in ("viof", "vi0f", "vi-0", "rove", "70mai", "7omai", "zomai", "redtiger", "km/h", "mph", "3840x", "1080p", "1440p", "uhd")):
        return True
    words = [w for w in re.findall(r"[a-zA-Z]+", low) if len(w) >= 3]
    if not words:
        return True
    return all(w in _HUD_TRAFFIC_STOPWORDS for w in words)


def _localize_timestamped_cooccurring_poi_street(
    frames_bgr,
    q_idx: np.ndarray,
    video_path: Path,
    city: str,
    city_center: tuple[float, float],
    data_dir: Path,
    shared_root: Path,
    *,
    source: str,
    token: str | None,
    device: str,
    model_name: str,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    ocr_engine: str = "rapidocr",
) -> tuple[np.ndarray, dict] | None:
    """Localize an unmapped drive when a timestamped frame shows both a street suffix and a named POI.

    Uses Overpass-free Photon forward + reverse lookup to find the intersection where the
    named POI and street-name fragment co-occur within 320 m, then enumerates bidirectional
    OSM walks through that timestamped anchor scored jointly by horizon VPR and VO Procrustes.
    """
    import requests
    from .frame_extraction import extract_frames
    from .net import prefer_reachable_host
    from .osm_data import fetch_city_graph, walk_to_polyline, walks_from_node
    from .position import latlon_to_xy, xy_to_latlon
    from .scene_text import extract_scene_text, is_position_stamp
    from .visual_odometry import estimate_trajectory

    try:
        dets = extract_scene_text(
            Path(video_path),
            sample_interval_sec=6.0,
            start_sec=float(vo_start_sec or 0.0),
            end_sec=vo_end_sec,
            min_confidence=0.3,
            cache_path=Path(data_dir) / "scene_text_cache.json",
            engine=ocr_engine,
        )
    except Exception:
        return None

    s0 = float(vo_start_sec or 0.0)
    s1 = float(vo_end_sec) if vo_end_sec is not None else None
    valid = []
    for d in dets:
        conf = float(getattr(d, "confidence", 0.0) or 0.0)
        raw = str(getattr(d, "text", "") or "").strip()
        t_s = float(getattr(d, "t_sec", 0.0) or 0.0)
        if conf < 0.85 or not raw or is_position_stamp(raw) or _CLOCK_NOISE_RE.search(raw) or _is_hud_or_camera_text(raw):
            continue
        if s1 is not None and not (s0 - 1.0 <= t_s <= s1 + 1.0):
            continue
        if sum(c.isalpha() for c in raw) >= 4 and len(raw) <= 32:
            valid.append((t_s, conf, raw))

    if len(valid) < 2:
        return None

    co_pairs: list[tuple[float, str, str]] = []
    for i, (t_a, _, txt_a) in enumerate(valid):
        words_a = re.findall(r"[A-Za-z]+", txt_a)
        if len(words_a) >= 2 and words_a[-1].lower() in _ROAD_SUFFIX_WORDS and len(words_a[-2]) >= 3:
            frag = f"{words_a[-2]} {words_a[-1]}"
            for j, (t_b, _, txt_b) in enumerate(valid):
                if i == j or abs(t_a - t_b) > 6.5:
                    continue
                words_b = re.findall(r"[A-Za-z]+", txt_b)
                if not words_b or words_b[-1].lower() in _ROAD_SUFFIX_WORDS:
                    continue
                poi_cand = " ".join(words_b)
                if len(poi_cand) >= 4 and poi_cand.lower() not in _HUD_TRAFFIC_STOPWORDS:
                    co_pairs.append((0.5 * (t_a + t_b), frag, poi_cand))

    if not co_pairs:
        return None

    clat, clon = float(city_center[0]), float(city_center[1])
    bbox_str = f"{clon - 0.22:.4f},{clat - 0.22:.4f},{clon + 0.22:.4f},{clat + 0.22:.4f}"
    anchor_hit = None
    with prefer_reachable_host("https://photon.komoot.io") as addr:
        if addr is None:
            return None
        sess = requests.Session()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        seen_q = set()
        for t_anc, st_frag, poi_q in co_pairs[:4]:
            qk = (st_frag.lower(), poi_q.lower())
            if qk in seen_q:
                continue
            seen_q.add(qk)
            r_poi = _photon_get_json(
                sess,
                "https://photon.komoot.io/api/",
                params={"q": poi_q, "bbox": bbox_str, "limit": 45},
                timeout=12.0,
            )
            if not r_poi:
                continue
            matches = []
            seen_poi_pts: list[tuple[float, float]] = []
            for f in r_poi.get("features") or []:
                coords = (f.get("geometry") or {}).get("coordinates") or []
                if len(coords) < 2:
                    continue
                plon, plat = float(coords[0]), float(coords[1])
                if geodesic_distance_m(clat, clon, plat, plon) > 25000.0:
                    continue
                if any(geodesic_distance_m(plat, plon, p0[0], p0[1]) < 80.0 for p0 in seen_poi_pts):
                    continue
                seen_poi_pts.append((plat, plon))
                rev = _photon_get_json(
                    sess,
                    "https://photon.komoot.io/reverse",
                    params={"lat": plat, "lon": plon, "radius": 0.4, "limit": 25, "osm_tag": "highway"},
                    timeout=10.0,
                )
                if not rev:
                    continue
                for rf in rev.get("features") or []:
                    hname = str((rf.get("properties") or {}).get("name") or "")
                    if st_frag.lower() in hname.lower():
                        rcoords = (rf.get("geometry") or {}).get("coordinates") or []
                        if len(rcoords) >= 2:
                            rlon, rlat = float(rcoords[0]), float(rcoords[1])
                            d_m = float(geodesic_distance_m(plat, plon, rlat, rlon))
                            if d_m <= 320.0:
                                mid = (0.5 * (plat + rlat), 0.5 * (plon + rlon))
                                if all(geodesic_distance_m(mid[0], mid[1], m[2][0], m[2][1]) >= 800.0 for m in matches):
                                    matches.append((d_m, hname, mid))
            if matches and len(matches) <= 2:
                matches.sort(key=lambda x: x[0])
                anchor_hit = (t_anc, poi_q, matches[0][1], matches[0][2], matches[0][0])
                break

    if anchor_hit is None:
        return None

    t_anc, poi_lbl, st_lbl, anc_ll, co_dist_m = anchor_hit
    fr_vo = extract_frames(
        Path(video_path),
        stride=6,
        start_sec=s0,
        end_sec=s1,
        max_frames=None,
        max_width=960,
    )
    try:
        if len(fr_vo.frames) < 20:
            return None
        vo_xz = estimate_trajectory(fr_vo.frames).xz
        t_start = float(fr_vo.timestamps[0])
        t_end = float(fr_vo.timestamps[-1])
    finally:
        fr_vo.close()

    dur_s = max(30.0, t_end - t_start)
    alpha_t = float(np.clip((t_anc - t_start) / dur_s, 0.05, 0.98))

    # Fetch/embed dense 3 km VPR pool around the co-occurring intersection.
    c_key = f"{source}:coanchor:{anc_ll[0]:.4f}:{anc_ll[1]:.4f}:3000:3200:8.0"
    c_tag = hashlib.sha256(c_key.encode()).hexdigest()[:12]
    c_dir = Path(shared_root) / f"corridor_{source}_{c_tag}"
    e_anc, xy_anc, _ = _fetch_and_embed_region(
        source, anc_ll, 3000.0, c_dir, 3200, token, device, model_name,
        spatial_dedup_m=8.0, batch_size=24, auto_fallback=True, fallback_min_refs=3201,
    )
    if e_anc is None or xy_anc is None or len(xy_anc) < 20:
        return None
    sims_h = kv._query_similarities(
        frames_bgr, q_idx, e_anc, device, mode="horizon", batch_size=24, model_name=model_name,
    )
    prom_a = sims_h - 0.80 * np.median(sims_h, axis=0, keepdims=True) - 0.20 * np.median(sims_h, axis=1, keepdims=True)

    g_tag = hashlib.sha256(f"coanchor:{anc_ll[0]:.3f}:{anc_ll[1]:.3f}:3200".encode()).hexdigest()[:10]
    g_cache = Path(data_dir) / f"metro_coanchor_osm_{g_tag}.graphml"
    road = fetch_city_graph(
        city, cache_path=g_cache, network_type="drive", around=(anc_ll[0], anc_ll[1], 3200.0),
    )
    anc_xy = latlon_to_xy(np.array([[anc_ll[0], anc_ll[1]]]), road.crs)[0]
    ref_proj = latlon_to_xy(xy_anc, road.crs)
    rev_g = road.graph.reverse(copy=True)
    anc_nodes = [
        nid for nid, nd in road.graph.nodes(data=True)
        if float(np.hypot(float(nd.get("x", 0.0)) - anc_xy[0], float(nd.get("y", 0.0)) - anc_xy[1])) <= 280.0
    ]
    if not anc_nodes:
        return None

    est_art_m = max(1200.0, dur_s * 20.5)
    up_target = max(400.0, alpha_t * est_art_m)
    dn_target = max(250.0, (1.0 - alpha_t) * est_art_m)
    best_w = None
    for nid in anc_nodes:
        up_walks = walks_from_node(rev_g, nid, target_length_m=up_target, max_walks=40, max_depth=80) if alpha_t >= 0.12 else [[]]
        dn_walks = walks_from_node(road.graph, nid, target_length_m=dn_target, max_walks=15, max_depth=35) if alpha_t <= 0.94 else [[]]
        if not up_walks:
            up_walks = [[]]
        if not dn_walks:
            dn_walks = [[]]
        for uw in up_walks:
            fwd_up = [(v, u, k) for (u, v, k) in reversed(uw)]
            for dw in dn_walks[:6]:
                if fwd_up and dw and fwd_up[-1][0] == dw[0][1]:
                    continue
                full_w = fwd_up + dw
                if len(full_w) < 2:
                    continue
                w_xy = walk_to_polyline(road.graph, full_w)
                s_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w_xy, axis=0), axis=1))])
                if not (0.55 * est_art_m <= float(s_cum[-1]) <= 1.45 * est_art_m):
                    continue
                s_grid = np.linspace(0.0, float(s_cum[-1]), max(2, len(q_idx)))
                ixy = np.column_stack([np.interp(s_grid, s_cum, w_xy[:, 0]), np.interp(s_grid, s_cum, w_xy[:, 1])])
                v_idx = np.linspace(0, len(vo_xz) - 1, len(ixy)).astype(int)
                k_err = _kendall_procrustes_error(vo_xz[v_idx], ixy)
                ndp, nhit = _score_walk_norm_dp(ixy, ref_proj, prom_a)
                if nhit < 6:
                    continue
                comb = 10.0 * ndp - 4.0 * k_err
                if best_w is None or comb > best_w[0]:
                    best_w = (comb, ndp, nhit, k_err, float(s_cum[-1]), ixy)

    if best_w is None or best_w[1] < 0.16:
        return None
    comb, ndp, nhit, k_err, w_len, win_ixy = best_w
    out_ll = np.asarray(xy_to_latlon(win_ixy, road.crs), dtype=np.float64)
    return out_ll, {
        "poi": poi_lbl,
        "street": st_lbl,
        "t_sec": round(t_anc, 1),
        "co_distance_m": round(co_dist_m, 1),
        "norm_dp": round(float(ndp), 4),
        "kendall_procrustes": round(float(k_err), 4),
        "walk_length_m": round(w_len, 1),
    }


def _localize_timestamped_highway_spine(
    video_path: Path,
    city_center: tuple[float, float],
    data_dir: Path,
    n_queries: int,
    *,
    seed_around: tuple[float, float, float] | None = None,
    ref_xy: np.ndarray | None = None,
    sims_h: np.ndarray | None = None,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    ocr_engine: str = "rapidocr",
) -> tuple[np.ndarray, dict] | None:
    """Localize a low-light/night highway drive via timestamped roadside signs + OSRM spine + VO."""
    import requests
    from rapidfuzz.fuzz import partial_ratio
    from .frame_extraction import extract_frames
    from .net import prefer_reachable_host
    from .scene_text import extract_scene_text, is_position_stamp
    from .visual_odometry import estimate_trajectory

    try:
        dets = extract_scene_text(
            Path(video_path),
            sample_interval_sec=6.0,
            start_sec=float(vo_start_sec or 0.0),
            end_sec=vo_end_sec,
            min_confidence=0.3,
            cache_path=Path(data_dir) / "scene_text_cache.json",
            engine=ocr_engine,
        )
    except Exception:
        return None

    s0 = float(vo_start_sec or 0.0)
    s1 = float(vo_end_sec) if vo_end_sec is not None else None
    raw_items: list[tuple[float, str]] = []
    for d in dets:
        conf = float(getattr(d, "confidence", 0.0) or 0.0)
        raw = str(getattr(d, "text", "") or "").strip()
        t_s = float(getattr(d, "t_sec", 0.0) or 0.0)
        if conf < 0.76 or not raw or is_position_stamp(raw) or _CLOCK_NOISE_RE.search(raw) or _is_hud_or_camera_text(raw):
            continue
        if s1 is not None and not (s0 - 1.0 <= t_s <= s1 + 1.0):
            continue
        if sum(c.isalpha() for c in raw) >= 4 and len(raw) <= 28:
            if not any(abs(t_s - pt) < 18.0 and raw.casefold() == pr.casefold() for pt, pr in raw_items):
                raw_items.append((t_s, raw))

    if len(raw_items) < 2:
        return None

    allowed_vals = {
        "motorway_junction", "primary", "secondary", "trunk",
        "suburb", "town", "quarter", "station", "park",
    }
    clat, clon = float(city_center[0]), float(city_center[1])
    bbox_str = f"{clon - 0.42:.4f},{clat - 0.42:.4f},{clon + 0.42:.4f},{clat + 0.42:.4f}"
    resolved_anchors: list[tuple[float, str, tuple[float, float]]] = []

    with prefer_reachable_host("https://photon.komoot.io") as addr:
        if addr is None:
            return None
        sess = requests.Session()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for t_s, raw_txt in sorted(raw_items, key=lambda x: x[0])[:10]:
            words = [w for w in re.findall(r"[A-Za-z]+", raw_txt) if len(w) >= 3]
            if not words:
                continue
            queries = [" ".join(words)] + [w for w in words if len(w) >= 5]
            matched_pts = []
            hit_label = " ".join(words)
            for qi, q_str in enumerate(queries):
                rj = _photon_get_json(
                    sess,
                    "https://photon.komoot.io/api/",
                    params={"q": q_str, "bbox": bbox_str, "limit": 15},
                    timeout=12.0,
                )
                if not rj:
                    continue
                cands_q = []
                for f in rj.get("features") or []:
                    props = f.get("properties") or {}
                    oval = str(props.get("osm_value") or "")
                    nm = str(props.get("name") or "")
                    coords = (f.get("geometry") or {}).get("coordinates") or []
                    if oval not in allowed_vals or len(coords) < 2 or not nm:
                        continue
                    flon, flat = float(coords[0]), float(coords[1])
                    if geodesic_distance_m(clat, clon, flat, flon) > 55000.0:
                        continue
                    if seed_around is not None and geodesic_distance_m(seed_around[0], seed_around[1], flat, flon) > 14000.0:
                        continue
                    if qi == 0 and partial_ratio(q_str.lower(), nm.lower()) < 76.0:
                        continue
                    if qi > 0 and q_str.lower() not in nm.lower():
                        continue
                    cands_q.append((flat, flon, nm))
                if cands_q:
                    ref0 = cands_q[0]
                    cluster = [(la, lo) for la, lo, _ in cands_q if geodesic_distance_m(ref0[0], ref0[1], la, lo) <= 4000.0]
                    med_lat = float(np.median([p[0] for p in cluster]))
                    med_lon = float(np.median([p[1] for p in cluster]))
                    matched_pts.append((med_lat, med_lon))
                    hit_label = ref0[2]
                    break
            if matched_pts:
                pt = matched_pts[0]
                if not any(geodesic_distance_m(pt[0], pt[1], prev[2][0], prev[2][1]) < 800.0 for prev in resolved_anchors):
                    resolved_anchors.append((t_s, hit_label, pt))

    if len(resolved_anchors) < 2:
        return None

    fr_vo = extract_frames(
        Path(video_path),
        stride=8,
        start_sec=s0,
        end_sec=s1,
        max_frames=None,
        max_width=960,
    )
    try:
        if len(fr_vo.frames) < 25:
            return None
        vo_xz = estimate_trajectory(fr_vo.frames).xz
        t_start = float(fr_vo.timestamps[0])
        t_end = float(fr_vo.timestamps[-1])
    finally:
        fr_vo.close()

    dur_s = max(120.0, t_end - t_start)
    prom_h = None
    if sims_h is not None and ref_xy is not None and len(ref_xy) >= 20:
        prom_h = sims_h - 0.80 * np.median(sims_h, axis=0, keepdims=True) - 0.20 * np.median(sims_h, axis=1, keepdims=True)

    pair_results: dict[tuple[int, int], list[tuple[float, float, np.ndarray, str, float]]] = {}
    with prefer_reachable_host("https://router.project-osrm.org") as addr:
        if addr is None:
            return None
        sess = requests.Session()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for i in range(len(resolved_anchors)):
            for j in range(i + 1, len(resolved_anchors)):
                t1, n1, p1 = resolved_anchors[i]
                t2, n2, p2 = resolved_anchors[j]
                dt = t2 - t1
                dist12 = float(geodesic_distance_m(p1[0], p1[1], p2[0], p2[1]))
                if dt < 90.0 or not (14.0 <= dist12 / dt <= 42.0):
                    continue
                lf = LocalFrame(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
                ref_xy_m = np.column_stack(lf.to_xy(ref_xy[:, 0], ref_xy[:, 1])) if prom_h is not None else None
                xy1 = np.array(lf.to_xy(p1[0], p1[1]), dtype=np.float64)
                xy2 = np.array(lf.to_xy(p2[0], p2[1]), dtype=np.float64)
                u_dir = (xy2 - xy1) / max(float(np.linalg.norm(xy2 - xy1)), 1.0)
                up_lat, up_lon = lf.to_latlon(*(xy1 - 7500.0 * u_dir))
                dn_lat, dn_lon = lf.to_latlon(*(xy2 + 7500.0 * u_dir))
                try:
                    rj = sess.get(
                        f"https://router.project-osrm.org/route/v1/driving/{up_lon:.5f},{up_lat:.5f};{dn_lon:.5f},{dn_lat:.5f}",
                        params={"alternatives": "2", "overview": "full", "geometries": "geojson"},
                        timeout=12,
                    ).json()
                except Exception:
                    continue
                a1 = (t1 - t_start) / dur_s
                a2 = (t2 - t_start) / dur_s
                for rt in rj.get("routes") or []:
                    coords = ((rt.get("geometry") or {}).get("coordinates")) or []
                    if len(coords) < 6:
                        continue
                    pts_ll = np.asarray(coords, dtype=np.float64)[:, [1, 0]]
                    pts_xy = np.column_stack(lf.to_xy(pts_ll[:, 0], pts_ll[:, 1]))
                    s_d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_xy, axis=0), axis=1))])
                    s1_m = float(s_d[int(np.argmin(np.hypot(pts_xy[:, 0] - xy1[0], pts_xy[:, 1] - xy1[1])))])
                    s2_m = float(s_d[int(np.argmin(np.hypot(pts_xy[:, 0] - xy2[0], pts_xy[:, 1] - xy2[1])))])
                    if s2_m <= s1_m + 1500.0:
                        continue
                    for s_start in np.linspace(max(0.0, s1_m - 5000.0), max(0.0, s1_m - 1200.0), 16):
                        for total_l in np.linspace(max(5000.0, 15.5 * dur_s), 26.0 * dur_s, 16):
                            s_end = s_start + total_l
                            if s_end > float(s_d[-1]):
                                continue
                            if not (s1_m - 2200.0 <= s_start + a1 * total_l <= s1_m + 400.0):
                                continue
                            if not (s2_m - 3500.0 <= s_start + a2 * total_l <= s2_m + 600.0):
                                continue
                            sg = np.linspace(s_start, s_end, max(2, int(n_queries)))
                            c_xy = np.column_stack([np.interp(sg, s_d, pts_xy[:, 0]), np.interp(sg, s_d, pts_xy[:, 1])])
                            v_idx = np.linspace(0, len(vo_xz) - 1, len(c_xy)).astype(int)
                            k_err = _kendall_procrustes_error(vo_xz[v_idx], c_xy)
                            ndp = 0.0
                            if prom_h is not None and ref_xy_m is not None:
                                ndp, _ = _score_walk_norm_dp(c_xy, ref_xy_m, prom_h, corridor_m=60.0)
                            c_ll = np.column_stack(lf.to_latlon(c_xy[:, 0], c_xy[:, 1]))
                            pair_results.setdefault((i, j), []).append((k_err, ndp, c_ll, f"{n1}->{n2}", float(total_l)))

    if not pair_results:
        return None
    # Stage 1: choose the sign-pair spine with best VO shape alignment (rejects 90-deg off-ramp detours).
    best_pair_key = min(pair_results.keys(), key=lambda pk: min(item[0] for item in pair_results[pk]))
    cands_pair = pair_results[best_pair_key]
    min_k = min(item[0] for item in cands_pair)
    if min_k > 0.22:
        return None
    # Stage 2: refine longitudinal (s_start, L) along the winning spine using VPR + VO.
    near_k = [it for it in cands_pair if it[0] <= min_k + 0.025]
    win = max(near_k, key=lambda it: 6.0 * it[1] - 4.0 * it[0])
    return win[2], {
        "signs": win[3],
        "kendall_procrustes": round(float(win[0]), 4),
        "norm_dp": round(float(win[1]), 4),
        "spine_length_m": round(win[4], 1),
    }


def _fetch_and_embed_region(
    source: str,
    center: tuple[float, float],
    radius_m: float,
    cache_dir: Path,
    cap: int,
    token: str | None,
    device: str,
    model_name: str,
    *,
    spatial_dedup_m: float | None = None,
    batch_size: int = 24,
    auto_fallback: bool = True,
    fallback_min_refs: int = 200,
) -> tuple[object, np.ndarray | None, dict]:
    """Fetch + embed one region, augmenting with open providers if primary is sparse."""
    cache_dir = Path(cache_dir)
    embs, xys = [], []
    provider_counts: dict[str, int] = {}
    listings: dict[str, dict] = {}

    if source == "union":
        sources = ("mapillary", "panoramax", "kartaview")
    else:
        sources = (source,)

    def run_one(src: str):
        sub_dir = cache_dir if (len(sources) == 1 and src == source) else (cache_dir / src)
        tok = token if src == "mapillary" else None
        if src == "mapillary" and not tok and not kv.has_mapillary_cache(str(sub_dir)):
            return
        kv.LAST_FETCH_STATS = {}
        refs = kv._fetch_refs_for(
            src, center, radius_m, str(sub_dir), cap, tok,
            spatial_dedup_m=spatial_dedup_m,
        )
        if src == "mapillary" and kv.LAST_FETCH_STATS:
            listings[src] = dict(kv.LAST_FETCH_STATS)
        if not refs:
            provider_counts[src] = 0
            return
        e, xy = kv._embed_refs_streaming(
            refs, device, str(sub_dir), model_name=model_name, batch_size=batch_size,
        )
        if e is not None and xy is not None and len(xy):
            embs.append(e)
            xys.append(np.asarray(xy, dtype=np.float64))
            provider_counts[src] = int(len(xy))
        else:
            provider_counts[src] = 0

    for src in sources:
        try:
            run_one(src)
        except Exception as exc:
            print(f"      -> [metro-dense] {src} fetch/embed failed: {type(exc).__name__}: {exc}")
            provider_counts[src] = 0

    total_primary = sum(provider_counts.values())
    if auto_fallback and source != "union" and total_primary < fallback_min_refs:
        for extra_src in ("panoramax", "kartaview"):
            if extra_src in provider_counts:
                continue
            try:
                run_one(extra_src)
            except Exception as exc:
                print(f"      -> [metro-dense] fallback {extra_src} failed: {type(exc).__name__}: {exc}")
                continue

    emb_out, xy_out = _dedup_pool(embs, xys)
    meta = {
        "center": [round(float(center[0]), 5), round(float(center[1]), 5)],
        "radius_m": float(radius_m),
        "cap": int(cap),
        "spatial_dedup_m": spatial_dedup_m,
        "provider_counts": provider_counts,
        "n_unique": 0 if xy_out is None else int(len(xy_out)),
        "listings": listings,
    }
    return emb_out, xy_out, meta


def _shared_metro_dir(
    shared_root: Path,
    source: str,
    center: tuple[float, float],
    radius_m: float,
    cap: int,
    spatial_dedup_m: float | None,
) -> Path:
    json_key = (
        f"{source}:{round(float(center[0]), 4)}:{round(float(center[1]), 4)}:"
        f"{round(float(radius_m), 1)}:{int(cap)}:{spatial_dedup_m}"
    )
    tag = hashlib.sha256(json_key.encode()).hexdigest()[:14]
    return Path(shared_root) / f"metro_{source}_{tag}"


def _decode_exact(sims: np.ndarray, ref_xy: np.ndarray, dt_s: float,
                  device: str) -> tuple[np.ndarray, str]:
    """Exact Viterbi decode for any reference count on CUDA or CPU."""
    import torch

    n_q, n_r = sims.shape
    if n_q < 3:
        return sims.argmax(axis=1).astype(np.int32), "argmax"
    if n_r <= kv._STREAM_MIN_REFS:
        return kv._viterbi_decode(sims, ref_xy, float(dt_s)), "viterbi"
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dec_dev = "cuda" if use_cuda else "cpu"
    blk = 2048 if use_cuda else 512
    return (
        kv._viterbi_decode_torch(sims, ref_xy, float(dt_s), device=dec_dev, block_size=blk),
        f"viterbi_tiled_{dec_dev}",
    )


def _score_queries_multiview(
    frames_bgr,
    q_idx: np.ndarray,
    ref_emb,
    device: str,
    *,
    query_mode: str,
    batch_size: int,
    q_cache: dict,
    model_name: str,
    enable_multiview: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute ensemble similarity matrix ``(warp + crops + horizon)`` and raw ``horizon``."""
    q_opts = {"query_cache": q_cache, "model_name": model_name}
    if not enable_multiview or query_mode != "warp":
        sims = kv._query_similarities(
            frames_bgr, q_idx, ref_emb, device, mode=query_mode,
            batch_size=batch_size, **q_opts,
        )
        return sims, None
    sims_w = kv._query_similarities(
        frames_bgr, q_idx, ref_emb, device, mode="warp",
        batch_size=batch_size, **q_opts,
    )
    sims_c = kv._query_similarities(
        frames_bgr, q_idx, ref_emb, device, mode="crops",
        batch_size=batch_size, **q_opts,
    )
    sims_h = kv._query_similarities(
        frames_bgr, q_idx, ref_emb, device, mode="horizon",
        batch_size=batch_size, **q_opts,
    )
    sims_ens = 0.50 * sims_w + 0.50 * sims_c
    return sims_ens, sims_h


def run_metro_dense_vpr(
    frames_bgr,
    timestamps,
    *,
    city: str,
    city_center: tuple[float, float],
    seed_around: tuple[float, float, float] | None = None,
    video_title: str | None = None,
    video_description: str | None = None,
    video_path: Path | None = None,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    ocr_engine: str = "rapidocr",
    data_dir: Path,
    shared_cache_root: Path | None = None,
    metro_radius_m: float = 20000.0,
    metro_cap: int = 24000,
    spatial_dedup_m: float = 25.0,
    corridor_radius_m: float = 2500.0,
    corridor_max_discs: int = 4,
    corridor_disc_cap: int = 2500,
    n_query: int = 80,
    source: str = "mapillary",
    token: str | None = None,
    device: str | None = "cuda",
    model_name: str = "megaloc",
    query_mode: str = "warp",
    query_batch_size: int = 4,
    query_cache: dict | None = None,
    sequence_decode: bool = True,
    query_dt_s: float = 4.0,
    auto_fallback_sources: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict]:
    """Unified metro-scale Pass-1 + multi-hypothesis corridor Pass-2 VPR localizer."""
    import torch
    from .location_prior import resolve_retrieval_regions

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kv._MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    kv._STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    resolved_model = kv._resolve_backbone(model_name, device)
    batch_sz = max(4, int(query_batch_size or 24))
    local_q_cache = query_cache if query_cache is not None else {}

    f0_shape = np.asarray(frames_bgr[0]).shape[:2] if len(frames_bgr) else (0, 0)
    real_video_frames = bool(min(f0_shape) >= 64)

    shared_root = (Path(shared_cache_root)
                   if shared_cache_root is not None
                   else Path(data_dir).parent / "_metro_shared")
    metro_dir = _shared_metro_dir(
        shared_root, source, city_center, metro_radius_m, metro_cap, spatial_dedup_m
    )

    print(
        f"      -> [metro-dense] pass 1: r={metro_radius_m:.0f} m around {city} "
        f"({city_center[0]:.4f}, {city_center[1]:.4f}), cap={metro_cap}, "
        f"dedup={spatial_dedup_m:.0f} m"
    )
    p1_embs, p1_xys = [], []
    region_records = []

    m_emb, m_xy, m_meta = _fetch_and_embed_region(
        source, city_center, metro_radius_m, metro_dir, metro_cap, token,
        device, resolved_model, spatial_dedup_m=spatial_dedup_m,
        batch_size=max(batch_sz, 24), auto_fallback=auto_fallback_sources,
        fallback_min_refs=300,
    )
    m_meta["role"] = "metro_disc"
    region_records.append(m_meta)
    if m_emb is not None and m_xy is not None:
        p1_embs.append(m_emb)
        p1_xys.append(m_xy)

    # Additive seed / title regions: densify named places without clamping.
    extra_targets: list[tuple[str, tuple[float, float], float]] = []
    if seed_around is not None:
        extra_targets.append((
            "coarse_seed",
            (float(seed_around[0]), float(seed_around[1])),
            float(np.clip(seed_around[2], 2500.0, 5000.0)),
        ))
    if video_title or video_description:
        try:
            named = resolve_retrieval_regions(
                city, video_title, video_description,
                center=city_center, radius_m=3500.0, max_regions=6,
                max_km_from_city=60.0,
            )
            for reg in named:
                if reg.get("origin") == "video_named":
                    rc = tuple(map(float, reg["center"]))
                    extra_targets.append((str(reg.get("name", "named")), rc, 3500.0))
        except Exception as exc:
            print(f"      -> [metro-dense] named-region lookup skipped ({exc})")

    city_suffix = ", ".join(p.strip() for p in city.split(",")[1:] if p.strip())
    deduped_targets: list[tuple[str, tuple[float, float], float, int]] = []
    inner_kept = 0
    for label, rc, r_m in extra_targets:
        if any(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) < 1500.0
               for prev in deduped_targets):
            continue
        dist_city = float(geodesic_distance_m(city_center[0], city_center[1], rc[0], rc[1]))
        is_outer = dist_city > 0.60 * float(metro_radius_m)
        if not is_outer:
            if inner_kept >= 3:
                continue
            inner_kept += 1
        eff_r = float(r_m)
        if is_outer and label != "coarse_seed" and not label.startswith("ocr:"):
            # Outer named municipalities (e.g. Mississauga, Gresham, Howwood) span
            # 6-12 km; size the disc to the municipality's OSM polygon extent so
            # drives outside the suburb's town hall are covered.
            try:
                from .text_anchor import city_extent_radius
                q_sub = f"{label}, {city_suffix}" if city_suffix else f"{label}, {city}"
                ext = city_extent_radius(q_sub, Path(data_dir) / "geocode_cache.json")
                if ext is not None:
                    sub_reach = geodesic_distance_m(rc[0], rc[1], ext[0], ext[1]) + float(ext[2])
                    eff_r = float(np.clip(sub_reach, eff_r, 9500.0))
            except Exception:
                pass
        seed_cap = 4500 if eff_r > 5000.0 else (2200 if is_outer else 1800)
        deduped_targets.append((label, rc, eff_r, seed_cap))
        if len(deduped_targets) >= 5:
            break

    for idx_extra, (label, rc, r_m, seed_cap) in enumerate(deduped_targets):
        s_dedup = 20.0 if r_m > 5000.0 else 15.0
        tag = hashlib.sha256(f"{label}:{rc[0]:.4f}:{rc[1]:.4f}:{r_m:.0f}:{seed_cap}:{s_dedup}".encode()).hexdigest()[:12]
        sub_dir = Path(data_dir) / f"{source}_metro_seeds" / f"seed_{tag}"
        print(f"      -> [metro-dense] additive region {idx_extra + 1}/{len(deduped_targets)}: "
              f"{label} ({rc[0]:.4f}, {rc[1]:.4f}) r={r_m:.0f} m cap={seed_cap}")
        s_emb, s_xy, s_meta = _fetch_and_embed_region(
            source, rc, r_m, sub_dir, seed_cap, token, device, resolved_model,
            spatial_dedup_m=s_dedup, batch_size=max(batch_sz, 24),
            auto_fallback=auto_fallback_sources, fallback_min_refs=80,
        )
        s_meta["role"] = f"additive:{label}"
        region_records.append(s_meta)
        if s_emb is not None and s_xy is not None:
            p1_embs.append(s_emb)
            p1_xys.append(s_xy)

    p1_emb, p1_xy = _dedup_pool(p1_embs, p1_xys)
    diagnostics: dict = {
        "mode": "metro_dense",
        "backbone": kv.backbone_info(),
        "metro_radius_m": float(metro_radius_m),
        "metro_cap": int(metro_cap),
        "spatial_dedup_m": float(spatial_dedup_m),
        "pass1_regions": region_records,
        "pass1_n_references": 0 if p1_xy is None else int(len(p1_xy)),
    }
    if p1_emb is None or p1_xy is None or len(p1_xy) < 30:
        diagnostics["status"] = "unavailable"
        diagnostics["reason"] = (
            f"only {0 if p1_xy is None else len(p1_xy)} references across metro pool (need 30)"
        )
        return None, diagnostics

    q_idx = np.linspace(0, len(frames_bgr) - 1, min(int(n_query), len(frames_bgr))).astype(int)
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    q_ts = ts_arr[q_idx] if len(ts_arr) > int(q_idx[-1]) else np.arange(len(q_idx), dtype=np.float64) * float(query_dt_s)

    sims_p1, sims_p1_h = _score_queries_multiview(
        frames_bgr, q_idx, p1_emb, device,
        query_mode=query_mode, batch_size=batch_sz,
        q_cache=local_q_cache, model_name=resolved_model,
        enable_multiview=real_video_frames,
    )
    if sequence_decode:
        path_p1, dec_p1 = _decode_exact(sims_p1, p1_xy, float(query_dt_s), device)
    else:
        path_p1, dec_p1 = sims_p1.argmax(axis=1).astype(np.int32), "argmax"

    p1_track_xy = p1_xy[path_p1].astype(float)
    p1_track_sims = sims_p1[np.arange(len(q_idx)), path_p1].astype(float)
    p1_center = kv._robust_center(p1_track_xy, p1_track_sims)
    p1_med_sim = float(np.median(p1_track_sims)) if len(p1_track_sims) else 0.0

    # Low-confidence open-provider augmentation (Panoramax + KartaView v2).
    low_sim_augment = bool(auto_fallback_sources and source == "mapillary" and p1_med_sim < 0.160)
    if low_sim_augment:
        aug_added = 0
        n_prev_chunks = len(p1_embs)
        for extra_src, extra_cap in (("panoramax", 5000), ("kartaview", 3000)):
            if (m_meta.get("provider_counts") or {}).get(extra_src, 0) > 0:
                continue
            extra_dir = metro_dir / extra_src
            e_emb, e_xy, e_meta = _fetch_and_embed_region(
                extra_src, city_center, metro_radius_m, extra_dir, extra_cap, None,
                device, resolved_model, spatial_dedup_m=spatial_dedup_m,
                batch_size=max(batch_sz, 24), auto_fallback=False,
            )
            e_meta["role"] = f"low_sim_open:{extra_src}"
            region_records.append(e_meta)
            if e_emb is not None and e_xy is not None and len(e_xy):
                p1_embs.append(e_emb)
                p1_xys.append(e_xy)
                aug_added += int(len(e_xy))
        if aug_added > 0:
            aug_emb, aug_xy = _dedup_pool(p1_embs, p1_xys)
            sims_aug, sims_aug_h = _score_queries_multiview(
                frames_bgr, q_idx, aug_emb, device,
                query_mode=query_mode, batch_size=batch_sz,
                q_cache=local_q_cache, model_name=resolved_model,
                enable_multiview=real_video_frames,
            )
            if sequence_decode:
                path_aug, dec_aug = _decode_exact(sims_aug, aug_xy, float(query_dt_s), device)
            else:
                path_aug, dec_aug = sims_aug.argmax(axis=1).astype(np.int32), "argmax"
            aug_track_xy = aug_xy[path_aug].astype(float)
            aug_track_sims = sims_aug[np.arange(len(q_idx)), path_aug].astype(float)
            aug_med_sim = float(np.median(aug_track_sims)) if len(aug_track_sims) else 0.0
            primary_sparse = int((m_meta.get("provider_counts") or {}).get(source, 0)) < 5000
            if primary_sparse or aug_med_sim >= p1_med_sim + 0.005:
                p1_emb, p1_xy = aug_emb, aug_xy
                sims_p1, sims_p1_h, path_p1, dec_p1 = sims_aug, sims_aug_h, path_aug, dec_aug
                p1_track_xy, p1_track_sims = aug_track_xy, aug_track_sims
                p1_center = kv._robust_center(p1_track_xy, p1_track_sims)
                p1_med_sim = aug_med_sim
                print(f"      -> [metro-dense] accepted open-provider augmentation "
                      f"(+{aug_added} refs, sim {p1_med_sim:.3f}, pool={len(p1_xy)})")
            else:
                del p1_embs[n_prev_chunks:]
                del p1_xys[n_prev_chunks:]
                p1_emb, p1_xy = _dedup_pool(p1_embs, p1_xys)

    diagnostics["pass1"] = {
        "decoder": dec_p1,
        "n_references": int(len(p1_xy)),
        "n_queries": int(len(q_idx)),
        "center": [float(p1_center[0]), float(p1_center[1])],
        "median_sim": round(p1_med_sim, 4),
    }

    eff_corr_r = (
        max(float(corridor_radius_m), 3000.0)
        if real_video_frames and float(metro_radius_m) >= 15000.0
        else float(corridor_radius_m)
    )
    eff_corr_cap = (
        max(int(corridor_disc_cap), 3200)
        if real_video_frames and float(metro_radius_m) >= 15000.0
        else int(corridor_disc_cap)
    )
    eff_max_discs = (
        max(int(corridor_max_discs), 5)
        if real_video_frames and float(metro_radius_m) >= 15000.0
        else int(corridor_max_discs)
    )
    corridor_fb_min = (eff_corr_cap + 1) if low_sim_augment else 50

    def evaluate_corridor(
        hyp_name: str,
        init_centres: list[tuple[float, float]],
        *,
        dedup_m: float = 10.0,
        disc_r: float = eff_corr_r,
        disc_cap: int = eff_corr_cap,
        baseline_med: float = 0.0,
    ):
        c_embs, c_xys = [], []
        used_centres = list(init_centres)
        records = []
        if used_centres and p1_emb is not None:
            near_mask = np.zeros(len(p1_xy), dtype=bool)
            keep_r = float(disc_r) + 1000.0
            for cc in used_centres:
                near_mask |= geodesic_distance_m(cc[0], cc[1], p1_xy[:, 0], p1_xy[:, 1]) <= keep_r
            if near_mask.any():
                idx_near = torch.tensor(np.flatnonzero(near_mask), dtype=torch.long)
                c_embs.append(p1_emb.index_select(0, idx_near))
                c_xys.append(p1_xy[near_mask])

        def fetch_discs(new_centres: list[tuple[float, float]], start_idx: int):
            fb_min = (
                (disc_cap + 1)
                if (start_idx > 0 and auto_fallback_sources and source == "mapillary")
                else corridor_fb_min
            )
            for off_i, cc in enumerate(new_centres):
                c_tag = hashlib.sha256(
                    f"{source}:{cc[0]:.4f}:{cc[1]:.4f}:{disc_r:.0f}:{disc_cap}:{dedup_m}".encode()
                ).hexdigest()[:12]
                c_dir = shared_root / f"corridor_{source}_{c_tag}"
                ce, cxy, cmeta = _fetch_and_embed_region(
                    source, cc, disc_r, c_dir, disc_cap, token,
                    device, resolved_model, spatial_dedup_m=dedup_m,
                    batch_size=max(batch_sz, 24), auto_fallback=auto_fallback_sources,
                    fallback_min_refs=fb_min,
                )
                cmeta["disc_index"] = start_idx + off_i
                cmeta["hypothesis"] = hyp_name
                records.append(cmeta)
                if ce is not None and cxy is not None:
                    c_embs.append(ce)
                    c_xys.append(cxy)

        fetch_discs(used_centres, 0)
        pool_emb, pool_xy = _dedup_pool(c_embs, c_xys)
        if pool_emb is None or pool_xy is None or len(pool_xy) < 30:
            return None

        def decode_pool(pe, pxy):
            s_mat, s_mat_h = _score_queries_multiview(
                frames_bgr, q_idx, pe, device,
                query_mode=query_mode, batch_size=batch_sz,
                q_cache=local_q_cache, model_name=resolved_model,
                enable_multiview=real_video_frames,
            )
            if sequence_decode:
                pth, dec = _decode_exact(s_mat, pxy, float(query_dt_s), device)
            else:
                pth, dec = s_mat.argmax(axis=1).astype(np.int32), "argmax"
            tr_xy = pxy[pth].astype(float)
            tr_s = s_mat[np.arange(len(q_idx)), pth].astype(float)
            # On dark/night corridors where full-frame warp+crops lacks landmark lock (< 0.215)
            # because pitch-black sky and hood reflections dominate cosine, check sky/hood-stripped
            # horizon similarity and adopt the horizon blend when it achieves much stronger lock.
            if s_mat_h is not None and len(tr_s) >= 8 and float(np.max(tr_s)) < 0.215:
                if sequence_decode:
                    pth_h, _ = _decode_exact(s_mat_h, pxy, float(query_dt_s), device)
                else:
                    pth_h = s_mat_h.argmax(axis=1).astype(np.int32)
                tr_sh = s_mat_h[np.arange(len(q_idx)), pth_h].astype(float)
                if (
                    float(np.max(tr_sh)) >= float(np.max(tr_s)) + 0.035
                    and float(np.median(tr_sh)) >= float(np.median(tr_s)) - 0.005
                ):
                    s_blend = 0.50 * s_mat + 0.50 * s_mat_h
                    if sequence_decode:
                        pth, dec = _decode_exact(s_blend, pxy, float(query_dt_s), device)
                    else:
                        pth, dec = s_blend.argmax(axis=1).astype(np.int32), "argmax"
                    tr_xy = pxy[pth].astype(float)
                    tr_s = s_blend[np.arange(len(q_idx)), pth].astype(float)
                    s_mat = s_blend
            return tr_xy, tr_s, dec, s_mat

        tr_xy, tr_s, dec_name, s_mat = decode_pool(pool_emb, pool_xy)
        med_s = float(np.median(tr_s)) if len(tr_s) else 0.0

        max_s = float(np.max(tr_s)) if len(tr_s) else 0.0

        # Bidirectional corridor frontier extension (up to 3 rounds). Skip extending
        # clearly uncompetitive clue corridors so distractors don't fetch extra discs.
        allow_frontier = (
            not hyp_name.startswith("clue-corridor:")
            or (
                float(disc_r) <= 4500.0
                and (
                    (baseline_med < 0.132 and med_s >= baseline_med + 0.004 and max_s >= 0.20)
                    or med_s >= baseline_med - 0.005
                )
            )
        )
        if real_video_frames and allow_frontier:
            for _round in range(3):
                if len(used_centres) >= 10:
                    break
                frontiers = _plan_frontier_discs(tr_xy, used_centres, disc_r, tr_s)
                if not frontiers:
                    break
                prev_idx = len(records)
                used_centres.extend(frontiers)
                fetch_discs(frontiers, prev_idx)
                ext_emb, ext_xy = _dedup_pool(c_embs, c_xys)
                if ext_emb is None or len(ext_xy) <= len(pool_xy):
                    break
                ext_tr_xy, ext_tr_s, ext_dec, ext_s_mat = decode_pool(ext_emb, ext_xy)
                ext_med = float(np.median(ext_tr_s)) if len(ext_tr_s) else 0.0
                if ext_med >= med_s - 0.015:
                    pool_emb, pool_xy = ext_emb, ext_xy
                    tr_xy, tr_s, dec_name, s_mat = ext_tr_xy, ext_tr_s, ext_dec, ext_s_mat
                    med_s = ext_med

        cen = kv._robust_center(tr_xy, tr_s)
        return {
            "name": hyp_name,
            "track_xy": tr_xy,
            "track_sims": tr_s,
            "center": cen,
            "med_sim": med_s,
            "p90_sim": float(np.percentile(tr_s, 90)) if len(tr_s) else 0.0,
            "max_sim": float(np.max(tr_s)) if len(tr_s) else 0.0,
            "span_m": _track_span_m(tr_xy),
            "decoder": dec_name,
            "n_refs": int(len(pool_xy)),
            "centres": used_centres,
            "records": records,
            "pool_xy": pool_xy,
            "sims_mat": s_mat,
        }

    # Hypothesis 0: Standard multi-disc Pass-2 corridor along Pass-1 Viterbi track.
    corridor_centres = plan_corridor_discs(
        p1_track_xy, p1_track_sims,
        radius_m=eff_corr_r,
        max_discs=eff_max_discs,
    )
    print(
        f"      -> [metro-dense] pass 2: {len(corridor_centres)} corridor disc(s) "
        f"(r={eff_corr_r:.0f} m, cap={eff_corr_cap}/disc) along pass-1 track"
    )
    h0 = evaluate_corridor("pass-2-corridor", corridor_centres, dedup_m=8.0)

    # Build alternative Pass-2 hypotheses when Pass-1/H0 is not already strongly locked.
    alt_hyps: list[dict] = []
    h0_med = h0["med_sim"] if h0 is not None else p1_med_sim
    h0_cen = h0["center"] if h0 is not None else p1_center

    if real_video_frames and sims_p1_h is not None and h0_med < 0.215:
        sm_hyp = _semimarkov_horizon_hypothesis(sims_p1_h, p1_xy, q_ts)
        if sm_hyp is not None:
            _, sm_cen, sm_pts = sm_hyp
            if geodesic_distance_m(sm_cen[0], sm_cen[1], h0_cen[0], h0_cen[1]) >= 2800.0:
                sm_discs = plan_corridor_discs(
                    sm_pts, np.ones(len(sm_pts)), radius_m=eff_corr_r, max_discs=3
                )
                print(
                    f"      -> [metro-dense] evaluating Semi-Markov horizon hypothesis "
                    f"({sm_cen[0]:.4f}, {sm_cen[1]:.4f}) with {len(sm_discs)} disc(s)"
                )
                h_sm = evaluate_corridor("semimarkov-horizon-corridor", sm_discs, dedup_m=10.0)
                if h_sm is not None:
                    alt_hyps.append(h_sm)

    if real_video_frames and h0_med < 0.195:
        burst_hyp = _burst_corridor_hypothesis(sims_p1, p1_xy)
        if burst_hyp is not None:
            _, b_cen, b_pts = burst_hyp
            checked_b = [h0_cen] + [h["center"] for h in alt_hyps]
            if all(geodesic_distance_m(b_cen[0], b_cen[1], c[0], c[1]) >= 2500.0 for c in checked_b):
                b_discs = plan_corridor_discs(
                    b_pts, np.ones(len(b_pts)), radius_m=eff_corr_r, max_discs=2
                )
                print(
                    f"      -> [metro-dense] evaluating sub-segment burst hypothesis "
                    f"({b_cen[0]:.4f}, {b_cen[1]:.4f}) with {len(b_discs)} disc(s)"
                )
                h_br = evaluate_corridor("burst-corridor", b_discs, dedup_m=8.0)
                if h_br is not None:
                    h_br["is_burst"] = True
                    alt_hyps.append(h_br)

    if real_video_frames and h0_med < 0.205:
        clue_targets = [(lbl, rc, r_m) for lbl, rc, r_m, _ in deduped_targets[:3]]
        if video_path is not None:
            ocr_lazy = _extract_ocr_corridor_regions(
                city, city_center, video_path, Path(data_dir),
                vo_start_sec=vo_start_sec, vo_end_sec=vo_end_sec,
                ocr_engine=ocr_engine, max_regions=3,
                suburb_targets=clue_targets,
            )
            for lbl, rc, r_m in ocr_lazy:
                if not any(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) < 1500.0
                           for prev in clue_targets):
                    clue_targets.append((lbl, rc, r_m))
        for label, rc, r_m in clue_targets[:4]:
            checked_cens = [h0_cen] + [h["center"] for h in alt_hyps]
            if any(geodesic_distance_m(rc[0], rc[1], c[0], c[1]) < 2800.0 for c in checked_cens):
                continue
            print(
                f"      -> [metro-dense] evaluating corroborated clue corridor "
                f"'{label}' ({rc[0]:.4f}, {rc[1]:.4f})"
            )
            c_dedup = 8.0 if float(r_m) <= 3500.0 else 12.0
            h_cl = evaluate_corridor(
                f"clue-corridor:{label}",
                [(round(rc[0] / 0.0001) * 0.0001, round(rc[1] / 0.0001) * 0.0001)],
                dedup_m=c_dedup,
                disc_r=max(eff_corr_r, float(r_m)),
                baseline_med=h0_med,
            )
            if h_cl is not None:
                h_cl["is_clue"] = True
                alt_hyps.append(h_cl)

    # Retain local Pass-1 references near seed_around before freeing p1_emb.
    seed_local_pair = None
    if seed_around is not None:
        s_lat, s_lon, s_rad = float(seed_around[0]), float(seed_around[1]), float(seed_around[2])
        s_mask = geodesic_distance_m(s_lat, s_lon, p1_xy[:, 0], p1_xy[:, 1]) <= max(s_rad, 3500.0) + 1000.0
        if s_mask.any():
            idx_s = torch.tensor(np.flatnonzero(s_mask), dtype=torch.long)
            seed_local_pair = (p1_emb.index_select(0, idx_s), p1_xy[s_mask])

    del p1_emb

    if h0 is None and not alt_hyps:
        diagnostics["status"] = "ok"
        diagnostics["kept"] = "pass-1 (corridor unavailable)"
        diagnostics["corridor_discs"] = []
        return (q_idx, p1_track_xy, p1_track_sims), diagnostics

    chosen = h0 if h0 is not None else alt_hyps[0]
    for alt in alt_hyps:
        if chosen is None:
            chosen = alt
            continue
        # 1) Clear median visual cosine improvement wins unconditionally.
        if alt["med_sim"] >= chosen["med_sim"] + 0.012:
            chosen = alt
            continue
        # 1b) Corroborated clue beats an uncorroborated alt hypothesis when it clearly
        #     exceeds baseline H0 (+0.010), exceeds chosen median, and reaches landmark lock (>= 0.225).
        if (chosen is not h0
                and not chosen.get("is_clue")
                and alt.get("is_clue")
                and alt["med_sim"] >= h0_med + 0.010
                and alt["med_sim"] > chosen["med_sim"]
                and alt["max_sim"] >= 0.225):
            chosen = alt
            continue
        # 2) Noise-floor baseline (< 0.132): accept corroborated clue or visual corridor
        #    that beats baseline median and reaches genuine landmark lock (>= 0.225).
        if (chosen["med_sim"] < 0.132
                and alt["med_sim"] >= chosen["med_sim"] + 0.008
                and alt["max_sim"] >= 0.225):
            chosen = alt
            continue
        # 3) Below the reliability threshold (< 0.165), accept non-clue visual hypotheses
        #    (Semi-Markov horizon or sub-segment burst) with stronger peak/tail lock,
        #    never a lower-similarity single-word directional sign clue.
        if chosen["med_sim"] < 0.165 and not alt.get("is_clue"):
            if (alt.get("is_burst")
                    and alt["max_sim"] >= chosen["max_sim"] + 0.055
                    and alt["med_sim"] >= chosen["med_sim"] - 0.015):
                chosen = alt
            elif (alt["med_sim"] >= chosen["med_sim"] - 0.008
                  and (alt["p90_sim"] >= chosen["p90_sim"] + 0.004
                       or alt["max_sim"] >= chosen["max_sim"] + 0.025
                       or (chosen["span_m"] < 450.0 and alt["span_m"] >= 800.0))):
                chosen = alt

    p2_track_xy = chosen["track_xy"]
    p2_track_sims = chosen["track_sims"]
    p2_center = chosen["center"]
    p2_med_sim = chosen["med_sim"]
    dec_p2 = chosen["decoder"]
    corridor_records = list(h0["records"] if h0 is not None else [])
    if chosen is not h0:
        corridor_records.extend(chosen["records"])

    keep_p2 = p2_med_sim >= p1_med_sim - 0.02 or bool(chosen.get("is_clue")) or bool(chosen.get("is_burst"))
    kept_label = chosen["name"] if keep_p2 else "pass-1 (corridor sim lower)"
    final_xy = p2_track_xy if keep_p2 else p1_track_xy
    final_sims = p2_track_sims if keep_p2 else p1_track_sims
    final_center = p2_center if keep_p2 else p1_center
    final_med_sim = p2_med_sim if keep_p2 else p1_med_sim

    # Step 3: Corroborated-seed recovery on low-cosine (e.g. night) drives,
    # upgraded with frontier extension for long commuter night routes (e.g. Melbourne).
    if seed_around is not None and final_med_sim < 0.155:
        s_lat, s_lon, s_rad = float(seed_around[0]), float(seed_around[1]), float(seed_around[2])
        drift_m = float(geodesic_distance_m(final_center[0], final_center[1], s_lat, s_lon))
        if drift_m > 2500.0:
            r_seed_dense = float(np.clip(s_rad, 3500.0, 6000.0))
            s_tag = hashlib.sha256(
                f"{source}:night_seed:{s_lat:.4f}:{s_lon:.4f}:{r_seed_dense:.0f}:6000:10.0".encode()
            ).hexdigest()[:12]
            s_dir = Path(data_dir) / f"{source}_metro_seeds" / f"dense_seed_{s_tag}"
            se, sxy, _ = _fetch_and_embed_region(
                source, (s_lat, s_lon), r_seed_dense, s_dir, 6000, token,
                device, resolved_model, spatial_dedup_m=10.0,
                batch_size=max(batch_sz, 24), auto_fallback=auto_fallback_sources,
                fallback_min_refs=200,
            )
            seed_embs, seed_xys = [], []
            if seed_local_pair is not None:
                seed_embs.append(seed_local_pair[0])
                seed_xys.append(seed_local_pair[1])
            if se is not None and sxy is not None:
                seed_embs.append(se)
                seed_xys.append(sxy)
            seed_centres = [(s_lat, s_lon)]
            seed_pool_emb, seed_pool_xy = _dedup_pool(seed_embs, seed_xys)
            seed_sims_h_saved = None
            if seed_pool_emb is not None and seed_pool_xy is not None and len(seed_pool_xy) >= 30:
                sims_seed, sims_seed_h = _score_queries_multiview(
                    frames_bgr, q_idx, seed_pool_emb, device,
                    query_mode=query_mode, batch_size=batch_sz,
                    q_cache=local_q_cache, model_name=resolved_model,
                    enable_multiview=real_video_frames,
                )
                seed_sims_h_saved = sims_seed_h
                if sequence_decode:
                    path_seed, dec_seed = _decode_exact(sims_seed, seed_pool_xy, float(query_dt_s), device)
                else:
                    path_seed, dec_seed = sims_seed.argmax(axis=1).astype(np.int32), "argmax"
                s_track_xy = seed_pool_xy[path_seed].astype(float)
                s_track_sims = sims_seed[np.arange(len(q_idx)), path_seed].astype(float)
                cur_s_med = float(np.median(s_track_sims)) if len(s_track_sims) else 0.0

                # Frontier extension on night seed corridor: accept only non-degrading discs.
                if real_video_frames:
                    for _sr in range(3):
                        s_frontiers = _plan_frontier_discs(s_track_xy, seed_centres, r_seed_dense, s_track_sims)
                        if not s_frontiers:
                            break
                        prev_n_chunks = len(seed_embs)
                        prev_n_cens = len(seed_centres)
                        for sfc in s_frontiers:
                            seed_centres.append(sfc)
                            sf_tag = hashlib.sha256(
                                f"{source}:night_ext:{sfc[0]:.4f}:{sfc[1]:.4f}:{r_seed_dense:.0f}:4000:12.0".encode()
                            ).hexdigest()[:12]
                            sf_dir = Path(data_dir) / f"{source}_metro_seeds" / f"dense_ext_{sf_tag}"
                            sfe, sfxy, _ = _fetch_and_embed_region(
                                source, sfc, r_seed_dense, sf_dir, 4000, token,
                                device, resolved_model, spatial_dedup_m=12.0,
                                batch_size=max(batch_sz, 24), auto_fallback=auto_fallback_sources,
                                fallback_min_refs=150,
                            )
                            if sfe is not None and sfxy is not None:
                                seed_embs.append(sfe)
                                seed_xys.append(sfxy)
                        ext_pool_emb, ext_pool_xy = _dedup_pool(seed_embs, seed_xys)
                        ext_sims, ext_sims_h = _score_queries_multiview(
                            frames_bgr, q_idx, ext_pool_emb, device,
                            query_mode=query_mode, batch_size=batch_sz,
                            q_cache=local_q_cache, model_name=resolved_model,
                            enable_multiview=real_video_frames,
                        )
                        if sequence_decode:
                            ext_path, ext_dec = _decode_exact(ext_sims, ext_pool_xy, float(query_dt_s), device)
                        else:
                            ext_path, ext_dec = ext_sims.argmax(axis=1).astype(np.int32), "argmax"
                        ext_tr_sims = ext_sims[np.arange(len(q_idx)), ext_path].astype(float)
                        ext_med = float(np.median(ext_tr_sims)) if len(ext_tr_sims) else 0.0
                        if ext_med >= cur_s_med:
                            seed_pool_emb, seed_pool_xy = ext_pool_emb, ext_pool_xy
                            sims_seed, seed_sims_h_saved = ext_sims, ext_sims_h
                            path_seed, dec_seed = ext_path, ext_dec
                            s_track_xy = ext_pool_xy[ext_path].astype(float)
                            s_track_sims = ext_tr_sims
                            cur_s_med = ext_med
                        else:
                            del seed_embs[prev_n_chunks:]
                            del seed_xys[prev_n_chunks:]
                            del seed_centres[prev_n_cens:]
                            break

                s_med_sim = float(np.median(s_track_sims)) if len(s_track_sims) else 0.0
                s_center = kv._robust_center(s_track_xy, s_track_sims)
                accepted_seed = s_med_sim >= final_med_sim - 0.025
                diagnostics["seed_recovery"] = {
                    "triggered": True,
                    "drift_m": round(drift_m, 1),
                    "seed_radius_m": r_seed_dense,
                    "n_seed_discs": len(seed_centres),
                    "n_references": int(len(seed_pool_xy)),
                    "decoder": dec_seed,
                    "seed_median_sim": round(s_med_sim, 4),
                    "global_median_sim": round(final_med_sim, 4),
                    "accepted": accepted_seed,
                }
                if accepted_seed:
                    final_xy, final_sims = s_track_xy, s_track_sims
                    p2_center, p2_med_sim = s_center, s_med_sim
                    final_med_sim = s_med_sim
                    kept_label = "seed-corridor (low-cosine recovery)"
                    print(
                        f"      -> [metro-dense] low-cosine ({final_med_sim:.3f}) drifted "
                        f"{drift_m:.0f} m from corroborated seed; recovered seed-corridor "
                        f"(sim {s_med_sim:.3f}, refs={len(seed_pool_xy)}, discs={len(seed_centres)})"
                    )
                    # Step 3b: On ultra-low-cosine night highway drives (< 0.138, p85 < 0.195),
                    # refine with timestamped highway signs + OSRM spine + VO alignment.
                    if (real_video_frames
                            and video_path is not None
                            and s_med_sim < 0.138
                            and float(np.percentile(s_track_sims, 85)) < 0.195):
                        try:
                            hw_spine = _localize_timestamped_highway_spine(
                                Path(video_path),
                                city_center,
                                Path(data_dir),
                                len(q_idx),
                                seed_around=seed_around,
                                ref_xy=seed_pool_xy,
                                sims_h=seed_sims_h_saved,
                                vo_start_sec=vo_start_sec,
                                vo_end_sec=vo_end_sec,
                                ocr_engine=ocr_engine,
                            )
                            if hw_spine is not None:
                                sp_ll, sp_info = hw_spine
                                final_xy = sp_ll
                                p2_center = kv._robust_center(final_xy, final_sims)
                                kept_label = f"{kept_label}+highway-sign-vo-spine"
                                diagnostics["highway_sign_spine"] = sp_info
                                print(
                                    f"      -> [metro-dense] refined night seed along highway spine "
                                    f"'{sp_info['signs']}' (kendall={sp_info['kendall_procrustes']:.3f}, "
                                    f"len={sp_info['spine_length_m']:.0f} m)"
                                )
                        except Exception as exc:
                            print(f"      -> [metro-dense] highway-spine refinement skipped ({exc})")

    # Step 4a: Timestamped co-occurring street-suffix + POI anchor + bidirectional VO/OSM walk
    # when Pass-2 median cosine remains weak (< 0.165, e.g. suburban arterial with sparse refs).
    coanchor_applied = False
    if (real_video_frames
            and video_path is not None
            and final_med_sim < 0.165
            and not kept_label.startswith("clue-corridor:")
            and not kept_label.endswith("+highway-sign-vo-spine")):
        try:
            co_res = _localize_timestamped_cooccurring_poi_street(
                frames_bgr,
                q_idx,
                Path(video_path),
                city,
                city_center,
                Path(data_dir),
                shared_root,
                source=source,
                token=token,
                device=device,
                model_name=resolved_model,
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
                ocr_engine=ocr_engine,
            )
            if co_res is not None:
                co_ll, co_info = co_res
                final_xy = co_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                kept_label = f"{kept_label}+timestamped-poi-street-vo"
                diagnostics["timestamped_poi_street_vo"] = co_info
                coanchor_applied = True
                print(
                    f"      -> [metro-dense] localized via timestamped '{co_info['poi']}' + "
                    f"'{co_info['street']}' @ {co_info['t_sec']:.0f}s (ndp={co_info['norm_dp']:.3f}, "
                    f"len={co_info['walk_length_m']:.0f} m)"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] timestamped POI+street VO skipped ({exc})")

    # Step 4: Partial-coverage OSM road-graph + VO completion when Pass 2 landed
    # on a partially unmapped arterial (0.132 <= med_sim < 0.165, max_sim >= 0.198,
    # and Pass-2 spatial span is truncated relative to the expected drive length).
    from .stages.length_prior import _auto_estimated_length_m

    est_clip_dur_s = max(
        30.0,
        float(vo_end_sec - float(vo_start_sec or 0.0))
        if vo_end_sec is not None
        else float(q_ts[-1] - q_ts[0]) if len(q_ts) >= 2 else 120.0,
    )
    est_clip_len_m = _auto_estimated_length_m(est_clip_dur_s)
    if (real_video_frames
            and not coanchor_applied
            and video_path is not None
            and kept_label in ("pass-2-corridor", "semimarkov-horizon-corridor", "burst-corridor")
            and 0.132 <= chosen["med_sim"] < 0.165
            and chosen["max_sim"] >= 0.198
            and len(chosen["centres"]) <= 2
            and chosen["span_m"] < 0.48 * est_clip_len_m):
        try:
            osm_comp = _complete_partial_corridor_with_osm_vo(
                Path(video_path),
                city,
                chosen["center"],
                chosen["pool_xy"],
                chosen["sims_mat"],
                len(q_idx),
                Path(data_dir),
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
            )
            if osm_comp is not None:
                comp_ll, comp_info = osm_comp
                final_xy = comp_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                kept_label = f"{kept_label}+osm-vo-completion"
                diagnostics["osm_vo_completion"] = comp_info
                print(
                    f"      -> [metro-dense] completed partial-coverage corridor on OSM graph "
                    f"(ndp={comp_info['norm_dp']:.3f}, bcorr={comp_info['bearing_corr']:.3f}, "
                    f"len={comp_info['walk_length_m']:.0f} m)"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] OSM+VO completion skipped ({exc})")

    # Step 5: Clamp noise-floor head/tail excursions on visually locked corridors.
    if real_video_frames:
        final_xy, final_sims, clamp_info = _clamp_boundary_noise_excursions(final_xy, final_sims)
        if clamp_info is not None:
            diagnostics["boundary_clamp"] = clamp_info
            p2_center = kv._robust_center(final_xy, final_sims)

    # Step 5b: VO-Procrustes OSM driving bridge when an outer head/tail has zero street-view
    # coverage and aligns with a corroborated title/description place upstream/downstream.
    named_only = [(lbl, rc) for lbl, rc, _ in extra_targets if lbl != "coarse_seed"]
    if real_video_frames and named_only and video_path is not None:
        try:
            bridged = _bridge_unmapped_named_endpoint(
                final_xy,
                final_sims,
                named_only,
                Path(video_path),
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
            )
            if bridged is not None:
                b_ll, b_info = bridged
                final_xy = b_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                kept_label = f"{kept_label}+named-endpoint-bridge"
                diagnostics["named_endpoint_bridge"] = b_info
                print(
                    f"      -> [metro-dense] bridged unmapped {b_info['mode']} to "
                    f"'{b_info['place']}' ({b_info['bridge_length_m']:.0f} m, "
                    f"kendall={b_info['kendall_procrustes']:.3f})"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] named-endpoint bridge skipped ({exc})")

    diagnostics.update(
        status="ok",
        kept=kept_label,
        corridor_discs=corridor_records,
        pass2={
            "decoder": dec_p2,
            "n_references": int(chosen["n_refs"]),
            "n_corridor_discs": int(len(chosen["centres"])),
            "center": [float(p2_center[0]), float(p2_center[1])],
            "median_sim": round(p2_med_sim, 4),
        },
    )
    print(
        f"      -> [metro-dense] kept {kept_label} "
        f"(sim p1 {p1_med_sim:.3f} / p2 {p2_med_sim:.3f}, "
        f"p2 refs={chosen['n_refs']}, discs={len(chosen['centres'])})"
    )
    return (q_idx, final_xy, final_sims), diagnostics
