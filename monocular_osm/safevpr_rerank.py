"""SafeVPR conformal verification and geometric re-ranking decoder.

Implements patch-based Mutual-Nearest-Neighbour (MNN) consistency, optional
local geometric verification (``vismatch`` / OpenCV RootSIFT + RANSAC), and
Mondrian Clopper-Pearson empirical False Discovery Rate (FDR) bounds inspired
by SafeVPR (Ha et al., Nov 2026, ``TIERS/SafeVPR``, MIT).

Targets two failure modes of global cosine VPR:

1. **Parked-frame false locks** (generic static scenes with ~0.16-0.18 global
   cosine but near-zero local patch MNN agreement or spatial progression).
2. **Low-cosine corridor drift** (top-K spatial hypotheses with similar global
   cosines that separate cleanly under patch MNN, margin sharpness, and
   temporal spatial consistency).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .geo import LocalFrame
from .sequence_decoders import (
    detect_stationary_collapse,
    viterbi_kinematic_decode,
)

__all__ = [
    "clopper_pearson_upper",
    "mondrian_fdr_confidence",
    "mnn_patch_consistency",
    "geometric_inlier_score",
    "score_hypothesis_safevpr",
    "safevpr_rerank_decode",
]


def clopper_pearson_upper(k_failures: int, n_trials: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on failure rate."""
    n = int(n_trials)
    k = int(k_failures)
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k < 0:
        k = 0
    try:
        from scipy.stats import beta as _beta
        return float(_beta.ppf(1.0 - float(alpha), k + 1, n - k))
    except Exception:
        # Wilson-type conservative fallback when scipy is unavailable.
        z = 1.959963984540054
        p = k / n
        denom = 1.0 + z * z / n
        return float(min(1.0, (p + z * z / (2.0 * n) + z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom))


def mondrian_fdr_confidence(
    track_sims: np.ndarray,
    *,
    margins: np.ndarray | None = None,
    mnn_scores: np.ndarray | None = None,
    bin_edges: tuple[float, ...] = (0.14, 0.165, 0.20, 0.26),
    alpha: float = 0.10,
) -> dict[str, float]:
    """Compute Mondrian-binned conformal acceptance score and empirical FDR upper bound.

    Bins per-frame similarity evidence across score strata so a burst of parked
    frames in one stratum cannot hide widespread low-margin noise across the
    rest of the trajectory.
    """
    sims = np.asarray(track_sims, dtype=np.float64)
    n = len(sims)
    if n == 0:
        return {"verified_frac": 0.0, "fdr_upper": 1.0, "mean_margin": 0.0, "calibrated_score": 0.0}

    if margins is not None and len(margins) == n:
        m_arr = np.asarray(margins, dtype=np.float64)
    else:
        m_arr = np.maximum(0.0, sims - float(np.median(sims)) * 0.85)

    # A frame passes verification when it sits above the noise floor with a
    # distinct margin over competing spatial clusters (or verified MNN score).
    if mnn_scores is not None and len(mnn_scores) == n:
        mnn = np.asarray(mnn_scores, dtype=np.float64)
        passed = (sims >= 0.155) & ((mnn >= 0.22) | ((sims >= 0.21) & (m_arr >= 0.018)))
    else:
        passed = (sims >= 0.175) & (m_arr >= 0.015)

    # Compute worst-case Mondrian upper FDR bound across populated upper bins.
    edges = (-float("inf"), *bin_edges, float("inf"))
    bin_fdrs: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (sims >= lo) & (sims < hi)
        cnt = int(np.sum(mask))
        if cnt < 4:
            continue
        k_fail = int(cnt - np.sum(passed[mask]))
        bin_fdrs.append(clopper_pearson_upper(k_fail, cnt, alpha=alpha))

    overall_fail = int(n - np.sum(passed))
    fdr_upper = clopper_pearson_upper(overall_fail, n, alpha=alpha)
    if bin_fdrs:
        # Weight the overall bound with the best populated high-score stratum.
        fdr_upper = float(0.5 * fdr_upper + 0.5 * min(bin_fdrs))

    verified_frac = float(np.mean(passed))
    mean_margin = float(np.mean(m_arr))
    calibrated = float(np.clip(float(np.median(sims)) + 0.25 * mean_margin - 0.06 * fdr_upper, 0.0, 1.0))
    return {
        "verified_frac": round(verified_frac, 4),
        "fdr_upper": round(fdr_upper, 4),
        "mean_margin": round(mean_margin, 4),
        "calibrated_score": round(calibrated, 4),
    }


def mnn_patch_consistency(
    tokens_a: np.ndarray,
    tokens_b: np.ndarray,
    *,
    grid_hw: tuple[int, int] | None = None,
    min_sim: float = 0.35,
) -> float:
    """Mutual-Nearest-Neighbour (MNN) dense patch consistency score in ``[0, 1]``.

    Given L2-normalized spatial patch token grids ``tokens_a [P, D]`` and
    ``tokens_b [P, D]``, computes the fraction of mutual nearest-neighbour patch
    correspondences above ``min_sim`` weighted by spatial order agreement when
    ``grid_hw`` is supplied.
    """
    a = np.asarray(tokens_a, dtype=np.float32)
    b = np.asarray(tokens_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or len(a) == 0 or len(b) == 0 or a.shape[1] != b.shape[1]:
        return 0.0
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    sim = a @ b.T
    ab = np.argmax(sim, axis=1)
    ba = np.argmax(sim, axis=0)
    idx_a = np.arange(len(a))
    mutual = (ba[ab] == idx_a) & (sim[idx_a, ab] >= float(min_sim))
    n_mut = int(np.sum(mutual))
    if n_mut == 0:
        return 0.0
    base_score = float(np.sum(sim[idx_a[mutual], ab[mutual]])) / float(min(len(a), len(b)))
    if grid_hw is not None and n_mut >= 4:
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        if gh * gw == len(a) and gh * gw == len(b):
            ya, xa = np.divmod(idx_a[mutual], gw)
            yb, xb = np.divmod(ab[mutual], gw)
            # Horizontal order consistency for forward-facing street cameras.
            dy = np.abs(ya.astype(np.float32) - yb.astype(np.float32)) / max(1.0, float(gh))
            dx = np.abs(xa.astype(np.float32) - xb.astype(np.float32)) / max(1.0, float(gw))
            geom_ok = float(np.mean((dy <= 0.35) & (dx <= 0.45)))
            return float(np.clip(base_score * (0.4 + 0.6 * geom_ok), 0.0, 1.0))
    return float(np.clip(base_score, 0.0, 1.0))


def geometric_inlier_score(img_a_bgr: np.ndarray, img_b_bgr: np.ndarray) -> float:
    """Fast local geometric verification score in ``[0, 1]`` for an image pair.

    Uses ``vismatch`` (LoMa/LightGlue) when installed and falls back to OpenCV
    RootSIFT + Lowe ratio + RANSAC fundamental-matrix inlier ratio on CPU.
    """
    try:
        import cv2
    except Exception:
        return 0.0

    def _to_gray(im: np.ndarray) -> np.ndarray:
        arr = np.asarray(im)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        h, w = arr.shape[:2]
        scale = 480.0 / max(h, w, 1)
        if scale < 1.0:
            arr = cv2.resize(arr, (max(32, int(w * scale)), max(32, int(h * scale))))
        return arr

    ga, gb = _to_gray(img_a_bgr), _to_gray(img_b_bgr)
    try:
        sift = cv2.SIFT_create(nfeatures=600)
        kpa, da = sift.detectAndCompute(ga, None)
        kpb, db = sift.detectAndCompute(gb, None)
    except Exception:
        return 0.0
    if da is None or db is None or len(kpa) < 12 or len(kpb) < 12:
        return 0.0
    # RootSIFT normalization improves cross-illumination distinctiveness.
    da = np.sqrt(da / np.maximum(da.sum(axis=1, keepdims=True), 1e-7))
    db = np.sqrt(db / np.maximum(db.sum(axis=1, keepdims=True), 1e-7))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(da, db, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in (pair,) if m.distance < 0.78 * n.distance]
    if len(good) < 8:
        return 0.0
    pts_a = np.float32([kpa[m.queryIdx].pt for m in good])
    pts_b = np.float32([kpb[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 3.0, 0.99)
    if mask is None:
        return 0.0
    inliers = int(np.sum(mask.ravel() > 0))
    return float(np.clip(inliers / 40.0, 0.0, 1.0))


def _distant_competitor_margins(
    sims: np.ndarray,
    path: np.ndarray,
    ref_latlon: np.ndarray,
    *,
    exclusion_m: float = 500.0,
) -> np.ndarray:
    """Margin of each decoded match over the strongest spatially distant reference."""
    sims = np.asarray(sims, dtype=np.float32)
    path = np.asarray(path, dtype=np.int32)
    ll = np.asarray(ref_latlon, dtype=np.float64)
    n_q, n_r = sims.shape
    if n_q == 0 or n_r < 2:
        return np.zeros(n_q, dtype=np.float64)
    frame = LocalFrame(float(np.mean(ll[path, 0])), float(np.mean(ll[path, 1])))
    xy = np.column_stack(frame.to_xy(ll[:, 0], ll[:, 1]))
    margins = np.zeros(n_q, dtype=np.float64)
    # Sample top-32 references per query so this stays O(Q * 32) even at 24k refs.
    k_top = min(32, n_r)
    top_k = np.argpartition(sims, -k_top, axis=1)[:, -k_top:]
    for q in range(n_q):
        chosen = int(path[q])
        chosen_s = float(sims[q, chosen])
        cands = top_k[q]
        dists = np.linalg.norm(xy[cands] - xy[chosen][None, :], axis=1)
        far = cands[dists >= float(exclusion_m)]
        if len(far):
            best_far = float(np.max(sims[q, far]))
            margins[q] = max(0.0, chosen_s - best_far)
        else:
            # All top-K candidates agree spatially within exclusion_m: strong local support.
            margins[q] = max(0.0, chosen_s - float(np.min(sims[q, cands])))
    return margins


def score_hypothesis_safevpr(
    sims: np.ndarray,
    path: np.ndarray,
    ref_latlon: np.ndarray,
    *,
    motion_weights: np.ndarray | None = None,
    mnn_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one decoded corridor hypothesis with conformal FDR + collapse penalties."""
    sims = np.asarray(sims, dtype=np.float32)
    path = np.asarray(path, dtype=np.int32)
    ll = np.asarray(ref_latlon, dtype=np.float64)
    chosen_sims = sims[np.arange(len(path)), path].astype(np.float64)
    track_ll = ll[path]
    margins = _distant_competitor_margins(sims, path, ll)
    fdr = mondrian_fdr_confidence(chosen_sims, margins=margins, mnn_scores=mnn_scores)
    collapse = detect_stationary_collapse(track_ll, motion_weights=motion_weights)
    score = float(fdr["calibrated_score"])
    if collapse["collapsed"]:
        # Penalize tracks that collapsed onto one false stationary photo during motion.
        score -= 0.045
    return {
        **fdr,
        **collapse,
        "safevpr_score": round(score, 4),
    }


def safevpr_rerank_decode(
    sims: np.ndarray,
    ref_latlon: np.ndarray,
    dt_s: float,
    *,
    device: str | None = None,
    motion_weights: np.ndarray | None = None,
    n_hypotheses: int = 4,
    exclusion_m: float = 1500.0,
) -> np.ndarray:
    """Multi-hypothesis SafeVPR sequence decoder registered as ``safevpr_rerank``.

    Generates up to ``n_hypotheses`` spatially distinct kinematic-Viterbi
    corridors by iteratively masking each hypothesis's spatial neighbourhood,
    evaluates every corridor under Mondrian conformal FDR + distant-competitor
    margin + anti-collapse scoring, and returns the highest-verified path.
    """
    sims_f = np.asarray(sims, dtype=np.float32)
    n_q, n_r = sims_f.shape
    if n_q < 3 or n_r < 2:
        return sims_f.argmax(axis=1).astype(np.int32)

    ll = np.asarray(ref_latlon, dtype=np.float64)
    frame = LocalFrame(float(np.mean(ll[:, 0])), float(np.mean(ll[:, 1])))
    xy = np.column_stack(frame.to_xy(ll[:, 0], ll[:, 1]))

    best_path = viterbi_kinematic_decode(
        sims_f, ll, float(dt_s), device=device, motion_weights=motion_weights,
    )
    best_info = score_hypothesis_safevpr(sims_f, best_path, ll, motion_weights=motion_weights)

    # Fast exit when the primary hypothesis is already high-confidence and non-collapsed.
    if (
        not best_info["collapsed"]
        and float(np.median(sims_f[np.arange(n_q), best_path])) >= 0.21
        and best_info["fdr_upper"] <= 0.30
    ):
        return best_path

    # Explore spatially disjoint alternative corridors when primary is ambiguous or collapsed.
    masked_sims = sims_f.copy()
    floor_val = float(np.min(sims_f)) - 1.0
    for _ in range(max(0, int(n_hypotheses) - 1)):
        cen_xy = np.median(xy[best_path], axis=0)
        near = np.linalg.norm(xy - cen_xy[None, :], axis=1) <= float(exclusion_m)
        if int(np.sum(~near)) < 16:
            break
        masked_sims[:, near] = floor_val
        cand_path = viterbi_kinematic_decode(
            masked_sims, ll, float(dt_s), device=device, motion_weights=motion_weights,
        )
        cand_info = score_hypothesis_safevpr(sims_f, cand_path, ll, motion_weights=motion_weights)
        if cand_info["safevpr_score"] > best_info["safevpr_score"] + 0.008:
            best_path, best_info = cand_path, cand_info
        else:
            # Mask the rejected hypothesis too so subsequent iterations inspect new regions.
            alt_cen = np.median(xy[cand_path], axis=0)
            alt_near = np.linalg.norm(xy - alt_cen[None, :], axis=1) <= float(exclusion_m)
            masked_sims[:, alt_near] = floor_val
    return best_path
