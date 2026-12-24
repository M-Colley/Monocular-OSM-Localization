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
import json
import os
from pathlib import Path
import re
import time
from typing import Any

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


_PHOTON_DOWN_UNTIL: float = 0.0
_LAST_NOMINATIM_TS: float = 0.0


def _nominatim_fallback_search(sess, params: dict, timeout: float = 12.0) -> dict | None:
    """Translate a Photon ``/api/`` search into a Nominatim GeoJSON-compatible payload."""
    global _LAST_NOMINATIM_TS
    q = str(params.get("q") or "").strip()
    if not q:
        return None
    n_params: dict = {
        "q": q,
        "format": "jsonv2",
        "limit": min(max(1, int(params.get("limit") or 15)), 40),
    }
    bbox = params.get("bbox")
    if isinstance(bbox, str):
        parts = [p.strip() for p in bbox.split(",")]
        if len(parts) == 4:
            # Photon bbox is lon_min,lat_min,lon_max,lat_max; Nominatim viewbox is lon_min,lat_max,lon_max,lat_min.
            n_params["viewbox"] = f"{parts[0]},{parts[3]},{parts[2]},{parts[1]}"
            n_params["bounded"] = 1
    n_url = "https://nominatim.openstreetmap.org/search"
    def _query_nom(query_text: str) -> list | None:
        global _LAST_NOMINATIM_TS
        qp = {**n_params, "q": query_text}
        is_cached = isinstance(sess, _CachingSession) and sess.is_cached(n_url, qp)
        if not is_cached:
            wait = 1.05 - (time.monotonic() - _LAST_NOMINATIM_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_NOMINATIM_TS = time.monotonic()
        try:
            resp = sess.get(n_url, params=qp, timeout=timeout)
            if int(getattr(resp, "status_code", 0) or 0) != 200:
                return None
            data = resp.json()
            return data if isinstance(data, list) else None
        except Exception:
            return None

    items = _query_nom(q)
    if items is None:
        return None
    if not items and len(q.split()) >= 2:
        # Nominatim uses strict token matching (unlike Photon's fuzzy prefix index).
        # If an OCR-noisy multi-word phrase ('Crnat Wanke') misses, retry once with
        # its longest substantive token inside the same bounded metro viewbox; callers
        # still verify the returned names with rapidfuzz/token checks.
        toks = [
            t for t in re.findall(r"[A-Za-zÀ-ÿ]+", q)
            if len(t) >= 5 and t.lower() not in _ROAD_SUFFIX_WORDS
        ]
        for tok in sorted(toks, key=len, reverse=True)[:2]:
            items = _query_nom(tok) or []
            if items:
                break
    want_tag = str(params.get("osm_tag") or "").strip().lower()
    feats = []
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            lat = float(it["lat"])
            lon = float(it["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        okey = str(it.get("category") or it.get("class") or "")
        oval = str(it.get("type") or "")
        if want_tag and okey.lower() != want_tag:
            continue
        nm = str(it.get("name") or "").strip()
        if not nm:
            nm = str(it.get("display_name") or "").split(",")[0].strip()
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"name": nm, "osm_key": okey, "osm_value": oval},
        })
    return {"type": "FeatureCollection", "features": feats}


def _photon_get_json(
    sess,
    url: str,
    *,
    params: dict,
    timeout: float = 12.0,
    retries: int = 3,
) -> dict | None:
    """Resilient JSON GET for photon.komoot.io with cache-first lookup, outage circuit-breaker, and Nominatim fallback."""
    global _PHOTON_DOWN_UNTIL
    if isinstance(sess, _CachingSession) and sess.is_cached(url, params):
        try:
            data = sess.get(url, params=params, timeout=timeout).json()
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    if time.monotonic() >= _PHOTON_DOWN_UNTIL:
        eff_timeout = min(float(timeout), 6.0)
        eff_retries = min(max(1, int(retries)), 2)
        for attempt in range(eff_retries):
            try:
                resp = sess.get(url, params=params, timeout=eff_timeout)
                code = int(getattr(resp, "status_code", 200) or 200)
                if code == 200:
                    data = resp.json()
                    return data if isinstance(data, dict) else None
                if code not in (408, 429, 500, 502, 503, 504):
                    return None
            except Exception:
                pass
            if attempt + 1 < eff_retries:
                time.sleep(0.5 * (2 ** attempt))
        # Trip circuit breaker for 5 minutes so subsequent queries don't stall on a down host.
        _PHOTON_DOWN_UNTIL = time.monotonic() + 300.0

    if "/api" in str(url):
        return _nominatim_fallback_search(sess, params, timeout=timeout)
    return None


class _CachedJsonResponse:
    status_code = 200

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


class _CachingSession:
    """``requests.Session`` wrapper with a persistent JSON cache for Photon / Nominatim / OSRM GETs.

    Successful (HTTP 200, JSON) geocoder and router answers are stored under
    ``MONO_OSM_HTTP_CACHE`` (default ``~/.cache/monocular_osm/http``) so reruns are
    reproducible and do not re-query public services; failures are never cached.
    """

    _HOSTS = ("photon.komoot.io", "nominatim.openstreetmap.org", "router.project-osrm.org")

    def __init__(self):
        import requests

        self._sess = requests.Session()
        self.headers = self._sess.headers
        env = os.environ.get("MONO_OSM_HTTP_CACHE")
        self._root = Path(env) if env else Path.home() / ".cache" / "monocular_osm" / "http"

    def _path(self, url: str, params: dict | None) -> Path:
        key = json.dumps([url, sorted((params or {}).items())], sort_keys=True, default=str)
        return self._root / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}.json"

    def is_cached(self, url: str, params: dict | None = None) -> bool:
        return any(h in str(url) for h in self._HOSTS) and self._path(url, params).is_file()

    def get(self, url, params=None, timeout=12, **kw):
        cacheable = any(h in str(url) for h in self._HOSTS)
        path = self._path(url, params) if cacheable else None
        if path is not None and path.is_file():
            try:
                return _CachedJsonResponse(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                pass
        resp = self._sess.get(url, params=params, timeout=timeout, **kw)
        if path is not None and int(getattr(resp, "status_code", 0) or 0) == 200:
            try:
                data = resp.json()
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                os.replace(tmp, path)
                return _CachedJsonResponse(data)
            except Exception:
                pass
        return resp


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


_SPEED_MULT_PATTERNS = (
    re.compile(
        r"(?<!\d)\b([2-8](?:\.\d)?)\s*[x×]\s*(?:speed|fast|timelapse|time[- ]?lapse|hyperlapse)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:fast|speed|sped(?:\s+up)?|timelapse|time[- ]?lapse|hyperlapse)\s*[x×]?\s*([2-8](?:\.\d)?)\b(?!\s*[kKpP\d])",
        re.IGNORECASE,
    ),
)
_GENERIC_SPED_RE = re.compile(
    r"(?:\[\s*sped(?:\s+up)?\s*\]|\bsped\s+up\b|\bhyperlapse\b|\btimelapse\b|\btime-lapse\b)",
    re.IGNORECASE,
)


def _infer_speed_multiplier(video_title: str | None, video_description: str | None) -> float:
    """Infer explicit timelapse / hyperlapse playback speed factor (1.0 for normal clips)."""
    text = " | ".join(t for t in (video_title, video_description) if t)
    if not text:
        return 1.0
    for pat in _SPEED_MULT_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                val = float(m.group(1))
                if 1.5 <= val <= 8.0:
                    return val
            except ValueError:
                pass
    if _GENERIC_SPED_RE.search(text):
        return 2.5
    return 1.0


def _query_motion_weights(frames_bgr, q_idx: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect stationary/parked sub-segments and return per-query weights ``(w_q, has_parked)``.

    When a clip starts or lingers parked (e.g. setting up navigation at 0 km/h or crawling inside
    a shaded off-road campsite before entering the street network), stationary frames otherwise
    dominate the 50th-percentile median similarity and outvote the moving road segment.
    """
    n_q = len(q_idx)
    if n_q < 12 or not len(frames_bgr):
        return np.ones(n_q, dtype=np.float64), False
    f0 = np.asarray(frames_bgr[int(q_idx[0])])
    if f0.ndim < 2 or min(f0.shape[:2]) < 64:
        return np.ones(n_q, dtype=np.float64), False

    bands = []
    for qi in q_idx:
        arr = np.asarray(frames_bgr[int(qi)])
        h, w = arr.shape[:2]
        y0, y1 = int(0.35 * h), max(int(0.35 * h) + 8, int(0.78 * h))
        x0, x1 = int(0.10 * w), max(int(0.10 * w) + 8, int(0.90 * w))
        sy = max(1, (y1 - y0) // 48)
        sx = max(1, (x1 - x0) // 80)
        patch = arr[y0:y1:sy, x0:x1:sx]
        if patch.ndim == 3:
            gray = 0.114 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.299 * patch[:, :, 2]
        else:
            gray = patch.astype(np.float64)
        bands.append(gray.astype(np.float32))

    raw_d = np.zeros(n_q, dtype=np.float64)
    lumas = np.array([float(np.mean(b)) for b in bands], dtype=np.float64)
    for i in range(1, n_q):
        b0, b1 = bands[i - 1], bands[i]
        mh, mw = min(b0.shape[0], b1.shape[0]), min(b0.shape[1], b1.shape[1])
        raw_d[i] = float(np.mean(np.abs(b1[:mh, :mw] - b0[:mh, :mw])))
    raw_d[0] = raw_d[1]
    sm_d = np.array([float(np.median(raw_d[max(0, i - 1):min(n_q, i + 2)])) for i in range(n_q)])
    p85 = float(np.percentile(sm_d, 85))
    # Require non-dark brightness (mean luma >= 45) so pitch-black tunnels or night stretches
    # driving at highway speed are never misclassified as stationary/parked frames.
    low_mask = (sm_d < 0.45 * p85) & (sm_d < 18.5) & (lumas >= 45.0)
    has_parked = bool(p85 >= 20.0 and int(np.sum(low_mask)) >= max(8, int(0.15 * n_q)))
    if not has_parked:
        return np.ones(n_q, dtype=np.float64), False
    ref_scale = max(float(np.percentile(sm_d, 75)), 18.0)
    weights = np.clip(sm_d / ref_scale, 0.18, 1.0)
    return weights, True


def _crop_road_frames(frames_bgr, indices: np.ndarray, *, left_only: bool = False) -> list[np.ndarray]:
    """Slice sampled frames to the undistorted road/horizon band (strips sky, dashboard hood, and optional right PiP)."""
    out: list[np.ndarray] = []
    for idx in indices:
        arr = np.asarray(frames_bgr[int(idx)])
        h, w = arr.shape[:2]
        y0 = int((0.10 if left_only else 0.08) * h)
        y1 = max(y0 + 32, int(0.72 * h))
        x0 = int(0.04 * w)
        x1 = max(x0 + 32, int((0.74 if left_only else 0.96) * w))
        out.append(arr[y0:y1, x0:x1])
    return out


def _interpolate_subset_track(
    full_ts: np.ndarray,
    sub_mask: np.ndarray,
    sub_xy: np.ndarray,
    sub_sims: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a moving-subset track back to all query timestamps via piecewise-linear hold/interp."""
    n = len(full_ts)
    idx_sub = np.flatnonzero(sub_mask)
    if len(idx_sub) == 0 or len(sub_xy) != len(idx_sub):
        return np.zeros((n, 2), dtype=np.float64), np.zeros(n, dtype=np.float64)
    t_sub = np.asarray(full_ts[idx_sub], dtype=np.float64)
    t_all = np.asarray(full_ts, dtype=np.float64)
    if len(t_sub) == 1 or float(t_sub[-1] - t_sub[0]) <= 1e-6:
        lat = np.full(n, float(sub_xy[0, 0]), dtype=np.float64)
        lon = np.full(n, float(sub_xy[0, 1]), dtype=np.float64)
        sim = np.full(n, float(sub_sims[0]), dtype=np.float64)
    else:
        lat = np.interp(t_all, t_sub, sub_xy[:, 0])
        lon = np.interp(t_all, t_sub, sub_xy[:, 1])
        sim = np.interp(t_all, t_sub, sub_sims)
    return np.column_stack([lat, lon]), sim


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
                imp_idx = np.flatnonzero(imp)
                k1_idx = best_k1[imp_idx]
                in_dir[q2, imp_idx] = np.where(
                    (dist[k1_idx, imp_idx] >= min_step_m)[:, None],
                    unit_step[k1_idx, imp_idx],
                    in_dir[q1, k1_idx],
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


def _semimarkov_interpolated_track(
    sims: np.ndarray,
    ref_ll: np.ndarray,
    timestamps: np.ndarray,
    *,
    raw_sims: np.ndarray | None = None,
    top_m: int = 40,
    max_skip: int = 24,
    vmax_mps: float = 36.0,
    min_step_m: float = 22.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Anti-dwell Semi-Markov trajectory interpolated across all ``n_q`` query timestamps.

    When 1-step Viterbi camps on a single high-hubness reference along a mapped arterial,
    this hubness-debiased DAG enforces forward spatial progression and interpolates
    smoothly across intermediate query frames.
    """
    n_q, n_r = sims.shape
    if n_q < 12 or n_r < 30:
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
                imp_idx = np.flatnonzero(imp)
                k1_idx = best_k1[imp_idx]
                in_dir[q2, imp_idx] = np.where(
                    (dist[k1_idx, imp_idx] >= min_step_m)[:, None],
                    unit_step[k1_idx, imp_idx],
                    in_dir[q1, k1_idx],
                )

    tail_start = max(0, n_q - max(6, n_q // 5))
    sub_dp = dp[tail_start:]
    rel_q, bk = divmod(int(np.argmax(sub_dp)), m)
    bq = tail_start + rel_q
    if float(dp[bq, bk]) <= 0.12:
        return None
    chain_q: list[int] = []
    chain_r: list[int] = []
    cq, ck = bq, bk
    while cq >= 0 and ck >= 0:
        chain_q.append(int(cq))
        chain_r.append(int(cand_r[cq, ck]))
        cq, ck = int(prev_q[cq, ck]), int(prev_k[cq, ck])
    chain_q = chain_q[::-1]
    chain_r = chain_r[::-1]
    if len(chain_q) < 5 or (chain_q[-1] - chain_q[0]) < int(0.45 * n_q):
        return None
    kf_ll = ref_ll[np.array(chain_r, dtype=int)]
    if _track_span_m(kf_ll) < 550.0:
        return None

    kf_ts = np.asarray(timestamps[np.array(chain_q, dtype=int)], dtype=np.float64)
    ts_all = np.asarray(timestamps, dtype=np.float64)
    interp_lat = np.interp(ts_all, kf_ts, kf_ll[:, 0])
    interp_lon = np.interp(ts_all, kf_ts, kf_ll[:, 1])
    interp_ll = np.column_stack([interp_lat, interp_lon])

    eval_mat = raw_sims if raw_sims is not None else sims
    interp_xy = np.column_stack(frame.to_xy(interp_ll[:, 0], interp_ll[:, 1]))
    snapped_s = np.zeros(n_q, dtype=np.float64)
    for q in range(n_q):
        d_r = np.hypot(all_xy[:, 0] - interp_xy[q, 0], all_xy[:, 1] - interp_xy[q, 1])
        near = np.flatnonzero(d_r <= 140.0)
        if len(near):
            snapped_s[q] = float(np.max(eval_mat[q, near]))
        else:
            snapped_s[q] = float(eval_mat[q, int(np.argmin(d_r))])
    return interp_ll, snapped_s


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

    with prefer_reachable_host("https://photon.komoot.io"):
        sess = _CachingSession()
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


def _photon_multilandmark_consensus(
    phrases: list[str],
    city_center: tuple[float, float],
    *,
    max_out: int = 2,
) -> list[tuple[str, tuple[float, float], float]]:
    """Multi-clue spatial intersection across civic landmarks, stations, parks, and streets via Photon.

    Requires >= 2 distinct OCR phrases geocoding within 2.6 km of each other inside the metro
    area so a single shop or truck billboard can never generate a false corridor seed.
    """
    from rapidfuzz.fuzz import partial_ratio
    from .location_prior import _BUSINESS_AMENITIES, _BUSINESS_CLASSES, _GENERIC
    from .net import prefer_reachable_host

    if len(phrases) < 2:
        return []
    clat, clon = float(city_center[0]), float(city_center[1])
    bbox = f"{clon - 0.36:.4f},{clat - 0.32:.4f},{clon + 0.36:.4f},{clat + 0.32:.4f}"
    hits_by_q: dict[str, list[tuple[float, float, str]]] = {}

    with prefer_reachable_host("https://photon.komoot.io"):
        sess = _CachingSession()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for raw in phrases[:12]:
            q = " ".join(raw.split()).strip(" -.,/|")
            if not q:
                continue
            has_cjk = any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in q)
            if not has_cjk:
                toks = [t for t in re.findall(r"[A-Za-zÀ-ÿ]+", q) if len(t) >= 3 and t.lower() not in _GENERIC]
                if not toks:
                    continue
            payload = _photon_get_json(
                sess,
                "https://photon.komoot.io/api/",
                params={"q": q, "bbox": bbox, "limit": 15},
                timeout=10.0,
            )
            if not payload:
                continue
            pts: list[tuple[float, float, str]] = []
            for f in payload.get("features") or []:
                props = f.get("properties") or {}
                okey = str(props.get("osm_key") or "")
                oval = str(props.get("osm_value") or "")
                nm = str(props.get("name") or "").strip()
                if not nm:
                    continue
                if okey in _BUSINESS_CLASSES or (okey == "amenity" and oval in _BUSINESS_AMENITIES):
                    continue
                if has_cjk:
                    if q not in nm and nm not in q and partial_ratio(q, nm) < 75.0:
                        continue
                else:
                    if partial_ratio(q.casefold(), nm.casefold()) < 80.0:
                        continue
                coords = (f.get("geometry") or {}).get("coordinates") or []
                if len(coords) < 2:
                    continue
                lat, lon = float(coords[1]), float(coords[0])
                if geodesic_distance_m(clat, clon, lat, lon) > 42000.0:
                    continue
                if all(geodesic_distance_m(lat, lon, p[0], p[1]) >= 1200.0 for p in pts):
                    pts.append((lat, lon, nm))
            if pts:
                hits_by_q[q] = pts

    if len(hits_by_q) < 2:
        return []

    clusters: list[tuple[int, float, float, float, str]] = []
    for q1, pts1 in hits_by_q.items():
        for lat1, lon1, nm1 in pts1:
            sup_pts = [(lat1, lon1)]
            sup_names = [nm1]
            sup_keys = {q1.casefold()}
            for q2, pts2 in hits_by_q.items():
                if q2.casefold() in sup_keys:
                    continue
                near2 = [
                    (lat2, lon2, nm2)
                    for lat2, lon2, nm2 in pts2
                    if geodesic_distance_m(lat1, lon1, lat2, lon2) <= 2600.0
                ]
                if near2:
                    sup_keys.add(q2.casefold())
                    sup_pts.append((near2[0][0], near2[0][1]))
                    if near2[0][2].casefold() not in {s.casefold() for s in sup_names}:
                        sup_names.append(near2[0][2])
            if len(sup_keys) >= 2:
                m_lat = float(np.median([p[0] for p in sup_pts]))
                m_lon = float(np.median([p[1] for p in sup_pts]))
                spread = max(geodesic_distance_m(m_lat, m_lon, p[0], p[1]) for p in sup_pts)
                lbl = "+".join(sup_names[:2])
                clusters.append((len(sup_keys), -spread, m_lat, m_lon, lbl))

    clusters.sort(key=lambda x: (-x[0], -x[1]))
    out: list[tuple[str, tuple[float, float], float]] = []
    for _, _, m_lat, m_lon, lbl in clusters:
        if any(geodesic_distance_m(m_lat, m_lon, prev[1][0], prev[1][1]) < 2500.0 for prev in out):
            continue
        out.append((f"ocr_multi:{lbl}", (m_lat, m_lon), 3500.0))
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
    select_sharpest: bool = False,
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
            select_sharpest=bool(select_sharpest),
        )
    except Exception as exc:
        print(f"      -> [metro-dense] scene-text seed scan skipped ({exc})")
        return []

    counts: dict[str, tuple[int, float, str]] = {}
    for d in dets:
        if float(getattr(d, "confidence", 0.0)) < 0.82:
            continue
        raw = str(getattr(d, "text", "") or "").strip()
        if not raw or is_position_stamp(raw) or _CLOCK_NOISE_RE.search(raw) or _is_hud_or_camera_text(raw):
            continue
        has_non_latin = any(
            "\u3040" <= ch <= "\u9fff"
            or "\uac00" <= ch <= "\ud7af"
            or "\u0e00" <= ch <= "\u0e7f"
            or "\u0600" <= ch <= "\u06ff"
            or "\u0900" <= ch <= "\u097f"
            for ch in raw
        )
        alpha = sum(c.isalpha() for c in raw)
        if alpha < (3 if has_non_latin else 4) or len(raw) > 36:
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
        for item in sorted(counts.values(), key=lambda x: (-x[0], -x[1]))[:20]
        if item[0] >= 2 or item[1] >= 0.88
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
    # 0b) Multi-landmark spatial consensus across civic POIs, stations, and streets (>= 2 phrases).
    if len(ranked_phrases) >= 2 and len(out) < max_regions:
        try:
            multi_clues = _photon_multilandmark_consensus(
                ranked_phrases, city_center, max_out=min(2, max_regions - len(out))
            )
            for lbl, rc, r_m in multi_clues:
                if all(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) >= 2000.0 for prev in out):
                    out.append((lbl, rc, r_m))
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


def _segment_trajectory(
    video_path,
    start_sec,
    end_sec,
    *,
    stride: int,
    max_width: int,
    min_rows: int,
    speed_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Cached top-down ``(xz, timestamps)`` of the analysed segment (ORB VO or LoopMap)."""
    from .clip_trajectory import clip_trajectory

    res = clip_trajectory(
        Path(video_path),
        float(start_sec or 0.0),
        float(end_sec) if end_sec is not None else None,
        stride=int(stride),
        max_width=int(max_width),
        speed_mult=float(speed_mult),
    )
    if res is None:
        return None
    xz, ts, _ = res
    if len(xz) < int(min_rows) and not (res[2] != "orb" and len(xz) >= 12):
        return None
    return np.asarray(xz, dtype=np.float64), np.asarray(ts, dtype=np.float64)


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
    from .net import prefer_reachable_host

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
    seg = _segment_trajectory(video_path, vo_start_sec, vo_end_sec, stride=8, max_width=640, min_rows=25)
    if seg is None:
        return None
    vo_xz, _ = seg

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
        sess = _CachingSession()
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


def _align_named_route_corridor(
    track_xy: np.ndarray,
    track_sims: np.ndarray,
    route_places: list[tuple[str, tuple[float, float]]],
    video_path: Path,
    q_ts: np.ndarray,
    est_clip_len_m: float,
    *,
    pool_xy: np.ndarray | None = None,
    sims_mat: np.ndarray | None = None,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    speed_mult: float = 1.0,
) -> tuple[np.ndarray, dict] | None:
    """Align a partially unmapped / tunnel / forest drive along an OSRM corridor between named places.

    Applies when >= 2 video-named or corroborated landmarks define a route corridor whose OSRM
    geometry passes through the VPR prior's center/locked frames, while raw VPR has unmapped
    stretches (e.g. a 2 km road tunnel or unmapped forest arterial).
    """
    from .net import prefer_reachable_host

    if len(route_places) < 2 or not Path(video_path).is_file():
        return None
    ll = np.asarray(track_xy, dtype=np.float64)
    sims = np.asarray(track_sims, dtype=np.float64)
    n_q = len(sims)
    if n_q < 24:
        return None

    med3 = np.array([float(np.median(sims[max(0, i - 1):min(n_q, i + 2)])) for i in range(n_q)])
    locked_q = np.flatnonzero(med3 >= 0.190)
    vpr_cen = kv._robust_center(ll, sims)

    # Deduplicate places within 900 m while preserving title/description order.
    places: list[tuple[str, tuple[float, float]]] = []
    for nm, rc in route_places:
        if all(geodesic_distance_m(rc[0], rc[1], p[1][0], p[1][1]) >= 900.0 for p in places):
            places.append((nm, (float(rc[0]), float(rc[1]))))
        if len(places) >= 6:
            break
    if len(places) < 2:
        return None

    # Build ordered waypoint queries: direct pairs (A -> B, B -> A) and 3-point A -> M -> B chains first,
    # keeping via-VPR-anchor routes (A -> peak_ll -> B) as a clean fallback only when no direct/3-place
    # named route aligns (e.g. when OSRM routes A -> B along a distant bypass motorway instead of the
    # visually locked scenic arterial).
    q_peak = int(np.argmax(med3))
    vpr_peak_ll: tuple[float, float] | None = (
        (float(ll[q_peak, 0]), float(ll[q_peak, 1]))
        if (float(med3[q_peak]) >= 0.205 and float(np.max(sims)) >= 0.240)
        else None
    )
    wp_specs: list[tuple[str, list[tuple[float, float]], int | None, bool]] = []
    via_specs: list[tuple[str, list[tuple[float, float]], int | None, bool]] = []
    seen_specs: set[tuple[tuple[int, int], ...]] = set()
    for i in range(len(places)):
        for j in range(len(places)):
            if i == j:
                continue
            ni, pi = places[i]
            nj, pj = places[j]
            fwd_order = i < j
            dij = float(geodesic_distance_m(pi[0], pi[1], pj[0], pj[1]))
            if not (1800.0 <= dij <= 28000.0):
                continue
            k2 = (_coord_key(*pi), _coord_key(*pj))
            if k2 not in seen_specs:
                seen_specs.add(k2)
                wp_specs.append((f"{ni}->{nj}", [pi, pj], None, fwd_order))
            if vpr_peak_ll is not None and fwd_order:
                d_ip = float(geodesic_distance_m(pi[0], pi[1], vpr_peak_ll[0], vpr_peak_ll[1]))
                d_pj = float(geodesic_distance_m(vpr_peak_ll[0], vpr_peak_ll[1], pj[0], pj[1]))
                if min(d_ip, d_pj) >= 800.0 and (d_ip + d_pj) <= 1.65 * dij:
                    import math as _math
                    _lf_b = LocalFrame(vpr_peak_ll[0], vpr_peak_ll[1])
                    _xa, _ya = _lf_b.to_xy(pi[0], pi[1])
                    _xb, _yb = _lf_b.to_xy(pj[0], pj[1])
                    brg_ij = int(round((_math.degrees(_math.atan2(_xb - _xa, _yb - _ya)) + 360.0) % 360.0))
                    kv3 = (_coord_key(*pi), _coord_key(*vpr_peak_ll), _coord_key(*pj))
                    if kv3 not in seen_specs:
                        seen_specs.add(kv3)
                        via_specs.append((f"{ni}->vpr->{nj}", [pi, vpr_peak_ll, pj], brg_ij, True))
            for m_idx in range(len(places)):
                if m_idx in (i, j):
                    continue
                nm_m, pm = places[m_idx]
                dim = float(geodesic_distance_m(pi[0], pi[1], pm[0], pm[1]))
                dmj = float(geodesic_distance_m(pm[0], pm[1], pj[0], pj[1]))
                if min(dim, dmj) >= 900.0 and (dim + dmj) <= 1.48 * dij:
                    k3 = (_coord_key(*pi), _coord_key(*pm), _coord_key(*pj))
                    if k3 not in seen_specs:
                        seen_specs.add(k3)
                        wp_specs.append((f"{ni}->{nm_m}->{nj}", [pi, pm, pj], None, fwd_order))
    if not wp_specs and not via_specs:
        return None

    s0 = float(vo_start_sec or 0.0)
    s1 = float(vo_end_sec) if vo_end_sec is not None else None
    base_stride = 6
    vo_stride = max(1, int(round(base_stride / max(1.0, float(speed_mult)))))
    seg = _segment_trajectory(video_path, s0, s1, stride=vo_stride, max_width=640,
                              min_rows=20, speed_mult=speed_mult)
    if seg is None:
        return None
    vo_xz, vo_ts = seg

    vo_steps = np.linalg.norm(np.diff(vo_xz, axis=0), axis=1)
    vo_cum = np.concatenate([[0.0], np.cumsum(vo_steps)])
    if float(vo_cum[-1]) < 1e-3:
        return None
    q_ts_arr = np.asarray(q_ts, dtype=np.float64)
    if len(q_ts_arr) == n_q and len(vo_ts) >= 2:
        u_q = np.interp(np.clip(q_ts_arr, vo_ts[0], vo_ts[-1]), vo_ts, vo_cum)
    else:
        u_q = np.interp(np.linspace(0.0, 1.0, n_q), np.linspace(0.0, 1.0, len(vo_cum)), vo_cum)
    u_span = max(float(u_q[-1] - u_q[0]), 1e-6)
    u_norm = (u_q - u_q[0]) / u_span
    vo_q = np.column_stack([
        np.interp(u_q, vo_cum, vo_xz[:, 0]),
        np.interp(u_q, vo_cum, vo_xz[:, 1]),
    ])
    # Trim leading/trailing parked VO segments before Kendall Procrustes scoring
    # so shopping-center parking-lot jitter does not reject valid named routes.
    q_steps = np.linalg.norm(np.diff(vo_q, axis=0), axis=1)
    pos_steps = q_steps[q_steps > 1e-6]
    mov_lo, mov_hi = 0, n_q
    if len(pos_steps) >= 8:
        step_thr = 0.20 * float(np.median(pos_steps))
        mov_idx = np.flatnonzero(q_steps >= step_thr)
        if len(mov_idx) >= max(10, int(0.35 * n_q)):
            cand_lo = int(mov_idx[0])
            cand_hi = min(n_q, int(mov_idx[-1]) + 2)
            if (cand_hi - cand_lo) >= max(10, int(0.35 * n_q)):
                mov_lo, mov_hi = cand_lo, cand_hi

    prom = None
    if sims_mat is not None and pool_xy is not None and len(pool_xy) >= 15:
        prom = (
            sims_mat
            - 0.80 * np.median(sims_mat, axis=0, keepdims=True)
            - 0.20 * np.median(sims_mat, axis=1, keepdims=True)
        )

    best_win = None
    with prefer_reachable_host("https://router.project-osrm.org") as addr:
        if addr is None:
            return None
        sess = _CachingSession()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for route_lbl, wps, via_brg, _fwd_order in (wp_specs[:12] + via_specs[:6]):
            if via_brg is not None and best_win is not None:
                break
            coord_q = ";".join(f"{pt[1]:.5f},{pt[0]:.5f}" for pt in wps)
            params = {"overview": "full", "geometries": "geojson"}
            if len(wps) == 2:
                params["alternatives"] = "2"
            elif via_brg is not None:
                params["bearings"] = f";{via_brg},85;"
            try:
                resp = sess.get(
                    f"https://router.project-osrm.org/route/v1/driving/{coord_q}",
                    params=params,
                    timeout=12,
                )
                if resp.status_code != 200:
                    continue
                routes = (resp.json() or {}).get("routes") or []
            except Exception:
                continue

            for rt in routes:
                coords = ((rt.get("geometry") or {}).get("coordinates")) or []
                if len(coords) < 6:
                    continue
                pts_ll = np.asarray(coords, dtype=np.float64)[:, [1, 0]]
                d_cen = float(np.min(geodesic_distance_m(vpr_cen[0], vpr_cen[1], pts_ll[:, 0], pts_ll[:, 1])))
                if len(locked_q) >= 6:
                    lock_med = np.median(ll[locked_q], axis=0)
                    d_lock = float(np.min(geodesic_distance_m(lock_med[0], lock_med[1], pts_ll[:, 0], pts_ll[:, 1])))
                    min_prox = min(d_cen, d_lock)
                    prox_limit = 1600.0
                else:
                    min_prox = d_cen
                    # When VPR never locked (< 6 frames >= 0.190), allow named title/description
                    # origin-to-destination corridors within 6.5 km under strict VO Procrustes gating.
                    prox_limit = 6500.0 if len(places) >= 2 else 1600.0
                if min_prox > prox_limit:
                    continue

                lf = LocalFrame(float(np.mean(pts_ll[:, 0])), float(np.mean(pts_ll[:, 1])))
                pts_xy = np.column_stack(lf.to_xy(pts_ll[:, 0], pts_ll[:, 1]))
                s_d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_xy, axis=0), axis=1))])
                rt_len = float(s_d[-1])
                if rt_len < max(1200.0, 0.45 * est_clip_len_m):
                    continue
                ref_xy_m = (
                    np.column_stack(lf.to_xy(pool_xy[:, 0], pool_xy[:, 1]))
                    if prom is not None and pool_xy is not None else None
                )
                vpr_xy_m = np.column_stack(lf.to_xy(ll[:, 0], ll[:, 1]))

                min_l = min(rt_len, max(1100.0, 0.52 * est_clip_len_m))
                max_l = min(rt_len, max(min_l + 200.0, 2.15 * est_clip_len_m))
                is_via_vpr = via_brg is not None and vpr_peak_ll is not None
                if is_via_vpr:
                    # Anchor candidate windows around the high-confidence VPR peak on the via route,
                    # capping window length to <= 1.65 * est_clip_len_m so sparse-coverage stretches
                    # cannot over-stretch onto dense urban ends.
                    pk_xy = np.array(lf.to_xy(vpr_peak_ll[0], vpr_peak_ll[1]), dtype=np.float64)
                    s_anc = float(s_d[int(np.argmin(np.hypot(pts_xy[:, 0] - pk_xy[0], pts_xy[:, 1] - pk_xy[1])))])
                    lk_strong = np.flatnonzero(med3 >= 0.200)
                    via_min_l = min(rt_len, max(2400.0, 0.92 * est_clip_len_m))
                    via_max_l = min(rt_len, max(via_min_l + 200.0, 1.65 * est_clip_len_m))
                    for total_l in np.linspace(via_min_l, via_max_l, 13):
                        for ds_off in (-250.0, 0.0, 250.0):
                            s_start = s_anc + ds_off - float(u_norm[q_peak]) * float(total_l)
                            if s_start < -200.0 or s_start + float(total_l) > rt_len + 200.0:
                                continue
                            sg = np.clip(s_start + u_norm * float(total_l), 0.0, rt_len)
                            c_xy = np.column_stack([
                                np.interp(sg, s_d, pts_xy[:, 0]),
                                np.interp(sg, s_d, pts_xy[:, 1]),
                            ])
                            k_err = _kendall_procrustes_error(vo_q, c_xy)
                            if k_err > 0.78:
                                continue
                            anc_pen = 0.0
                            if len(lk_strong) >= 4:
                                med_lk = float(np.median(np.hypot(
                                    c_xy[lk_strong, 0] - vpr_xy_m[lk_strong, 0],
                                    c_xy[lk_strong, 1] - vpr_xy_m[lk_strong, 1],
                                )))
                                if med_lk > 380.0:
                                    continue
                                anc_pen = 0.004 * med_lk
                            ndp, nhit = (0.0, 0)
                            if prom is not None and ref_xy_m is not None:
                                ndp, nhit = _score_walk_norm_dp(c_xy, ref_xy_m, prom, corridor_m=65.0)
                            if ndp < 0.24 or nhit < 8:
                                continue
                            # Slight preference for moderate speed (~7-12 m/s on scenic arterials)
                            # when long winding roads have noisy VO curvature.
                            len_pen = 0.35 * abs(np.log(max(float(total_l), 500.0) / max(est_clip_len_m, 1000.0)))
                            score = 7.5 * ndp - 2.2 * k_err - anc_pen - len_pen
                            if best_win is None or score > best_win[0]:
                                c_ll = np.column_stack(lf.to_latlon(c_xy[:, 0], c_xy[:, 1]))
                                best_win = (score, k_err, ndp, nhit, float(total_l), route_lbl, c_ll)
                    continue

                l_grid = np.linspace(min_l, max_l, 10) if max_l > min_l + 50.0 else np.array([min_l])
                for total_l in l_grid:
                    rem = max(0.0, rt_len - float(total_l))
                    n_s = max(1, min(28, int(rem / 250.0) + 1))
                    for s_start in np.linspace(0.0, rem, n_s):
                        sg = float(s_start) + u_norm * float(total_l)
                        c_xy = np.column_stack([
                            np.interp(sg, s_d, pts_xy[:, 0]),
                            np.interp(sg, s_d, pts_xy[:, 1]),
                        ])
                        k_full = _kendall_procrustes_error(vo_q, c_xy)
                        k_err = (
                            min(k_full, _kendall_procrustes_error(vo_q[mov_lo:mov_hi], c_xy[mov_lo:mov_hi]))
                            if (mov_lo > 0 or mov_hi < n_q)
                            else k_full
                        )
                        k_cap = 0.25 if (len(locked_q) < 6 and min_prox > 1600.0) else 0.29
                        if k_err > k_cap:
                            continue
                        anc_pen = 0.0
                        if len(locked_q) >= 6:
                            d_lk = np.hypot(
                                c_xy[locked_q, 0] - vpr_xy_m[locked_q, 0],
                                c_xy[locked_q, 1] - vpr_xy_m[locked_q, 1],
                            )
                            med_lk = float(np.median(d_lk))
                            if med_lk > 420.0:
                                continue
                            anc_pen = 0.006 * med_lk
                        ndp, nhit = (0.0, 0)
                        if prom is not None and ref_xy_m is not None:
                            ndp, nhit = _score_walk_norm_dp(c_xy, ref_xy_m, prom, corridor_m=65.0)
                        if (prom is not None and ndp < 0.24) or (nhit < 5 and len(locked_q) < 6):
                            continue
                        score = 6.5 * ndp - 4.5 * k_err - anc_pen + (0.35 if len(wps) == 3 else 0.0)
                        if best_win is None or score > best_win[0]:
                            c_ll = np.column_stack(lf.to_latlon(c_xy[:, 0], c_xy[:, 1]))
                            best_win = (score, k_err, ndp, nhit, float(total_l), route_lbl, c_ll)

    if best_win is None:
        return None
    _, k_err, ndp, nhit, win_len, route_lbl, win_ll = best_win
    return _median_smooth_latlon(win_ll, window=3), {
        "corridor": route_lbl,
        "kendall_procrustes": round(float(k_err), 4),
        "norm_dp": round(float(ndp), 4),
        "mapped_bins": int(nhit),
        "window_length_m": round(win_len, 1),
    }


def _extrapolate_unmapped_head_or_tail(
    track_xy: np.ndarray,
    track_sims: np.ndarray,
    video_path: Path,
    q_ts: np.ndarray,
    *,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    speed_mult: float = 1.0,
) -> tuple[np.ndarray, dict] | None:
    """Extrapolate a collapsed unmapped highway/arterial head or tail along the locked carriageway.

    When >= 65% of a drive is strongly VPR-locked (p85 >= 0.215, locked span >= 1.8 km) while an
    outer entry/exit leg had zero street-view coverage (Viterbi camped at the coverage boundary
    even though VO recorded >= 12% of total drive motion), traces the upstream/downstream OSM
    carriageway via OSRM with dual-carriageway bearing lock and slices the VO-proportional length.
    """
    import math
    from .net import prefer_reachable_host

    if not Path(video_path).is_file():
        return None
    ll = np.asarray(track_xy, dtype=np.float64)
    sims = np.asarray(track_sims, dtype=np.float64)
    n = len(sims)
    p85_sim = float(np.percentile(sims, 85)) if n else 0.0
    max_sim = float(np.max(sims)) if n else 0.0
    relaxed_expressway = bool(p85_sim >= 0.175 and max_sim >= 0.28)
    if n < 36 or (p85_sim < 0.205 and not relaxed_expressway):
        return None

    sm_ll = _median_smooth_latlon(ll, window=5)
    frame = LocalFrame(float(np.mean(sm_ll[:, 0])), float(np.mean(sm_ll[:, 1])))
    sm_xy = np.column_stack(frame.to_xy(sm_ll[:, 0], sm_ll[:, 1]))

    # Detect spatial boundary stagnation where Viterbi piled up within 260 m at the upstream
    # or downstream edge of street-view coverage (even when highway self-similarity keeps
    # cosine ~0.18-0.20 on the boundary reference), followed/preceded by >= 1.8 km (or
    # >= 850 m on high-peak expressway locks) progression.
    min_core_m = 850.0 if relaxed_expressway else 1800.0
    k_head = 0
    for k in range(int(0.48 * n), 9, -1):
        if float(np.max(np.linalg.norm(sm_xy[:k + 1] - sm_xy[k], axis=1))) <= 260.0:
            k_head = k
            break
    k_tail = n - 1
    for k in range(int(0.52 * n), n - 10):
        if float(np.max(np.linalg.norm(sm_xy[k:] - sm_xy[k], axis=1))) <= 260.0:
            k_tail = k
            break

    # Or a low-similarity (noise-floor) entry/exit leg before/after a locked core: Viterbi
    # then wanders over unrelated references instead of stagnating.
    med5 = np.array([float(np.median(sims[max(0, i - 2):min(n, i + 3)])) for i in range(n)])
    good_thr = 0.165 if relaxed_expressway else 0.188
    good = np.flatnonzero(med5 >= good_thr)
    noise_head = noise_tail = False
    if len(good) >= (20 if relaxed_expressway else 26):
        g0, g1 = int(good[0]), int(good[-1])
        noise_head = 8 <= g0 <= int(0.55 * n) and float(np.median(sims[:g0])) < 0.160
        noise_tail = 8 <= (n - 1 - g1) <= int(0.55 * n) and float(np.median(sims[g1 + 1:])) < 0.160

    # Evaluate BOTH head and tail candidates independently so dual-clamped clips
    # (e.g. night expressways with both boundary head and tail gaps) can repair
    # whichever or both legs pass VO-Procrustes verification.
    leg_specs: list[tuple[str, bool, int, int]] = []
    if k_head >= 10 and float(np.linalg.norm(sm_xy[-1] - sm_xy[k_head])) >= min_core_m:
        leg_specs.append(("head", False, k_head, n - 1))
    elif noise_head and float(np.linalg.norm(sm_xy[-1] - sm_xy[int(good[0])])) >= min_core_m:
        leg_specs.append(("head", True, int(good[0]), n - 1))

    if (n - 1 - k_tail) >= 10 and float(np.linalg.norm(sm_xy[k_tail] - sm_xy[0])) >= min_core_m:
        leg_specs.append(("tail", False, 0, k_tail))
    elif noise_tail and float(np.linalg.norm(sm_xy[int(good[-1])] - sm_xy[0])) >= min_core_m:
        leg_specs.append(("tail", True, 0, int(good[-1])))

    if not leg_specs:
        return None

    s0 = float(vo_start_sec or 0.0)
    s1 = float(vo_end_sec) if vo_end_sec is not None else None
    vo_stride = max(1, int(round(8.0 / max(1.0, float(speed_mult)))))
    seg = _segment_trajectory(video_path, s0, s1, stride=vo_stride, max_width=640,
                              min_rows=25, speed_mult=speed_mult)
    if seg is None:
        return None
    vo_xz, vo_ts = seg

    vo_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(vo_xz, axis=0), axis=1))])
    if float(vo_cum[-1]) < 1e-3:
        return None
    q_ts_arr = np.asarray(q_ts, dtype=np.float64)
    if len(q_ts_arr) == n and len(vo_ts) >= 2:
        u_q = np.interp(np.clip(q_ts_arr, vo_ts[0], vo_ts[-1]), vo_ts, vo_cum)
    else:
        u_q = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(vo_cum)), vo_cum)

    vo_q = np.column_stack([
        np.interp(u_q, vo_cum, vo_xz[:, 0]),
        np.interp(u_q, vo_cum, vo_xz[:, 1]),
    ])

    cur_ll = ll.copy()
    applied_infos: list[dict] = []

    with prefer_reachable_host("https://router.project-osrm.org") as addr:
        if addr is None:
            return None
        sess = _CachingSession()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"

        for mode, is_noise_leg, q_first, q_last in leg_specs:
            cur_sm = _median_smooth_latlon(cur_ll, window=5)
            cur_sm_xy = np.column_stack(frame.to_xy(cur_sm[:, 0], cur_sm[:, 1]))
            good_xy = cur_sm_xy[q_first:q_last + 1]
            locked_arc_m = float(np.sum(np.linalg.norm(np.diff(good_xy, axis=0), axis=1)))
            locked_chord_m = float(np.linalg.norm(good_xy[-1] - good_xy[0]))
            if locked_chord_m < min_core_m or locked_arc_m < min_core_m:
                continue

            u_locked = float(u_q[q_last] - u_q[q_first])
            if u_locked <= 1e-3:
                continue

            if mode == "head":
                q_anc = min(n - 8, q_first + 2)
                u_leg = float(u_q[q_anc] - u_q[0])
                cur_leg_span = float(geodesic_distance_m(cur_ll[0, 0], cur_ll[0, 1], cur_ll[q_anc, 0], cur_ll[q_anc, 1]))
                q_ahead = min(n - 1, q_anc + 7)
                p0_xy = np.array(frame.to_xy(float(cur_ll[q_anc, 0]), float(cur_ll[q_anc, 1])), dtype=np.float64)
                p1_xy = np.array(frame.to_xy(float(cur_ll[q_ahead, 0]), float(cur_ll[q_ahead, 1])), dtype=np.float64)
                fwd_vec = p1_xy - p0_xy
            else:
                q_anc = max(7, q_last - 2)
                u_leg = float(u_q[-1] - u_q[q_anc])
                cur_leg_span = float(geodesic_distance_m(cur_ll[q_anc, 0], cur_ll[q_anc, 1], cur_ll[-1, 0], cur_ll[-1, 1]))
                q_behind = max(0, q_anc - 7)
                p0_xy = np.array(frame.to_xy(float(cur_ll[q_behind, 0]), float(cur_ll[q_behind, 1])), dtype=np.float64)
                p1_xy = np.array(frame.to_xy(float(cur_ll[q_anc, 0]), float(cur_ll[q_anc, 1])), dtype=np.float64)
                fwd_vec = p1_xy - p0_xy

            vo_leg_frac = u_leg / max(float(u_q[-1] - u_q[0]), 1e-6)
            exp_leg_m = float(np.clip(locked_arc_m * (u_leg / u_locked), 0.0, 8500.0))
            fwd_norm = float(np.linalg.norm(fwd_vec))
            min_leg_m = 450.0 if relaxed_expressway else 850.0
            collapsed = cur_leg_span < 0.35 * exp_leg_m or (is_noise_leg and cur_leg_span < 0.78 * exp_leg_m)
            if vo_leg_frac < 0.09 or exp_leg_m < min_leg_m or not collapsed or fwd_norm < 80.0:
                continue

            fwd_unit = fwd_vec / fwd_norm
            anc_ll = cur_ll[q_anc]
            anc_xy = np.array(frame.to_xy(float(anc_ll[0]), float(anc_ll[1])), dtype=np.float64)
            anc_brg = int(round((math.degrees(math.atan2(fwd_unit[0], fwd_unit[1])) + 360.0) % 360.0))
            reach_m = max(1200.0, 1.38 * exp_leg_m)
            probe_dir = -fwd_unit if mode == "head" else fwd_unit

            # Wide fan angles cover straight carriageways plus curved entry/exit ramps.
            probe_pts: list[tuple[float, float]] = []
            for deg in (0.0, -18.0, 18.0, -36.0, 36.0, -54.0, 54.0, -75.0, 75.0, -95.0, 95.0):
                rad = math.radians(deg)
                cs, sn = math.cos(rad), math.sin(rad)
                rot_d = np.array([cs * probe_dir[0] - sn * probe_dir[1], sn * probe_dir[0] + cs * probe_dir[1]])
                t_xy = anc_xy + reach_m * rot_d
                probe_pts.append(frame.to_latlon(float(t_xy[0]), float(t_xy[1])))

            best_cand = None
            for plat, plon in probe_pts:
                if mode == "head":
                    coord_q = f"{plon:.5f},{plat:.5f};{anc_ll[1]:.5f},{anc_ll[0]:.5f}"
                    brg_q = f";{anc_brg},42"
                else:
                    coord_q = f"{anc_ll[1]:.5f},{anc_ll[0]:.5f};{plon:.5f},{plat:.5f}"
                    brg_q = f"{anc_brg},42;"
                try:
                    resp = sess.get(
                        f"https://router.project-osrm.org/route/v1/driving/{coord_q}",
                        params={"bearings": brg_q, "alternatives": "2", "overview": "full", "geometries": "geojson", "steps": "true"},
                        timeout=12,
                    )
                    if resp.status_code != 200:
                        continue
                    routes = (resp.json() or {}).get("routes") or []
                except Exception:
                    continue

                for rt in routes:
                    coords = ((rt.get("geometry") or {}).get("coordinates")) or []
                    if len(coords) < 4:
                        continue
                    pts_ll = np.asarray(coords, dtype=np.float64)[:, [1, 0]]
                    pts_xy = np.column_stack(frame.to_xy(pts_ll[:, 0], pts_ll[:, 1]))
                    s_d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_xy, axis=0), axis=1))])
                    tot_rt = float(s_d[-1])
                    if tot_rt < 0.72 * exp_leg_m:
                        continue
                    # Reject oncoming-carriageway U-turns near anchor.
                    d_anc = np.hypot(pts_xy[:, 0] - anc_xy[0], pts_xy[:, 1] - anc_xy[1])
                    if mode == "head":
                        interior = s_d < (tot_rt - 220.0)
                    else:
                        interior = s_d > 220.0
                    if bool(np.any(d_anc[interior] < 60.0)):
                        continue

                    use_len = min(tot_rt, exp_leg_m)
                    if mode == "head":
                        u_rel = (u_q[:q_anc + 1] - u_q[0]) / max(u_leg, 1e-6)
                        s_grid = (tot_rt - use_len) + u_rel * use_len
                        seg_ll = np.column_stack([
                            np.interp(s_grid, s_d, pts_ll[:, 0]),
                            np.interp(s_grid, s_d, pts_ll[:, 1]),
                        ])
                        cand_ll = np.vstack([seg_ll[:-1], cur_ll[q_anc:]])
                        vo_seg = vo_q[:q_anc + 1]
                    else:
                        u_rel = (u_q[q_anc:] - u_q[q_anc]) / max(u_leg, 1e-6)
                        s_grid = u_rel * use_len
                        seg_ll = np.column_stack([
                            np.interp(s_grid, s_d, pts_ll[:, 0]),
                            np.interp(s_grid, s_d, pts_ll[:, 1]),
                        ])
                        cand_ll = np.vstack([cur_ll[:q_anc + 1], seg_ll[1:]])
                        vo_seg = vo_q[q_anc:]

                    seg_xy = np.column_stack(frame.to_xy(seg_ll[:, 0], seg_ll[:, 1]))
                    cand_xy = np.column_stack(frame.to_xy(cand_ll[:, 0], cand_ll[:, 1]))
                    k_seg = _kendall_procrustes_error(vo_seg, seg_xy)
                    k_full = _kendall_procrustes_error(vo_q, cand_xy)
                    long_hw = locked_chord_m >= 3000.0
                    if long_hw:
                        if k_seg > 0.42:
                            continue
                        steps = [st for leg in (rt.get("legs") or []) for st in (leg.get("steps") or [])]
                        n_turns = sum(
                            1 for st in steps
                            if (st.get("maneuver") or {}).get("type") in ("turn", "off ramp", "on ramp", "fork")
                        )
                        if len(seg_xy) >= 3:
                            t_vec = (seg_xy[-1] - seg_xy[-3]) if mode == "head" else (seg_xy[2] - seg_xy[0])
                            t_norm = float(np.linalg.norm(t_vec))
                            tan_cos = float(np.dot(t_vec / max(t_norm, 1e-6), fwd_unit)) if t_norm >= 30.0 else 0.0
                        else:
                            tan_cos = 0.0
                        if tan_cos < 0.45:
                            continue
                        score = k_seg + 0.018 * min(n_turns, 5) - 0.05 * tan_cos
                    else:
                        if k_seg > 0.30 or k_full > 0.42:
                            continue
                        score = k_seg + 0.5 * k_full
                    if best_cand is None or score < best_cand[0]:
                        best_cand = (score, k_seg, k_full, use_len, cand_ll)

            if best_cand is not None:
                _, k_seg, k_full, use_len, cand_ll = best_cand
                cur_ll = cand_ll
                applied_infos.append({
                    "mode": mode,
                    "anchor_query": int(q_anc),
                    "extrapolated_length_m": round(float(use_len), 1),
                    "kendall_segment": round(float(k_seg), 4),
                    "kendall_full": round(float(k_full), 4),
                })

    if not applied_infos:
        return None
    modes_str = "+".join(info["mode"] for info in applied_infos)
    total_len = sum(float(info["extrapolated_length_m"]) for info in applied_infos)
    return _median_smooth_latlon(cur_ll, window=5), {
        "mode": modes_str,
        "anchor_query": int(applied_infos[0]["anchor_query"]),
        "extrapolated_length_m": round(total_len, 1),
        "kendall_segment": applied_infos[0]["kendall_segment"],
        "kendall_full": applied_infos[-1]["kendall_full"],
        "legs": applied_infos,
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
    from .fast_frame_extract import extract_frames_fast as extract_frames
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
    # Preserve non-Latin signage (CJK, Hangul, Cyrillic, Arabic, Greek, Thai, etc.).
    if any(ord(c) > 127 and c.isalpha() for c in raw):
        return False
    words = [w for w in re.findall(r"[a-zA-Z]+", low) if len(w) >= 3]
    if not words:
        return True
    return all(w in _HUD_TRAFFIC_STOPWORDS for w in words)


def _localize_seed_poi_chain_vo(
    video_path: Path,
    city: str,
    seed_center: tuple[float, float],
    data_dir: Path,
    q_ts: np.ndarray,
    *,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    ocr_engine: str = "rapidocr",
    speed_mult: float = 1.0,
) -> tuple[np.ndarray, dict] | None:
    """Localize a low-cosine urban/night drive via >= 2 exact local OSM POIs + bidirectional VO walk.

    Fetches named OSM elements once within 4.2 km of a corroborated seed, matches non-stamp
    scene-text detections by exact unique POI name (supporting all scripts including CJK/Hangul),
    and searches bidirectional road-graph walks anchored at the first matched POI scored jointly
    by full-clip VO Procrustes shape and timestamped POI proximity.
    """
    from .osm_data import fetch_city_graph, walk_to_polyline, walks_from_node
    from .position import latlon_to_xy, xy_to_latlon
    from .scene_text import extract_scene_text, is_position_stamp

    if not Path(video_path).is_file():
        return None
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
    cand_ocr: list[tuple[float, str]] = []
    for d in dets:
        cf = float(getattr(d, "confidence", 0.0) or 0.0)
        txt = str(getattr(d, "text", "") or "").strip()
        t_s = float(getattr(d, "t_sec", 0.0) or 0.0)
        if cf < 0.72 or not txt or is_position_stamp(txt) or _CLOCK_NOISE_RE.search(txt) or _is_hud_or_camera_text(txt):
            continue
        if s1 is not None and not (s0 - 1.0 <= t_s <= s1 + 1.0):
            continue
        has_cjk = any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in txt)
        if sum(c.isalpha() for c in txt) < (3 if has_cjk else 5) or len(txt) > 32:
            continue
        if not any(abs(t_s - pt) < 15.0 and txt.casefold() == pr.casefold() for pt, pr in cand_ocr):
            cand_ocr.append((t_s, txt))
    if len(cand_ocr) < 2:
        return None

    slat, slon = float(seed_center[0]), float(seed_center[1])
    q_ov = f'[out:json][timeout:30];(nwr(around:4200,{slat:.5f},{slon:.5f})["name"];);out center tags;'
    ov = _overpass_json(q_ov, timeout_s=40.0)
    if not ov:
        return None
    pois: list[tuple[float, float, list[str]]] = []
    for el in ov.get("elements") or []:
        tags = el.get("tags") or {}
        la = el.get("lat") if el.get("lat") is not None else (el.get("center") or {}).get("lat")
        lo = el.get("lon") if el.get("lon") is not None else (el.get("center") or {}).get("lon")
        if la is None or lo is None:
            continue
        names = [
            str(tags[k]).strip()
            for k in ("name", "name:en", "name:ja", "name:ja-Latn", "alt_name", "short_name")
            if tags.get(k)
        ]
        if names:
            pois.append((float(la), float(lo), names))
    if not pois:
        return None

    poi_by_norm: dict[str, list[tuple[float, float, str]]] = {}
    for la, lo, names in pois:
        for nm in names:
            norm = nm.casefold().replace(" ", "").replace(".", "").replace("・", "")
            poi_by_norm.setdefault(norm, []).append((la, lo, nm))

    exact_lms: list[tuple[float, str, tuple[float, float]]] = []
    for t_s, txt in sorted(cand_ocr):
        tok_cf = txt.strip().casefold().replace(" ", "").replace(".", "").replace("・", "")
        ex = poi_by_norm.get(tok_cf) or []
        cl: list[tuple[float, float, str]] = []
        for la, lo, nm in ex:
            if all(geodesic_distance_m(la, lo, c[0], c[1]) > 250.0 for c in cl):
                cl.append((la, lo, nm))
        if len(cl) == 1:
            exact_lms.append((t_s, cl[0][2], (cl[0][0], cl[0][1])))

    uniq_ex: list[tuple[float, str, tuple[float, float]]] = []
    for lm in exact_lms:
        if all(
            geodesic_distance_m(lm[2][0], lm[2][1], u[2][0], u[2][1]) >= 200.0
            and abs(lm[0] - u[0]) >= 20.0
            for u in uniq_ex
        ):
            uniq_ex.append(lm)
    if len(uniq_ex) < 2:
        return None

    vo_stride = max(1, int(round(8.0 / max(1.0, float(speed_mult)))))
    seg = _segment_trajectory(video_path, s0, s1, stride=vo_stride, max_width=640,
                              min_rows=25, speed_mult=speed_mult)
    if seg is None:
        return None
    vo_xz, vo_ts = seg
    vo_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(vo_xz, axis=0), axis=1))])
    if float(vo_cum[-1]) < 1e-3:
        return None

    q_ts_arr = np.asarray(q_ts, dtype=np.float64)
    n_q = len(q_ts_arr)
    if n_q < 20:
        return None
    u_q = np.interp(np.clip(q_ts_arr, vo_ts[0], vo_ts[-1]), vo_ts, vo_cum)
    u_norm = (u_q - u_q[0]) / max(float(u_q[-1] - u_q[0]), 1e-6)
    vo_q = np.column_stack([
        np.interp(u_q, vo_cum, vo_xz[:, 0]),
        np.interp(u_q, vo_cum, vo_xz[:, 1]),
    ])

    cen_lat = float(np.mean([u[2][0] for u in uniq_ex]))
    cen_lon = float(np.mean([u[2][1] for u in uniq_ex]))
    g_tag = hashlib.sha256(f"seedpoi:{cen_lat:.3f}:{cen_lon:.3f}:3800".encode()).hexdigest()[:10]
    g_cache = Path(data_dir) / f"metro_seedpoi_osm_{g_tag}.graphml"
    road = fetch_city_graph(
        city, cache_path=g_cache, network_type="drive", around=(cen_lat, cen_lon, 3800.0),
    )
    rev_g = road.graph.reverse(copy=True)
    lm_xys = [(u[0], latlon_to_xy(np.array([[u[2][0], u[2][1]]]), road.crs)[0]) for u in uniq_ex]
    t_anc, nm_anc, pt_anc = uniq_ex[0]
    u_anc_frac = float(np.clip(np.interp(t_anc, q_ts_arr, u_norm), 0.08, 0.92))
    q_mid = int(np.clip(np.argmin(np.abs(q_ts_arr - t_anc)), 4, n_q - 5))
    anc_xy = latlon_to_xy(np.array([[pt_anc[0], pt_anc[1]]]), road.crs)[0]

    cand_nodes = []
    for nid, nd in road.graph.nodes(data=True):
        d = float(np.hypot(float(nd.get("x", 0.0)) - anc_xy[0], float(nd.get("y", 0.0)) - anc_xy[1]))
        if d <= 450.0:
            is_maj = any(
                (ed.get("highway") in _MAJOR_HIGHWAYS if isinstance(ed.get("highway"), str)
                 else any(h in _MAJOR_HIGHWAYS for h in (ed.get("highway") or [])))
                for _, _, ed in road.graph.out_edges(nid, data=True)
            )
            cand_nodes.append((0 if is_maj else 1, d, nid))
    cand_nodes.sort()
    anc_nodes = [n for _, _, n in cand_nodes[:18]]
    if not anc_nodes:
        return None

    best = None
    for tot_m in (2400.0, 3200.0, 4000.0, 4800.0):
        up_m = tot_m * u_anc_frac
        dn_m = tot_m * (1.0 - u_anc_frac)
        for nid in anc_nodes:
            ups = walks_from_node(rev_g, nid, target_length_m=up_m, max_walks=45, max_depth=105)
            dns = walks_from_node(road.graph, nid, target_length_m=dn_m, max_walks=45, max_depth=105)
            up_scored = []
            for uw in ups:
                if not uw:
                    continue
                fwd_up = [(v, u, k) for (u, v, k) in reversed(uw)]
                uxy = walk_to_polyline(road.graph, fwd_up)
                sc_u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(uxy, axis=0), axis=1))])
                if sc_u[-1] < 0.6 * up_m:
                    continue
                sg_u = (u_norm[:q_mid + 1] / max(u_anc_frac, 1e-4)) * sc_u[-1]
                iu = np.column_stack([np.interp(sg_u, sc_u, uxy[:, 0]), np.interp(sg_u, sc_u, uxy[:, 1])])
                up_scored.append((_kendall_procrustes_error(vo_q[:q_mid + 1], iu), fwd_up, uxy))
            up_scored.sort(key=lambda x: x[0])

            dn_scored = []
            for dw in dns:
                if not dw:
                    continue
                dxy = walk_to_polyline(road.graph, dw)
                sc_d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dxy, axis=0), axis=1))])
                if sc_d[-1] < 0.6 * dn_m:
                    continue
                sg_d = ((u_norm[q_mid:] - u_anc_frac) / max(1.0 - u_anc_frac, 1e-4)) * sc_d[-1]
                idn = np.column_stack([np.interp(sg_d, sc_d, dxy[:, 0]), np.interp(sg_d, sc_d, dxy[:, 1])])
                dn_scored.append((_kendall_procrustes_error(vo_q[q_mid:], idn), dw, dxy))
            dn_scored.sort(key=lambda x: x[0])

            for _, fwd_up, uxy in up_scored[:8]:
                for _, dw, dxy in dn_scored[:8]:
                    if fwd_up[-1][0] == dw[0][1]:
                        continue
                    w_xy = np.vstack([uxy, dxy[1:]])
                    sc_c = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w_xy, axis=0), axis=1))])
                    sg = u_norm * sc_c[-1]
                    ixy = np.column_stack([np.interp(sg, sc_c, w_xy[:, 0]), np.interp(sg, sc_c, w_xy[:, 1])])
                    lm_errs = [
                        float(np.hypot(
                            ixy[int(np.argmin(np.abs(q_ts_arr - lt))), 0] - lxy[0],
                            ixy[int(np.argmin(np.abs(q_ts_arr - lt))), 1] - lxy[1],
                        ))
                        for lt, lxy in lm_xys
                    ]
                    mean_lm = float(np.mean(lm_errs))
                    if mean_lm > 450.0:
                        continue
                    kf = _kendall_procrustes_error(vo_q, ixy)
                    if kf > 0.25:
                        continue
                    tot_e, maj_e = 0.0, 0.0
                    for eu, ev, ek in fwd_up + dw:
                        ed = road.graph.edges[eu, ev, ek]
                        el = float(ed.get("length", 0.0))
                        hw = ed.get("highway", "")
                        if isinstance(hw, list):
                            hw = hw[0] if hw else ""
                        tot_e += el
                        if hw in _MAJOR_HIGHWAYS:
                            maj_e += el
                    maj_f = maj_e / max(tot_e, 1.0)
                    obj = kf + mean_lm / 2200.0 - 0.08 * maj_f
                    if best is None or obj < best[0]:
                        best = (obj, kf, mean_lm, maj_f, float(sc_c[-1]), ixy)

    if best is None:
        return None
    _, kf, mean_lm, maj_f, w_len, win_ixy = best
    out_ll = np.asarray(xy_to_latlon(win_ixy, road.crs), dtype=np.float64)
    return out_ll, {
        "pois": [u[1] for u in uniq_ex],
        "n_pois": int(len(uniq_ex)),
        "kendall_procrustes": round(float(kf), 4),
        "mean_poi_error_m": round(float(mean_lm), 1),
        "major_highway_frac": round(float(maj_f), 3),
        "walk_length_m": round(float(w_len), 1),
    }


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
    q_cache: dict | None = None,
) -> tuple[np.ndarray, dict] | None:
    """Localize an unmapped drive when a timestamped frame shows both a street suffix and a named POI.

    Uses Overpass-free Photon forward + reverse lookup to find the intersection where the
    named POI and street-name fragment co-occur within 320 m, then enumerates bidirectional
    OSM walks through that timestamped anchor scored jointly by horizon VPR and VO Procrustes.
    """
    from .net import prefer_reachable_host
    from .osm_data import fetch_city_graph, walk_to_polyline, walks_from_node
    from .position import latlon_to_xy, xy_to_latlon
    from .scene_text import extract_scene_text, is_position_stamp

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
        sess = _CachingSession()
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
            if addr is not None and time.monotonic() >= _PHOTON_DOWN_UNTIL:
                for plat, plon in seen_poi_pts:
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
            if not matches and seen_poi_pts and (addr is None or time.monotonic() < _PHOTON_DOWN_UNTIL):
                # Fallback when Photon reverse is unreachable: single cached Overpass query for
                # the named road inside the metro bbox, matched against all POI locations.
                esc = re.sub(r"([.\\^$*+?{}\[\]|()])", r"\\\1", st_frag).replace('"', '\\"')
                ov_q = (
                    f'[out:json][timeout:25];'
                    f'way["highway"]["name"~"{esc}",i]'
                    f'({clat - 0.22:.4f},{clon - 0.22:.4f},{clat + 0.22:.4f},{clon + 0.22:.4f});'
                    f'out geom;'
                )
                ov = _overpass_json(ov_q, timeout_s=30.0)
                road_pts: list[tuple[str, np.ndarray]] = []
                for el in (ov or {}).get("elements") or []:
                    hname = str((el.get("tags") or {}).get("name") or "")
                    geom = el.get("geometry") or []
                    if st_frag.lower() in hname.lower() and geom:
                        arr = np.array([(float(g["lat"]), float(g["lon"])) for g in geom], dtype=np.float64)
                        road_pts.append((hname, arr))
                for plat, plon in seen_poi_pts:
                    for hname, arr in road_pts:
                        ds = geodesic_distance_m(plat, plon, arr[:, 0], arr[:, 1])
                        k_min = int(np.argmin(ds))
                        d_m = float(ds[k_min])
                        if d_m <= 320.0:
                            rlat, rlon = float(arr[k_min, 0]), float(arr[k_min, 1])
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
    seg = _segment_trajectory(video_path, s0, s1, stride=6, max_width=960, min_rows=20)
    if seg is None:
        return None
    vo_xz, vo_ts_c = seg
    t_start = float(vo_ts_c[0])
    t_end = float(vo_ts_c[-1])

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
        frames_bgr, q_idx, e_anc, device, mode="horizon", batch_size=24,
        query_cache=q_cache, model_name=model_name,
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


_SIGN_NAME_SUFFIX = frozenset({
    "road", "rd", "street", "st", "drive", "dr", "avenue", "ave", "boulevard", "blvd",
    "parkway", "pkwy", "lane", "ln", "way", "exit", "only", "mile", "miles", "next",
})
_SIGN_NAME_PREFIX = frozenset({"north", "south", "east", "west", "n", "s", "e", "w"})


def _sign_core_name(raw: str) -> str | None:
    """Core street name of an exit-sign text ('Belt Line Rd' -> 'Belt Line'), or None."""
    toks = re.findall(r"[A-Za-zÀ-ÿ]+", raw or "")
    while toks and (toks[-1].lower() in _SIGN_NAME_SUFFIX or len(toks[-1]) <= 2):
        toks.pop()
    while toks and toks[0].lower() in _SIGN_NAME_PREFIX:
        toks.pop(0)
    if not toks or sum(len(t) for t in toks) < 5 or len(toks) > 4:
        return None
    return " ".join(toks)


def _overpass_json(query: str, *, timeout_s: float = 120.0) -> dict | None:
    """POST an Overpass QL query to the public mirrors; successful answers are cached on disk."""
    import requests
    from .net import OVERPASS_MIRRORS

    env = os.environ.get("MONO_OSM_HTTP_CACHE")
    root = Path(env) if env else Path.home() / ".cache" / "monocular_osm" / "http"
    path = root / f"ovp_{hashlib.sha256(query.encode('utf-8')).hexdigest()[:24]}.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    for ep in OVERPASS_MIRRORS:
        try:
            resp = requests.post(
                ep.rstrip("/") + "/interpreter", data={"data": query},
                timeout=(8, timeout_s), headers={"User-Agent": "MonocularOSMLocalization/1.0"},
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            if data.get("remark"):
                continue
            root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, path)
            return data
        except Exception:
            continue
    return None


def _segment_intersections(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    out = []
    for i in range(len(a) - 1):
        p, r = a[i], a[i + 1] - a[i]
        for j in range(len(b) - 1):
            q, s = b[j], b[j + 1] - b[j]
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-9:
                continue
            qp = q - p
            t = (qp[0] * s[1] - qp[1] * s[0]) / den
            u = (qp[0] * r[1] - qp[1] * r[0]) / den
            if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                out.append(p + t * r)
    return out


def _motorway_crossings(
    cores: list[str],
    center: tuple[float, float],
    radius_m: float = 50000.0,
) -> dict[str, list[tuple[float, float, str]]]:
    """Where streets named on exit signs cross a motorway/trunk: ``{core: [(lat, lon, ref)]}``.

    One Overpass query fetches the named streets inside the metro radius and the
    motorway/trunk ways within 250 m of them; their planar intersections are the
    exits, each tagged with the highway ``ref`` (e.g. 'I 45') so a sign chain can be
    required to lie on one highway.
    """
    cores = sorted({c for c in cores if c})
    if not cores:
        return {}
    alt = "|".join(re.escape(c).replace("\\ ", " ") for c in cores)
    suffix = "( (Road|Rd|Street|St|Drive|Dr|Avenue|Ave|Boulevard|Blvd|Parkway|Pkwy|Lane|Ln|Way))?"
    prefix = "((North|South|East|West|N|S|E|W) )?"
    query = (
        f'[out:json][timeout:110];'
        f'way["highway"]["name"~"^{prefix}({alt}){suffix}$",i]'
        f'(around:{int(radius_m)},{center[0]:.5f},{center[1]:.5f})->.n;'
        f'way(around.n:250)["highway"~"^(motorway|trunk)$"]->.h;'
        f'.n out tags geom;.h out tags geom;'
    )
    data = _overpass_json(query)
    if not data:
        return {}
    lf = LocalFrame(float(center[0]), float(center[1]))
    named, hws = [], []
    for el in data.get("elements") or []:
        tg = el.get("tags") or {}
        geom = el.get("geometry") or []
        if len(geom) < 2:
            continue
        g = np.array([[p["lat"], p["lon"]] for p in geom], dtype=np.float64)
        xy = np.column_stack(lf.to_xy(g[:, 0], g[:, 1]))
        if tg.get("highway") in ("motorway", "trunk"):
            hws.append((str(tg.get("ref") or tg.get("name") or f"way{el.get('id')}"), xy))
        else:
            named.append((str(tg.get("name") or ""), xy))
    out: dict[str, list[tuple[float, float, str]]] = {}
    for nm, nxy in named:
        key = next((c for c in cores if c.casefold() in nm.casefold()), None)
        if key is None:
            continue
        nlo, nhi = nxy.min(axis=0) - 30.0, nxy.max(axis=0) + 30.0
        for ref, hxy in hws:
            if (hxy.min(axis=0) > nhi).any() or (hxy.max(axis=0) < nlo).any():
                continue
            for pt in _segment_intersections(nxy, hxy):
                la, lo = lf.to_latlon(float(pt[0]), float(pt[1]))
                lst = out.setdefault(key, [])
                if all(c[2] != ref or geodesic_distance_m(la, lo, c[0], c[1]) > 350.0 for c in lst):
                    lst.append((float(la), float(lo), ref))
    return out


def _localize_timestamped_highway_spine(
    video_path: Path,
    city_center: tuple[float, float],
    data_dir: Path,
    n_queries: int,
    *,
    q_ts: np.ndarray | None = None,
    seed_around: tuple[float, float, float] | None = None,
    ref_xy: np.ndarray | None = None,
    sims_h: np.ndarray | None = None,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    ocr_engine: str = "rapidocr",
    speed_mult: float = 1.0,
) -> tuple[np.ndarray, dict] | None:
    """Localize a low-cosine highway drive via a colinear chain of timestamped exit signs + OSRM + VO."""
    from rapidfuzz.fuzz import partial_ratio
    from .location_prior import _GENERIC
    from .net import prefer_reachable_host
    from .scene_text import extract_scene_text, is_position_stamp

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
    raw_items: list[tuple[float, float, str]] = []
    for d in dets:
        conf = float(getattr(d, "confidence", 0.0) or 0.0)
        raw = str(getattr(d, "text", "") or "").strip()
        t_s = float(getattr(d, "t_sec", 0.0) or 0.0)
        if conf < 0.76 or not raw or is_position_stamp(raw) or _CLOCK_NOISE_RE.search(raw) or _is_hud_or_camera_text(raw):
            continue
        if s1 is not None and not (s0 - 1.0 <= t_s <= s1 + 1.0):
            continue
        if sum(c.isalpha() for c in raw) >= 4 and len(raw) <= 32:
            if not any(abs(t_s - pt) < 18.0 and raw.casefold() == pr.casefold() for pt, _, pr in raw_items):
                raw_items.append((t_s, conf, raw))

    if len(raw_items) < 2:
        return None

    # Keep road-suffix / multi-word highway exit candidates prioritized if > 28 raw OCR items exist.
    def _sign_priority(item: tuple[float, float, str]) -> tuple[int, float]:
        toks = [w.lower() for w in re.findall(r"[A-Za-z]+", item[2])]
        has_rd = int(any(t in _ROAD_SUFFIX_WORDS or t in {"bridge", "ferry", "junction", "loop"} for t in toks))
        multi = int(len(toks) >= 2)
        return (2 * has_rd + multi, item[1])

    if len(raw_items) > 28:
        raw_items = sorted(sorted(raw_items, key=_sign_priority, reverse=True)[:28], key=lambda x: x[0])
    else:
        raw_items = sorted(raw_items, key=lambda x: x[0])

    allowed_vals = {
        "motorway", "motorway_junction", "motorway_link",
        "trunk", "trunk_link", "primary", "primary_link",
        "secondary", "secondary_link", "tertiary", "unclassified",
        "residential", "suburb", "town", "quarter", "station", "park",
        "administrative", "neighbourhood", "village", "locality", "city_district",
    }
    sign_noise = {"exit", "salida", "ausfahrt", "sortie", "next", "only", "mile", "miles"}
    clat, clon = float(city_center[0]), float(city_center[1])
    bbox_str = f"{clon - 0.48:.4f},{clat - 0.48:.4f},{clon + 0.48:.4f},{clat + 0.48:.4f}"
    # Each entry: (t_sec, raw_label, [(lat, lon, matched_name), ...]); a name of the form
    # 'core@ref' carries the motorway ref of an exact OSM street/motorway crossing.
    obs_crossings: list[tuple[float, str, list[tuple[float, float, str]]]] = []
    cores_by_item = [(t_s, raw_txt, _sign_core_name(raw_txt)) for t_s, _, raw_txt in raw_items]
    try:
        crossings = _motorway_crossings([c for _, _, c in cores_by_item if c], city_center, 55000.0)
    except Exception:
        crossings = {}
    seen_cores_obs: set[str] = set()
    for t_s, raw_txt, core in cores_by_item:
        pts = crossings.get(core) if core else None
        # An exit name re-read later (repeat signs, gantries at the exit itself) adds no
        # new position; keep its first sighting, the advance sign.
        if pts and core.casefold() not in seen_cores_obs:
            seen_cores_obs.add(core.casefold())
            obs_crossings.append((t_s, raw_txt, [(la, lo, f"{core}@{ref}") for la, lo, ref in pts[:24]]))

    min_chain_len = 2 if seed_around is not None else 3

    def _build_top_chains(obs_list_in: list[tuple[float, str, list[tuple[float, float, str]]]]):
        if len(obs_list_in) < 2:
            return []
        lf_metro = LocalFrame(clat, clon)
        obs_xy: list[np.ndarray] = [
            np.column_stack(lf_metro.to_xy([c[0] for c in cs], [c[1] for c in cs]))
            for _, _, cs in obs_list_in
        ]
        n_obs = len(obs_list_in)
        dp_chains: dict[tuple[int, int], tuple[int, float, np.ndarray | None, float, list[tuple[int, int]]]] = {}
        for k in range(n_obs):
            for c in range(len(obs_list_in[k][2])):
                dp_chains[(k, c)] = (1, 0.0, None, 0.0, [(k, c)])

        for k2 in range(1, n_obs):
            t2 = obs_list_in[k2][0]
            for c2 in range(len(obs_list_in[k2][2])):
                xy2 = obs_xy[k2][c2]
                for k1 in range(k2):
                    t1 = obs_list_in[k1][0]
                    dt_real = (t2 - t1) * max(1.0, float(speed_mult))
                    if dt_real < 25.0:
                        continue
                    for c1 in range(len(obs_list_in[k1][2])):
                        xy1 = obs_xy[k1][c1]
                        ref1 = obs_list_in[k1][2][c1][2].partition("@")[2]
                        ref2 = obs_list_in[k2][2][c2][2].partition("@")[2]
                        if ref1 and ref2 and ref1 != ref2:
                            continue
                        vec = xy2 - xy1
                        dist = float(np.hypot(vec[0], vec[1]))
                        if dist < 600.0:
                            continue
                        spd = dist / dt_real
                        if not (9.0 <= spd <= 42.0):
                            continue
                        u_step = vec / dist
                        prev_len, prev_sc, prev_u, prev_spd, prev_nodes = dp_chains[(k1, c1)]
                        if any(
                            float(np.linalg.norm(xy2 - obs_xy[pk][pc])) < 600.0
                            for pk, pc in prev_nodes
                        ):
                            continue
                        if prev_u is not None:
                            cos_b = float(np.dot(prev_u, u_step))
                            spd_rat = spd / max(prev_spd, 1e-3)
                            if cos_b < 0.78 or not (0.42 <= spd_rat <= 2.4):
                                continue
                            edge_bonus = 1.0 + 0.35 * cos_b - 0.12 * abs(np.log(spd_rat))
                        else:
                            edge_bonus = 1.0
                        cand_len = prev_len + 1
                        cand_sc = prev_sc + edge_bonus
                        cur_len, cur_sc, _, _, _ = dp_chains[(k2, c2)]
                        if cand_len > cur_len or (cand_len == cur_len and cand_sc > cur_sc):
                            dp_chains[(k2, c2)] = (cand_len, cand_sc, u_step, spd, prev_nodes + [(k2, c2)])

        valid_chains = []
        for state, (c_len, c_sc, _, _, nodes) in dp_chains.items():
            if c_len < min_chain_len:
                continue
            if c_len == 2 and seed_around is not None:
                (k_a, c_a), (k_b, c_b) = nodes[0], nodes[-1]
                pa = obs_list_in[k_a][2][c_a]
                pb = obs_list_in[k_b][2][c_b]
                if (obs_list_in[k_b][0] - obs_list_in[k_a][0]) * max(1.0, float(speed_mult)) < 75.0:
                    continue
                if (
                    geodesic_distance_m(seed_around[0], seed_around[1], pa[0], pa[1]) > 16000.0
                    and geodesic_distance_m(seed_around[0], seed_around[1], pb[0], pb[1]) > 16000.0
                ):
                    continue
            chain_ref = obs_list_in[nodes[0][0]][2][nodes[0][1]][2].partition("@")[2]
            support = 0
            if chain_ref:
                chain_cores = {obs_list_in[k][2][c][2].partition("@")[0].casefold() for k, c in nodes}
                node_xy = np.array([obs_xy[k][c] for k, c in nodes])
                seen_cores: set[str] = set()
                for k_o, (_, _, cands_o) in enumerate(obs_list_in):
                    core_o = cands_o[0][2].partition("@")[0].casefold()
                    if core_o in chain_cores or core_o in seen_cores:
                        continue
                    for c_o, cand in enumerate(cands_o):
                        if cand[2].partition("@")[2] != chain_ref:
                            continue
                        if float(np.min(np.linalg.norm(node_xy - obs_xy[k_o][c_o], axis=1))) <= 6000.0:
                            seen_cores.add(core_o)
                            support += 1
                            break
            valid_chains.append((c_len, c_sc, nodes, support))

        if not valid_chains:
            return []
        valid_chains.sort(key=lambda x: (-x[0], -x[3], -x[1]))
        seen_chain_keys: set[tuple] = set()
        uniq_chains = []
        for ch in valid_chains:
            ch_key = tuple(round(float(v), 4) for k, c in ch[2] for v in obs_list_in[k][2][c][:2])
            if ch_key not in seen_chain_keys:
                seen_chain_keys.add(ch_key)
                uniq_chains.append(ch)
        max_found_len = uniq_chains[0][0]
        return [ch for ch in uniq_chains if ch[0] >= max(min_chain_len, max_found_len - 1)][:6]

    obs_list = obs_crossings
    top_chains = _build_top_chains(obs_crossings) if len({o[1].casefold() for o in obs_crossings}) >= min_chain_len else []
    if not top_chains:
        obs_list = []
        with prefer_reachable_host("https://photon.komoot.io"):
            sess = _CachingSession()
            sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
            for t_s, _, raw_txt in raw_items:
                words = [
                    w for w in re.findall(r"[A-Za-zÀ-ÿ]+", raw_txt)
                    if len(w) >= 2 and w.lower() not in sign_noise
                ]
                substantive = [w for w in words if len(w) >= 3 and w.lower() not in _GENERIC and w.lower() not in _ROAD_SUFFIX_WORDS]
                if not substantive:
                    continue
                full_q = " ".join(words)
                queries = [full_q]
                if len(substantive) >= 2:
                    stem_q = " ".join(substantive)
                    if stem_q.casefold() != full_q.casefold():
                        queries.append(stem_q)
                elif len(substantive[0]) >= 6 and substantive[0].casefold() != full_q.casefold():
                    queries.append(substantive[0])

                clusters_for_sign: list[tuple[float, float, str]] = []
                for qi, q_str in enumerate(queries):
                    rj = _photon_get_json(
                        sess,
                        "https://photon.komoot.io/api/",
                        params={"q": q_str, "bbox": bbox_str, "limit": 28},
                        timeout=12.0,
                    )
                    if not rj:
                        continue
                    raw_hits: list[tuple[float, float, str]] = []
                    for f in rj.get("features") or []:
                        props = f.get("properties") or {}
                        oval = str(props.get("osm_value") or "")
                        nm = str(props.get("name") or "")
                        coords = (f.get("geometry") or {}).get("coordinates") or []
                        if oval not in allowed_vals or len(coords) < 2 or not nm:
                            continue
                        flon, flat = float(coords[0]), float(coords[1])
                        if geodesic_distance_m(clat, clon, flat, flon) > 58000.0:
                            continue
                        if qi == 0 and partial_ratio(q_str.lower(), nm.lower()) < 78.0:
                            continue
                        if qi > 0 and not all(s.lower() in nm.lower() for s in substantive):
                            continue
                        raw_hits.append((flat, flon, nm))
                    for flat, flon, nm in raw_hits:
                        if any(geodesic_distance_m(flat, flon, c[0], c[1]) <= 1800.0 for c in clusters_for_sign):
                            continue
                        grp = [(la, lo) for la, lo, _ in raw_hits if geodesic_distance_m(flat, flon, la, lo) <= 1800.0]
                        clusters_for_sign.append((
                            float(np.median([p[0] for p in grp])),
                            float(np.median([p[1] for p in grp])),
                            nm,
                        ))
                        if len(clusters_for_sign) >= 8:
                            break
                    if clusters_for_sign:
                        break
                if clusters_for_sign:
                    obs_list.append((t_s, full_q, clusters_for_sign))
        top_chains = _build_top_chains(obs_list)

    if not top_chains:
        return None

    vo_stride = max(1, int(round(8.0 / max(1.0, float(speed_mult)))))
    seg = _segment_trajectory(video_path, s0, s1, stride=vo_stride, max_width=960,
                              min_rows=25, speed_mult=speed_mult)
    if seg is None:
        return None
    vo_xz, vo_ts = seg
    t_start = float(vo_ts[0])
    t_end = float(vo_ts[-1])

    vo_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(vo_xz, axis=0), axis=1))])
    if float(vo_cum[-1]) < 1e-3:
        return None
    if q_ts is not None and len(q_ts) == n_queries and len(vo_ts) >= 2:
        u_q = np.interp(np.clip(np.asarray(q_ts, dtype=np.float64), t_start, t_end), vo_ts, vo_cum)
    else:
        u_q = np.interp(np.linspace(t_start, t_end, max(2, int(n_queries))), vo_ts, vo_cum)
    u_span = max(float(u_q[-1] - u_q[0]), 1e-6)
    u_norm = (u_q - u_q[0]) / u_span
    vo_q = np.column_stack([
        np.interp(u_q, vo_cum, vo_xz[:, 0]),
        np.interp(u_q, vo_cum, vo_xz[:, 1]),
    ])

    dur_real_s = max(90.0, (t_end - t_start) * max(1.0, float(speed_mult)))
    prom_h = None
    if sims_h is not None and ref_xy is not None and len(ref_xy) >= 20:
        prom_h = sims_h - 0.80 * np.median(sims_h, axis=0, keepdims=True) - 0.20 * np.median(sims_h, axis=1, keepdims=True)

    candidates_out: list[tuple[int, float, float, np.ndarray, str, float]] = []
    with prefer_reachable_host("https://router.project-osrm.org") as addr:
        if addr is None:
            return None
        sess = _CachingSession()
        sess.headers["User-Agent"] = "MonocularOSMLocalization/1.0"
        for c_len, _, nodes, support in top_chains:
            anc_t = np.array([obs_list[k][0] for k, _ in nodes], dtype=np.float64)
            anc_pts = [obs_list[k][2][c] for k, c in nodes]
            anc_lbl = "->".join(p[2] for p in anc_pts)
            p_first, p_last = anc_pts[0], anc_pts[-1]
            lf = LocalFrame(0.5 * (p_first[0] + p_last[0]), 0.5 * (p_first[1] + p_last[1]))
            ref_xy_m = np.column_stack(lf.to_xy(ref_xy[:, 0], ref_xy[:, 1])) if prom_h is not None else None
            anc_xy = np.array([lf.to_xy(p[0], p[1]) for p in anc_pts], dtype=np.float64)
            u_dir = (anc_xy[-1] - anc_xy[0]) / max(float(np.linalg.norm(anc_xy[-1] - anc_xy[0])), 1.0)
            pad_up_m = max(6500.0, 32.0 * max(0.0, float(anc_t[0] - t_start)) * max(1.0, float(speed_mult)))
            pad_dn_m = max(6500.0, 32.0 * max(0.0, float(t_end - anc_t[-1])) * max(1.0, float(speed_mult)))
            up_lat, up_lon = lf.to_latlon(*(anc_xy[0] - min(pad_up_m, 12000.0) * u_dir))
            dn_lat, dn_lon = lf.to_latlon(*(anc_xy[-1] + min(pad_dn_m, 12000.0) * u_dir))
            try:
                rj = sess.get(
                    f"https://router.project-osrm.org/route/v1/driving/{up_lon:.5f},{up_lat:.5f};{dn_lon:.5f},{dn_lat:.5f}",
                    params={"alternatives": "2", "overview": "full", "geometries": "geojson"},
                    timeout=12,
                ).json()
            except Exception:
                continue

            u_anc = np.interp(np.clip(anc_t, t_start, t_end), vo_ts, vo_cum)
            for rt in rj.get("routes") or []:
                coords = ((rt.get("geometry") or {}).get("coordinates")) or []
                if len(coords) < 6:
                    continue
                pts_ll = np.asarray(coords, dtype=np.float64)[:, [1, 0]]
                pts_xy = np.column_stack(lf.to_xy(pts_ll[:, 0], pts_ll[:, 1]))
                s_d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_xy, axis=0), axis=1))])
                # Verify all chain signs project near this motorway spine in strictly increasing order.
                s_anc = []
                perp_ok = True
                max_perp_m = 750.0 if c_len >= 3 else 2800.0
                for ax, ay in anc_xy:
                    d_p = np.hypot(pts_xy[:, 0] - ax, pts_xy[:, 1] - ay)
                    min_i = int(np.argmin(d_p))
                    if float(d_p[min_i]) > max_perp_m:
                        perp_ok = False
                        break
                    s_anc.append(float(s_d[min_i]))
                if not perp_ok:
                    continue
                s_anc_arr = np.asarray(s_anc, dtype=np.float64)
                if np.any(np.diff(s_anc_arr) < 400.0):
                    continue

                sg_list: list[np.ndarray] = []
                if c_len >= 3 and bool(np.all(np.diff(u_anc) > 1e-6)):
                    # >= 3 chronological crossings: piecewise-linear map from VO arclength to
                    # spine arclength through the anchors (absorbs speed changes between exits),
                    # extrapolated with the mean anchor slope. Advance exit signs stand
                    # ~0.3-1.5 km before the crossing, so the shared offset is searched.
                    glob_b = float((s_anc_arr[-1] - s_anc_arr[0]) / (u_anc[-1] - u_anc[0]))
                    for off in (300.0, 650.0, 1000.0, 1350.0):
                        tgt = s_anc_arr - off
                        sg = np.interp(u_q, u_anc, tgt)
                        lo_m = u_q < u_anc[0]
                        hi_m = u_q > u_anc[-1]
                        sg[lo_m] = tgt[0] - glob_b * (u_anc[0] - u_q[lo_m])
                        sg[hi_m] = tgt[-1] + glob_b * (u_q[hi_m] - u_anc[-1])
                        if float(sg[0]) < -500.0 or float(sg[-1]) > float(s_d[-1]) + 500.0:
                            continue
                        sg_list.append(np.clip(sg, 0.0, float(s_d[-1])))
                elif c_len < 3:
                    a_rel = (u_anc - float(u_q[0])) / u_span
                    s1_m = float(s_anc_arr[0])
                    for s_start in np.linspace(max(0.0, s1_m - 5500.0), max(0.0, s1_m - 800.0), 14):
                        for total_l in np.linspace(max(4500.0, 14.0 * dur_real_s), 28.0 * dur_real_s, 14):
                            if float(s_start + total_l) > float(s_d[-1]):
                                continue
                            pred_anc_s = float(s_start) + a_rel * float(total_l)
                            if not (s_anc_arr[0] - 2200.0 <= pred_anc_s[0] <= s_anc_arr[0] + 400.0):
                                continue
                            if not (s_anc_arr[-1] - 3500.0 <= pred_anc_s[-1] <= s_anc_arr[-1] + 600.0):
                                continue
                            sg_list.append(float(s_start) + u_norm * float(total_l))

                for sg in sg_list:
                    c_xy = np.column_stack([np.interp(sg, s_d, pts_xy[:, 0]), np.interp(sg, s_d, pts_xy[:, 1])])
                    k_err = _kendall_procrustes_error(vo_q, c_xy)
                    ndp = 0.0
                    if prom_h is not None and ref_xy_m is not None:
                        ndp, _ = _score_walk_norm_dp(c_xy, ref_xy_m, prom_h, corridor_m=60.0)
                    c_ll = np.column_stack(lf.to_latlon(c_xy[:, 0], c_xy[:, 1]))
                    candidates_out.append((c_len + support, k_err, ndp, c_ll, anc_lbl, float(sg[-1] - sg[0])))

    if not candidates_out:
        return None
    best_chain_m = max(it[0] for it in candidates_out)
    pool_m = [it for it in candidates_out if it[0] == best_chain_m]
    min_k = min(it[1] for it in pool_m)
    # Three chronological crossings of one highway plus an off-chain board name on it
    # pin the route by text alone; VO shape then only refines the longitudinal offset.
    max_k_allowed = 0.50 if best_chain_m >= 4 else (0.26 if best_chain_m >= 3 else 0.22)
    if min_k > max_k_allowed:
        return None
    near_k = [it for it in pool_m if it[1] <= min_k + 0.030]
    win = max(near_k, key=lambda it: 6.0 * it[2] - 4.0 * it[1])
    return win[3], {
        "signs": win[4],
        "n_signs": int(best_chain_m),
        "kendall_procrustes": round(float(win[1]), 4),
        "norm_dp": round(float(win[2]), 4),
        "spine_length_m": round(win[5], 1),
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
    from concurrent.futures import ThreadPoolExecutor

    cache_dir = Path(cache_dir)
    global_emb_dir = str(cache_dir.parent / f"_global_photo_emb_{model_name}")
    embs, xys = [], []
    provider_counts: dict[str, int] = {}
    listings: dict[str, dict] = {}

    if source == "union":
        sources = ("mapillary", "panoramax", "kartaview")
    else:
        sources = (source,)

    def _list_one(src: str) -> tuple[str, Path, list, dict]:
        sub_dir = cache_dir if (len(sources) == 1 and src == source) else (cache_dir / src)
        tok = token if src == "mapillary" else None
        if src == "mapillary" and not tok and not kv.has_mapillary_cache(str(sub_dir)):
            return src, sub_dir, [], {}
        kv.LAST_FETCH_STATS = {}
        refs = kv._fetch_refs_for(
            src, center, radius_m, str(sub_dir), cap, tok,
            spatial_dedup_m=spatial_dedup_m,
        )
        lstats = dict(kv.LAST_FETCH_STATS) if (src == "mapillary" and kv.LAST_FETCH_STATS) else {}
        return src, sub_dir, refs or [], lstats

    def _embed_one(src: str, sub_dir: Path, refs: list, lstats: dict):
        import inspect
        if lstats:
            listings[src] = lstats
        if not refs:
            provider_counts[src] = 0
            return
        extra_kw = {}
        try:
            sig_params = inspect.signature(kv._embed_refs_streaming).parameters
            if "global_emb_dir" in sig_params:
                extra_kw["global_emb_dir"] = global_emb_dir
            if "id_prefix" in sig_params:
                extra_kw["id_prefix"] = src
        except Exception:
            pass
        e, xy = kv._embed_refs_streaming(
            refs, device, str(sub_dir), model_name=model_name, batch_size=batch_size,
            **extra_kw,
        )
        if e is not None and xy is not None and len(xy):
            embs.append(e)
            xys.append(np.asarray(xy, dtype=np.float64))
            provider_counts[src] = int(len(xy))
        else:
            provider_counts[src] = 0

    if len(sources) > 1:
        listed_by_src: dict[str, tuple[Path, list, dict]] = {}
        with ThreadPoolExecutor(max_workers=len(sources)) as ex:
            futs = {ex.submit(_list_one, s): s for s in sources}
            for fut, s in futs.items():
                try:
                    _, sub_dir, refs, lstats = fut.result()
                    listed_by_src[s] = (sub_dir, refs, lstats)
                except Exception as exc:
                    print(f"      -> [metro-dense] {s} listing failed: {type(exc).__name__}: {exc}")
                    provider_counts[s] = 0
        for s in sources:
            if s not in listed_by_src:
                continue
            sub_dir, refs, lstats = listed_by_src[s]
            try:
                _embed_one(s, sub_dir, refs, lstats)
            except Exception as exc:
                print(f"      -> [metro-dense] {s} embed failed: {type(exc).__name__}: {exc}")
                provider_counts[s] = 0
    else:
        for src in sources:
            try:
                _, sub_dir, refs, lstats = _list_one(src)
                _embed_one(src, sub_dir, refs, lstats)
            except Exception as exc:
                print(f"      -> [metro-dense] {src} fetch/embed failed: {type(exc).__name__}: {exc}")
                provider_counts[src] = 0

    total_primary = sum(provider_counts.values())
    if auto_fallback and source != "union" and total_primary < fallback_min_refs:
        extras = [s for s in ("panoramax", "kartaview") if s not in provider_counts]
        listed_extra: dict[str, tuple[Path, list, dict]] = {}
        if len(extras) > 1:
            with ThreadPoolExecutor(max_workers=len(extras)) as ex:
                futs = {ex.submit(_list_one, s): s for s in extras}
                for fut, s in futs.items():
                    try:
                        _, sub_dir, refs, lstats = fut.result()
                        listed_extra[s] = (sub_dir, refs, lstats)
                    except Exception as exc:
                        print(f"      -> [metro-dense] fallback {s} failed: {type(exc).__name__}: {exc}")
        elif len(extras) == 1:
            s = extras[0]
            try:
                _, sub_dir, refs, lstats = _list_one(s)
                listed_extra[s] = (sub_dir, refs, lstats)
            except Exception as exc:
                print(f"      -> [metro-dense] fallback {s} failed: {type(exc).__name__}: {exc}")
        for extra_src in extras:
            if extra_src not in listed_extra:
                continue
            sub_dir, refs, lstats = listed_extra[extra_src]
            try:
                _embed_one(extra_src, sub_dir, refs, lstats)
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
                  device: str, *, decoder: str | None = None,
                  motion_weights: np.ndarray | None = None,
                  query_frames: Any = None) -> tuple[np.ndarray, str]:
    """Decode a query-reference similarity matrix using the active sequence decoder."""
    from . import components as _comp

    eff = str(decoder).strip().lower() if decoder is not None else _comp.get_active_component("sequence_decoder", "viterbi")
    if eff not in {"viterbi", "argmax"}:
        return kv._run_sequence_decoder(
            sims, ref_xy, float(dt_s), decoder=eff, device=device,
            motion_weights=motion_weights, query_frames=query_frames,
        )
    if eff == "argmax":
        return np.asarray(sims).argmax(axis=1).astype(np.int32), "argmax"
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
    traj_backend: str | None = None,
    sequence_decoder: str | None = None,
    zero_ref_fallback: str | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict]:
    """Unified metro-scale Pass-1 + multi-hypothesis corridor Pass-2 VPR localizer."""
    from . import components as _comp

    eff_decoder = (
        sequence_decoder
        if sequence_decoder is not None
        else ("argmax" if not sequence_decode else _comp.get_active_component("sequence_decoder", "viterbi"))
    )
    eff_fallback = (
        zero_ref_fallback
        if zero_ref_fallback is not None
        else _comp.get_active_component("zero_ref_fallback", "none")
    )
    with _comp.active_components(
        ocr=ocr_engine,
        trajectory=traj_backend,
        vpr_backbone=model_name,
        ref_provider=source,
        sequence_decoder=eff_decoder,
        zero_ref_fallback=eff_fallback,
    ):
        return _run_metro_dense_vpr_impl(
            frames_bgr,
            timestamps,
            city=city,
            city_center=city_center,
            seed_around=seed_around,
            video_title=video_title,
            video_description=video_description,
            video_path=video_path,
            vo_start_sec=vo_start_sec,
            vo_end_sec=vo_end_sec,
            ocr_engine=ocr_engine,
            data_dir=data_dir,
            shared_cache_root=shared_cache_root,
            metro_radius_m=metro_radius_m,
            metro_cap=metro_cap,
            spatial_dedup_m=spatial_dedup_m,
            corridor_radius_m=corridor_radius_m,
            corridor_max_discs=corridor_max_discs,
            corridor_disc_cap=corridor_disc_cap,
            n_query=n_query,
            source=source,
            token=token,
            device=device,
            model_name=model_name,
            query_mode=query_mode,
            query_batch_size=query_batch_size,
            query_cache=query_cache,
            sequence_decode=bool(sequence_decode and eff_decoder != "argmax"),
            query_dt_s=query_dt_s,
            auto_fallback_sources=auto_fallback_sources,
            zero_ref_fallback=eff_fallback,
        )


def _run_metro_dense_vpr_impl(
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
    zero_ref_fallback: str = "none",
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict]:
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
                center=city_center, radius_m=3500.0, max_regions=8,
                max_km_from_city=65.0,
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
    outer_thresh_m = min(9000.0, 0.55 * float(metro_radius_m))
    for label, rc, r_m in extra_targets:
        if any(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) < 1500.0
               for prev in deduped_targets):
            continue
        dist_city = float(geodesic_distance_m(city_center[0], city_center[1], rc[0], rc[1]))
        is_outer = dist_city > outer_thresh_m
        if not is_outer and label != "coarse_seed":
            if inner_kept >= 4:
                continue
            inner_kept += 1
        eff_r = float(r_m)
        if is_outer and label != "coarse_seed" and not label.startswith("ocr:"):
            # Outer named municipalities (e.g. Mississauga, Monza, Howwood) span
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
        if len(deduped_targets) >= 6:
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
        if zero_ref_fallback and zero_ref_fallback != "none" and video_path is not None:
            from . import components as _comp
            try:
                fb_spec = _comp.get_component("zero_ref_fallback", zero_ref_fallback)
                fb_res = _comp.call_with_compatible_kwargs(
                    fb_spec.factory,
                    Path(video_path),
                    city,
                    city_center,
                    Path(data_dir),
                    frames_bgr=frames_bgr,
                    vo_start_sec=vo_start_sec,
                    vo_end_sec=vo_end_sec,
                    n_query=int(n_query),
                    ocr_engine=ocr_engine,
                )
                if fb_res is not None:
                    fb_ll, fb_conf, fb_diag = fb_res
                    q_fb = np.linspace(0, max(0, len(frames_bgr) - 1), len(fb_ll)).astype(int)
                    diagnostics["status"] = "ok"
                    diagnostics["kept"] = f"zero-ref-fallback:{fb_spec.name}"
                    diagnostics["zero_ref_fallback"] = fb_diag
                    return (q_fb, fb_ll, fb_conf), diagnostics
            except Exception as exc:
                diagnostics["zero_ref_fallback_error"] = f"{type(exc).__name__}: {exc}"
        diagnostics["status"] = "unavailable"
        diagnostics["reason"] = (
            f"only {0 if p1_xy is None else len(p1_xy)} references across metro pool (need 30)"
        )
        return None, diagnostics

    q_idx = np.linspace(0, len(frames_bgr) - 1, min(int(n_query), len(frames_bgr))).astype(int)
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    q_ts = ts_arr[q_idx] if len(ts_arr) > int(q_idx[-1]) else np.arange(len(q_idx), dtype=np.float64) * float(query_dt_s)
    speed_mult = _infer_speed_multiplier(video_title, video_description) if real_video_frames else 1.0
    eff_qdt_s = float(query_dt_s) * speed_mult
    q_ts_eff = (q_ts[0] + (q_ts - q_ts[0]) * speed_mult) if len(q_ts) >= 2 else q_ts
    motion_w, has_parked_frames = (
        _query_motion_weights(frames_bgr, q_idx)
        if real_video_frames else (np.ones(len(q_idx), dtype=np.float64), False)
    )
    moving_mask = motion_w >= 0.65
    if int(np.sum(moving_mask)) < 8:
        moving_mask = np.ones(len(q_idx), dtype=bool)
    mov_idx = q_idx[moving_mask]
    mov_qdt_s = (
        float(np.median(np.diff(q_ts_eff[moving_mask])))
        if int(np.sum(moving_mask)) >= 2 else eff_qdt_s
    )
    mov_qdt_s = max(0.5, mov_qdt_s)
    road_frames_full = _crop_road_frames(frames_bgr, q_idx, left_only=False) if real_video_frames else None
    mov_left_frames = (
        _crop_road_frames(frames_bgr, mov_idx, left_only=True)
        if (real_video_frames and has_parked_frames) else None
    )
    road_q_cache: dict = {}
    mov_q_cache: dict = {}
    diagnostics["speed_multiplier"] = round(float(speed_mult), 2)
    diagnostics["has_parked_frames"] = bool(has_parked_frames)

    from .stages.length_prior import _auto_estimated_length_m

    est_clip_dur_s = max(
        30.0,
        float(vo_end_sec - float(vo_start_sec or 0.0))
        if vo_end_sec is not None
        else float(q_ts[-1] - q_ts[0]) if len(q_ts) >= 2 else 120.0,
    )
    est_clip_len_m = _auto_estimated_length_m(est_clip_dur_s * speed_mult)

    from . import components as _comp
    _active_seq_dec = _comp.get_active_component("sequence_decoder", "viterbi")
    q_frames_seq = (
        [frames_bgr[int(i)] for i in q_idx]
        if (real_video_frames and _active_seq_dec not in {"viterbi", "argmax", "viterbi_kinematic", "safevpr_rerank"})
        else None
    )

    sims_p1, sims_p1_h = _score_queries_multiview(
        frames_bgr, q_idx, p1_emb, device,
        query_mode=query_mode, batch_size=batch_sz,
        q_cache=local_q_cache, model_name=resolved_model,
        enable_multiview=real_video_frames,
    )
    if sequence_decode:
        path_p1, dec_p1 = _decode_exact(
            sims_p1, p1_xy, eff_qdt_s, device, motion_weights=motion_w, query_frames=q_frames_seq,
        )
    else:
        path_p1, dec_p1 = sims_p1.argmax(axis=1).astype(np.int32), "argmax"

    p1_track_xy = p1_xy[path_p1].astype(float)
    p1_track_sims = sims_p1[np.arange(len(q_idx)), path_p1].astype(float)
    p1_center = kv._robust_center(p1_track_xy, p1_track_sims * motion_w)
    p1_med_sim = float(np.median(p1_track_sims)) if len(p1_track_sims) else 0.0

    # Pass-1b adaptive metropolitan-boundary outer ring (20 to 45 km) on abstention:
    # recovers sprawling metropolitan drives just outside the 20 km Pass-1 disc (e.g.
    # Mumbai Atal Setu / Navi Mumbai at 21-22 km from city hall) without diluting Pass-1.
    if real_video_frames and p1_med_sim < 0.162 and float(metro_radius_m) >= 15000.0:
        try:
            from .location_prior import fetch_metro_bbox
            bbox_info = fetch_metro_bbox(
                city,
                cache_path=str(shared_root / "metro_bbox_cache.json"),
                max_radius_m=45_000.0,
            )
            bbox_rad = float((bbox_info or {}).get("radius_m") or 0.0)
            outer_r_m = float(np.clip(max(bbox_rad + 5000.0, float(metro_radius_m) + 15_000.0), float(metro_radius_m) + 8000.0, 45_000.0))
            if outer_r_m > float(metro_radius_m) + 4000.0:
                outer_cap = min(12_000, max(4000, int(metro_cap) // 2))
                outer_dedup = 180.0
                outer_dir = _shared_metro_dir(
                    shared_root, f"{source}_outer_ring", city_center, outer_r_m, outer_cap, outer_dedup
                )
                o_emb, o_xy, o_meta = _fetch_and_embed_region(
                    source, city_center, outer_r_m, outer_dir, outer_cap, token,
                    device, resolved_model, spatial_dedup_m=outer_dedup,
                    batch_size=max(batch_sz, 24),
                    auto_fallback=auto_fallback_sources, fallback_min_refs=200,
                )
                o_meta["role"] = "pass1b_outer_ring"
                o_meta["outer_radius_m"] = outer_r_m
                region_records.append(o_meta)
                if o_emb is not None and o_xy is not None and len(o_xy) >= 30:
                    # Keep outer-ring refs beyond 82% of Pass-1 radius to avoid re-scoring core noise.
                    ring_dist = geodesic_distance_m(city_center[0], city_center[1], o_xy[:, 0], o_xy[:, 1])
                    ring_mask = ring_dist >= 0.82 * float(metro_radius_m)
                    if int(np.sum(ring_mask)) >= 30:
                        r_idx = torch.tensor(np.flatnonzero(ring_mask), dtype=torch.long)
                        r_emb = o_emb.index_select(0, r_idx)
                        r_xy = o_xy[ring_mask]
                        sims_r, sims_r_h = _score_queries_multiview(
                            frames_bgr, q_idx, r_emb, device,
                            query_mode=query_mode, batch_size=batch_sz,
                            q_cache=local_q_cache, model_name=resolved_model,
                            enable_multiview=real_video_frames,
                        )
                        if sequence_decode:
                            path_r, dec_r = _decode_exact(
                                sims_r, r_xy, eff_qdt_s, device, motion_weights=motion_w, query_frames=q_frames_seq,
                            )
                        else:
                            path_r, dec_r = sims_r.argmax(axis=1).astype(np.int32), "argmax"
                        r_tr_xy = r_xy[path_r].astype(float)
                        r_tr_sims = sims_r[np.arange(len(q_idx)), path_r].astype(float)
                        r_med = float(np.median(r_tr_sims)) if len(r_tr_sims) else 0.0
                        r_max = float(np.max(r_tr_sims)) if len(r_tr_sims) else 0.0
                        p1_max = float(np.max(p1_track_sims)) if len(p1_track_sims) else 0.0
                        outer_accept = bool(
                            r_med >= p1_med_sim + 0.012
                            or (r_max >= max(0.25, p1_max + 0.05) and r_med >= p1_med_sim)
                        )
                        diagnostics["pass1b_outer_ring"] = {
                            "outer_radius_m": round(outer_r_m, 1),
                            "n_ring_refs": int(len(r_xy)),
                            "ring_median_sim": round(r_med, 4),
                            "ring_max_sim": round(r_max, 4),
                            "accepted": outer_accept,
                        }
                        if outer_accept:
                            p1_embs.append(r_emb)
                            p1_xys.append(r_xy)
                            p1_emb, p1_xy = _dedup_pool(p1_embs, p1_xys)
                            sims_p1, sims_p1_h = _score_queries_multiview(
                                frames_bgr, q_idx, p1_emb, device,
                                query_mode=query_mode, batch_size=batch_sz,
                                q_cache=local_q_cache, model_name=resolved_model,
                                enable_multiview=real_video_frames,
                            )
                            dec_p1 = f"{dec_r}+outer_ring"
                            p1_track_xy, p1_track_sims = r_tr_xy, r_tr_sims
                            p1_center = kv._robust_center(p1_track_xy, p1_track_sims * motion_w)
                            p1_med_sim = r_med
                            print(
                                f"      -> [metro-dense] accepted Pass-1b outer ring "
                                f"(r={outer_r_m:.0f} m, ring_refs={len(r_xy)}, sim={r_med:.3f}, max={r_max:.3f})"
                            )
        except Exception as exc:
            diagnostics["pass1b_outer_ring_error"] = f"{type(exc).__name__}: {exc}"
            print(f"      -> [metro-dense] Pass-1b outer ring skipped ({type(exc).__name__}: {exc})")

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
                path_aug, dec_aug = _decode_exact(sims_aug, aug_xy, eff_qdt_s, device)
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
                p1_center = kv._robust_center(p1_track_xy, p1_track_sims * motion_w)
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
            if hyp_name.startswith("clue-corridor:") or hyp_name == "moving-clean-corridor":
                # Only augment exploratory clue/moving-clean discs with Panoramax/KartaView when
                # primary Mapillary is genuinely sparse (< 250 refs); never stall on 3,200-image
                # Panoramax downloads over dense distractor hypotheses.
                fb_min = 250 if (auto_fallback_sources and source == "mapillary") else 50
            else:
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
                pth, dec = _decode_exact(s_mat, pxy, eff_qdt_s, device, query_frames=q_frames_seq)
            else:
                pth, dec = s_mat.argmax(axis=1).astype(np.int32), "argmax"
            tr_xy = pxy[pth].astype(float)
            tr_s = s_mat[np.arange(len(q_idx)), pth].astype(float)
            # On dark/night corridors where full-frame warp+crops lacks landmark lock (< 0.215)
            # because pitch-black sky and hood reflections dominate cosine, check sky/hood-stripped
            # horizon similarity and adopt the horizon blend when it achieves much stronger lock.
            if s_mat_h is not None and len(tr_s) >= 8 and float(np.max(tr_s)) < 0.215:
                if sequence_decode:
                    pth_h, _ = _decode_exact(s_mat_h, pxy, eff_qdt_s, device, query_frames=q_frames_seq)
                else:
                    pth_h = s_mat_h.argmax(axis=1).astype(np.int32)
                tr_sh = s_mat_h[np.arange(len(q_idx)), pth_h].astype(float)
                if (
                    float(np.max(tr_sh)) >= float(np.max(tr_s)) + 0.035
                    and float(np.median(tr_sh)) >= float(np.median(tr_s)) - 0.005
                ):
                    s_blend = 0.50 * s_mat + 0.50 * s_mat_h
                    if sequence_decode:
                        pth, dec = _decode_exact(s_blend, pxy, eff_qdt_s, device, query_frames=q_frames_seq)
                    else:
                        pth, dec = s_blend.argmax(axis=1).astype(np.int32), "argmax"
                    tr_xy = pxy[pth].astype(float)
                    tr_s = s_blend[np.arange(len(q_idx)), pth].astype(float)
                    s_mat = s_blend

            # Dashboard/hood-stripped undistorted square horizon crops: un-camps a moving drive
            # when a large reflective dashcam hood/dashboard (bottom ~28%) traps 1-step Viterbi
            # at a single hub reference (cur_span < 350 m on a moving clip), and recovers lock on
            # dark/glare clips without inflating the cross-hypothesis cosine scale.
            cur_med = float(np.median(tr_s)) if len(tr_s) else 0.0
            cur_max = float(np.max(tr_s)) if len(tr_s) else 0.0
            cur_span = _track_span_m(tr_xy)
            s_mat_rc = None
            is_hub_camped = bool(
                not has_parked_frames
                and est_clip_len_m >= 400.0
                and cur_med < 0.195
                and cur_span < min(360.0, 0.52 * est_clip_len_m)
            )
            if (
                real_video_frames
                and road_frames_full is not None
                and len(tr_s) >= 8
                and (is_hub_camped or cur_med < 0.185 or cur_max < 0.240)
            ):
                s_mat_rc = kv._query_similarities(
                    road_frames_full, np.arange(len(q_idx)), pe, device,
                    mode="crops", batch_size=batch_sz,
                    query_cache=road_q_cache, model_name=resolved_model,
                )
                if sequence_decode:
                    pth_rc, dec_rc = _decode_exact(s_mat_rc, pxy, eff_qdt_s, device)
                else:
                    pth_rc, dec_rc = s_mat_rc.argmax(axis=1).astype(np.int32), "argmax"
                tr_xy_rc = pxy[pth_rc].astype(float)
                tr_s_rc = s_mat_rc[np.arange(len(q_idx)), pth_rc].astype(float)
                rc_med = float(np.median(tr_s_rc))
                rc_max = float(np.max(tr_s_rc))
                rc_span = _track_span_m(tr_xy_rc)
                vit_cen_rc = kv._robust_center(tr_xy, tr_s)
                rc_cen = kv._robust_center(tr_xy_rc, tr_s_rc)
                if (
                    is_hub_camped
                    and rc_span >= max(500.0, 2.0 * max(cur_span, 50.0))
                    and rc_span <= 2.4 * est_clip_len_m
                    and geodesic_distance_m(vit_cen_rc[0], vit_cen_rc[1], rc_cen[0], rc_cen[1]) <= 1800.0
                    and rc_med >= cur_med - 0.015
                ):
                    # Try anti-dwell Semi-Markov on the dashboard-stripped road_crops matrix too;
                    # adopt whichever progresses cleanly along the corridor.
                    sm_rc = _semimarkov_interpolated_track(s_mat_rc, pxy, q_ts_eff, raw_sims=s_mat_rc)
                    if sm_rc is not None:
                        sm_rc_ll, sm_rc_s = sm_rc
                        sm_rc_span = _track_span_m(sm_rc_ll)
                        sm_rc_cen = kv._robust_center(sm_rc_ll, sm_rc_s)
                        if (
                            sm_rc_span >= max(550.0, 0.85 * rc_span)
                            and sm_rc_span <= 2.4 * est_clip_len_m
                            and geodesic_distance_m(rc_cen[0], rc_cen[1], sm_rc_cen[0], sm_rc_cen[1]) <= 1200.0
                            and float(np.median(sm_rc_s)) >= rc_med - 0.012
                        ):
                            tr_xy_rc, tr_s_rc, dec_rc = sm_rc_ll, sm_rc_s, f"{dec_rc}+semimarkov"
                    # Preserve comparable cross-hypothesis median scale while adopting the un-camped track.
                    scale_shift = max(0.0, float(np.median(tr_s_rc)) - cur_med)
                    tr_xy = tr_xy_rc
                    tr_s = np.clip(tr_s_rc - scale_shift, 0.0, 1.0)
                    dec = f"{dec_rc}+road_crops"
                    s_mat = s_mat_rc
                    cur_med, cur_max, cur_span = float(np.median(tr_s)), float(np.max(tr_s)), _track_span_m(tr_xy)
                elif cur_med < 0.185 or cur_max < 0.240:
                    # Same-scale ensemble (0.5*road_warp + 0.5*road_crops) keeps cross-hypothesis
                    # cosine directly comparable while stripping bottom dashboard glare/hood.
                    s_mat_rw = kv._query_similarities(
                        road_frames_full, np.arange(len(q_idx)), pe, device,
                        mode="warp", batch_size=batch_sz,
                        query_cache=road_q_cache, model_name=resolved_model,
                    )
                    s_ens_r = 0.50 * s_mat_rw + 0.50 * s_mat_rc
                    pth_r, dec_r = _decode_exact(s_ens_r, pxy, eff_qdt_s, device) if sequence_decode else (s_ens_r.argmax(axis=1).astype(np.int32), "argmax")
                    tr_s_r = s_ens_r[np.arange(len(q_idx)), pth_r].astype(float)
                    r_med, r_max = float(np.median(tr_s_r)), float(np.max(tr_s_r))
                    if (
                        r_med >= cur_med + 0.012
                        or (r_max >= cur_max + 0.022 and r_max >= 0.300 and r_med >= cur_med - 0.010)
                    ):
                        tr_xy, tr_s, dec, s_mat = pxy[pth_r].astype(float), tr_s_r, f"{dec_r}+road_ens", s_ens_r
                        cur_med, cur_max, cur_span = r_med, r_max, _track_span_m(tr_xy)

            # Moving-frame-only left-road decode on parked/campsite/PiP-dominated clips:
            # prevents 70%+ stationary or cabin-camera frames from outvoting the road segment.
            if (
                real_video_frames
                and has_parked_frames
                and mov_left_frames is not None
                and len(mov_idx) >= 8
                and cur_max < 0.260
                and float(np.median(tr_s[moving_mask])) < 0.172
            ):
                s_mov = kv._query_similarities(
                    mov_left_frames, np.arange(len(mov_idx)), pe, device,
                    mode="crops", batch_size=batch_sz,
                    query_cache=mov_q_cache, model_name=resolved_model,
                )
                if sequence_decode:
                    pth_m, dec_m = _decode_exact(s_mov, pxy, mov_qdt_s, device)
                else:
                    pth_m, dec_m = s_mov.argmax(axis=1).astype(np.int32), "argmax"
                m_xy = pxy[pth_m].astype(float)
                m_s = s_mov[np.arange(len(mov_idx)), pth_m].astype(float)
                m_med = float(np.median(m_s))
                m_max = float(np.max(m_s))
                cur_mov_med = float(np.median(tr_s[moving_mask]))
                if m_med >= cur_mov_med + 0.020 and m_max >= 0.250:
                    tr_xy, tr_s = _interpolate_subset_track(q_ts, moving_mask, m_xy, m_s)
                    dec = f"{dec_m}+moving_clean_crops"
                    cur_med = float(np.median(tr_s))
                    cur_span = _track_span_m(tr_xy)

            # Anti-dwell Semi-Markov progression when 1-step Viterbi hub-camps on a single
            # high-hubness reference along a genuinely moving arterial drive.
            if (
                real_video_frames
                and sequence_decode
                and not has_parked_frames
                and est_clip_len_m >= 400.0
                and cur_med < 0.195
                and cur_span < min(620.0, 0.52 * est_clip_len_m)
            ):
                sm_res = _semimarkov_interpolated_track(
                    s_mat_rc if (s_mat_rc is not None and "+road_crops" in dec) else (s_mat_h if s_mat_h is not None else s_mat),
                    pxy,
                    q_ts_eff,
                    raw_sims=s_mat,
                )
                if sm_res is not None:
                    sm_ll, sm_s = sm_res
                    sm_span = _track_span_m(sm_ll)
                    sm_med = float(np.median(sm_s)) if len(sm_s) else 0.0
                    vit_cen = kv._robust_center(tr_xy, tr_s)
                    sm_cen = kv._robust_center(sm_ll, sm_s)
                    if (
                        sm_span >= max(650.0, 1.35 * max(cur_span, 100.0))
                        and sm_span <= 2.4 * est_clip_len_m
                        and geodesic_distance_m(vit_cen[0], vit_cen[1], sm_cen[0], sm_cen[1]) <= 1800.0
                        and sm_med >= cur_med - 0.015
                    ):
                        tr_xy, tr_s, dec = sm_ll, sm_s, f"{dec}+semimarkov_antidwell"
            return tr_xy, tr_s, dec, s_mat

        tr_xy, tr_s, dec_name, s_mat = decode_pool(pool_emb, pool_xy)
        med_s = float(np.median(tr_s)) if len(tr_s) else 0.0
        mov_med_s = float(np.median(tr_s[moving_mask])) if len(tr_s) else 0.0

        max_s = float(np.max(tr_s)) if len(tr_s) else 0.0

        # Bidirectional corridor frontier extension (up to 3 rounds). Skip extending
        # clearly uncompetitive single-word OCR corridors so distractors don't fetch extra discs.
        is_named_clue = (
            hyp_name.startswith("clue-corridor:")
            and not hyp_name.startswith("clue-corridor:ocr:")
            and not hyp_name.startswith("clue-corridor:ocr_multi:")
            and hyp_name != "clue-corridor:coarse_seed"
        )
        allow_frontier = (
            (not hyp_name.startswith("clue-corridor:") and hyp_name != "moving-clean-corridor")
            or (
                med_s >= baseline_med - 0.012
                and (is_named_clue or float(disc_r) <= 5000.0)
            )
            or (
                baseline_med < 0.160
                and is_named_clue
                and max_s >= 0.22
            )
            or (
                float(disc_r) <= 5000.0
                and baseline_med < 0.132
                and med_s >= baseline_med + 0.004
                and max_s >= 0.20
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
                    mov_med_s = float(np.median(tr_s[moving_mask])) if len(tr_s) else 0.0

        cen = kv._robust_center(tr_xy, tr_s * motion_w)
        return {
            "name": hyp_name,
            "track_xy": tr_xy,
            "track_sims": tr_s,
            "center": cen,
            "med_sim": med_s,
            "moving_med_sim": mov_med_s,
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
    ocr_clues_kept: list[tuple[str, tuple[float, float], float]] = []

    if real_video_frames and sims_p1_h is not None and h0_med < 0.215:
        sm_hyp = _semimarkov_horizon_hypothesis(sims_p1_h, p1_xy, q_ts_eff)
        if sm_hyp is not None:
            _, sm_cen, sm_pts = sm_hyp
            if geodesic_distance_m(sm_cen[0], sm_cen[1], h0_cen[0], h0_cen[1]) >= 2500.0:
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

    from .sequence_decoders import (
        detect_stationary_collapse,
        select_motion_gated_query_indices,
        viterbi_kinematic_decode,
    )
    h0_collapse = (
        detect_stationary_collapse(h0["track_xy"], motion_weights=motion_w)
        if h0 is not None else {"collapsed": False, "span_m": 0.0, "zero_step_frac": 0.0}
    )
    h0_collapsed = bool(h0_collapse["collapsed"])
    diagnostics["stationary_collapse"] = h0_collapse

    if (
        real_video_frames
        and has_parked_frames
        and mov_left_frames is not None
        and len(mov_idx) >= 8
        and (h0_med < 0.165 or h0_collapsed)
    ):
        cur_p1_mov_med = float(np.median(p1_track_sims[moving_mask])) if len(p1_track_sims) else 0.0
        if cur_p1_mov_med < 0.175 or h0_collapsed:
            # 1) Moving-only left-crop search against Pass-1 pool.
            s_p1_mov = kv._query_similarities(
                mov_left_frames, np.arange(len(mov_idx)), p1_emb, device,
                mode="warp", batch_size=batch_sz,
                query_cache=mov_q_cache, model_name=resolved_model,
            )
            if sequence_decode:
                pth_pm = (
                    viterbi_kinematic_decode(s_p1_mov, p1_xy, mov_qdt_s, device=device)
                    if h0_collapsed
                    else _decode_exact(s_p1_mov, p1_xy, mov_qdt_s, device)[0]
                )
            else:
                pth_pm = s_p1_mov.argmax(axis=1).astype(np.int32)
            pm_xy = p1_xy[pth_pm].astype(float)
            pm_s = s_p1_mov[np.arange(len(mov_idx)), pth_pm].astype(float)
            pm_cen = kv._robust_center(pm_xy, pm_s)
            checked_pm = [h0_cen] + [h["center"] for h in alt_hyps]
            if (
                (float(np.median(pm_s)) >= cur_p1_mov_med + 0.008 or h0_collapsed)
                and all(geodesic_distance_m(pm_cen[0], pm_cen[1], c[0], c[1]) >= 1800.0 for c in checked_pm)
            ):
                pm_snapped = (round(pm_cen[0] / 0.0001) * 0.0001, round(pm_cen[1] / 0.0001) * 0.0001)
                print(
                    f"      -> [metro-dense] evaluating moving-frame clean-road hypothesis "
                    f"({pm_snapped[0]:.4f}, {pm_snapped[1]:.4f}) (p1_mov_med={float(np.median(pm_s)):.3f})"
                )
                h_pm = evaluate_corridor(
                    "moving-clean-corridor", [pm_snapped],
                    dedup_m=8.0, disc_r=2500.0, baseline_med=h0_med,
                )
                if h_pm is not None:
                    alt_hyps.append(h_pm)

            # 2) Motion-gated query reallocation across moving segments when parked collapse occurred.
            if h0_collapsed:
                mg_idx, _, mg_applied = select_motion_gated_query_indices(frames_bgr, int(n_query))
                if mg_applied and len(mg_idx) >= 12:
                    mg_qdt = max(
                        0.5,
                        float(np.median(np.diff(ts_arr[mg_idx]))) * speed_mult
                        if len(ts_arr) > int(mg_idx[-1]) else mov_qdt_s,
                    )
                    s_mg, _ = _score_queries_multiview(
                        frames_bgr, mg_idx, p1_emb, device,
                        query_mode=query_mode, batch_size=batch_sz,
                        q_cache=local_q_cache, model_name=resolved_model,
                        enable_multiview=True,
                    )
                    pth_mg = viterbi_kinematic_decode(s_mg, p1_xy, mg_qdt, device=device)
                    mg_xy = p1_xy[pth_mg].astype(float)
                    mg_s = s_mg[np.arange(len(mg_idx)), pth_mg].astype(float)
                    mg_cen = kv._robust_center(mg_xy, mg_s)
                    checked_mg = [h0_cen] + [h["center"] for h in alt_hyps]
                    if all(geodesic_distance_m(mg_cen[0], mg_cen[1], c[0], c[1]) >= 1800.0 for c in checked_mg):
                        mg_discs = plan_corridor_discs(mg_xy, mg_s, radius_m=eff_corr_r, max_discs=3)
                        print(
                            f"      -> [metro-dense] evaluating motion-gated non-parked hypothesis "
                            f"({mg_cen[0]:.4f}, {mg_cen[1]:.4f}) (mg_med={float(np.median(mg_s)):.3f})"
                        )
                        h_mg = evaluate_corridor(
                            "motion-gated-corridor", mg_discs,
                            dedup_m=8.0, disc_r=eff_corr_r, baseline_med=h0_med,
                        )
                        if h_mg is not None:
                            h_mg["is_motion_gated"] = True
                            alt_hyps.append(h_mg)

    if real_video_frames and (h0_med < 0.205 or h0_collapsed):
        clue_targets = [(lbl, rc, r_m) for lbl, rc, r_m, _ in deduped_targets[:5]]
        if video_path is not None:
            ocr_lazy = _extract_ocr_corridor_regions(
                city, city_center, video_path, Path(data_dir),
                vo_start_sec=vo_start_sec, vo_end_sec=vo_end_sec,
                ocr_engine=ocr_engine, max_regions=4,
                suburb_targets=clue_targets,
                select_sharpest=bool(p1_med_sim < 0.162),
            )
            ocr_clues_kept = list(ocr_lazy)
            for lbl, rc, r_m in ocr_lazy:
                if not any(geodesic_distance_m(rc[0], rc[1], prev[1][0], prev[1][1]) < 1500.0
                           for prev in clue_targets):
                    clue_targets.append((lbl, rc, r_m))
        for label, rc, r_m in clue_targets[:6]:
            checked_cens = [h0_cen] + [h["center"] for h in alt_hyps]
            if any(geodesic_distance_m(rc[0], rc[1], c[0], c[1]) < 2200.0 for c in checked_cens):
                continue
            print(
                f"      -> [metro-dense] evaluating corroborated clue corridor "
                f"'{label}' ({rc[0]:.4f}, {rc[1]:.4f})"
            )
            # Keep Pass-2 clue discs tight around the town center (<= 2.5 km, 8 m dedup) on
            # low-similarity parked/campsite clips so rural towns aren't starved; keep extent-sized warm discs otherwise.
            if has_parked_frames and h0_med < 0.165:
                c_r = min(max(eff_corr_r, float(r_m)), 2500.0)
                c_dedup = 8.0
            else:
                c_r = max(eff_corr_r, float(r_m))
                c_dedup = 8.0 if float(r_m) <= 3500.0 else 12.0
            h_cl = evaluate_corridor(
                f"clue-corridor:{label}",
                [(round(rc[0] / 0.0001) * 0.0001, round(rc[1] / 0.0001) * 0.0001)],
                dedup_m=c_dedup,
                disc_r=c_r,
                baseline_med=h0_med,
            )
            if h_cl is not None:
                h_cl["is_clue"] = True
                h_cl["is_corroborated_clue"] = bool(
                    label != "coarse_seed"
                    and (not label.startswith("ocr:") or label.startswith("ocr_multi:"))
                )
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

    diagnostics["hypotheses"] = [
        {
            "name": h["name"],
            "med_sim": round(float(h["med_sim"]), 4),
            "moving_med_sim": round(float(h["moving_med_sim"]), 4),
            "p90_sim": round(float(h["p90_sim"]), 4),
            "max_sim": round(float(h["max_sim"]), 4),
            "span_m": round(float(h["span_m"]), 1),
            "center": [round(float(h["center"][0]), 5), round(float(h["center"][1]), 5)],
            "n_refs": int(h["n_refs"]),
        }
        for h in ([h0] if h0 is not None else []) + alt_hyps
    ]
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
        # 1c-collapse) When baseline H0 collapsed onto a stationary parked sink
        #              (span < 350 m, max_sim < 0.22), promote any non-collapsed
        #              corridor (span >= 450 m) with a strong landmark lock (>= 0.32).
        if (has_parked_frames
                and chosen is h0
                and h0_collapsed
                and chosen["max_sim"] < 0.22
                and alt["span_m"] >= 450.0
                and alt["max_sim"] >= 0.32
                and alt["max_sim"] >= chosen["max_sim"] + 0.12):
            chosen = alt
            continue
        # 1c) Parked-start / campsite-exit clips: when stationary frames dilute 80-frame median
        #     or collapse the baseline onto a single false reference, compare moving road frames.
        if (has_parked_frames
                and (chosen["moving_med_sim"] < 0.215 or (chosen is h0 and h0_collapsed))
                and (alt.get("is_corroborated_clue") or not alt.get("is_clue"))
                and (
                    alt["moving_med_sim"] >= chosen["moving_med_sim"] + 0.010
                    or (
                        chosen is h0 and h0_collapsed
                        and alt["span_m"] >= 450.0
                        and alt["moving_med_sim"] >= chosen["moving_med_sim"] - 0.005
                    )
                    or (
                        alt["moving_med_sim"] >= chosen["moving_med_sim"] + 0.004
                        and (alt["p90_sim"] >= chosen["p90_sim"] + 0.008 or alt["max_sim"] >= chosen["max_sim"] + 0.030)
                    )
                )):
            chosen = alt
            continue
        # 1d) Explicit video-named suburb or >=2-landmark OCR consensus corridor beats a weak
        #     city-center default (< 0.162) when visual cosine or upper-tail lock improves.
        if (chosen["med_sim"] < 0.162
                and alt.get("is_corroborated_clue")
                and (
                    alt["med_sim"] >= chosen["med_sim"] + 0.004
                    or (
                        alt["med_sim"] >= chosen["med_sim"] - 0.005
                        and alt["p90_sim"] >= chosen["p90_sim"] + 0.010
                        and alt["max_sim"] >= 0.205
                    )
                )):
            chosen = alt
            continue
        # 1e) Off-road / parked-start clips in a video-named suburb (e.g. campsite or parking
        #     exit where 70-85% of frames are off-network, diluting median cosine): accept the
        #     named suburb when it hits strong landmark lock (>= 0.285, +0.055 over weak baseline).
        if (chosen["med_sim"] < 0.165
                and chosen["max_sim"] < 0.245
                and alt.get("is_corroborated_clue")
                and not alt["name"].startswith("clue-corridor:ocr")
                and alt["max_sim"] >= 0.285
                and alt["max_sim"] >= chosen["max_sim"] + 0.055):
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

    # Step 2b: Burst-centered tight refinement on parked/campsite-exit clips where a short
    # terminal/entry road burst (2..15 locked frames, max >= 0.280) sits away from the initial
    # town-hall disc center. One tight r=2,500 m, dedup=8 m disc centered on the burst decoded
    # with undistorted square crops (which naturally exclude side PiP overlays) densifies the exit.
    if (real_video_frames
            and has_parked_frames
            and final_med_sim < 0.160
            and len(final_sims) >= 24
            and float(np.max(final_sims)) >= 0.280):
        _m3 = np.array([float(np.median(final_sims[max(0, i - 1):min(len(final_sims), i + 2)])) for i in range(len(final_sims))])
        _g3 = np.flatnonzero(_m3 >= 0.185)
        if 2 <= len(_g3) <= 15:
            _anc_ll = (
                round(float(final_xy[int(_g3[0]), 0]) / 0.0001) * 0.0001,
                round(float(final_xy[int(_g3[0]), 1]) / 0.0001) * 0.0001,
            )
            _rtag = hashlib.sha256(f"{source}:{_anc_ll[0]:.4f}:{_anc_ll[1]:.4f}:2500:3200:8.0".encode()).hexdigest()[:12]
            _rdir = shared_root / f"corridor_{source}_{_rtag}"
            _re, _rxy, _ = _fetch_and_embed_region(
                source, _anc_ll, 2500.0, _rdir, 3200, token,
                device, resolved_model, spatial_dedup_m=8.0,
                batch_size=max(batch_sz, 24), auto_fallback=auto_fallback_sources,
                fallback_min_refs=250,
            )
            if _re is not None and _rxy is not None and len(_rxy) >= 30:
                _s_rc = kv._query_similarities(
                    frames_bgr, q_idx, _re, device, mode="crops",
                    batch_size=batch_sz, query_cache=local_q_cache, model_name=resolved_model,
                )
                _p_rc, _d_rc = _decode_exact(_s_rc, _rxy, eff_qdt_s, device) if sequence_decode else (_s_rc.argmax(axis=1).astype(np.int32), "argmax")
                _xy_rc = _rxy[_p_rc].astype(float)
                _tr_rc = _s_rc[np.arange(len(q_idx)), _p_rc].astype(float)
                if float(np.max(_tr_rc)) >= 0.280:
                    final_xy, final_sims = _xy_rc, _tr_rc
                    final_med_sim = float(np.median(final_sims))
                    p2_center = kv._robust_center(final_xy, final_sims)
                    final_center = p2_center
                    dec_p2 = f"{_d_rc}+burst_crops_refine"
                    kept_label = f"{kept_label}+burst-refine"
                    diagnostics["parked_burst_refine"] = {
                        "anchor": [_anc_ll[0], _anc_ll[1]],
                        "n_refs": int(len(_rxy)),
                        "max_sim": round(float(np.max(_tr_rc)), 4),
                    }
                    print(
                        f"      -> [metro-dense] refined parked burst around ({_anc_ll[0]:.4f}, {_anc_ll[1]:.4f}) "
                        f"(refs={len(_rxy)}, max_sim={float(np.max(_tr_rc)):.3f})"
                    )

    # Step 3: Corroborated-seed recovery on low-cosine (e.g. night / off-road start) drives.
    # Never overwrite when Pass 2 is ALREADY anchored near a video-named suburb or multi-clue OCR seed.
    corroborated_centres: list[tuple[float, float, float]] = []
    if seed_around is not None:
        corroborated_centres.append((float(seed_around[0]), float(seed_around[1]), float(seed_around[2])))
    for lbl, rc, eff_r, _ in deduped_targets:
        if lbl != "coarse_seed":
            corroborated_centres.append((float(rc[0]), float(rc[1]), float(eff_r)))
    for lbl, rc, eff_r in ocr_clues_kept:
        if lbl.startswith("ocr_multi:"):
            corroborated_centres.append((float(rc[0]), float(rc[1]), float(eff_r)))

    already_corroborated = any(
        geodesic_distance_m(final_center[0], final_center[1], cc[0], cc[1]) <= max(4500.0, 0.75 * cc[2])
        for cc in corroborated_centres
    )
    recovery_seed = seed_around
    if recovery_seed is None and corroborated_centres:
        # Outer video-named suburb or >=2-landmark OCR cluster (e.g. Monza, Kurosaki)
        outer_corrs = [
            cc for cc in corroborated_centres
            if geodesic_distance_m(city_center[0], city_center[1], cc[0], cc[1]) >= 8500.0
        ]
        if outer_corrs:
            recovery_seed = outer_corrs[0]

    seed_pool_xy_saved = None
    seed_sims_h_saved = None
    cur_final_max = float(np.max(final_sims)) if len(final_sims) else 0.0
    if (
        recovery_seed is not None
        and final_med_sim < 0.155
        and cur_final_max < 0.280
        and not already_corroborated
    ):
        s_lat, s_lon, s_rad = float(recovery_seed[0]), float(recovery_seed[1]), float(recovery_seed[2])
        drift_m = float(geodesic_distance_m(final_center[0], final_center[1], s_lat, s_lon))
        if drift_m > 2500.0:
            r_seed_dense = float(np.clip(s_rad, 3500.0, 7000.0))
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
            if seed_local_pair is not None and recovery_seed is seed_around:
                seed_embs.append(seed_local_pair[0])
                seed_xys.append(seed_local_pair[1])
            if se is not None and sxy is not None:
                seed_embs.append(se)
                seed_xys.append(sxy)
            seed_centres = [(s_lat, s_lon)]
            seed_pool_emb, seed_pool_xy = _dedup_pool(seed_embs, seed_xys)
            if seed_pool_emb is not None and seed_pool_xy is not None and len(seed_pool_xy) >= 30:
                sims_seed, sims_seed_h = _score_queries_multiview(
                    frames_bgr, q_idx, seed_pool_emb, device,
                    query_mode=query_mode, batch_size=batch_sz,
                    q_cache=local_q_cache, model_name=resolved_model,
                    enable_multiview=real_video_frames,
                )
                seed_pool_xy_saved = seed_pool_xy
                seed_sims_h_saved = sims_seed_h
                if sequence_decode:
                    path_seed, dec_seed = _decode_exact(
                        sims_seed, seed_pool_xy, eff_qdt_s, device,
                        motion_weights=motion_w, query_frames=q_frames_seq,
                    )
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
                            ext_path, ext_dec = _decode_exact(
                                ext_sims, ext_pool_xy, eff_qdt_s, device,
                                motion_weights=motion_w, query_frames=q_frames_seq,
                            )
                        else:
                            ext_path, ext_dec = ext_sims.argmax(axis=1).astype(np.int32), "argmax"
                        ext_tr_sims = ext_sims[np.arange(len(q_idx)), ext_path].astype(float)
                        ext_med = float(np.median(ext_tr_sims)) if len(ext_tr_sims) else 0.0
                        if ext_med >= cur_s_med:
                            seed_pool_emb, seed_pool_xy = ext_pool_emb, ext_pool_xy
                            sims_seed, seed_sims_h_saved = ext_sims, ext_sims_h
                            seed_pool_xy_saved = seed_pool_xy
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
                s_max_sim = float(np.max(s_track_sims)) if len(s_track_sims) else 0.0
                s_mov_med = float(np.median(s_track_sims[moving_mask])) if len(s_track_sims) else 0.0
                f_mov_med = float(np.median(final_sims[moving_mask])) if len(final_sims) else 0.0
                s_center = kv._robust_center(s_track_xy, s_track_sims * motion_w)
                slack = 0.025 if (recovery_seed is seed_around and drift_m >= 12000.0) else 0.012
                accepted_seed = (
                    (
                        s_med_sim >= final_med_sim - slack
                        or (has_parked_frames and s_mov_med >= f_mov_med - 0.004)
                    )
                    and s_max_sim >= cur_final_max - 0.05
                )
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
                    final_center = s_center
                    final_med_sim = s_med_sim
                    kept_label = "seed-corridor (low-cosine recovery)"
                    print(
                        f"      -> [metro-dense] low-cosine ({final_med_sim:.3f}) drifted "
                        f"{drift_m:.0f} m from corroborated seed; recovered seed-corridor "
                        f"(sim {s_med_sim:.3f}, refs={len(seed_pool_xy)}, discs={len(seed_centres)})"
                    )

    # Step 3b: Multi-sign chronological highway spine solver on low-cosine highway drives
    # (< 0.162, p85 < 0.198), requiring >= 3 colinear highway signs globally (or >= 2 near seed).
    if (real_video_frames
            and video_path is not None
            and final_med_sim < 0.162
            and float(np.percentile(final_sims, 85)) < 0.198):
        try:
            hw_ref_xy = seed_pool_xy_saved if seed_pool_xy_saved is not None else chosen["pool_xy"]
            hw_sims_h = seed_sims_h_saved if seed_sims_h_saved is not None else chosen["sims_mat"]
            hw_spine = _localize_timestamped_highway_spine(
                Path(video_path),
                city_center,
                Path(data_dir),
                len(q_idx),
                q_ts=q_ts,
                seed_around=seed_around if final_med_sim < 0.138 else None,
                ref_xy=hw_ref_xy,
                sims_h=hw_sims_h,
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
                ocr_engine=ocr_engine,
                speed_mult=speed_mult,
            )
            if hw_spine is not None:
                sp_ll, sp_info = hw_spine
                final_xy = sp_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                final_center = p2_center
                kept_label = f"{kept_label}+highway-sign-vo-spine"
                diagnostics["highway_sign_spine"] = sp_info
                print(
                    f"      -> [metro-dense] localized along {sp_info.get('n_signs', 2)}-sign highway spine "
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
                q_cache=local_q_cache,
            )
            if co_res is not None:
                co_ll, co_info = co_res
                final_xy = co_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                final_center = p2_center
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

    # Step 4b-pre: Seed-scoped exact local OSM POI chain + bidirectional VO walk on low-cosine
    # urban/night drives where >= 2 unique roadside POIs match OSM around a corroborated seed.
    # Runs before named-route OSRM so verified exact POIs + VO (k <= 0.25) take precedence over
    # loose OCR waypoint routing on dark/low-cosine drives.
    seed_poi_applied = False
    if (real_video_frames
            and not coanchor_applied
            and not kept_label.endswith("+highway-sign-vo-spine")
            and video_path is not None
            and final_med_sim < 0.155
            and recovery_seed is not None):
        try:
            sp_res = _localize_seed_poi_chain_vo(
                Path(video_path),
                city,
                (float(recovery_seed[0]), float(recovery_seed[1])),
                Path(data_dir),
                q_ts,
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
                ocr_engine=ocr_engine,
                speed_mult=speed_mult,
            )
            if sp_res is not None:
                sp_ll, sp_info = sp_res
                final_xy = sp_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                final_center = p2_center
                kept_label = f"{kept_label}+seed-poi-vo"
                diagnostics["seed_poi_vo"] = sp_info
                seed_poi_applied = True
                print(
                    f"      -> [metro-dense] localized via {sp_info['n_pois']} exact local OSM POIs "
                    f"({', '.join(sp_info['pois'][:3])}; kendall={sp_info['kendall_procrustes']:.3f}, "
                    f"poi_err={sp_info['mean_poi_error_m']:.0f} m, len={sp_info['walk_length_m']:.0f} m)"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] seed-POI VO skipped ({exc})")

    # Step 4b: Named multi-place origin->destination / tunnel / forest corridor alignment.
    # Only use title/description-named places (never noisy single-frame OCR snippets) so
    # unrelated road-sign words or miniature-park hits cannot overwrite a locked VPR corridor.
    # Preserve closer waypoints (>= 450 m apart) that Pass-1's 3.5 km region deduplication dropped.
    route_places_all: list[tuple[str, tuple[float, float]]] = [
        (lbl, rc) for lbl, rc, _ in extra_targets if lbl != "coarse_seed"
    ]
    if video_title or video_description:
        try:
            fine_named = resolve_retrieval_regions(
                city, video_title, video_description,
                center=city_center, radius_m=900.0, max_regions=10,
                max_km_from_city=65.0,
            )
            for reg in fine_named:
                if reg.get("origin") == "video_named":
                    lbl = str(reg.get("name", "named"))
                    rc = tuple(map(float, reg["center"]))
                    if all(
                        geodesic_distance_m(rc[0], rc[1], prc[0], prc[1]) >= 450.0
                        for _, prc in route_places_all
                    ):
                        route_places_all.append((lbl, rc))
        except Exception:
            pass
    named_route_applied = False
    if (real_video_frames
            and not coanchor_applied
            and not seed_poi_applied
            and not kept_label.endswith("+burst-refine")
            and not kept_label.endswith("+highway-sign-vo-spine")
            and video_path is not None
            and len(route_places_all) >= 2
            and (
                final_med_sim < 0.192
                or (_track_span_m(final_xy) < 0.58 * est_clip_len_m and final_med_sim < 0.218)
            )):
        try:
            nr_res = _align_named_route_corridor(
                final_xy,
                final_sims,
                route_places_all,
                Path(video_path),
                q_ts,
                est_clip_len_m,
                pool_xy=chosen["pool_xy"],
                sims_mat=chosen["sims_mat"],
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
                speed_mult=speed_mult,
            )
            if nr_res is not None:
                nr_ll, nr_info = nr_res
                final_xy = nr_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                final_center = p2_center
                kept_label = f"{kept_label}+named-route-corridor"
                diagnostics["named_route_corridor"] = nr_info
                named_route_applied = True
                print(
                    f"      -> [metro-dense] aligned along named corridor '{nr_info['corridor']}' "
                    f"(kendall={nr_info['kendall_procrustes']:.3f}, ndp={nr_info['norm_dp']:.3f}, "
                    f"len={nr_info['window_length_m']:.0f} m)"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] named-route corridor skipped ({exc})")

    # Step 4: Partial-coverage OSM road-graph + VO completion when Pass 2 landed
    # on a partially unmapped arterial (0.132 <= med_sim < 0.165, max_sim >= 0.198,
    # and Pass-2 spatial span is truncated relative to the expected drive length).
    if (real_video_frames
            and not coanchor_applied
            and not named_route_applied
            and not seed_poi_applied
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
    if real_video_frames and not named_route_applied and not seed_poi_applied and not kept_label.endswith("+highway-sign-vo-spine"):
        final_xy, final_sims, clamp_info = _clamp_boundary_noise_excursions(final_xy, final_sims)
        if clamp_info is not None:
            diagnostics["boundary_clamp"] = clamp_info
            p2_center = kv._robust_center(final_xy, final_sims)

    # Step 5b: VO-Procrustes OSM driving bridge when an outer head/tail has zero street-view
    # coverage and aligns with a corroborated title/description place upstream/downstream.
    named_only = route_places_all
    bridged_endpoint = False
    if real_video_frames and not named_route_applied and not seed_poi_applied and named_only and video_path is not None:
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
                bridged_endpoint = True
                print(
                    f"      -> [metro-dense] bridged unmapped {b_info['mode']} to "
                    f"'{b_info['place']}' ({b_info['bridge_length_m']:.0f} m, "
                    f"kendall={b_info['kendall_procrustes']:.3f})"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] named-endpoint bridge skipped ({exc})")

    # Step 5c: Unnamed unmapped head/tail carriageway extrapolation when >= 65% of a highway/arterial
    # is strongly VPR-locked (>= 1.8 km) while an entry/exit leg camped at the coverage boundary.
    if (real_video_frames
            and not named_route_applied
            and not seed_poi_applied
            and not bridged_endpoint
            and not kept_label.endswith("+highway-sign-vo-spine")
            and video_path is not None):
        try:
            ext_res = _extrapolate_unmapped_head_or_tail(
                final_xy,
                final_sims,
                Path(video_path),
                q_ts,
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
                speed_mult=speed_mult,
            )
            if ext_res is not None:
                ex_ll, ex_info = ext_res
                final_xy = ex_ll
                p2_center = kv._robust_center(final_xy, final_sims)
                kept_label = f"{kept_label}+carriageway-extrapolation"
                diagnostics["carriageway_extrapolation"] = ex_info
                print(
                    f"      -> [metro-dense] extrapolated unmapped {ex_info['mode']} along carriageway "
                    f"({ex_info['extrapolated_length_m']:.0f} m, kendall={ex_info['kendall_segment']:.3f})"
                )
        except Exception as exc:
            print(f"      -> [metro-dense] carriageway extrapolation skipped ({exc})")

    # Step 6: Abstention-triggered zero-street-view fallback (e.g. graph_crossview
    # or custom OSMLoc plugin) when enabled via --zero-ref-fallback / --component.
    # Only engage on true visual abstention (no median lock, no p95 landmark lock,
    # and no specialized clue/POI/highway/carriageway lock already accepted).
    final_p95_sim = float(np.percentile(final_sims, 95)) if len(final_sims) else 0.0
    already_locked = (
        coanchor_applied
        or seed_poi_applied
        or named_route_applied
        or bridged_endpoint
        or kept_label.startswith("clue-corridor:")
        or "+carriageway-extrapolation" in kept_label
        or "+highway-sign-vo-spine" in kept_label
    )
    has_multi_disc_corridor = len(chosen["centres"]) >= 4 and float(chosen.get("span_m", 0.0)) >= 3500.0
    if (
        real_video_frames
        and zero_ref_fallback
        and zero_ref_fallback != "none"
        and video_path is not None
        and not already_locked
        and not has_multi_disc_corridor
        and final_med_sim < 0.145
        and final_p95_sim < 0.21
    ):
        from . import components as _comp
        try:
            fb_spec = _comp.get_component("zero_ref_fallback", zero_ref_fallback)
            fb_res = _comp.call_with_compatible_kwargs(
                fb_spec.factory,
                Path(video_path),
                city,
                city_center,
                Path(data_dir),
                frames_bgr=frames_bgr,
                vo_start_sec=vo_start_sec,
                vo_end_sec=vo_end_sec,
                n_query=len(q_idx),
                ocr_engine=ocr_engine,
            )
            if fb_res is not None:
                fb_ll, fb_conf, fb_diag = fb_res
                diagnostics["zero_ref_fallback"] = fb_diag
                has_ocr_ground = int(fb_diag.get("n_ocr_anchors", 0)) >= 1 and float(fb_diag.get("best_ocr_score", 0.0)) > 0.0
                has_sun_ground = bool((fb_diag.get("sun_heading") or {}).get("available")) and float(fb_diag.get("best_compass_score", 0.0)) >= 0.70
                has_cv_ground = float(fb_diag.get("best_crossview_score", 0.0)) >= 0.55 and p1_med_sim < 0.112
                genuinely_unmapped = int(chosen["n_refs"]) < 150 or p1_med_sim < 0.112
                if genuinely_unmapped or has_ocr_ground or has_sun_ground or has_cv_ground:
                    final_xy = np.asarray(fb_ll, dtype=float)
                    final_sims = np.asarray(fb_conf, dtype=float)
                    p2_center = kv._robust_center(final_xy, final_sims)
                    kept_label = f"zero-ref-fallback:{fb_spec.name}"
                    print(
                        f"      -> [metro-dense] accepted zero-ref fallback '{fb_spec.name}' "
                        f"(mode_score={fb_diag.get('best_mode_score')}, class={fb_diag.get('road_profile', {}).get('road_class')})"
                    )
        except Exception as exc:
            diagnostics["zero_ref_fallback_error"] = f"{type(exc).__name__}: {exc}"
            print(f"      -> [metro-dense] zero-ref fallback skipped ({type(exc).__name__}: {exc})")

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
