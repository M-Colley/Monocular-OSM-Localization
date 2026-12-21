"""Abstention-triggered zero-reference localization fallback.

Targets zero-street-view drives (such as ``Bangkok`` ``overlay_lc2YfKXCUv8``,
where Mapillary, Panoramax, and KartaView have zero photos within 1.5 km) by
combining four globally available, street-view-independent signals:

1. **Visual road-class and turning-rate estimation:** Distinguishes narrow
   residential alleys (*sois*, high turn rate) from wide arterials and
   motorways using VO curvature rate and horizon road-width geometry.
2. **Solar-azimuth compass prior:** Uses :mod:`monocular_osm.sun_heading` when
   capture time and daylight sky cues are available to pin the global heading.
3. **Whole-city road-graph particle filter modes:** Runs the reviewed
   :mod:`monocular_osm.graph_filter` externally (without modifying it) on the
   monocular VO trajectory to generate spatially distinct top-K candidate routes.
4. **Sequential cross-view BEV/OSM/satellite + sharp-OCR scoring:** Ranks the
   top-K modes by OSM road-class agreement, solar compass agreement, sequential
   aerial/OSM patch similarity (real Esri satellite tiles via ``contextily``
   and OSM rasters via :mod:`monocular_osm.aerial_match`, plus OrienterNet when
   available), and multilingual sharp-frame OCR POI proximity.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .geo import LocalFrame, geodesic_distance_m

__all__ = [
    "estimate_road_class_profile",
    "mode_road_class_compatibility",
    "compass_alignment_score",
    "score_modes_crossview",
    "run_zero_ref_fallback",
    "run_zero_ref_geosem_bev",
]

_HIGHWAY_TIER: dict[str, str] = {
    "motorway": "motorway",
    "motorway_link": "motorway",
    "trunk": "arterial",
    "trunk_link": "arterial",
    "primary": "arterial",
    "primary_link": "arterial",
    "secondary": "arterial",
    "secondary_link": "arterial",
    "tertiary": "urban",
    "tertiary_link": "urban",
    "unclassified": "residential",
    "residential": "residential",
    "living_street": "residential",
    "service": "residential",
}


def estimate_road_class_profile(
    vo_xz: np.ndarray,
    frames_bgr: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Classify the clip's road hierarchy from trajectory curvature and horizon clutter.

    Returns ``{"road_class": "residential"|"urban"|"arterial"|"motorway",
    "turn_rate_deg_per_step": float, "n_sharp_turns": int, "edge_density": float}``.
    """
    xz = np.asarray(vo_xz, dtype=np.float64)
    if xz.ndim != 2 or len(xz) < 8:
        return {"road_class": "urban", "turn_rate_deg_per_step": 0.0, "n_sharp_turns": 0, "edge_density": 0.0}

    # Subsample to ~40 steps so turning statistics are comparable across frame strides.
    idx = np.linspace(0, len(xz) - 1, min(40, len(xz))).astype(int)
    pts = xz[idx]
    diffs = np.diff(pts, axis=0)
    norms = np.linalg.norm(diffs, axis=1)
    valid = norms > 1e-4
    diffs = diffs[valid]
    if len(diffs) < 4:
        return {"road_class": "urban", "turn_rate_deg_per_step": 0.0, "n_sharp_turns": 0, "edge_density": 0.0}
    headings = np.unwrap(np.arctan2(diffs[:, 0], diffs[:, 1]))
    d_deg = np.abs(np.degrees(np.diff(headings)))
    turn_rate = float(np.mean(d_deg))
    total_turn_deg = float(np.sum(d_deg))
    # Count distinct >= 45 deg bends over a 3-step window.
    win_turn = np.abs(np.degrees(headings[3:] - headings[:-3])) if len(headings) > 3 else d_deg
    n_sharp = int(np.sum(win_turn >= 50.0))

    # Measure side-clutter edge density on sampled frames (narrow alleys have dense
    # building walls/poles/wires in the left and right thirds; motorways are open).
    edge_density = 0.0
    if frames_bgr:
        try:
            import cv2
            picks = np.linspace(0, len(frames_bgr) - 1, min(12, len(frames_bgr))).astype(int)
            dens = []
            for fi in picks:
                arr = np.asarray(frames_bgr[int(fi)])
                if arr.ndim < 2 or min(arr.shape[:2]) < 64:
                    continue
                h, w = arr.shape[:2]
                band = arr[int(0.22 * h):int(0.68 * h), :]
                gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
                gray = cv2.resize(gray, (256, 112))
                edges = cv2.Canny(gray, 70, 160)
                sides = np.concatenate([edges[:, :85], edges[:, 171:]], axis=1)
                dens.append(float(np.mean(sides > 0)))
            if dens:
                edge_density = float(np.mean(dens))
        except Exception:
            edge_density = 0.0

    if n_sharp >= 3 or (total_turn_deg >= 190.0 and edge_density >= 0.075):
        road_class = "residential"
    elif total_turn_deg <= 45.0 and n_sharp == 0 and edge_density < 0.06:
        road_class = "motorway"
    elif total_turn_deg <= 95.0 and n_sharp <= 1:
        road_class = "arterial"
    else:
        road_class = "urban"

    return {
        "road_class": road_class,
        "turn_rate_deg_per_step": round(turn_rate, 2),
        "total_turn_deg": round(total_turn_deg, 1),
        "n_sharp_turns": n_sharp,
        "edge_density": round(edge_density, 4),
    }


def mode_road_class_compatibility(
    mode_highways: list[str],
    predicted_class: str,
) -> float:
    """Compatibility score in ``[0, 1]`` between a mode's OSM highway tags and visual road class."""
    if not mode_highways:
        return 0.5
    tiers = [_HIGHWAY_TIER.get(str(hw).lower(), "urban") for hw in mode_highways]
    order = {"residential": 0, "urban": 1, "arterial": 2, "motorway": 3}
    target = order.get(predicted_class, 1)
    scores = [max(0.0, 1.0 - 0.38 * abs(order.get(t, 1) - target)) for t in tiers]
    return float(np.mean(scores))


def compass_alignment_score(
    route_latlon: np.ndarray,
    sun_heading_deg: float | None,
) -> float:
    """Agreement in ``[0, 1]`` between a candidate route's initial bearing and solar heading."""
    if sun_heading_deg is None or not math.isfinite(float(sun_heading_deg)):
        return 0.5
    ll = np.asarray(route_latlon, dtype=np.float64)
    if len(ll) < 2:
        return 0.5
    k_end = min(len(ll) - 1, max(1, int(0.25 * len(ll))))
    frame = LocalFrame(float(ll[0, 0]), float(ll[0, 1]))
    x1, y1 = frame.to_xy(float(ll[k_end, 0]), float(ll[k_end, 1]))
    if math.hypot(x1, y1) < 10.0:
        x1, y1 = frame.to_xy(float(ll[-1, 0]), float(ll[-1, 1]))
    if math.hypot(x1, y1) < 10.0:
        return 0.5
    route_brg = (math.degrees(math.atan2(x1, y1)) + 360.0) % 360.0
    diff = abs(((route_brg - float(sun_heading_deg) + 180.0) % 360.0) - 180.0)
    return float(max(0.0, math.cos(math.radians(diff))))


def _edge_highways_along_route(road_graph: Any, route_latlon: np.ndarray) -> list[str]:
    """Collect OSM ``highway`` tags for the road-graph edges nearest to ``route_latlon``."""
    if road_graph is None or len(route_latlon) == 0:
        return []
    G = getattr(road_graph, "graph", road_graph)
    if G is None:
        return []
    try:
        import osmnx as ox
        from .position import latlon_to_xy

        picks = np.linspace(0, len(route_latlon) - 1, min(12, len(route_latlon))).astype(int)
        sub_ll = np.asarray(route_latlon[picks], dtype=np.float64)
        crs = getattr(road_graph, "crs", None)
        if crs:
            xy = latlon_to_xy(sub_ll, str(crs))
            xs, ys = xy[:, 0], xy[:, 1]
        else:
            xs, ys = sub_ll[:, 1], sub_ll[:, 0]
        nearest = ox.nearest_edges(G, X=xs, Y=ys)
        tags: list[str] = []
        for u, v, k in nearest:
            ed = G.get_edge_data(u, v, k) or {}
            hw = ed.get("highway")
            if isinstance(hw, list) and hw:
                hw = hw[0]
            if hw:
                tags.append(str(hw))
        return tags
    except Exception:
        return []


def score_modes_crossview(
    modes: list[dict[str, Any]],
    *,
    road_profile: dict[str, Any],
    sun_heading_deg: float | None = None,
    road_graph: Any = None,
    ocr_anchors_latlon: list[tuple[float, float]] | None = None,
    satellite_scorer: Any = None,
) -> list[dict[str, Any]]:
    """Rank top-K graph-filter modes using road class, compass, OCR POIs, and cross-view BEV."""
    ranked: list[dict[str, Any]] = []
    anchors = list(ocr_anchors_latlon or [])
    for idx, mode in enumerate(modes):
        route = np.asarray(mode["route_latlon"], dtype=np.float64)
        pf_weight = float(mode.get("weight", 0.0))
        highways = mode.get("highways")
        if highways is None and road_graph is not None:
            highways = _edge_highways_along_route(road_graph, route)
        rc_score = mode_road_class_compatibility(list(highways or []), road_profile["road_class"])
        comp_score = compass_alignment_score(route, sun_heading_deg)

        ocr_score = 0.0
        if anchors and len(route):
            hits = 0
            for alat, alon in anchors:
                d_min = float(np.min(geodesic_distance_m(alat, alon, route[:, 0], route[:, 1])))
                if d_min <= 450.0:
                    hits += 1
            ocr_score = min(1.0, hits / max(1.0, min(3.0, float(len(anchors)))))

        cv_score = 0.0
        if callable(satellite_scorer):
            try:
                cv_score = float(satellite_scorer(route))
            except Exception:
                cv_score = 0.0

        if callable(satellite_scorer):
            total = (
                0.30 * pf_weight
                + 0.22 * rc_score
                + 0.16 * comp_score
                + 0.12 * ocr_score
                + 0.20 * cv_score
            )
        else:
            total = (
                0.35 * pf_weight
                + 0.25 * rc_score
                + 0.20 * comp_score
                + 0.12 * ocr_score
                + 0.08 * cv_score
            )
        ranked.append({
            **mode,
            "mode_index": idx,
            "road_class_score": round(rc_score, 4),
            "compass_score": round(comp_score, 4),
            "ocr_poi_score": round(ocr_score, 4),
            "crossview_score": round(cv_score, 4),
            "combined_score": round(total, 4),
        })
    ranked.sort(key=lambda m: m["combined_score"], reverse=True)
    return ranked


def run_zero_ref_fallback(
    video_path: Path,
    city: str,
    city_center: tuple[float, float],
    data_dir: Path,
    *,
    frames_bgr: list[np.ndarray] | None = None,
    vo_start_sec: float = 0.0,
    vo_end_sec: float | None = None,
    n_query: int = 80,
    ocr_engine: str = "rapidocr",
    n_particles: int = 60_000,
    top_k_modes: int = 8,
    search_radius_m: float = 6_000.0,
    use_geosem_bev: bool = False,
    satellite_scorer: Any = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Zero-street-view fallback returning ``(track_latlon[Q, 2], conf[Q], diagnostics)``.

    Invokes the clip trajectory backend, estimates road class and solar heading,
    runs :mod:`monocular_osm.graph_filter` over the city's OSM driving graph
    (loaded read-only without mutating ``graph_filter.py``), and scores the top-K
    modes with road-class compatibility, solar compass alignment, sharp-keyframe
    multilingual OCR anchors, and cross-view OSM/satellite agreement.
    """
    from .clip_trajectory import clip_trajectory

    video_path = Path(video_path)
    seg = clip_trajectory(video_path, float(vo_start_sec or 0.0), vo_end_sec, stride=6, max_width=640)
    if seg is None:
        return None
    vo_xz, vo_ts, traj_backend = seg
    if len(vo_xz) < 15:
        return None

    road_profile = estimate_road_class_profile(vo_xz, frames_bgr)

    # 1) Solar-azimuth compass prior (exact astronomy when capture time + sun visible).
    sun_deg: float | None = None
    sun_headings_seq: np.ndarray | None = None
    sun_times_sec: np.ndarray | None = None
    sun_info: dict[str, Any] = {"available": False}
    try:
        from .sun_heading import estimate_heading
        t0 = float(vo_start_sec or 0.0)
        t1 = float(vo_end_sec) if vo_end_sec is not None else float(vo_ts[-1])
        sun_times_sec = np.linspace(t0, max(t0 + 1.0, t1), min(12, max(4, len(vo_ts))))
        sh = estimate_heading(
            video_path,
            (float(city_center[0]), float(city_center[1])),
            sun_times_sec,
            ocr_engine=ocr_engine,
        )
        if sh and sh.get("available") and sh.get("median_heading") is not None:
            sun_deg = float(sh["median_heading"])
            sun_headings_seq = np.asarray(sh.get("headings", []), dtype=np.float64)
            sun_info = {
                "available": True,
                "heading_deg": round(sun_deg, 1),
                "n_used": int(sh.get("n_used", 0)),
                "source": str(sh.get("source", "")),
            }
    except Exception as exc:
        sun_info = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    # 2) Sharp-frame multilingual OCR anchors (offline-safe when geocoder fails).
    ocr_pts: list[tuple[float, float]] = []
    ocr_labels: list[str] = []
    try:
        from .location_prior import extract_place_candidates, _default_geocode, _latlon
        from .scene_text import extract_scene_text
        dets = extract_scene_text(
            video_path,
            start_sec=float(vo_start_sec or 0.0),
            end_sec=vo_end_sec,
            sample_interval_sec=4.0,
            cache_path=Path(data_dir) / "zero_ref_sharp_ocr_cache.json",
            engine=ocr_engine,
            select_sharpest=True,
        )
        ocr_text = " , ".join(d.text for d in dets if getattr(d, "text", None))
        for cand in extract_place_candidates(ocr_text, None, max_candidates=20):
            ll = _latlon(_default_geocode(f"{cand}, {city}"))
            if ll is not None and geodesic_distance_m(city_center[0], city_center[1], ll[0], ll[1]) <= 35_000.0:
                ocr_pts.append(ll)
                ocr_labels.append(cand)
    except Exception:
        pass

    # 3) OSM driving graph + GraphParticleFilter & trajectory_matching mode extraction.
    try:
        from .osm_data import fetch_city_graph
        from . import graph_filter as gf
    except Exception:
        return None

    # Search around city center; if >= 2 sharp-OCR anchors cluster > search_radius_m away,
    # also search around that OCR cluster center.
    search_centers: list[tuple[float, float]] = [(float(city_center[0]), float(city_center[1]))]
    if len(ocr_pts) >= 2:
        pts_arr = np.asarray(ocr_pts, dtype=np.float64)
        med_pt = (float(np.median(pts_arr[:, 0])), float(np.median(pts_arr[:, 1])))
        if geodesic_distance_m(city_center[0], city_center[1], med_pt[0], med_pt[1]) > 0.6 * float(search_radius_m):
            search_centers.append(med_pt)

    modes: list[dict[str, Any]] = []
    primary_road = None
    diffs = np.diff(vo_xz, axis=0)
    steps = np.hypot(diffs[:, 0], diffs[:, 1])
    dts = np.diff(vo_ts) if len(vo_ts) == len(vo_xz) else np.full(len(steps), 0.2, dtype=np.float64)
    dts = np.clip(dts, 0.05, 5.0)
    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    headings = np.where(steps > 1e-4, headings, np.nan)
    est_len = float(max(300.0, min(6000.0, 6.0 * max(30.0, float(vo_ts[-1] - vo_ts[0])))))

    radius_attempts: list[float] = [float(search_radius_m)]
    backoff_r = min(4500.0, 0.75 * float(search_radius_m))
    if backoff_r < float(search_radius_m) - 250.0 and backoff_r >= 2000.0:
        radius_attempts.append(float(backoff_r))

    for sc_idx, sc in enumerate(search_centers):
        road = None
        for r_try in radius_attempts:
            g_cache = Path(data_dir) / f"zero_ref_graph_{sc_idx}_{int(round(r_try))}m.graphml"
            try:
                road = fetch_city_graph(
                    city,
                    cache_path=g_cache,
                    around=(sc[0], sc[1], float(r_try)),
                )
            except Exception:
                road = None
            if road is not None:
                break
        if road is None:
            continue
        if primary_road is None:
            primary_road = road

        # 3a) Reviewed GraphParticleFilter over the OSM RoadNetwork.
        try:
            if len(steps) >= 8:
                net = gf.RoadNetwork.from_graph(road.graph)
                odom = gf.Odometry(
                    step=steps,
                    heading=headings,
                    dt=dts,
                    metric=False,
                    unit_seconds=float(np.median(dts)),
                )
                h_obs: list[Any] = []
                if sun_headings_seq is not None and sun_times_sec is not None and len(sun_headings_seq):
                    odom_t = float(vo_start_sec or 0.0) + odom.times[1:]
                    for st, sh_deg in zip(sun_times_sec, sun_headings_seq):
                        if math.isfinite(float(sh_deg)):
                            step_i = int(np.argmin(np.abs(odom_t - float(st))))
                            h_obs.append(
                                gf.HeadingObservation(
                                    step=step_i,
                                    heading_rad=float(gf.compass_deg_to_heading_rad(float(sh_deg))),
                                    kappa=3.0,
                                )
                            )
                cfg = gf.FilterConfig(n_particles=int(n_particles), seed=0)
                gf_res = gf.GraphParticleFilter(net, cfg).run(odom, heading_obs=h_obs)
                ll_seq = gf_res.smoothed_latlon if gf_res.smoothed_latlon is not None else gf_res.mode_latlon
                if ll_seq is not None and len(ll_seq) >= 2:
                    modes.append({
                        "route_latlon": np.asarray(ll_seq, dtype=np.float64),
                        "weight": float(np.clip(getattr(gf_res, "confidence", 0.5), 0.1, 1.0)),
                        "source": f"graph_filter_{sc_idx}",
                    })
        except Exception:
            pass

        # 3b) Complementary multi-modal OSM trajectory_matching candidates.
        try:
            from .trajectory_matching import match_trajectory
            from .position import xy_to_latlon

            cands = match_trajectory(
                vo_xz,
                road,
                estimated_length_m=est_len,
                final_top_k=int(top_k_modes),
                progress=False,
            )
            for rank_i, cand in enumerate(cands or ()):
                xy = getattr(cand, "aligned_traj_xy", None)
                if xy is None or len(xy) < 2:
                    continue
                ll = np.asarray(xy_to_latlon(xy, road.crs), dtype=np.float64)
                modes.append({
                    "route_latlon": ll,
                    "weight": float(max(0.05, 0.9 - 0.1 * rank_i)),
                    "source": f"trajectory_match_{sc_idx}",
                })
        except Exception:
            pass

    if not modes:
        return None

    eff_sat_scorer = satellite_scorer
    if eff_sat_scorer is None and use_geosem_bev and frames_bgr:
        from .iclr2027_components import score_route_geosem_bev

        def _geosem_scorer(route_ll: np.ndarray) -> float:
            return score_route_geosem_bev(
                route_ll,
                frames_bgr,
                road_graph=primary_road,
                cache_dir=Path(data_dir),
            )

        eff_sat_scorer = _geosem_scorer

    ranked = score_modes_crossview(
        modes,
        road_profile=road_profile,
        sun_heading_deg=sun_deg,
        road_graph=primary_road,
        ocr_anchors_latlon=ocr_pts,
        satellite_scorer=eff_sat_scorer,
    )
    best = ranked[0]
    best_route = np.asarray(best["route_latlon"], dtype=np.float64)
    # Resample to n_query points to match the VPR track contract.
    src_u = np.linspace(0.0, 1.0, len(best_route))
    dst_u = np.linspace(0.0, 1.0, int(n_query))
    out_ll = np.column_stack([
        np.interp(dst_u, src_u, best_route[:, 0]),
        np.interp(dst_u, src_u, best_route[:, 1]),
    ])
    conf = np.full(int(n_query), float(min(0.155, best["combined_score"] * 0.16)), dtype=np.float64)
    diag = {
        "backend": "geosem_bev" if use_geosem_bev else "graph_crossview",
        "traj_backend": traj_backend,
        "road_profile": road_profile,
        "sun_heading": sun_info,
        "n_ocr_anchors": len(ocr_pts),
        "n_modes": len(ranked),
        "best_mode_score": best["combined_score"],
        "best_road_class_score": best["road_class_score"],
        "best_compass_score": best["compass_score"],
        "best_ocr_score": best["ocr_poi_score"],
        "best_crossview_score": best["crossview_score"],
    }
    return out_ll, conf, diag


def run_zero_ref_geosem_bev(
    video_path: Path,
    city: str,
    city_center: tuple[float, float],
    data_dir: Path,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Zero-street-view fallback augmented with ICLR 2027 GeoSem-BEV / Loc2 aerial scoring."""
    kwargs.setdefault("use_geosem_bev", True)
    return run_zero_ref_fallback(video_path, city, city_center, data_dir, **kwargs)
