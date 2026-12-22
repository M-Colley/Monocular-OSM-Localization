#!/usr/bin/env python3
"""Head-to-head multilingual OCR sweep on non-Latin benchmark misses.

Compares ``rapidocr_sharp`` (Latin+CJK ONNX) against local GPU ``qwen_vl``
(``Qwen/Qwen2.5-VL-3B-Instruct``, Apache-2.0) or ``paddleocr`` across the
sharpest keyframes of non-Latin localization misses (Bangkok, Riyadh, Ankara,
Mumbai), reporting raw detections, non-Latin script hits, extracted place
candidates, and geocodable in-city anchors without leaking ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monocular_osm import components as comp  # noqa: E402
from monocular_osm.geo import geodesic_distance_m  # noqa: E402
from monocular_osm.location_prior import (  # noqa: E402
    _default_geocode,
    _latlon,
    extract_place_candidates,
)
from monocular_osm.scene_text import is_position_stamp  # noqa: E402

_NON_LATIN_RE = re.compile(r"[\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\u011E\u011F\u0130\u0131\u015E\u015F]")


def sample_sharpest_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    n_candidates: int = 24,
    n_keep: int = 6,
) -> list[tuple[float, np.ndarray]]:
    """Select the ``n_keep`` sharpest frames across ``[start_sec, end_sec]`` via Laplacian variance."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        times = np.linspace(float(start_sec), float(end_sec), int(n_candidates))
        scored: list[tuple[float, float, np.ndarray]] = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            gray = cv2.cvtColor(bgr[::4, ::4, :3], cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            scored.append((sharp, float(t), bgr))
        # Pick the sharpest frame inside each of n_keep uniform temporal bins.
        bins = np.array_split(np.arange(len(scored)), min(int(n_keep), max(1, len(scored))))
        chosen: list[tuple[float, np.ndarray]] = []
        for idxs in bins:
            if len(idxs) == 0:
                continue
            best_i = max(idxs, key=lambda i: scored[int(i)][0])
            _, t_s, bgr = scored[int(best_i)]
            chosen.append((t_s, bgr))
        return chosen
    finally:
        cap.release()


def evaluate_engine_on_clip(
    engine_name: str,
    frames: list[tuple[float, np.ndarray]],
    city: str,
    city_center: tuple[float, float],
    *,
    languages: tuple[str, ...] = ("en",),
    use_gpu: bool = True,
    geocode: bool = True,
) -> dict[str, Any]:
    spec = comp.get_component("ocr", engine_name)
    reader = comp.call_with_compatible_kwargs(spec.factory, tuple(languages), bool(use_gpu))
    t0 = time.perf_counter()
    raw_texts: list[str] = []
    non_latin_texts: list[str] = []
    for _t_s, bgr in frames:
        dets = reader.readtext(bgr) or []
        for item in dets:
            txt = str(item[1]).strip() if len(item) >= 2 else ""
            if not txt or is_position_stamp(txt):
                continue
            raw_texts.append(txt)
            if _NON_LATIN_RE.search(txt):
                non_latin_texts.append(txt)
    elapsed_s = time.perf_counter() - t0
    joined = " , ".join(raw_texts)
    cands = extract_place_candidates(joined, None, max_candidates=20)
    geocoded: list[dict[str, Any]] = []
    if geocode:
        for cand in cands:
            ll = _latlon(_default_geocode(f"{cand}, {city}"))
            if ll is None:
                continue
            dist_km = float(geodesic_distance_m(city_center[0], city_center[1], ll[0], ll[1])) / 1000.0
            if dist_km <= 35.0:
                geocoded.append({"name": cand, "lat": round(ll[0], 5), "lon": round(ll[1], 5), "dist_city_km": round(dist_km, 2)})
    return {
        "engine": engine_name,
        "elapsed_s": round(elapsed_s, 2),
        "n_frames": len(frames),
        "n_raw_detections": len(raw_texts),
        "n_unique_texts": len({t.casefold() for t in raw_texts}),
        "n_non_latin_detections": len(non_latin_texts),
        "sample_non_latin": sorted(set(non_latin_texts))[:8],
        "n_place_candidates": len(cands),
        "n_geocoded_in_city": len(geocoded),
        "geocoded_places": geocoded[:8],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate multilingual OCR engines on non-Latin misses.")
    parser.add_argument("--engines", nargs="+", default=["rapidocr_sharp", "qwen_vl"])
    parser.add_argument("--n-frames", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-geocode", action="store_true")
    args = parser.parse_args(argv)

    targets = [
        ("Bangkok", "overlay_lc2YfKXCUv8", "Bangkok, Thailand", (13.7525, 100.4935), ("th", "en"),
         Path("E:/claude-scoring/test6/data/lc2yfkxcuv8-dash-cam-one-day-with-traffic-in-bangkok/input_0-600.mp4"), 233.0, 323.0),
        ("Riyadh", "overlay_JAlCmdL3u0U", "Riyadh, Saudi Arabia", (24.6389, 46.7160), ("ar", "en"),
         Path("C:/Users/markc/test8-eval/data/jalcmdl3u0u-daily-back-to-home-trip-hd-riyadh-saudi-arabia-70mai-dash-cam/input_0-600.mp4"), 19.0, 597.0),
        ("Ankara", "overlay_0-2FddJzvCw", "Ankara, Turkey", (39.9208, 32.8541), ("tr", "en"),
         Path("C:/Users/markc/test8-eval/data/0-2fddjzvcw-driving-in-ankara-turkey-dashcam-footage/input_0-600.mp4"), 0.0, 305.0),
        ("Mumbai", "overlay_4HIs4fWT3ZI", "Mumbai, India", (19.0760, 72.8777), ("hi", "en"),
         Path("C:/Users/markc/test8-eval/data/4his4fwt3zi-atal-setu-mumbai-trans-harbour-link-mthl-dashcam/input_0-600.mp4"), 10.0, 120.0),
    ]
    # Resolve glob fallback if exact slug differs on disk.
    results: list[dict[str, Any]] = []
    for label, cid, city, cen, langs, vpath, t0, t1 in targets:
        if not vpath.is_file():
            vid = cid.replace("overlay_", "").lower()
            matches = list(vpath.parent.parent.glob(f"{vid}*/input_0-600.mp4"))
            if matches:
                vpath = matches[0]
        if not vpath.is_file():
            results.append({"label": label, "clip": cid, "status": "video_missing", "path": str(vpath)})
            continue
        frames = sample_sharpest_frames(vpath, t0, t1, n_keep=int(args.n_frames))
        row: dict[str, Any] = {"label": label, "clip": cid, "city": city, "languages": list(langs), "engines": {}}
        for eng in args.engines:
            try:
                res = evaluate_engine_on_clip(
                    eng, frames, city, cen, languages=langs, geocode=not args.no_geocode
                )
                row["engines"][eng] = res
                print(
                    f"[{label:8s} | {eng:14s}] raw={res['n_raw_detections']:3d} "
                    f"non_latin={res['n_non_latin_detections']:2d} "
                    f"geocoded={res['n_geocoded_in_city']:2d} ({res['elapsed_s']:.1f}s)"
                )
            except Exception as exc:
                row["engines"][eng] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[{label:8s} | {eng:14s}] ERROR: {type(exc).__name__}: {exc}")
        results.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[multilingual-ocr] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
