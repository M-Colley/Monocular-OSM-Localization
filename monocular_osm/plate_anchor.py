"""License-plate registration-district anchor.

European (here: German) number plates encode the *registration district* in the
leading 1-3 letters (UL = Ulm, M = Munchen, B = Berlin, ...). Most vehicles are
registered locally, so the modal district prefix seen across a dashcam clip is a
strong, free, absolute coarse-location prior — exactly the kind of region gate
the OSM shape-matcher needs to resolve its selection ambiguity.

PRIVACY: we read plates only to extract the *district code* (the 1-3 letter
prefix), which is shared by tens of thousands of vehicles and is not an
individual identifier. We never store or use the full plate number. Consecutive
reads of the same full plate are collapsed so one nearby car cannot dominate the
vote — but only the prefix and a transient hash leave the per-frame scope.

Usage:
    from monocular_osm.plate_anchor import plate_district_anchor
    anchor = plate_district_anchor("clip.mp4")  # -> {lat, lon, radius_m, code, ...}
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .kfz_codes import KFZ_DISTRICTS

# German plate format: <district 1-3 letters> <serial 1-2 letters> <1-4 digits>,
# at most 8 characters total.
_SERIAL_RE = re.compile(r"^[A-ZÄÖÜ]{1,2}\d{1,4}$")
# OCR text that PRESERVED the district separator ("UL-AB 123") — the split is
# explicit, so even otherwise-ambiguous strings resolve correctly.
_SEP_RE = re.compile(r"^([A-ZÄÖÜ]{1,3})[\s\-.·:]+([A-ZÄÖÜ]{1,2})[\s\-.·:]*(\d{1,4})$")


def _candidate_codes(raw_text: str) -> list[str]:
    """All KFZ district codes consistent with one OCR plate read.

    The old greedy longest-prefix regex mis-split 1-2-letter-code cities:
    stripped 'BAB123' (Berlin B-AB 123) matched as 'BA' = Bamberg, 'MAB123'
    (Munich M-AB) as 'MA' = Mannheim. If the separator survived OCR we split
    on it; otherwise we enumerate EVERY split (prefix 1-3 letters, remainder
    1-2 serial letters + 1-4 digits) and return all valid codes. Callers only
    vote when exactly one code survives — an ambiguous read must not vote.
    """
    up = raw_text.upper().strip()
    m = _SEP_RE.match(up)
    if m:
        return [m.group(1)] if m.group(1) in KFZ_DISTRICTS else []
    t = re.sub(r"[^A-ZÄÖÜ0-9]", "", up)
    if len(t) > 8:
        return []
    codes = []
    for n in (1, 2, 3):
        if t[:n] in KFZ_DISTRICTS and _SERIAL_RE.match(t[n:]):
            codes.append(t[:n])
    return codes


@dataclass
class PlateAnchor:
    lat: float
    lon: float
    radius_m: float
    code: str
    district: str
    votes: int
    total_unique: int
    margin: float          # winner_votes / second_votes  (confidence of the vote)
    tally: dict


_ALPR_SINGLETON = None


def _alpr():
    global _ALPR_SINGLETON
    if _ALPR_SINGLETON is None:
        from fast_alpr import ALPR
        alpr_kw: dict = {
            "detector_model": "yolo-v9-t-384-license-plate-end2end",
            "ocr_model": "global-plates-mobile-vit-v2-model",
        }
        try:
            import onnxruntime as ort
            avail = list(ort.get_available_providers())
            providers = [p for p in avail if p != "AzureExecutionProvider"] or ["CPUExecutionProvider"]
            alpr_kw["detector_providers"] = providers
            alpr_kw["ocr_providers"] = providers
            alpr_kw["ocr_device"] = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
        except Exception:
            pass
        try:
            if "detector_batch_size" in inspect.signature(ALPR.__init__).parameters:
                alpr_kw["detector_batch_size"] = 8
        except Exception:
            pass
        _ALPR_SINGLETON = ALPR(**alpr_kw)
    return _ALPR_SINGLETON


def _iter_frame_prefixes(results, min_conf: float):
    """Yield (district_prefix, plate_hash) for confident reads in one frame."""
    for r in results:
        o = getattr(r, "ocr", None)
        if o is None or not o.text:
            continue
        conf = getattr(o, "confidence", None)
        try:
            conf = float(np.mean(conf)) if conf is not None else 0.0
        except Exception:
            conf = float(conf or 0.0)
        t = re.sub(r"[^A-ZÄÖÜ0-9]", "", o.text.upper())
        if conf < min_conf or len(t) < 5:
            continue
        codes = _candidate_codes(o.text)
        # Ambiguous splits (BAB123 = B-AB or BA-B) must not vote: the old
        # greedy prefix credited Bamberg for every Berlin two-serial plate.
        if len(codes) != 1:
            continue
        yield codes[0], hashlib.md5(t.encode()).hexdigest()[:8]


def _read_prefixes(frames, alpr, min_conf: float = 0.55, batch_size: int = 16):
    """Yield (district_prefix, plate_hash) for confident plate reads.

    Uses ``alpr.predict_batch`` in bounded chunks when the installed ``fast-alpr``
    version supports batched inference, and falls back to single-frame
    ``alpr.predict`` otherwise.
    """
    predict_batch = getattr(alpr, "predict_batch", None)
    if callable(predict_batch):
        step = max(1, int(batch_size))
        chunk: list = []
        for img in frames:
            chunk.append(img)
            if len(chunk) >= step:
                for frame_results in predict_batch(chunk):
                    yield from _iter_frame_prefixes(frame_results, min_conf)
                chunk = []
        if chunk:
            for frame_results in predict_batch(chunk):
                yield from _iter_frame_prefixes(frame_results, min_conf)
        return

    for img in frames:
        yield from _iter_frame_prefixes(alpr.predict(img), min_conf)


def _sample_frames(video_path: str, every_sec: float, max_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(every_sec * fps)))
    out = []
    can_grab = callable(getattr(cap, "grab", None)) and callable(getattr(cap, "retrieve", None))
    if can_grab and step <= 180 and n > 0:
        for fi in range(n):
            if fi % step == 0:
                ok, f = cap.read()
                if not ok:
                    break
                out.append(f)
                if len(out) >= max_frames:
                    break
            else:
                if not cap.grab():
                    break
    else:
        for fi in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, f = cap.read()
            if ok:
                out.append(f)
            if len(out) >= max_frames:
                break
    cap.release()
    return out


def _plate_cache_sig(video_path: str, every_sec: float, max_frames: int) -> dict | None:
    try:
        st = os.stat(video_path)
        return {
            "v": 1,
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "every_sec": round(float(every_sec), 3),
            "max_frames": int(max_frames),
        }
    except OSError:
        return None


def plate_district_anchor(
    video_path: str,
    *,
    every_sec: float = 3.0,
    max_frames: int = 200,
    geocode_fn=None,
    frames=None,
    cache_path: str | Path | None = None,
    backend: str | None = None,
) -> PlateAnchor | None:
    """Read plates across the clip, vote on the registration district, and return
    a coarse region anchor (district centroid + radius). None if no confident
    district emerges.

    geocode_fn(name)->(lat,lon) defaults to osmnx/Nominatim. ``backend`` selects
    a registered ``plate_reader`` component (default ``fast_alpr``; ``none``
    disables plate reading cleanly for ablation runs).
    """
    from . import components as _comp

    eff_backend = (backend or _comp.get_active_component("plate_reader", "fast_alpr")).strip().lower()
    if eff_backend == "none":
        return None
    if eff_backend != "fast_alpr":
        spec = _comp.get_component("plate_reader", eff_backend)
        return _comp.call_with_compatible_kwargs(
            spec.factory,
            video_path,
            every_sec=every_sec,
            max_frames=max_frames,
            geocode_fn=geocode_fn,
            frames=frames,
            cache_path=cache_path,
        )

    sig = _plate_cache_sig(video_path, every_sec, max_frames) if (
        cache_path is not None and frames is None
    ) else None
    cpath = Path(cache_path) if (cache_path is not None and sig is not None) else None
    if cpath is not None and cpath.is_file():
        try:
            blob = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(blob, dict) and blob.get("signature") == sig:
                rec = blob.get("anchor")
                if rec is None:
                    return None
                return PlateAnchor(**rec)
        except Exception:
            pass

    if frames is None:
        frames = _sample_frames(video_path, every_sec, max_frames)
    if not frames:
        return None

    alpr = _alpr()
    # Collapse consecutive identical plates (same car tracked) into one vote each,
    # so a single nearby vehicle cannot stuff the ballot.
    seen_plate = None
    votes: Counter = Counter()
    unique_plates: set = set()
    for code, phash in _read_prefixes(frames, alpr):
        if phash == seen_plate:
            continue
        seen_plate = phash
        if phash in unique_plates:
            continue
        unique_plates.add(phash)
        votes[code] += 1

    def _save_cache(anchor: PlateAnchor | None) -> PlateAnchor | None:
        if cpath is not None and sig is not None:
            try:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "signature": sig,
                    "anchor": None if anchor is None else {
                        "lat": anchor.lat, "lon": anchor.lon, "radius_m": anchor.radius_m,
                        "code": anchor.code, "district": anchor.district, "votes": anchor.votes,
                        "total_unique": anchor.total_unique, "margin": anchor.margin,
                        "tally": anchor.tally,
                    },
                }
                tmp = cpath.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(tmp, cpath)
            except Exception:
                pass
        return anchor

    if not votes:
        return _save_cache(None)
    ranked = votes.most_common()
    code, n = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0
    margin = n / second if second else float(n)
    # Vote-margin gate: a confident anchor from a scattered ballot does more
    # harm than none (it drives the wrong-district penalty downstream). Require
    # at least 2 votes and a clear winner over the runner-up.
    if n < 2 or (second and n <= 1.5 * second):
        return _save_cache(None)
    district = KFZ_DISTRICTS[code]

    if geocode_fn is None:
        import osmnx as ox

        def geocode_fn(name):
            return tuple(ox.geocode(name))

    try:
        lat, lon = geocode_fn(f"{district}, Germany")
    except Exception:
        return _save_cache(None)

    # District radius: German Landkreise are ~15-30 km across; use a generous
    # gate so the true area is inside even for a city-edge drive.
    return _save_cache(PlateAnchor(
        lat=float(lat), lon=float(lon), radius_m=20000.0,
        code=code, district=district, votes=int(n),
        total_unique=len(unique_plates), margin=float(margin),
        tally=dict(ranked),
    ))
