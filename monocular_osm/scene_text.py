"""Scene-text extraction from video frames (OCR).

Reads text off sampled frames — shop/POI/building names, direction
signs — so the pipeline can geocode it into an *absolute* position
anchor (see :mod:`text_anchor`). This is the only channel that injects
absolute geographic information from the video; everything else is
relative shape matching, which is why it's the lever against the VO
drift that otherwise floats the whole solution (see the README's
"Why re-ranking has a ceiling").

OCR is slow, so results are cached to JSON keyed by the sampling
parameters AND the engine — two backends read different text off the
same pixels. Both engines (``rapidocr`` by default, ``easyocr``) are
imported lazily, and a reader can be injected for tests via
``ocr_reader``.

Resolution note: at the 720p of the reference clip, street-name plates
are not legible, but large signage (``Sedelhöfe``, ``Haus der
Wirtschaft``, ``Polizeipräsidium``) is — and those geocode to useful
anchors. A true-4K source additionally exposes street-name plates.
"""

from __future__ import annotations

import json
import math
import operator
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol


@dataclass(frozen=True)
class SceneText:
    """One OCR detection: recovered ``text`` with ``confidence`` in
    [0, 1] read from the frame at ``t_sec`` seconds.

    ``bbox`` is the axis-aligned pixel box ``(x_min, y_min, x_max, y_max)``
    of the detection in the source frame, or ``None`` when unavailable
    (older caches, injected test readers). It is kept so a downstream
    consumer can crop the sign back out of the frame — e.g. the VLM
    here-vs-direction sign classifier (:func:`src.vlm_anchor.classify_sign_types`)
    that decides whether a geocoded anchor names *this* location or a place
    a directional sign is pointing to. Added as an optional trailing field
    so positional ``SceneText(text, conf, t_sec)`` construction and
    ``SceneText(**old_cache_dict)`` both keep working.
    """
    text: str
    confidence: float
    t_sec: float
    bbox: tuple[float, float, float, float] | None = None


class OcrReader(Protocol):
    """Minimal contract matching ``easyocr.Reader``.

    ``readtext`` returns a list of ``(bbox, text, confidence)`` for one
    image (HxWx3 BGR uint8). Tests inject a stand-in; production wraps
    ``easyocr.Reader([...]).readtext``.
    """

    def readtext(self, image) -> list:  # pragma: no cover - structural
        ...


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


def _cache_signature(
    sample_interval_sec: float,
    start_sec: float,
    end_sec: float | None,
    languages: tuple[str, ...],
    min_confidence: float,
    min_len: int,
    super_res: bool = False,
    video_path: Path | None = None,
    engine: str = "rapidocr",
    sample_count: int | None = None,
    select_sharpest: bool = False,
) -> dict:
    sig = {
        "sample_interval_sec": sample_interval_sec,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "languages": list(languages),
        "min_confidence": min_confidence,
        "min_len": min_len,
        "super_res": super_res,
        # Bumped when the detection schema changed to also carry the pixel
        # bbox: an old cache (no bbox) must regenerate so the sign-type
        # classifier has boxes to crop from. Bump again on future schema
        # changes.
        "schema": 2,
        # Two engines read different text off the same pixels, so a cache
        # built with one must not be served to the other.
        "engine": engine,
    }
    if select_sharpest:
        sig["select_sharpest"] = True
    if sample_count is not None:
        sig["sample_count"] = sample_count
    # Video identity: re-downloading the same submission at a different
    # resolution/format into the same slug must invalidate the cache instead
    # of silently serving detections OCR'd from the old file.
    if video_path is not None:
        p = Path(video_path)
        try:
            st = p.stat()
            sig["video"] = {"name": p.name, "size": int(st.st_size),
                            "mtime": int(st.st_mtime)}
        except OSError:
            sig["video"] = {"name": p.name, "size": None, "mtime": None}
    return sig


def _upscale_sharpen(image, scale: float = 2.5):
    """Lanczos upscale + unsharp mask — recovers legible street text from low-res
    signage (London 720p: ~2x more high-conf detections; recovers Holborn/Bloomsbury)."""
    import cv2
    import numpy as np
    img = np.asarray(image)
    up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), 2.0)
    return cv2.addWeighted(up, 1.6, blur, -0.6, 0)


def _load_cache(cache_path: Path, sig: dict) -> list[SceneText] | None:
    if not cache_path.exists():
        return None
    try:
        blob = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if blob.get("signature") != sig:
        return None
    out: list[SceneText] = []
    for d in blob.get("detections", []):
        # JSON has no tuples: a persisted bbox comes back as a list. Restore
        # it to a tuple so equality with freshly-built detections holds.
        bb = d.get("bbox")
        if bb is not None:
            d = {**d, "bbox": tuple(bb)}
        out.append(SceneText(**d))
    return out


def _save_cache(cache_path: Path, sig: dict, detections: list[SceneText]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {"signature": sig, "detections": [asdict(d) for d in detections]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------


def _polygon_to_bbox(poly) -> tuple[float, float, float, float] | None:
    """easyocr's 4-point polygon [[x,y], ...] → axis-aligned
    ``(x_min, y_min, x_max, y_max)``. ``None`` for an empty/degenerate box
    (e.g. the ``[]`` that injected test readers supply)."""
    try:
        pts = [(float(x), float(y)) for x, y in poly]
    except (TypeError, ValueError):
        return None
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


class RapidOcrReader:
    """:class:`OcrReader` over RapidOCR (PP-OCRv6 on onnxruntime).

    Measured against easyocr on 320 frames of the overlay fleet, both
    engines seeing identical images and the same three preprocessing
    variants: parse yield 92.5% -> 96.6%, and coordinates landing more
    than 100 m from the neighbouring reference — a real character misread
    rather than interpolation noise — 4.1% -> 2.6%. Its gains concentrate
    on the formats that need the most repair downstream: the DOD LS460W
    DMS clips and the low-contrast ROVE stamp.

    It costs ~5x easyocr's wall clock as configured here (onnxruntime CPU
    versus easyocr on GPU); ``providers`` accepts the onnxruntime
    execution providers if a GPU build is available.

    RapidOCR returns parallel tuples rather than easyocr's per-detection
    triples, so this adapts them to the Protocol the rest of the pipeline
    expects. Note the pip metadata asks for ``opencv_python`` while this
    project installs ``opencv-python-headless`` — the same ``cv2`` module
    under a different distribution name. The version constraint
    (>=4.5.1.48) is satisfied; pip's complaint is about the name only, and
    RapidOCR runs fine on the headless build.
    """

    def __init__(self, *, use_gpu: bool = False, **kwargs):
        from rapidocr import RapidOCR

        if use_gpu and "params" not in kwargs:
            try:
                import onnxruntime as ort
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    self._engine = RapidOCR(
                        params={"EngineConfig.onnxruntime.use_cuda": True}, **kwargs
                    )
                    return
            except Exception:
                pass
        self._engine = RapidOCR(**kwargs)

    def readtext(self, image) -> list:
        result = self._engine(image)
        texts = getattr(result, "txts", None)
        if not texts:
            return []
        scores = getattr(result, "scores", None) or [1.0] * len(texts)
        boxes = getattr(result, "boxes", None)
        out = []
        for i, (text, score) in enumerate(zip(texts, scores)):
            box = boxes[i] if boxes is not None and i < len(boxes) else []
            out.append(([[float(x), float(y)] for x, y in box], str(text),
                        float(score)))
        return out


def _easyocr_reader(languages: tuple[str, ...], use_gpu: bool) -> OcrReader:
    import easyocr  # lazy: heavy import + model download on first use

    return easyocr.Reader(list(languages), gpu=use_gpu, verbose=False)


def _build_rapid_reader(use_gpu: bool) -> OcrReader:
    if use_gpu:
        import inspect
        try:
            if "use_gpu" in inspect.signature(RapidOcrReader).parameters:
                return RapidOcrReader(use_gpu=True)
        except (TypeError, ValueError):
            pass
    return RapidOcrReader()


def _default_reader(languages: tuple[str, ...], use_gpu: bool,
                    engine: str = "rapidocr") -> OcrReader:
    """Build the configured OCR engine, degrading rather than failing.

    ``rapidocr`` is the default — it reads the dashcam stamps measurably
    better (see :class:`RapidOcrReader`) and, unlike easyocr, needs no
    torch. Both built-in engines are optional extras, so a request for one
    that is not installed falls back to the other with a warning instead
    of taking down a run over a channel that is only one of several.
    Additional engines (including ``none`` and custom plugins registered via
    :mod:`monocular_osm.components`) are resolved from the component registry.
    """
    from . import components as _comp

    if engine in ("easyocr", "rapidocr"):
        order = ["rapidocr", "easyocr"] if engine == "rapidocr" else ["easyocr", "rapidocr"]
        errors = []
        for name in order:
            try:
                return (_build_rapid_reader(use_gpu) if name == "rapidocr"
                        else _easyocr_reader(languages, use_gpu))
            except ImportError as e:
                errors.append(f"{name}: {e}")
                if name == engine:
                    import warnings
                    warnings.warn(
                        f"OCR engine {engine!r} is not installed ({e}); falling back "
                        f"to the other backend. Install it with "
                        f"`pip install -e \".[{'rapidocr' if engine == 'rapidocr' else 'easyocr'}]\"`.",
                        RuntimeWarning, stacklevel=2)
        raise ImportError(
            "No OCR backend available. Install one:\n"
            "    pip install -e \".[rapidocr]\"   # default, no torch\n"
            "    pip install -e \".[easyocr]\"    # alternative\n"
            + "\n".join(f"  tried {e}" for e in errors))

    if _comp.has_component("ocr", engine):
        spec = _comp.get_component("ocr", engine)
        return _comp.call_with_compatible_kwargs(spec.factory, languages, use_gpu)

    avail = ", ".join(repr(s.name) for s in _comp.list_components("ocr")["ocr"])
    raise ValueError(f"unknown OCR engine {engine!r}; expected one of: {avail}")


# Text a dashcam burns into every frame - its GPS fix and speed - is the
# ground truth of the overlay benchmark and never location evidence: a
# geocoder accepts "41.8933, -87.6216" as a query, so a stamp read as a
# "place name" would hand the answer to the localizer. It is dropped here, at
# the source, so no consumer (the coarse OCR seed, sign anchors) can see it.
# Fragments go too: OCR often splits one stamp over several detections.
_COORD_FRAGMENT = re.compile(r"\d{1,3}[.,]\d{3,}")
# degrees-minutes with the degree sign kept, or lost to a space by OCR
_DMS_FRAGMENT = re.compile(r"\d{1,3}\s*(?:[°º*]|\s)\s*\d{1,2}\s*['’′]")
# OCR can join degrees+minutes and concatenate the next coordinate directly
# after the hemisphere: 4025'32"N7400'11"W. Require a minute mark, seconds
# and an explicit hemisphere so road refs, EAST/WEST and names like "1960's"
# stay available. This rejects fragments; it does not parse a geographic fix.
_COMPACT_DMS_BODY = r"\d{2,5}\s*['’′]\s*\d{1,2}(?:[.,]\d+)?\s*[\"”″]?"
_COMPACT_DMS_FRAGMENT = re.compile(
    r"(?<![A-Z0-9])(?:" + _COMPACT_DMS_BODY + r"\s*[NSEW](?![A-Z])|"
    r"[NSEW]\s*[:=]?\s*" + _COMPACT_DMS_BODY + r"(?![A-Z0-9]))", re.IGNORECASE)
_HEMI_FRAGMENT = re.compile(r"\b[NSEW]\s*[:=]\s*\d", re.IGNORECASE)
_SPEED_STAMP = re.compile(r"\d{1,3}\s*(?:MPH|KPH|KM\s*/?\s*H)\b", re.IGNORECASE)


def is_position_stamp(text: str) -> bool:
    """True for burned-in GPS / speed overlay text, whole or in fragments."""
    from .gps_overlay import normalize_overlay_text, parse_latlon

    t = normalize_overlay_text(str(text or ""))
    return bool(parse_latlon(t) or _COORD_FRAGMENT.search(t) or _DMS_FRAGMENT.search(t)
                or _COMPACT_DMS_FRAGMENT.search(t)
                or _HEMI_FRAGMENT.search(t) or _SPEED_STAMP.search(t))


def _without_stamps(detections: list) -> list:
    return [d for d in detections if not is_position_stamp(d.text)]


def extract_scene_text(
    video_path: Path,
    *,
    sample_interval_sec: float = 6.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    languages: tuple[str, ...] = ("de", "en"),
    min_confidence: float = 0.3,
    min_len: int = 3,
    cache_path: Path | None = None,
    ocr_reader: OcrReader | None = None,
    use_gpu: bool = True,
    super_res: bool = False,
    frame_reader: Callable[[Path, float, float | None, float], Iterable] | None = None,
    engine: str = "rapidocr",
    sample_count: int | None = None,
    select_sharpest: bool = False,
) -> list[SceneText]:
    """OCR text off frames of ``video_path`` every ``sample_interval_sec``.

    Returns detections with ``confidence >= min_confidence`` and at least
    ``min_len`` non-space characters, in time order, never including burned-in
    GPS or speed stamps (:func:`is_position_stamp`). Results are cached
    to ``cache_path`` keyed by the sampling parameters; a matching cache
    short-circuits the (slow) OCR entirely.

    ``sample_count`` optionally selects a fixed linspace frame grid instead
    of interval sampling. Native frames are consumed one at a time.
    ``select_sharpest`` picks the highest-Laplacian-variance frame in a small
    neighbourhood around each sample index to mitigate motion blur on
    accelerated clips. ``ocr_reader`` / ``frame_reader`` are injection points
    for tests so no real easyocr model or video decode is needed.
    """
    video_path = Path(video_path)
    if sample_count is not None:
        sample_count = _sample_count(sample_count)
    sig = _cache_signature(
        sample_interval_sec, start_sec, end_sec, tuple(languages),
        min_confidence, min_len, super_res, video_path=video_path,
        engine=engine, sample_count=sample_count,
        select_sharpest=select_sharpest,
    )
    if cache_path is not None:
        cached = _load_cache(Path(cache_path), sig)
        if cached is not None:
            return _without_stamps(cached)

    frames = (frame_reader(video_path, start_sec, end_sec, sample_interval_sec)
              if frame_reader is not None else _sample_frames(
                  video_path, start_sec, end_sec, sample_interval_sec,
                  sample_count=sample_count, select_sharpest=select_sharpest))
    reader = ocr_reader or _default_reader(tuple(languages), use_gpu, engine)

    detections: list[SceneText] = []
    try:
        for t_sec, image in frames:
            if super_res:
                image = _upscale_sharpen(image)
            for item in reader.readtext(image):
                # easyocr returns (bbox, text, confidence); bbox is a 4-point
                # polygon [[x,y], ...]. Keep an axis-aligned box so the sign
                # can be cropped back out later.
                _bbox, text, conf = item
                text = str(text).strip()
                if float(conf) >= min_confidence and len(text) >= min_len:
                    detections.append(SceneText(
                        text=text, confidence=float(conf), t_sec=float(t_sec),
                        bbox=_polygon_to_bbox(_bbox)))
    finally:
        close = getattr(frames, "close", None)
        if callable(close):
            close()

    if cache_path is not None:
        _save_cache(Path(cache_path), sig, detections)
    return _without_stamps(detections)


def _sample_count(value):
    try:
        count = operator.index(value)
    except TypeError as exc:
        raise ValueError("OCR sample count must be a positive integer") from exc
    if isinstance(value, bool) or count < 1:
        raise ValueError("OCR sample count must be a positive integer")
    return count


def _frame_sharpness(frame_bgr) -> float:
    """Laplacian focus variance on a downsampled frame for blur-resistant picking."""
    import cv2

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    h, w = gray.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / float(max(h, w))
        gray = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sample_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    interval_sec: float,
    *,
    sample_count: int | None = None,
    select_sharpest: bool = False,
    sharp_window_frames: int = 5,
) -> Iterator[tuple[float, object]]:
    """Yield ``(t_sec, frame_bgr)`` sampled every ``interval_sec``.

    Native resolution is retained for text legibility. Yielding each image
    directly to OCR bounds memory independently of recording length.
    """
    import cv2
    import numpy as np

    if not math.isfinite(interval_sec) or interval_sec <= 0:
        raise ValueError("OCR sample interval must be finite and positive")
    if sample_count is not None:
        sample_count = _sample_count(sample_count)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2 failed to open {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # Fragmented containers report zero frames: interval mode retains
        # its EOF fallback; fixed-count mode needs a finite requested window.
        end = (int(end_sec * fps) if end_sec is not None
               else (total if total > 0 else float("inf")))
        start = int(start_sec * fps)
        if sample_count is not None:
            if not math.isfinite(end):
                raise ValueError("fixed OCR sampling needs a known duration or end time")
            # Fixed-count callers pass a VO frame time (index / fps); flooring
            # its float product can land one frame before it (118.99999 -> 118).
            start = int(math.floor(start_sec * fps + 1e-6))
            stop = min(int(end), total) if total > 0 else int(end)
            indices = np.linspace(start, stop - 1, min(sample_count, max(0, stop - start))).astype(int)
        else:
            indices = None
        idx, selected = start, 0
        step = max(1, int(interval_sec * fps))
        half_win = max(1, int(sharp_window_frames) // 2)
        real_cv_cap = isinstance(cv2.VideoCapture, type) and isinstance(cap, cv2.VideoCapture)
        cur_pos = -1

        def _position_capture(target_idx: int) -> bool:
            nonlocal cur_pos
            if real_cv_cap and cur_pos >= 0 and target_idx >= cur_pos and (target_idx - cur_pos) <= 180:
                for _ in range(target_idx - cur_pos):
                    if not cap.grab():
                        cur_pos = -1
                        return False
                cur_pos = target_idx
                return True
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            cur_pos = target_idx
            return True

        while True:
            if indices is not None:
                if selected >= len(indices):
                    break
                idx = int(indices[selected])
            elif idx >= end:
                break
            if select_sharpest and sample_count is None:
                win_start = max(start, idx - half_win)
                if not _position_capture(win_start):
                    break
                best_frame = None
                best_idx = idx
                best_var = -1.0
                for off in range(int(sharp_window_frames)):
                    fi = win_start + off
                    if math.isfinite(end) and fi >= end:
                        break
                    ok, cand = cap.read()
                    if not ok:
                        cur_pos = -1
                        break
                    cur_pos = fi + 1
                    var = _frame_sharpness(cand)
                    if var > best_var:
                        best_var = var
                        best_frame = cand
                        best_idx = fi
                if best_frame is None:
                    break
                yield float(best_idx / fps), best_frame
            else:
                if not _position_capture(idx):
                    if sample_count is not None:
                        raise RuntimeError(f"cannot decode fixed OCR frame {idx}")
                    break
                ok, frame = cap.read()
                if not ok:
                    cur_pos = -1
                    if sample_count is not None:
                        raise RuntimeError(f"cannot decode fixed OCR frame {idx}")
                    break
                cur_pos = idx + 1
                timestamp = idx / fps
                if sample_count is not None:
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    timestamp = pos_ms / 1000 if pos_ms > 0 else timestamp
                yield float(timestamp), frame
            idx += step
            selected += 1
    finally:
        cap.release()
