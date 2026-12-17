"""Multilingual OCR and local VLM scene-text plugins.

Provides swappable ``ocr`` components registered in
:mod:`monocular_osm.components` plus an abstention-gated VLM coarse district
predictor:

* ``rapidocr_sharp`` (Apache-2.0): RapidOCR with CLAHE illumination recovery
  and 2x Lanczos unsharp masking for dark, night, and motion-blurred frames.
* ``paddleocr`` (Apache-2.0): PaddleOCR PP-OCRv5/v6 wrapper supporting 100+
  scripts (Thai, Arabic, Turkish, Devanagari, CJK, Latin) when ``paddleocr``
  is installed.
* ``qwen_vl`` (Apache-2.0): Local GPU vision-language sign reader over
  ``Qwen/Qwen2.5-VL-3B-Instruct`` or ``Qwen/Qwen3-VL-2B-Instruct`` via
  ``transformers`` (configurable with ``MONO_OSM_QWEN_VL_MODEL``).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np

__all__ = [
    "enhance_dashcam_frame_for_ocr",
    "RapidOcrSharpReader",
    "PaddleOcrReader",
    "QwenVlOcrReader",
    "vlm_coarse_district_hypotheses",
]

_DEFAULT_QWEN_VL_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def enhance_dashcam_frame_for_ocr(
    image_bgr: np.ndarray,
    *,
    scale: float = 1.6,
    max_dim: int = 1920,
) -> np.ndarray:
    """Apply CLAHE luminance recovery + Lanczos unsharp mask for dark/blurred signage."""
    import cv2

    img = np.asarray(image_bgr)
    if img.ndim != 3 or img.shape[2] < 3:
        return img
    h, w = img.shape[:2]
    long_side = max(h, w, 1)
    eff_scale = min(float(scale), float(max_dim) / float(long_side)) if long_side > 0 else 1.0
    if long_side > int(max_dim):
        # Downscale 4K inputs cleanly to max_dim before CLAHE to avoid 20+ MP CPU OCR overhead.
        img = cv2.resize(img[:, :, :3], None, fx=eff_scale, fy=eff_scale, interpolation=cv2.INTER_AREA)
        eff_scale = 1.0
    lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    eq = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    if eff_scale > 1.05:
        eq = cv2.resize(eq, None, fx=eff_scale, fy=eff_scale, interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(eq, (0, 0), 1.6)
    return cv2.addWeighted(eq, 1.5, blur, -0.5, 0)


_RAPID_BASE_CACHE: dict[bool, Any] = {}


class RapidOcrSharpReader:
    """RapidOCR augmented with CLAHE + Lanczos sharpening for night/blurred signs."""

    def __init__(self, *, use_gpu: bool = True, scale: float = 1.6, max_dim: int = 1280):
        key = bool(use_gpu)
        base = _RAPID_BASE_CACHE.get(key)
        if base is None:
            from .scene_text import _build_rapid_reader
            base = _build_rapid_reader(use_gpu)
            _RAPID_BASE_CACHE[key] = base
        self._base = base
        self._scale = float(scale)
        self._max_dim = int(max_dim)

    def readtext(self, image: Any) -> list:
        arr = np.asarray(image)
        raw = list(self._base.readtext(arr) or [])
        if arr.ndim >= 2:
            mean_luma = float(np.mean(arr[::8, ::8]))
            # Skip the second CLAHE pass on bright frames that already yielded abundant
            # detections, or bright sharp empty frames where CLAHE adds no text.
            if len(raw) >= 3 and mean_luma >= 70.0:
                return raw
            if len(raw) == 0 and mean_luma >= 95.0:
                try:
                    import cv2
                    g = cv2.cvtColor(arr[::4, ::4, :3], cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr[::4, ::4]
                    if float(cv2.Laplacian(g, cv2.CV_64F).var()) >= 60.0:
                        return raw
                except Exception:
                    pass
        h, w = arr.shape[:2]
        enh = enhance_dashcam_frame_for_ocr(arr, scale=self._scale, max_dim=self._max_dim)
        eh, ew = enh.shape[:2]
        sx = float(w) / max(float(ew), 1.0)
        sy = float(h) / max(float(eh), 1.0)
        extra = []
        seen = {str(t).strip().casefold() for _, t, _ in raw}
        for poly, text, conf in self._base.readtext(enh) or []:
            key = str(text).strip().casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            scaled_poly = [[float(x) * sx, float(y) * sy] for x, y in (poly or [])]
            extra.append((scaled_poly, str(text), float(conf)))
        return raw + extra


class PaddleOcrReader:
    """Multilingual PaddleOCR (PP-OCRv5/v6) adapter matching ``OcrReader``."""

    def __init__(self, languages: tuple[str, ...] = ("en",), use_gpu: bool = True, **kwargs: Any):
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR backend requires `pip install paddleocr paddlepaddle`."
            ) from exc
        lang = str(os.environ.get("MONO_OSM_PADDLEOCR_LANG") or (languages[0] if languages else "en"))
        init_kw: dict[str, Any] = {"lang": lang}
        init_kw.update(kwargs)
        try:
            self._ocr = PaddleOCR(use_textline_orientation=True, **init_kw)
        except TypeError:
            self._ocr = PaddleOCR(use_angle_cls=True, show_log=False, use_gpu=bool(use_gpu), **init_kw)

    def readtext(self, image: Any) -> list:
        img = np.asarray(image)
        if hasattr(self._ocr, "predict"):
            res = self._ocr.predict(img)
            out = []
            for page in res or []:
                texts = page.get("rec_texts") if isinstance(page, dict) else getattr(page, "rec_texts", None)
                scores = page.get("rec_scores") if isinstance(page, dict) else getattr(page, "rec_scores", None)
                polys = page.get("dt_polys") if isinstance(page, dict) else getattr(page, "dt_polys", None)
                for idx, txt in enumerate(texts or []):
                    sc = float(scores[idx]) if scores is not None and idx < len(scores) else 0.9
                    poly = polys[idx].tolist() if polys is not None and idx < len(polys) and hasattr(polys[idx], "tolist") else []
                    out.append((poly, str(txt), sc))
            return out
        res = self._ocr.ocr(img, cls=True)
        out = []
        for page in res or []:
            for item in page or []:
                poly, (txt, sc) = item[0], item[1]
                out.append(([[float(x), float(y)] for x, y in poly], str(txt), float(sc)))
        return out


_QWEN_CACHE: dict[str, tuple[Any, Any]] = {}


def _load_qwen_vl(model_id: str, use_gpu: bool = True) -> tuple[Any, Any]:
    if model_id in _QWEN_CACHE:
        return _QWEN_CACHE[model_id]
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.bfloat16 if (use_gpu and torch.cuda.is_available()) else torch.float32
    device_map = "auto" if (use_gpu and torch.cuda.is_available()) else None
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model.eval()
    _QWEN_CACHE[model_id] = (processor, model)
    return processor, model


def _parse_vlm_text_list(raw_output: str) -> list[str]:
    """Extract clean place/sign strings from a VLM JSON or line-delimited response."""
    text = str(raw_output or "").strip()
    if not text:
        return []
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                out = []
                for item in arr:
                    if isinstance(item, str) and item.strip():
                        out.append(item.strip())
                    elif isinstance(item, dict) and item.get("text"):
                        out.append(str(item["text"]).strip())
                if out:
                    return out
        except Exception:
            pass
    lines = []
    for line in text.splitlines():
        clean = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip().strip('"').strip("'")
        if 2 <= len(clean) <= 80:
            lines.append(clean)
    return lines


class QwenVlOcrReader:
    """Multilingual VLM street-sign reader (Qwen2.5-VL / Qwen3-VL via transformers)."""

    def __init__(self, languages: tuple[str, ...] = ("en",), use_gpu: bool = True, model_id: str | None = None):
        self.model_id = str(model_id or os.environ.get("MONO_OSM_QWEN_VL_MODEL") or _DEFAULT_QWEN_VL_MODEL)
        self.use_gpu = bool(use_gpu)
        self.languages = tuple(languages)

    def readtext(self, image: Any) -> list:
        from PIL import Image
        import torch

        processor, model = _load_qwen_vl(self.model_id, use_gpu=self.use_gpu)
        arr = np.asarray(image)
        rgb = arr[:, :, ::-1] if (arr.ndim == 3 and arr.shape[2] >= 3) else arr
        pil = Image.fromarray(rgb.astype(np.uint8))
        h, w = pil.height, pil.width
        prompt = (
            "Transcribe every legible street name, road number, highway exit sign, "
            "district name, or storefront/landmark name in this dashcam frame in its "
            "original script (including Thai, Arabic, Turkish, Devanagari, CJK, or Latin). "
            "Ignore GPS coordinates, timestamps, and speeds. Return a JSON array of strings."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text_in], images=[pil], padding=True, return_tensors="pt")
        if hasattr(model, "device"):
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=180, do_sample=False)
        trimmed = gen[:, inputs["input_ids"].shape[1]:]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        full_box = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
        return [(full_box, entry, 0.85) for entry in _parse_vlm_text_list(decoded)]


def vlm_coarse_district_hypotheses(
    frames_bgr: list[np.ndarray],
    city: str,
    *,
    model_id: str | None = None,
    max_frames: int = 4,
    max_hypotheses: int = 5,
) -> list[str]:
    """Ask a local VLM for district, bridge, highway, or suburb hypotheses on abstention."""
    if not frames_bgr:
        return []
    from PIL import Image
    import torch

    mid = str(model_id or os.environ.get("MONO_OSM_QWEN_VL_MODEL") or _DEFAULT_QWEN_VL_MODEL)
    processor, model = _load_qwen_vl(mid, use_gpu=True)
    picks = np.linspace(0, len(frames_bgr) - 1, min(int(max_frames), len(frames_bgr))).astype(int)
    pil_imgs = []
    for idx in picks:
        arr = np.asarray(frames_bgr[int(idx)])
        rgb = arr[:, :, ::-1] if (arr.ndim == 3 and arr.shape[2] >= 3) else arr
        pil_imgs.append(Image.fromarray(rgb.astype(np.uint8)).resize((672, 378)))
    prompt = (
        f"These dashcam frames were filmed in or near {city}. "
        "Identify the most likely districts, suburbs, expressways, bridges, or major landmarks "
        "visible in the scene (bridges, toll plazas, overhead gantries, street signs, architecture). "
        f"Return at most {int(max_hypotheses)} concise place names as a JSON array of strings."
    )
    content = [{"type": "image", "image": im} for im in pil_imgs]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_in], images=pil_imgs, padding=True, return_tensors="pt")
    if hasattr(model, "device"):
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    trimmed = gen[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    return _parse_vlm_text_list(decoded)[: int(max_hypotheses)]
