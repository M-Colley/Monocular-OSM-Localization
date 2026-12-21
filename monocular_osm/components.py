"""Swappable benchmark component registry and plugin loader.

Provides a unified, typed plugin architecture for swapping individual pipeline
components without editing core orchestration code. Seven benchmark tasks are
registered with built-in defaults and accept runtime Python registration,
``--component-plugin`` files/modules, or installed ``monocular_osm.components``
entry points:

* ``ocr``: scene-text and road-sign recognition (``rapidocr``, ``easyocr``, ``none``)
* ``trajectory``: monocular camera trajectory estimation (``orb``, ``loopmap``, ``da3``, ``auto``)
* ``vpr_backbone``: global visual place recognition descriptor (``megaloc``, ``eigenplaces``)
* ``ref_provider``: street-level reference imagery source (``mapillary``, ``kartaview``, ``panoramax``, ``union``)
* ``sequence_decoder``: temporal VPR sequence decoder (``viterbi``, ``argmax``)
* ``plate_reader``: license-plate district prior (``fast_alpr``, ``none``)
* ``geocoder``: place-name geocoder for text/OCR priors (``nominatim``, ``offline``)

Example custom swap in 15 lines::

    from monocular_osm.components import component

    @component("sequence_decoder", "my_decoder", description="Custom temporal matcher", license="MIT")
    def decode(sims, ref_latlon, dt_s):
        return sims.argmax(axis=1)
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import threading
from typing import Any, Protocol

__all__ = [
    "COMPONENT_TASKS",
    "TASK_ALIASES",
    "TASK_TO_CONFIG_FIELD",
    "TASK_TO_CLI_FLAG",
    "ComponentSpec",
    "OcrComponentFactory",
    "TrajectoryComponent",
    "VprBackboneFactory",
    "RefProviderComponent",
    "SequenceDecoderComponent",
    "PlateReaderComponent",
    "GeocoderComponent",
    "register_component",
    "unregister_component",
    "component",
    "temporary_component",
    "get_component",
    "has_component",
    "list_components",
    "default_component_name",
    "canonical_task",
    "load_plugin",
    "load_plugins",
    "loaded_plugins",
    "discover_entry_points",
    "active_components",
    "get_active_component",
    "current_active_components",
    "parse_component_overrides",
    "describe_active_components",
    "format_components_table",
    "call_with_compatible_kwargs",
]


class OcrComponentFactory(Protocol):
    """Factory returning an object with ``readtext(image) -> list[(poly, text, conf)]``."""

    def __call__(self, languages: tuple[str, ...], use_gpu: bool) -> Any: ...


class TrajectoryComponent(Protocol):
    """Callable returning ``(xz[N, 2], timestamps[N])`` or ``None`` for a video segment."""

    def __call__(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float | None,
        *,
        stride: int = 8,
        max_width: int = 640,
        speed_mult: float = 1.0,
        keyframe_hz: float = 1.0,
        max_keyframes: int = 320,
    ) -> tuple[Any, Any] | None: ...


class VprBackboneFactory(Protocol):
    """Factory returning a callable model mapping ``[B, 3, H, W]`` tensors to ``[B, D]`` features."""

    def __call__(self, device: str) -> Any: ...


class RefProviderComponent(Protocol):
    """Callable returning a list of ``{"id", "lat", "lon", "url"}`` reference dicts."""

    def __call__(
        self,
        center: tuple[float, float],
        radius_m: float,
        cache_dir: str | None,
        cap: int,
        token: str | None,
        *,
        spatial_dedup_m: float | None = None,
    ) -> list[dict[str, Any]]: ...


class SequenceDecoderComponent(Protocol):
    """Callable mapping ``(sims[Q, R], ref_latlon[R, 2], dt_s)`` to ``int32[Q]`` indices."""

    def __call__(self, sims: Any, ref_latlon: Any, dt_s: float) -> Any: ...


class PlateReaderComponent(Protocol):
    """Callable returning a ``PlateAnchor`` (or ``None``) for a video path."""

    def __call__(
        self,
        video_path: str,
        *,
        every_sec: float = 3.0,
        max_frames: int = 200,
        geocode_fn: Callable | None = None,
        frames: Any = None,
        cache_path: str | Path | None = None,
    ) -> Any: ...


class GeocoderComponent(Protocol):
    """Callable mapping a place query string to a Nominatim-style dict, ``(lat, lon)``, or ``None``."""

    def __call__(self, query: str) -> Any: ...


COMPONENT_TASKS: dict[str, str] = {
    "ocr": "Scene-text and road-sign OCR reader",
    "trajectory": "Monocular camera ego-motion / SfM trajectory estimator",
    "vpr_backbone": "Global Visual Place Recognition image descriptor",
    "ref_provider": "Street-level reference imagery provider",
    "sequence_decoder": "Temporal VPR sequence decoder",
    "plate_reader": "License-plate registration district prior",
    "geocoder": "Place-name geocoder for title and OCR priors",
    "zero_ref_fallback": "Zero-street-view abstention fallback (graph filter + cross-view BEV)",
}

TASK_ALIASES: dict[str, str] = {
    "ocr": "ocr",
    "ocr_engine": "ocr",
    "traj": "trajectory",
    "trajectory": "trajectory",
    "traj_backend": "trajectory",
    "vo": "trajectory",
    "vpr": "vpr_backbone",
    "backbone": "vpr_backbone",
    "vpr_backbone": "vpr_backbone",
    "source": "ref_provider",
    "vpr_source": "ref_provider",
    "ref_provider": "ref_provider",
    "provider": "ref_provider",
    "decoder": "sequence_decoder",
    "vpr_decoder": "sequence_decoder",
    "sequence_decoder": "sequence_decoder",
    "plate": "plate_reader",
    "plate_backend": "plate_reader",
    "plate_reader": "plate_reader",
    "geocode": "geocoder",
    "geocoder": "geocoder",
    "geocoder_backend": "geocoder",
    "fallback": "zero_ref_fallback",
    "zero_ref": "zero_ref_fallback",
    "zero_ref_fallback": "zero_ref_fallback",
}

TASK_TO_CONFIG_FIELD: dict[str, str] = {
    "ocr": "ocr_engine",
    "trajectory": "traj_backend",
    "vpr_backbone": "vpr_backbone",
    "ref_provider": "vpr_source",
    "sequence_decoder": "vpr_decoder",
    "plate_reader": "plate_backend",
    "geocoder": "geocoder_backend",
    "zero_ref_fallback": "zero_ref_fallback",
}

TASK_TO_CLI_FLAG: dict[str, str] = {
    "ocr": "--ocr-engine",
    "trajectory": "--traj-backend",
    "vpr_backbone": "--vpr-backbone",
    "ref_provider": "--vpr-source",
    "sequence_decoder": "--sequence-decoder",
    "plate_reader": "--plate-backend",
    "geocoder": "--geocoder-backend",
    "zero_ref_fallback": "--zero-ref-fallback",
}

_BUILTIN_DEFAULTS: dict[str, str] = {
    "ocr": "rapidocr",
    "trajectory": "orb",
    "vpr_backbone": "megaloc",
    "ref_provider": "mapillary",
    "sequence_decoder": "viterbi",
    "plate_reader": "fast_alpr",
    "geocoder": "nominatim",
    "zero_ref_fallback": "none",
}

ENTRY_POINT_GROUP = "monocular_osm.components"


@dataclass(frozen=True)
class ComponentSpec:
    """Metadata and factory for one registered benchmark component."""

    task: str
    name: str
    factory: Callable[..., Any]
    description: str = ""
    version: str = "builtin"
    license: str | None = None
    default: bool = False
    builtin: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "default": self.default,
            "builtin": self.builtin,
            "description": self.description,
            "meta": dict(self.meta),
        }


_LOCK = threading.RLock()
_REGISTRY: dict[str, dict[str, ComponentSpec]] = {t: {} for t in COMPONENT_TASKS}
_BUILTINS_INITIALIZED = False
_ENTRY_POINTS_DISCOVERED = False
_LOADED_PLUGINS: list[str] = []

_ACTIVE_COMPONENTS: ContextVar[dict[str, str]] = ContextVar(
    "monocular_osm_active_components",
    default={},
)


def canonical_task(task: str) -> str:
    """Resolve a task name or short alias to its canonical task key."""
    key = str(task or "").strip().lower().replace("-", "_")
    canon = TASK_ALIASES.get(key)
    if canon is None:
        valid = ", ".join(sorted(COMPONENT_TASKS))
        raise ValueError(f"unknown component task {task!r}; expected one of: {valid}")
    return canon


def _normalize_name(name: str) -> str:
    norm = str(name or "").strip().lower()
    if not norm:
        raise ValueError("component name must be non-empty")
    return norm


def call_with_compatible_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn(*args, **kwargs)`` while dropping unsupported optional kwargs.

    Allows minimal custom component plugins (for example ``def my_ocr(): ...``
    or ``def my_traj(video_path, start_sec, end_sec): ...``) to integrate without
    mirroring every internal keyword parameter.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_params = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    call_args = args if has_var_pos else args[: len(pos_params)]
    if has_var_kw:
        call_kwargs = kwargs
    else:
        accepted = {p.name for p in params if p.kind != inspect.Parameter.POSITIONAL_ONLY}
        bound_pos = {p.name for p in pos_params[: len(call_args)]}
        call_kwargs = {k: v for k, v in kwargs.items() if k in accepted and k not in bound_pos}
    return fn(*call_args, **call_kwargs)


# ---------------------------------------------------------------------------
# Built-in component registrations (lazy adapters, zero heavy import overhead)
# ---------------------------------------------------------------------------


class _NullOcrReader:
    """Ablation OCR backend that returns no detections."""

    def readtext(self, image: Any) -> list:
        return []


def _builtin_ocr_rapidocr(languages: tuple[str, ...], use_gpu: bool) -> Any:
    from .scene_text import _build_rapid_reader
    return _build_rapid_reader(use_gpu)


def _builtin_ocr_easyocr(languages: tuple[str, ...], use_gpu: bool) -> Any:
    from .scene_text import _easyocr_reader
    return _easyocr_reader(languages, use_gpu)


def _builtin_ocr_none(languages: tuple[str, ...], use_gpu: bool) -> Any:
    return _NullOcrReader()


def _builtin_ocr_rapidocr_sharp(languages: tuple[str, ...], use_gpu: bool) -> Any:
    from .ocr_plugins import RapidOcrSharpReader
    return RapidOcrSharpReader(use_gpu=use_gpu)


def _builtin_ocr_paddleocr(languages: tuple[str, ...], use_gpu: bool) -> Any:
    from .ocr_plugins import PaddleOcrReader
    return PaddleOcrReader(languages=languages, use_gpu=use_gpu)


def _builtin_ocr_qwen_vl(languages: tuple[str, ...], use_gpu: bool) -> Any:
    from .ocr_plugins import QwenVlOcrReader
    return QwenVlOcrReader(languages=languages, use_gpu=use_gpu)


def _builtin_traj_orb(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    *,
    stride: int = 8,
    max_width: int = 640,
    **_: Any,
) -> tuple[Any, Any] | None:
    from .clip_trajectory import _orb_trajectory
    return _orb_trajectory(Path(video_path), float(start_sec or 0.0), end_sec, int(stride), int(max_width))


def _builtin_traj_loopmap(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    *,
    keyframe_hz: float = 1.0,
    max_keyframes: int = 320,
    speed_mult: float = 1.0,
    **_: Any,
) -> tuple[Any, Any] | None:
    from .clip_trajectory import _loopmap_trajectory
    return _loopmap_trajectory(
        Path(video_path),
        float(start_sec or 0.0),
        end_sec,
        keyframe_hz=float(keyframe_hz),
        max_keyframes=int(max_keyframes),
        speed_mult=float(speed_mult),
    )


def _builtin_traj_da3(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    *,
    max_keyframes: int = 32,
    **_: Any,
) -> tuple[Any, Any] | None:
    from .clip_trajectory import _da3_trajectory
    return _da3_trajectory(
        Path(video_path),
        float(start_sec or 0.0),
        end_sec,
        max_keyframes=min(int(max_keyframes), 64),
    )


def _builtin_traj_auto(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    **kwargs: Any,
) -> tuple[Any, Any] | None:
    from .clip_trajectory import resolve_backend
    resolved, _ = resolve_backend("auto")
    if resolved == "loopmap":
        return _builtin_traj_loopmap(video_path, start_sec, end_sec, **kwargs)
    return _builtin_traj_orb(video_path, start_sec, end_sec, **kwargs)


def _builtin_vpr_megaloc(device: str) -> Any:
    import torch
    from .kartaview_vpr import HUB_MEGALOC
    return torch.hub.load(HUB_MEGALOC, "get_trained_model", trust_repo=True, verbose=False).to(device).eval()


def _builtin_vpr_eigenplaces(device: str) -> Any:
    import torch
    from .kartaview_vpr import HUB_EIGENPLACES
    return torch.hub.load(
        HUB_EIGENPLACES,
        "get_trained_model",
        backbone="ResNet50",
        fc_output_dim=2048,
        trust_repo=True,
        verbose=False,
    ).to(device).eval()


def _builtin_ref_mapillary(
    center: tuple[float, float],
    radius_m: float,
    cache_dir: str | None,
    cap: int,
    token: str | None,
    *,
    spatial_dedup_m: float | None = None,
) -> list[dict[str, Any]]:
    from .kartaview_vpr import _fetch_refs_mapillary
    kw = {"spatial_dedup_m": spatial_dedup_m} if spatial_dedup_m is not None else {}
    return _fetch_refs_mapillary(center, radius_m, cache_dir, cap=cap, token=token, **kw)


def _builtin_ref_kartaview(
    center: tuple[float, float],
    radius_m: float,
    cache_dir: str | None,
    cap: int,
    token: str | None = None,
    *,
    spatial_dedup_m: float | None = None,
) -> list[dict[str, Any]]:
    from .kartaview_vpr import _fetch_refs
    kw = {"spatial_dedup_m": spatial_dedup_m} if spatial_dedup_m is not None else {}
    return _fetch_refs(center, radius_m, cache_dir, cap=cap, **kw)


def _builtin_ref_panoramax(
    center: tuple[float, float],
    radius_m: float,
    cache_dir: str | None,
    cap: int,
    token: str | None = None,
    *,
    spatial_dedup_m: float | None = None,
) -> list[dict[str, Any]]:
    from .kartaview_vpr import _fetch_refs_panoramax
    kw = {"spatial_dedup_m": spatial_dedup_m} if spatial_dedup_m is not None else {}
    return _fetch_refs_panoramax(center, radius_m, cache_dir, cap=cap, **kw)


def _builtin_ref_union(
    center: tuple[float, float],
    radius_m: float,
    cache_dir: str | None,
    cap: int,
    token: str | None = None,
    *,
    spatial_dedup_m: float | None = None,
) -> list[dict[str, Any]]:
    # Handled as a composite multi-source pool in kartaview_vpr / metro_vpr;
    # direct callers receive the merged deduplicated metadata listing.
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name, fn in (
        ("mapillary", _builtin_ref_mapillary),
        ("panoramax", _builtin_ref_panoramax),
        ("kartaview", _builtin_ref_kartaview),
    ):
        try:
            sub_dir = os.path.join(cache_dir, name) if cache_dir else None
            rows = fn(center, radius_m, sub_dir, cap, token if name == "mapillary" else None,
                      spatial_dedup_m=spatial_dedup_m)
        except Exception:
            rows = []
        for row in rows or ():
            key = f"{name}:{row['id']}"
            if key not in seen:
                seen.add(key)
                merged.append({**row, "id": key})
    return merged


def _builtin_decoder_viterbi(sims: Any, ref_latlon: Any, dt_s: float) -> Any:
    from .kartaview_vpr import _viterbi_decode
    return _viterbi_decode(sims, ref_latlon, float(dt_s))


def _builtin_decoder_argmax(sims: Any, ref_latlon: Any, dt_s: float) -> Any:
    import numpy as np
    return np.asarray(sims).argmax(axis=1).astype(np.int32)


def _builtin_decoder_viterbi_kinematic(
    sims: Any, ref_latlon: Any, dt_s: float, *, device: str | None = None, motion_weights: Any = None,
) -> Any:
    from .sequence_decoders import viterbi_kinematic_decode
    return viterbi_kinematic_decode(sims, ref_latlon, float(dt_s), device=device, motion_weights=motion_weights)


def _builtin_decoder_safevpr_rerank(
    sims: Any, ref_latlon: Any, dt_s: float, *, device: str | None = None, motion_weights: Any = None,
) -> Any:
    from .safevpr_rerank import safevpr_rerank_decode
    return safevpr_rerank_decode(sims, ref_latlon, float(dt_s), device=device, motion_weights=motion_weights)


def _builtin_decoder_unips_morse_rerank(
    sims: Any,
    ref_latlon: Any,
    dt_s: float,
    *,
    device: str | None = None,
    motion_weights: Any = None,
    query_frames: Any = None,
) -> Any:
    from .iclr2027_components import unips_morse_rerank_decode
    return unips_morse_rerank_decode(
        sims,
        ref_latlon,
        float(dt_s),
        device=device or "cpu",
        motion_weights=motion_weights,
        query_frames=query_frames,
    )


def _builtin_zero_ref_none(*args: Any, **kwargs: Any) -> None:
    return None


def _builtin_zero_ref_graph_crossview(*args: Any, **kwargs: Any) -> Any:
    from .zero_ref_fallback import run_zero_ref_fallback
    return run_zero_ref_fallback(*args, **kwargs)


def _builtin_zero_ref_geosem_bev(*args: Any, **kwargs: Any) -> Any:
    from .zero_ref_fallback import run_zero_ref_geosem_bev
    return run_zero_ref_geosem_bev(*args, **kwargs)


def _builtin_plate_fast_alpr(video_path: str, **kwargs: Any) -> Any:
    from .plate_anchor import plate_district_anchor
    return plate_district_anchor(video_path, backend="fast_alpr", **kwargs)


def _builtin_plate_none(video_path: str, **kwargs: Any) -> None:
    return None


def _builtin_geocoder_nominatim(query: str) -> Any:
    from .location_prior import _nominatim_geocode
    return _nominatim_geocode(query)


def _builtin_geocoder_offline(query: str) -> None:
    return None


def _ensure_builtins() -> None:
    global _BUILTINS_INITIALIZED
    if _BUILTINS_INITIALIZED:
        return
    with _LOCK:
        if _BUILTINS_INITIALIZED:
            return
        specs = [
            # OCR
            ComponentSpec(
                task="ocr", name="rapidocr", factory=_builtin_ocr_rapidocr,
                description="PP-OCRv6 via ONNX Runtime (CPU or CUDA)",
                version="builtin", license="Apache-2.0", default=True, builtin=True,
            ),
            ComponentSpec(
                task="ocr", name="easyocr", factory=_builtin_ocr_easyocr,
                description="EasyOCR PyTorch scene-text detector and recognizer",
                version="builtin", license="Apache-2.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="ocr", name="none", factory=_builtin_ocr_none,
                description="No-op OCR reader for OCR ablation benchmarks",
                version="builtin", license="MIT", default=False, builtin=True,
            ),
            ComponentSpec(
                task="ocr", name="rapidocr_sharp", factory=_builtin_ocr_rapidocr_sharp,
                description="RapidOCR with CLAHE illumination recovery and Lanczos sharpening",
                version="1", license="Apache-2.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="ocr", name="paddleocr", factory=_builtin_ocr_paddleocr,
                description="PaddleOCR PP-OCRv5/v6 multilingual 100+ script reader (Thai/Arabic/Devanagari/Turkish)",
                version="1", license="Apache-2.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="ocr", name="qwen_vl", factory=_builtin_ocr_qwen_vl,
                description="Local GPU Qwen2.5-VL / Qwen3-VL multilingual road-sign reader via transformers",
                version="1", license="Apache-2.0", default=False, builtin=True,
            ),
            # Trajectory / Monocular VO & SfM
            ComponentSpec(
                task="trajectory", name="orb", factory=_builtin_traj_orb,
                description="Built-in ORB essential-matrix monocular visual odometry",
                version="builtin", license="MIT", default=True, builtin=True,
            ),
            ComponentSpec(
                task="trajectory", name="loopmap", factory=_builtin_traj_loopmap,
                description="LoopMap looped VGGT-Omega feed-forward SfM (requires loopmap + CUDA)",
                version="1", license="CC-BY-NC-4.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="trajectory", name="da3", factory=_builtin_traj_da3,
                description="Depth Anything 3 multi-view camera poses (requires depth_anything_3 + CUDA)",
                version="1", license="Apache-2.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="trajectory", name="auto", factory=_builtin_traj_auto,
                description="Selects LoopMap when installed with CUDA, otherwise ORB VO",
                version="builtin", license="MIT", default=False, builtin=True,
            ),
            # VPR backbones
            ComponentSpec(
                task="vpr_backbone", name="megaloc", factory=_builtin_vpr_megaloc,
                description="MegaLoc DINOv2-SALAD global VPR descriptor (8448-D, pinned commit)",
                version="5fe0dd69", license="MIT", default=True, builtin=True,
                meta={"dim": 8448, "hub": "gmberton/MegaLoc:5fe0dd697c4a70ba3e23607f6716ab3c606b16db"},
            ),
            ComponentSpec(
                task="vpr_backbone", name="megaloc_ttd", factory=_builtin_vpr_megaloc,
                description="MegaLoc with ICLR 2027 adaptive query-side Test-Time Denoising (reuses MegaLoc ref caches)",
                version="5fe0dd69+ttd1", license="MIT", default=False, builtin=True,
                meta={"dim": 8448, "hub": "gmberton/MegaLoc:5fe0dd697c4a70ba3e23607f6716ab3c606b16db", "ref_cache_space": "megaloc"},
            ),
            ComponentSpec(
                task="vpr_backbone", name="eigenplaces", factory=_builtin_vpr_eigenplaces,
                description="EigenPlaces ResNet50 global VPR descriptor (2048-D, pinned commit)",
                version="a2969f71", license="MIT", default=False, builtin=True,
                meta={"dim": 2048, "hub": "gmberton/eigenplaces:a2969f71d5ea31017443af490b15273ca4c50af1"},
            ),
            # Street-view reference providers
            ComponentSpec(
                task="ref_provider", name="mapillary", factory=_builtin_ref_mapillary,
                description="Mapillary vector-tile + Graph API street-level imagery (requires MLY_TOKEN)",
                version="builtin", license="CC-BY-SA-4.0", default=True, builtin=True,
            ),
            ComponentSpec(
                task="ref_provider", name="kartaview", factory=_builtin_ref_kartaview,
                description="KartaView open tokenless street-level imagery",
                version="builtin", license="CC-BY-SA-4.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="ref_provider", name="panoramax", factory=_builtin_ref_panoramax,
                description="Panoramax federated open tokenless street-level imagery",
                version="builtin", license="CC-BY-SA-4.0", default=False, builtin=True,
            ),
            ComponentSpec(
                task="ref_provider", name="union", factory=_builtin_ref_union,
                description="Concatenated Mapillary + Panoramax + KartaView reference pool",
                version="builtin", license="CC-BY-SA-4.0", default=False, builtin=True,
            ),
            # Temporal sequence decoders
            ComponentSpec(
                task="sequence_decoder", name="viterbi", factory=_builtin_decoder_viterbi,
                description="Exact continuity-constrained Viterbi decoder (NumPy / CUDA tiled)",
                version="builtin", license="MIT", default=True, builtin=True,
            ),
            ComponentSpec(
                task="sequence_decoder", name="argmax", factory=_builtin_decoder_argmax,
                description="Frame-independent per-query top-1 argmax baseline",
                version="builtin", license="MIT", default=False, builtin=True,
            ),
            ComponentSpec(
                task="sequence_decoder", name="viterbi_kinematic", factory=_builtin_decoder_viterbi_kinematic,
                description="Speed-conditioned Viterbi with anti-stagnation penalty and low-cosine excursion trimming",
                version="1", license="MIT", default=False, builtin=True,
            ),
            ComponentSpec(
                task="sequence_decoder", name="safevpr_rerank", factory=_builtin_decoder_safevpr_rerank,
                description="SafeVPR multi-hypothesis conformal FDR + anti-collapse sequence decoder",
                version="1", license="MIT", default=False, builtin=True,
            ),
            ComponentSpec(
                task="sequence_decoder", name="unips_morse_rerank", factory=_builtin_decoder_unips_morse_rerank,
                description="ICLR 2027 UniPS patch salience + MoRSe ego-flow dynamic masking + SafeVPR decoder",
                version="1", license="MIT", default=False, builtin=True,
            ),
            # License-plate district readers
            ComponentSpec(
                task="plate_reader", name="fast_alpr", factory=_builtin_plate_fast_alpr,
                description="fast-alpr YOLOv9-t + mobile-ViT German Kfz registration district prior",
                version="builtin", license="MIT", default=True, builtin=True,
            ),
            ComponentSpec(
                task="plate_reader", name="none", factory=_builtin_plate_none,
                description="Disabled plate prior for ablation benchmarks",
                version="builtin", license="MIT", default=False, builtin=True,
            ),
            # Place-name geocoders
            ComponentSpec(
                task="geocoder", name="nominatim", factory=_builtin_geocoder_nominatim,
                description="Memoized Nominatim (OpenStreetMap) place geocoder",
                version="builtin", license="ODbL-1.0", default=True, builtin=True,
            ),
            ComponentSpec(
                task="geocoder", name="offline", factory=_builtin_geocoder_offline,
                description="Offline no-network geocoder for text/geocoder ablation benchmarks",
                version="builtin", license="MIT", default=False, builtin=True,
            ),
            # Zero-reference abstention fallback
            ComponentSpec(
                task="zero_ref_fallback", name="none", factory=_builtin_zero_ref_none,
                description="Disabled zero-reference fallback (standard VPR abstention behavior)",
                version="builtin", license="MIT", default=True, builtin=True,
            ),
            ComponentSpec(
                task="zero_ref_fallback", name="graph_crossview", factory=_builtin_zero_ref_graph_crossview,
                description="Road-class-gated graph filter + solar compass + cross-view OSM/satellite mode scorer",
                version="1", license="MIT", default=False, builtin=True,
            ),
            ComponentSpec(
                task="zero_ref_fallback", name="geosem_bev", factory=_builtin_zero_ref_geosem_bev,
                description="ICLR 2027 GeoSem-BEV / Loc2 IPM-to-Esri/OSM cross-view scorer + road-graph particle filter",
                version="1", license="MIT", default=False, builtin=True,
            ),
        ]
        for spec in specs:
            _REGISTRY[spec.task].setdefault(spec.name, spec)
        _BUILTINS_INITIALIZED = True


def discover_entry_points(*, force: bool = False) -> int:
    """Discover installed third-party plugins via ``monocular_osm.components`` entry points."""
    global _ENTRY_POINTS_DISCOVERED
    _ensure_builtins()
    with _LOCK:
        if _ENTRY_POINTS_DISCOVERED and not force:
            return 0
        _ENTRY_POINTS_DISCOVERED = True
        loaded = 0
        try:
            eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
        except Exception:
            return 0
        for ep in eps:
            try:
                obj = ep.load()
                if callable(obj):
                    # Support either a zero-arg registrar function or a task.name entry point
                    if "." in ep.name:
                        task_part, name_part = ep.name.split(".", 1)
                        register_component(
                            task_part,
                            name_part,
                            obj,
                            description=f"Entry-point plugin {ep.value}",
                            version="entrypoint",
                            overwrite=False,
                        )
                    else:
                        obj()
                loaded += 1
            except Exception:
                continue
        return loaded


def register_component(
    task: str,
    name: str,
    factory: Callable[..., Any],
    *,
    description: str = "",
    version: str = "custom",
    license: str | None = None,
    default: bool = False,
    meta: Mapping[str, Any] | None = None,
    overwrite: bool = True,
) -> ComponentSpec:
    """Register a swappable component implementation for ``task``."""
    _ensure_builtins()
    canon = canonical_task(task)
    norm = _normalize_name(name)
    if not callable(factory):
        raise TypeError(f"component factory for {canon}={norm} must be callable")
    spec = ComponentSpec(
        task=canon,
        name=norm,
        factory=factory,
        description=str(description or ""),
        version=str(version or "custom"),
        license=license,
        default=bool(default),
        builtin=False,
        meta=dict(meta or {}),
    )
    with _LOCK:
        if not overwrite and norm in _REGISTRY[canon]:
            return _REGISTRY[canon][norm]
        _REGISTRY[canon][norm] = spec
    return spec


def unregister_component(task: str, name: str) -> ComponentSpec | None:
    """Remove a registered component; returns the removed spec or ``None``."""
    _ensure_builtins()
    canon = canonical_task(task)
    norm = _normalize_name(name)
    with _LOCK:
        return _REGISTRY[canon].pop(norm, None)


def component(
    task: str,
    name: str,
    *,
    description: str = "",
    version: str = "custom",
    license: str | None = None,
    meta: Mapping[str, Any] | None = None,
    overwrite: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator registering a function or class as a swappable benchmark component."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        register_component(
            task,
            name,
            fn,
            description=description or (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else description,
            version=version,
            license=license,
            meta=meta,
            overwrite=overwrite,
        )
        return fn

    return _decorator


@contextmanager
def temporary_component(
    task: str,
    name: str,
    factory: Callable[..., Any],
    *,
    description: str = "",
    version: str = "custom",
    license: str | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Iterator[ComponentSpec]:
    """Register a component for the duration of a ``with`` block, then restore prior state."""
    _ensure_builtins()
    canon = canonical_task(task)
    norm = _normalize_name(name)
    with _LOCK:
        previous = _REGISTRY[canon].get(norm)
    spec = register_component(
        canon,
        norm,
        factory,
        description=description,
        version=version,
        license=license,
        meta=meta,
        overwrite=True,
    )
    try:
        yield spec
    finally:
        with _LOCK:
            if previous is None:
                _REGISTRY[canon].pop(norm, None)
            else:
                _REGISTRY[canon][norm] = previous


def get_component(task: str, name: str) -> ComponentSpec:
    """Look up a registered component spec or raise ``ValueError`` with available choices."""
    _ensure_builtins()
    discover_entry_points()
    canon = canonical_task(task)
    norm = _normalize_name(name)
    with _LOCK:
        spec = _REGISTRY[canon].get(norm)
        available = sorted(_REGISTRY[canon])
    if spec is None:
        raise ValueError(
            f"unknown {canon} component {name!r}; registered choices: {', '.join(available)}"
        )
    return spec


def has_component(task: str, name: str) -> bool:
    """True when ``name`` is registered under ``task``."""
    _ensure_builtins()
    discover_entry_points()
    try:
        canon = canonical_task(task)
        norm = _normalize_name(name)
    except ValueError:
        return False
    with _LOCK:
        return norm in _REGISTRY[canon]


def list_components(task: str | None = None) -> dict[str, list[ComponentSpec]]:
    """Return registered components grouped by canonical task name."""
    _ensure_builtins()
    discover_entry_points()
    tasks = [canonical_task(task)] if task is not None else list(COMPONENT_TASKS)
    out: dict[str, list[ComponentSpec]] = {}
    with _LOCK:
        for t in tasks:
            specs = list(_REGISTRY[t].values())
            specs.sort(key=lambda s: (not s.default, not s.builtin, s.name))
            out[t] = specs
    return out


def default_component_name(task: str) -> str:
    """Return the built-in default backend name for ``task``."""
    return _BUILTIN_DEFAULTS[canonical_task(task)]


def load_plugin(spec: str) -> str:
    """Load a component plugin from a Python file path or importable module.

    Supported forms:

    * ``path/to/my_plugin.py``
    * ``path/to/my_plugin.py:register_fn``
    * ``my_package.my_plugin``
    * ``my_package.my_plugin:register_fn``

    If ``:register_fn`` is given (or the loaded module defines
    ``register_components``), it is called with no arguments after import.
    """
    _ensure_builtins()
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("component plugin specification must be non-empty")

    # Split optional ":callable" without breaking Windows drive letters ("C:\\...").
    target = raw
    attr: str | None = None
    if ":" in raw:
        left, right = raw.rsplit(":", 1)
        if right and not right.startswith(("\\", "/")) and len(left) > 1:
            target, attr = left, right

    path_candidate = Path(target)
    if path_candidate.suffix == ".py" or path_candidate.is_file():
        resolved = path_candidate.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"component plugin file not found: {resolved}")
        digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
        mod_name = f"_monocular_osm_plugin_{resolved.stem}_{digest}"
        mod_spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"could not load component plugin from {resolved}")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_name] = module
        mod_spec.loader.exec_module(module)
        canonical_spec = f"{resolved.as_posix()}:{attr}" if attr else resolved.as_posix()
    else:
        module = importlib.import_module(target)
        canonical_spec = f"{target}:{attr}" if attr else target

    if attr is not None:
        hook = getattr(module, attr, None)
        if not callable(hook):
            raise AttributeError(f"component plugin {target!r} has no callable {attr!r}")
        hook()
    else:
        hook = getattr(module, "register_components", None)
        if callable(hook):
            hook()

    with _LOCK:
        if canonical_spec not in _LOADED_PLUGINS:
            _LOADED_PLUGINS.append(canonical_spec)
    return canonical_spec


def load_plugins(specs: Sequence[str] | None) -> list[str]:
    """Load multiple component plugins in order."""
    return [load_plugin(s) for s in (specs or ()) if str(s or "").strip()]


def loaded_plugins() -> tuple[str, ...]:
    """Return all plugin specs loaded into this process."""
    with _LOCK:
        return tuple(_LOADED_PLUGINS)


@contextmanager
def active_components(**overrides: str | None) -> Iterator[dict[str, str]]:
    """Temporarily bind active component names for the current execution context."""
    _ensure_builtins()
    merged = dict(_ACTIVE_COMPONENTS.get())
    for raw_task, raw_name in overrides.items():
        if raw_name is None:
            continue
        canon = canonical_task(raw_task)
        merged[canon] = _normalize_name(raw_name)
    token = _ACTIVE_COMPONENTS.set(merged)
    try:
        yield dict(merged)
    finally:
        _ACTIVE_COMPONENTS.reset(token)


def get_active_component(task: str, fallback: str | None = None) -> str:
    """Return the active component name for ``task``, or ``fallback`` / default."""
    canon = canonical_task(task)
    cur = _ACTIVE_COMPONENTS.get()
    if canon in cur:
        return cur[canon]
    if fallback is not None:
        return _normalize_name(fallback)
    return _BUILTIN_DEFAULTS[canon]


def current_active_components() -> dict[str, str]:
    """Return the full task -> backend map active in this execution context."""
    cur = _ACTIVE_COMPONENTS.get()
    return {task: cur.get(task, default) for task, default in _BUILTIN_DEFAULTS.items()}


def parse_component_overrides(items: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable ``TASK=BACKEND`` CLI overrides with registry validation."""
    _ensure_builtins()
    discover_entry_points()
    resolved: dict[str, str] = {}
    for item in items or ():
        text = str(item or "").strip()
        if "=" not in text:
            raise ValueError(
                f"invalid --component value {item!r}; expected TASK=BACKEND "
                f"(for example ocr=rapidocr or trajectory=loopmap)"
            )
        raw_task, raw_name = text.split("=", 1)
        canon = canonical_task(raw_task)
        spec = get_component(canon, raw_name)
        resolved[canon] = spec.name
    return resolved


def describe_active_components(cfg: Any = None) -> dict[str, Any]:
    """Build the JSON-serializable component provenance block for a pipeline run."""
    _ensure_builtins()
    discover_entry_points()
    selected: dict[str, str] = {}
    for task, field_name in TASK_TO_CONFIG_FIELD.items():
        val = getattr(cfg, field_name, None) if cfg is not None else None
        if task == "trajectory" and not val:
            val = os.environ.get("MONO_OSM_TRAJ_BACKEND") or "orb"
        elif task == "sequence_decoder" and not val:
            if cfg is not None and not getattr(cfg, "vpr_viterbi", True):
                val = "argmax"
            else:
                val = "viterbi"
        if not val:
            val = get_active_component(task)
        selected[task] = _normalize_name(str(val))

    out: dict[str, Any] = {}
    for task, name in selected.items():
        if has_component(task, name):
            spec = get_component(task, name)
            out[task] = {
                "name": spec.name,
                "version": spec.version,
                "license": spec.license,
                "builtin": spec.builtin,
                "meta": dict(spec.meta),
            }
        else:
            out[task] = {
                "name": name,
                "version": "unregistered",
                "license": None,
                "builtin": False,
                "meta": {},
            }
    plugins = list(loaded_plugins())
    if cfg is not None:
        for p in getattr(cfg, "component_plugins", ()) or ():
            if str(p) not in plugins:
                plugins.append(str(p))
    if plugins:
        out["_plugins"] = plugins
    return out


def format_components_table(task: str | None = None) -> str:
    """Format registered benchmark tasks and backends as a readable Markdown table."""
    grouped = list_components(task)
    lines = [
        "| Task | Backend | Default | Version | License | CLI Flag | Description |",
        "|---|---|---|---|---|---|---|",
    ]
    for t, specs in grouped.items():
        flag = TASK_TO_CLI_FLAG.get(t, f"--component {t}=<name>")
        for s in specs:
            lines.append(
                f"| `{t}` | `{s.name}` | {'yes' if s.default else ''} | "
                f"`{s.version}` | {s.license or 'n/a'} | `{flag}` | {s.description} |"
            )
    return "\n".join(lines)
