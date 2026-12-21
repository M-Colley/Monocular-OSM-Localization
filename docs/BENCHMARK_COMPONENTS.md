# Swappable Component Benchmark Guide

This repository provides a modular benchmark registry in [`monocular_osm/components.py`](../monocular_osm/components.py) so researchers can swap individual localization components without modifying pipeline orchestration or compromising leak-free evaluation. Every active component name, version, license, and plugin path is recorded automatically inside `result.json["provenance"]["components"]` and aggregated by [`scripts/benchmark.py`](../scripts/benchmark.py).

## Swappable Task Slots

| Task | Short Alias | Built-in Backends | Default | Direct CLI Flag | Protocol Contract |
|---|---|---|---|---|---|
| `ocr` | `ocr_engine` | `rapidocr`, `easyocr`, `none`, `rapidocr_sharp`, `paddleocr`, `qwen_vl` | `rapidocr` | `--ocr-engine` | `factory(languages, use_gpu) -> OcrReader` with `.readtext(bgr) -> list[(poly, text, conf)]` |
| `trajectory` | `traj`, `vo` | `orb`, `loopmap`, `da3`, `auto` | `orb` | `--traj-backend` | `fn(video_path, start_sec, end_sec, **kw) -> (xz[N,2], timestamps[N]) \| None` |
| `vpr_backbone` | `vpr`, `backbone` | `megaloc`, `megaloc_ttd`, `eigenplaces` | `megaloc` | `--vpr-backbone` | `factory(device) -> nn.Module` mapping `[B,3,H,W]` tensors to `[B,D]` descriptors |
| `ref_provider` | `source`, `vpr_source` | `mapillary`, `kartaview`, `panoramax`, `union` | `mapillary` | `--vpr-source` | `fn(center, radius_m, cache_dir, cap, token, *, spatial_dedup_m) -> list[dict]` |
| `sequence_decoder` | `decoder` | `viterbi`, `argmax`, `viterbi_kinematic`, `safevpr_rerank`, `unips_morse_rerank` | `viterbi` | `--sequence-decoder` | `fn(sims[Q,R], ref_latlon[R,2], dt_s) -> int32[Q]` |
| `plate_reader` | `plate` | `fast_alpr`, `none` | `fast_alpr` | `--plate-backend` | `fn(video_path, **kw) -> PlateAnchor \| None` |
| `geocoder` | `geocode` | `nominatim`, `offline` | `nominatim` | `--geocoder-backend` | `fn(query: str) -> dict \| (lat, lon) \| None` |
| `zero_ref_fallback` | `fallback`, `zero_ref` | `none`, `graph_crossview`, `geosem_bev` | `none` | `--zero-ref-fallback` | `fn(video_path, city, city_center, data_dir, **kw) -> (latlon[Q,2], conf[Q], diag) \| None` |

Inspect live registered components from either the pipeline CLI or the benchmark CLI:

```bash
osm-localize --list-components
python scripts/benchmark.py components
python scripts/benchmark.py components --task trajectory --json
```

## Swapping Built-in Components

Every task accepts either its dedicated CLI flag or the uniform repeatable `--component TASK=BACKEND` interface.

```bash
# Single video run swapping LoopMap trajectory and EasyOCR
python main.py --video drive.mp4 --city "Dallas, USA" \
  --vpr-metro-dense --retrieval-only \
  --component trajectory=loopmap \
  --component ocr=easyocr

# Leak-free benchmark run swapping VPR backbone or disabling OCR
python scripts/benchmark.py run \
  --run-name test8_no_ocr --split test8 --fleet all --skip-download \
  --pipeline-arg=--vpr-metro-dense --pipeline-arg=--retrieval-only \
  --component ocr=none
```

## Plugging In a Custom Component in 15 Lines

Write a standalone Python module that decorates your implementation with `@component(task, name, ...)`. The registry inspects each callable signature and supplies only the arguments your function declares, so minimal implementations do not need to accept internal keyword options.

### Example 1: Custom OCR Plugin (`my_surya_ocr.py`)

```python
from monocular_osm.components import component

@component("ocr", "my_ocr", description="Custom multilingual OCR", version="1.0", license="Apache-2.0")
def build_reader(languages, use_gpu):
    class Reader:
        def readtext(self, image_bgr):
            # Return [(4-point-polygon, text, confidence), ...]
            return []
    return Reader()
```

### Example 2: Custom Feed-Forward Trajectory Plugin (`my_pi3_traj.py`)

```python
from pathlib import Path
import numpy as np
from monocular_osm.clip_trajectory import project_cameras_to_ground
from monocular_osm.components import component

@component("trajectory", "pi3", description="Pi3 permutation-equivariant SfM", version="1.0", license="BSD-3-Clause")
def run_pi3(video_path: Path, start_sec: float, end_sec: float | None, *, keyframe_hz: float = 1.0):
    # Compute camera-to-world 4x4 matrices (N, 4, 4) and timestamps (N,)
    c2w = ...
    timestamps = ...
    return project_cameras_to_ground(c2w), np.asarray(timestamps, dtype=np.float64)
```

### Example 3: Custom Sequence Decoder Plugin (`my_safevpr_decoder.py`)

```python
import numpy as np
from monocular_osm.components import component

@component("sequence_decoder", "safevpr_rerank", description="Conformal MNN re-ranking decoder", version="1.0", license="MIT")
def decode_safevpr(sims: np.ndarray, ref_latlon: np.ndarray, dt_s: float) -> np.ndarray:
    # Return int32 indices of shape (len(sims),)
    return np.asarray(sims).argmax(axis=1).astype(np.int32)
```

Load any plugin file or importable package via `--component-plugin` (or expose it automatically from an installed wheel via the `monocular_osm.components` entry-point group in `pyproject.toml`):

```bash
python scripts/benchmark.py components --plugin my_pi3_traj.py --task trajectory
python main.py --video drive.mp4 --city "Ulm, Germany" \
  --component-plugin my_pi3_traj.py --component trajectory=pi3
```

## Running Automated Component-Swap Sweeps

Use `scripts/benchmark.py sweep` to evaluate a Cartesian product of component choices under identical leak-free conditions and generate a paired statistical leaderboard (median error, `<= 200 m` Wilson 95% CI, `<= 1 km` rate, median wall time, and exact paired sign and Wilcoxon tests against the first variant).

```bash
# 1-axis OCR ablation on blind test8
python scripts/benchmark.py sweep \
  --sweep-name test8_ocr_ablation \
  --split test8 --fleet all --skip-download \
  --pipeline-arg=--vpr-metro-dense --pipeline-arg=--retrieval-only \
  --swap ocr=rapidocr,easyocr,none

# 2-axis trajectory x decoder matrix with a custom plugin
python scripts/benchmark.py sweep \
  --sweep-name dev_traj_decoder \
  --split dev --fleet core --skip-download \
  --component-plugin my_pi3_traj.py \
  --swap trajectory=orb,loopmap,pi3 \
  --swap sequence_decoder=viterbi,argmax
```

Add `--dry-run` to print exact leak-audited commands before running, or `--aggregate-only` to regenerate `output/benchmark_runs/<sweep_name>_leaderboard.md` and `.json` from completed run directories.

## Cache Isolation and Reproducibility Rules

1. **OCR caches** include `"engine"` inside `scene_text._cache_signature`, preventing cross-engine collisions.
2. **Trajectory caches** key `.npz` files by `(video_stat, segment, backend_name, backend_version, sampling_params)`.
3. **VPR embedding caches** key both per-clip stores and the global SQLite/f32 photo-ID cache (`_global_photo_emb_<model_name>`) by the resolved backbone name. Switching `vpr_backbone` in the same process flushes the resident model and GPU reference cache cleanly. Query-side test-time denoising (`megaloc_ttd`) shares the frozen `megaloc` reference embedding space while isolating query-side caches via `_MODEL_REQUESTED`.
4. **Provenance tracking** writes the complete active component map and plugin list to `result.json["provenance"]["components"]`. `scripts/benchmark.py compare` flags any component difference across runs automatically.
