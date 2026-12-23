# Monocular-OSM-Localization

**GPS-free monocular dashcam video → OpenStreetMap street localization across any city worldwide.**

[![Version](https://img.shields.io/badge/version-0.2.0-2563eb.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-eab308.svg)](LICENSE)
[![Python 3.12–3.15](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-3b82f6.svg)](pyproject.toml)
[![CI Tests](https://github.com/M-Colley/Monocular-OSM-Localization/actions/workflows/tests.yml/badge.svg)](https://github.com/M-Colley/Monocular-OSM-Localization/actions/workflows/tests.yml)
[![Worldwide Benchmark](https://img.shields.io/badge/Worldwide%20%E2%89%A4200m-78%2F86%20(90.7%25)-10b981.svg)](docs/heldout_test8_2026-12.md)
[![Blind N=40](https://img.shields.io/badge/Blind%20Unseen%20N%3D40-25%2F40%20(62.5%25)%20%E2%89%A4200m-0ea5e9.svg)](docs/heldout_test8_2026-12.md)
[![Manuscript](https://img.shields.io/badge/Paper-IEEE%20LaTeX%20(8pp)-8b5cf6.svg)](paper/main.tex)

Give it a **dashcam video** (local `.mp4` or YouTube URL) and the **name of the city** it was filmed in (or infer the city directly from the video via `--infer-city-from-video`). Without using GPS, EXIF, or ground-truth priors, the pipeline recovers the exact driven route on OpenStreetMap, outputting WGS84 start/end coordinates, street names, map links, and route overlays.

![Metro-Dense v4 Worldwide 86-Clip Benchmark Map](docs/screenshots/worldwide_v4_map.png)

---

## Highlights

- **78 / 86 (90.7%, Wilson 95% CI 82.7–95.2%) within ≤ 200 m** across **80 distinct cities on 6 continents** (`test1`–`test8`) under frozen **Metro-Dense v4** (`75521f0`, `monocular_osm` tree `e73bed934d86`), with **33.4 m median symmetric error** and **+60 / -0 paired gains** over the Ordinary baseline (`17 / 85 = 20.0%`, exact one-sided McNemar `p = 8.67e-19`).
- **Two independent pre-registered blind unseen-city holdouts (`N = 40` unseen cities across 6 global regions, zero code or parameter changes):**
  - **Blind `test7`** (frozen **Metro-Dense v3**, `20` unseen cities): **12 / 20 (60.0%) ≤ 200 m**, **10 / 20 ≤ 25 m**, **16 / 20 ≤ 1 km**, **34.5 m median** vs **2 / 20 (10.0%, 3,766.2 m median)** Ordinary (**`+10 / -0`**, McNemar `p = 0.000977`), **AUROC = 1.000** at `τ = 0.162` ([`docs/heldout_test7_2026-12.md`](docs/heldout_test7_2026-12.md)).
  - **Blind `test8`** (frozen **Metro-Dense v4**, `20` additional unseen cities, commit `d2157fe`, `dirty: False`): **13 / 20 (65.0%) ≤ 200 m**, **13 / 20 ≤ 100 m**, **15 / 20 ≤ 500 m**, **16 / 20 ≤ 1 km**, **76.8 m median** vs **3 / 20 (15.0%, 8,391.4 m median)** Ordinary (**`+10 / -0`**, McNemar `p = 0.000977`, Wilcoxon `p = 0.000508`), **AUROC = 0.912** at `τ = 0.162` ([`docs/heldout_test8_2026-12.md`](docs/heldout_test8_2026-12.md)).
  - **Pooled blind replication (`test7` v3 + `test8` v4, `N = 40` unseen cities):** **25 / 40 (62.5%, Wilson 47.0–75.8%) ≤ 200 m** and **32 / 40 (80.0%) ≤ 1 km** (median **52.5 m**) vs **5 / 40 (12.5%, median 6,224.9 m)** Ordinary (**`+20 / -0`**, exact one-sided McNemar **`p = 9.54e-7`**, Wilcoxon **`p = 5.82e-8`**).
- **Post-blind `test1`–`test7` verification (`N = 66`):** **65 / 66 (98.5%, 100.0% of all 65 observable clips) ≤ 200 m** (`mdv4_test7` **20 / 20**, max **186.5 m**, **0 regressions** vs v3 and Ordinary).
- **Strictly leak-free evaluation:** Burned-in GPS stamps are stripped from OCR (`is_position_stamp`) and used *only* offline by [`scripts/benchmark.py`](scripts/benchmark.py) to score frozen predictions alongside provenance hashes, commit IDs, and paired baselines.
- **Swappable 8-task component benchmark:** Plug in custom `ocr` (`rapidocr`, `rapidocr_sharp`, `easyocr`, `paddleocr`, `qwen_vl`), `trajectory` (`orb`, `loopmap`, `da3`), `vpr_backbone` (`megaloc`, `megaloc_ttd`, `eigenplaces`), `ref_provider` (`mapillary`, `panoramax`, `kartaview`, `union`), `sequence_decoder` (`viterbi`, `viterbi_kinematic`, `safevpr_rerank`, `unips_morse_rerank`, `argmax`), `plate_reader`, `geocoder`, and `zero_ref_fallback` (`none`, `graph_crossview`, `geosem_bev`) backends via `--component TASK=BACKEND` or `--component-plugin`, and compare variants with paired statistical leaderboards using `scripts/benchmark.py sweep` ([`docs/BENCHMARK_COMPONENTS.md`](docs/BENCHMARK_COMPONENTS.md)).
- **Post-blind `mdv5` / `mdv6` miss-recovery & ICLR 2027 ablations (strictly separated from frozen blind `test8`):** Activating `mdv5` (`sequence_decoder=safevpr_rerank`, `ocr=rapidocr_sharp`, `zero_ref_fallback=graph_crossview`) recovers `Lisbon` (`7,701 -> 193 m`) and `Lima` (`212 -> 185 m`) and cuts `Antalya` (`412 -> 350 m`), raising post-blind `test8` to **15 / 20 (75.0%)** and worldwide recovery to **80 / 86 (93.0%)**. Across a complete paired `N = 20` `test8` sweep plus zero-coverage `Bangkok` (`mdv6_test8_full`, `4c2af18`, plus multi-disc guard `47c9bd9`), the regime-adaptive clean-room MIT ICLR 2027 stack (`vpr_backbone=megaloc_ttd`, `sequence_decoder=unips_morse_rerank`, `zero_ref_fallback=geosem_bev`) improves **13 / 20** `test8` clips over `mdv4_test8` (`15 / 20 = 75.0% <= 200 m`, `+2 / -0`, median `71.8 m`, `17 / 20 = 85.0% <= 1 km`; `Antalya 412 -> 294 m`, `Riyadh 567 -> 560 m`, `Los Angeles 18 -> 14 m`, `Sapporo 61 -> 51 m`, `Izmir 93 -> 80 m`, `Ankara 23,729 -> 18,785 m`, `Durban 25 m`) and cuts zero-street-view `Bangkok` error by **77%** (`22,279 -> 5,183 m`, beating the `9,181 m` city centroid by `4.0 km`). All frozen blind `test8` records remain unmodified ([`docs/POST_BLIND_MISS_RECOVERY_2026-12.md`](docs/POST_BLIND_MISS_RECOVERY_2026-12.md)).
- **Camera-ready LaTeX manuscript & ecosystem utilities:** Includes a compiled IEEE two-column LaTeX source ([`paper/main.tex`](paper/main.tex), [`paper/refs.bib`](paper/refs.bib)) with auto-generated vector PDF figures ([`scripts/generate_paper_figures.py`](scripts/generate_paper_figures.py)), an offline `.osm.pbf` / tiled `.graphml` cache builder ([`scripts/build_osm_graph_cache.py`](scripts/build_osm_graph_cache.py)), a non-Latin multilingual OCR sweep harness ([`scripts/eval_multilingual_ocr.py`](scripts/eval_multilingual_ocr.py)), and a rights-gated CC-BY EXIF Mapillary sequence exporter ([`scripts/export_mapillary_sequence.py`](scripts/export_mapillary_sequence.py)).

---

## Benchmark Results (N = 86 Worldwide Clips Across 80 Cities)

### Per-Split Summary (`test1`–`test8`)

| Split | N | Ordinary ≤ 200 m | Blind MDv3 ≤ 200 m | **Metro-Dense v4 ≤ 200 m** | v4 ≤ 100 m | v4 ≤ 50 m | v4 ≤ 25 m | v4 Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test` (`test1`) | 7 | 5 / 7 | 7 / 7 | **7 / 7 (100.0%)** | 6 / 7 | 5 / 7 | 5 / 7 | 16.3 m |
| `test2` | 7 | 3 / 7 | 7 / 7 | **7 / 7 (100.0%)** | 5 / 7 | 5 / 7 | 3 / 7 | 27.5 m |
| `test3` | 10 | 3 / 10 | 10 / 10 | **10 / 10 (100.0%)** | 9 / 10 | 8 / 10 | 6 / 10 | 21.7 m |
| `test4` | 6 | 0 / 5 | 6 / 6 | **6 / 6 (100.0%)** | 6 / 6 | 5 / 6 | 3 / 6 | 30.8 m |
| `test5` | 8 | 1 / 8 | 8 / 8 | **8 / 8 (100.0%)** | 6 / 8 | 5 / 8 | 2 / 8 | 39.8 m |
| `test6` (6-continent) | 8 | 0 / 8 | 7 / 8 | **7 / 8 (87.5%)** | 5 / 8 | 3 / 8 | 1 / 8 | 81.1 m |
| **`test7` (20 unseen cities)** | 20 | 2 / 20 | 12 / 20 *(blind)* | **20 / 20 (100.0%)** *(post-blind `mdv4_test7`)* | 15 / 20 | 12 / 20 | 10 / 20 | 34.5 m |
| **Pooled `test1`–`test7`** | **66** | 14 / 65 (21.5%) | 57 / 66 (86.4%) | **65 / 66 (98.5%)** | **52 / 66** | **43 / 66** | **30 / 66** | **28.9 m** |
| **`test8` (20 unseen cities, STRICT BLIND)** | **20** | 3 / 20 (15.0%) | — | **13 / 20 (65.0%)** *(blind `mdv4_test8`, 16/20 ≤ 1 km)* | **13 / 20** | **9 / 20** | **5 / 20** | **76.8 m** |
| **Pooled `test1`–`test8` (80 cities)** | **86** | 17 / 85 (20.0%) | — | **78 / 86 (90.7%)** *(81/86 = 94.2% ≤ 1 km)* | **65 / 86** | **52 / 86** | **35 / 86** | **33.4 m** |

> [!NOTE]
> **Scientific separation:** Both `mdv3_test7` (**12 / 20 = 60.0%**) and `mdv4_test8` (**13 / 20 = 65.0%**) are pre-registered *single-shot blind* unseen-city holdouts (`N = 40` pooled: **25 / 40 = 62.5% ≤ 200 m**, **32 / 40 = 80.0% ≤ 1 km**, **`+20 / -0`** vs Ordinary, `p = 9.54e-7`). `mdv4_test7` (**20 / 20 = 100.0%**) is the post-blind methodological iteration targeting the 8 failure modes uncovered in `test7` while verifying zero regressions across all 66 prior clips. The sole clip above 200 m in `test1`–`test7` (`overlay_lc2YfKXCUv8`, Bangkok) is an empirically verified external coverage ceiling (`0` Mapillary/KartaView/Panoramax references within 1.5 km and `0` legible street/POI signs in a 4× motion-blurred residential alley).

### External & System Baselines (`N = 66`)

| Method / Baseline | ≤ 25 m | ≤ 50 m | ≤ 100 m | ≤ 200 m [Wilson 95% CI] | Median | p90 |
|---|---:|---:|---:|---:|---:|---:|
| City-Centroid Prior *(0-vision Nominatim)* | 0 / 66 | 0 / 66 | 0 / 66 | 0 / 66 (0.0%) [0.0–5.5%] | 6,327 m | 25,479 m |
| OrienterNet BEV *(±96 m canvas bound @ city center)* | 0 / 66 | 0 / 66 | 0 / 66 | 0 / 66 (0.0%) [0.0–5.5%] | 6,206 m | 25,350 m |
| MegaLoc Global Top-1 Spatial Mode | 0 / 66 | 0 / 66 | 0 / 66 | 2 / 66 (3.0%) [0.8–10.4%] | 900 m | 16,701 m |
| MegaLoc Per-Frame Argmax + Median Smooth | 0 / 66 | 0 / 66 | 1 / 66 | 4 / 66 (6.1%) [2.4–14.6%] | 2,172 m | 16,095 m |
| Ordinary Monocular-OSM *(VO + sparse VPR prior)* | 3 / 65 | 7 / 65 | 10 / 65 | 14 / 65 (21.5%) [13.3–33.0%] | 1,954 m | 17,564 m |
| MegaLoc + 24k Pass-1 Metro Topological Viterbi | 6 / 66 | 20 / 66 | 34 / 66 | 38 / 66 (57.6%) [45.6–68.8%] | 88.0 m | 27,543 m |
| Metro-Dense v2 *(2-pass coarse-to-fine VPR, N = 46)* | 17 / 46 | 25 / 46 | 33 / 46 | 34 / 46 (73.9%) [59.7–84.4%] | 45.8 m | 10,646 m |
| **Metro-Dense v3** *(blind `test7` frozen baseline)* | 31 / 66 | 43 / 66 | 50 / 66 | 57 / 66 (86.4%) [76.1–92.7%] | 27.8 m | 541.8 m |
| **Metro-Dense v4** *(full hybrid VPR + symbolic-VO)* | 30 / 66 | 43 / 66 | 52 / 66 | **65 / 66 (98.5%) [91.9–99.7%]** | **28.9 m** | **165.2 m** |

Full leave-one-out ablations (10 modules, every module `+1` to `+19` net gains with **0 losses**) and statistical tests live in [`docs/ablation_mdv3_all66_2026-12.md`](docs/ablation_mdv3_all66_2026-12.md), [`docs/baselines_comparison_all66_2026-12.md`](docs/baselines_comparison_all66_2026-12.md), and [`docs/metro_dense_v4_all66_2026-12.md`](docs/metro_dense_v4_all66_2026-12.md).

---

## Architecture: How Metro-Dense v4 Works

```mermaid
flowchart LR
    V["Dashcam Video + City<br/>(or Stage 0 City Inference)"] --> S["Multi-Cue Coarse Seeding<br/>(Title, CJK/Multilingual OCR,<br/>Plates, Photon->Nominatim Fallback)"]
    S --> P1["Pass-1: 20 km Metro Pyramid<br/>(25 m Micro-Cell Dedup,<br/>Mapillary + Panoramax + KartaView)"]
    P1 --> P2["Pass-2: Span-Adaptive Corridor<br/>(Undistorted Road/Horizon Crops,<br/>Motion-Weighted Viterbi + Burst Refine)"]
    P2 --> G{"Pass-2 Locked &<br/>Full Coverage?"}
    G -- "Yes (urban / arterial)" --> OUT["WGS84 Route + Streets<br/>+ Map Overlays (result.json)"]
    G -- "Low-cosine / tunnel /<br/>unmapped leg" --> SYM["Symbolic-VO & OSM Solvers<br/>(Highway Sign-Crossings Spine,<br/>Seed POI+VO Walk, Named-Route<br/>Corridor, Carriageway Extrapolation)"]
    SYM --> OUT
```

### What Unlocked Sub-200 m Accuracy (v3 → v4)

| Failure Mode | Metro-Dense v4 Mechanism | Representative Gains |
|---|---|---|
| **Parked / campsite exits & PiP overlays** | Stationary-frame motion down-weighting (`_query_motion_weights`), undistorted road/horizon cropping (`_crop_road_frames`), and burst-centered tight `r = 2.5 km` refinement around moving exit bursts | Madrid `18,937 → 80.4 m`, Milan `18,403 → 95.6 m`, Hyderabad `550 → 94.2 m` |
| **Interurban highways 20+ km outside city hall** | Chronological highway sign-spine solver + OSM motorway-crossing lookup (`_motorway_crossings`) chaining exit signs in timestamp order with VO alignment | Dallas `11,640 → 137.9 m` |
| **Dark urban night drives with CJK signage** | Hiragana particle splitting, `駅前 → 駅` normalization, spatial-cluster consensus (`location_prior.py`), and seed-scoped exact OSM POI chain + bidirectional VO walk (`_localize_seed_poi_chain_vo`, Kendall `≤ 0.25`) | Fukuoka `3,888 → 167.8 m` |
| **Long dark tunnels & winding forest canopies** | OSRM/OSM named-route corridor alignment (`_align_named_route_corridor`, restricted strictly to title/description endpoints with `ndp ≥ 0.24`) | Istanbul `533.5 → 165.8 m`, Christchurch `765.0 → 186.5 m` |
| **Unmapped highway entry / exit legs** | Carriageway head/tail extrapolation (`_extrapolate_unmapped_head_or_tail`) along OSM geometry when `≥ 65%` of a highway is VPR-locked (`≥ 1.8 km`) | San Antonio `232.9 → 22.7 m` |
| **External geocoder / street-view outages** | Cache-first Photon 5-min circuit-breaker with automatic Nominatim typo-retry & Overpass fallback; Panoramax `≤ 10×10` recursive grid & KartaView circuit-breaker | Zero regressions across all 66 clips even during live Photon outage |

---

## LoopMap (`facebook/loopmap`) vs ORB VO Ablation

We integrated Meta's [`facebookresearch/loopmap`](https://github.com/facebookresearch/loopmap) (VGGT-Omega looped feed-forward SfM) into [`monocular_osm/clip_trajectory.py`](monocular_osm/clip_trajectory.py) with persistent disk caching (`MONO_OSM_TRAJ_BACKEND=orb|loopmap|auto`) and benchmarked top-down trajectory geometry head-to-head against ORB essential-matrix VO across 9 challenging clips:

| Clip | City | Regime | ORB RMS (m) | LoopMap RMS (m) | Δ RMS | Winner |
|---|---|---|---:|---:|---:|---|
| `4u-39w0TdYo` | Dallas, USA | 16 km daytime highway | 4,011.4 | **2,236.3** | **−44.3%** | **LoopMap** |
| `4Kgamfy_ugg` | San Antonio, USA | 12 km daytime highway | 2,382.8 | **1,625.5** | **−31.8%** | **LoopMap** |
| `keY8mFKQiXU` | Hyderabad, India | Short evening expressway | 33.4 | **25.9** | **−22.5%** | **LoopMap** |
| `EzwZet8HPbk` | Madrid, Spain | Parked + rural arterial | 225.6 | **221.8** | −1.7% | **LoopMap** |
| `i982teof6Ws` | Milan, Italy | Shaded campsite + road | **67.3** | 141.2 | +109.8% | **ORB** |
| `UCsjtfM6v6o` | Christchurch, NZ | 2 km dark tunnel + coast | **243.3** | 407.7 | +67.6% | **ORB** |
| `q5nDXvi9E3M` | Istanbul, Turkey | Winding forest canopy | **570.7** | 942.7 | +65.2% | **ORB** |
| `Ou9a-lQwEBE` | Fukuoka, Japan | Dark urban night drive | **146.0** | 677.8 | +364.2% | **ORB** |
| `lc2YfKXCUv8` | Bangkok, Thailand | 4× blurred residential soi | **220.8** | 365.6 | +65.6% | **ORB** |

**Takeaway:** LoopMap cuts long-range trajectory drift by **22–44%** on long daytime highways, while ORB VO remains markedly stronger in dark night drives, tunnels, shaded forests, campsites, and blurred alleys (while running on CPU). Accordingly, `orb` remains the default backend and `MONO_OSM_TRAJ_BACKEND=loopmap` (or `auto`) is opt-in for GPU runs.

---

## Quickstart

### 1. Install

Requires **Python 3.12+** and **`ffmpeg`** on `PATH` (for `yt-dlp` audio/video muxing).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# Install core library + recommended VPR, OCR (RapidOCR), and license-plate extras:
pip install -e ".[dev,recommended]"

# Verify environment imports and credentials (offline, prints no secrets):
osm-localize-doctor --require recommended --strict
```

### 2. Set your free Mapillary token (`MLY_TOKEN`)

> [!IMPORTANT]
> **Dense street-level Mapillary imagery is the single largest accuracy lever.** Get a free client token (`MLY|...`) in two minutes at [mapillary.com](https://www.mapillary.com/) (*Settings → Developers → Register an application*). References and embeddings are cached under `data/<slug>/`, so warm reruns work offline. Without `MLY_TOKEN`, the pipeline falls back to tokenless Panoramax/KartaView (much sparser in many cities).

```bash
# Windows (PowerShell):
setx MLY_TOKEN "MLY|xxxxxxxx|xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# macOS / Linux:
export MLY_TOKEN="MLY|xxxxxxxx|xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

### 3. Run Localization

```bash
# Recommended Metro-Dense v4 configuration (GPU strongly recommended):
osm-localize --video path/to/dashcam.mp4 --city "Ulm, Germany" --retrieval-only --vpr-metro-dense

# Directly from a YouTube URL:
osm-localize --url "https://www.youtube.com/watch?v=ULl8s4qydrk" --city "Ulm, Germany" --retrieval-only --vpr-metro-dense

# Unknown city (Stage 0 automatic city inference from video metadata + OCR + plates):
osm-localize --video path/to/dashcam.mp4 --infer-city-from-video --retrieval-only --vpr-metro-dense

# Opt-in LoopMap GPU trajectory backend (requires gated huggingface access to facebook/loopmap):
MONO_OSM_TRAJ_BACKEND=loopmap osm-localize --video drive.mp4 --city "Dallas, Texas, USA" --retrieval-only --vpr-metro-dense
```

From a source checkout, `python main.py ...` is equivalent to `osm-localize ...`.

#### Example Output

```text
================================================================
ESTIMATED POSITION  (answer=track, method=vpr_track_only)
================================================================
  Video starts at:  48.401130, 9.987610
  Route center:     48.399870, 9.991020
  Streets:          Neutorstraße, Olgastraße, ...
  Google Maps:      https://www.google.com/maps?q=48.401130,9.987610
  OpenStreetMap:    https://www.openstreetmap.org/?mlat=48.401130&...
================================================================
```

Outputs are written to `output/<submission>/`: `result.json` (`answer`, coordinates, route geometry, provenance), `answer.png`, `trajectory.png`, `match.png`, and optional 3D splat / BEV diagnostics.

### Key CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--video` / `--url` | — | Local video file(s) or YouTube URL(s) (mutually exclusive) |
| `--city` | inferred | Target city as `"City, Country"` |
| `--infer-city-from-video` | off | Stage 0 automatic city inference when `--city` is unknown |
| `--vpr-metro-dense` | off | Enable **Metro-Dense v4** (20 km pyramid + multi-provider VPR + symbolic-VO solvers) |
| `--retrieval-only` | off | Emit the temporally filtered VPR/symbolic-VO route without full OSM walk enumeration |
| `--vo-segment` | `0:420` | Analysis window in seconds (`start:end`) |
| `--analyze-minutes` | none | Shorthand for `--vo-segment 0:N*60` with automatic frame stride |
| `--vpr-source` | `mapillary` | Primary street-view provider (`mapillary`, `kartaview`, `panoramax`, `union`) |
| `--component TASK=BACKEND` | registry defaults | Swap any of the 8 registered tasks (`ocr`, `trajectory`, `vpr_backbone`, `ref_provider`, `sequence_decoder`, `plate_reader`, `geocoder`, `zero_ref_fallback`); repeatable |
| `--component-plugin MODULE_OR_PATH` | none | Import an external Python module or `.py` file that registers custom benchmark components |
| `--list-components` | off | Print all registered benchmark tasks and backends and exit |
| `--answer filter` | `track` | Experimental road-graph particle filter (`--graph-filter-only`) |
| `--use-da3` / `--enable-ipm` / `--enable-bev-splat` | off | Optional Depth Anything 3 dense splat, IPM road-plane BEV, and BevSplat cross-view channels |

---

## Reproducible Benchmarks & Tests

```bash
# Run the full offline unit test suite (5,900+ tests):
pytest -q

# Verify the benchmark manifest matches all registered ground-truth files:
python benchmarks/build_manifest.py --check

# List all 8 swappable benchmark component tasks and backends:
python scripts/benchmark.py components

# Run leak-free benchmark evaluation on any registered split (e.g. test8):
python scripts/benchmark.py run --run-name mdv4_test8 --split test8 --repeats 1 \
    --pipeline-arg=--retrieval-only --pipeline-arg=--vpr-metro-dense

# Run a post-blind component ablation with the regime-adaptive mdv6 ICLR 2027 stack:
python scripts/benchmark.py run --run-name mdv6_test8 --split test8 --repeats 1 \
    --pipeline-arg=--retrieval-only --pipeline-arg=--vpr-metro-dense \
    --component vpr_backbone=megaloc_ttd \
    --component sequence_decoder=unips_morse_rerank \
    --component ocr=rapidocr_sharp \
    --component zero_ref_fallback=geosem_bev

# Run an automated multi-component sweep with paired McNemar / Wilcoxon leaderboards:
python scripts/benchmark.py sweep --sweep-name decoder_ocr_sweep --split test8 \
    --axis sequence_decoder=viterbi,viterbi_kinematic,safevpr_rerank,unips_morse_rerank \
    --axis ocr=rapidocr,rapidocr_sharp

# Pre-build a local UTM .graphml road-graph cache for MONO_OSM_GRAPH_CACHE:
python scripts/build_osm_graph_cache.py --city "Bangkok, Thailand" --lat 13.7525 --lon 100.4935 --radius-m 12000

# Benchmark multilingual OCR engines on non-Latin misses (Thai, Arabic, Turkish, Devanagari):
python scripts/eval_multilingual_ocr.py --engines rapidocr_sharp easyocr --n-frames 6

# Export EXIF-geotagged keyframes from permissively licensed / own-work dashcam clips for Mapillary:
python scripts/export_mapillary_sequence.py --video drive.mp4 --gpx track.gpx --license own-work --confirm-rights --output-dir out_seq

# Regenerate the 6 vector PDF paper figures from archived benchmark runs and compile paper/main.tex:
python scripts/generate_paper_figures.py --out-dir paper/figures
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# Score offline against ground truth and compare runs with exact paired tests:
python scripts/benchmark.py aggregate --run-name mdv4_test8 --offline
python scripts/benchmark.py compare --base ord_test8 --new mdv4_test8 --method answer
```

---

## Visual Outputs

| Output | Preview |
|---|---|
| **Recovered VO Trajectory** (`trajectory.png`) | ![trajectory](docs/screenshots/trajectory.png) |
| **Top-K Candidate Routes on OSM** (`match_5min.png`) | ![match](docs/screenshots/match_5min.png) |
| **Dense 3D Splat from Depth Anything 3** (`splat_da3_topdown.png`) | ![DA3 splat](docs/screenshots/splat_da3_topdown.png) |
| **Inverse Perspective Mapping BEV** (`ipm_bev.png`) | ![IPM](docs/screenshots/ipm_bev.png) |

---

## Repository Layout

```text
.
├── monocular_osm/                 # Core installable package (`osm-localize`)
│   ├── cli.py, pipeline.py        # CLI entry point & end-to-end orchestration
│   ├── components.py              # Swappable 8-task component registry & plugin loader
│   ├── metro_vpr.py               # Metro-Dense v4/v5/v6: 20-45 km pyramid, road-crop, burst & symbolic-VO solvers
│   ├── iclr2027_components.py     # Clean-room MIT megaloc_ttd, unips_morse_rerank, and geosem_bev backends
│   ├── sequence_decoders.py       # Motion-gated kinematic Viterbi & stationary-collapse detection
│   ├── safevpr_rerank.py          # Mondrian Clopper-Pearson conformal & MNN patch re-ranking
│   ├── ocr_plugins.py             # Sharp-frame CLAHE RapidOCR, PaddleOCR, and Qwen-VL plugins
│   ├── zero_ref_fallback.py       # Abstention-triggered road-graph + compass + cross-view fallback
│   ├── kartaview_vpr.py           # MegaLoc embeddings + Mapillary / Panoramax / KartaView fetchers
│   ├── location_prior.py          # Title/OCR/multilingual place extraction, geocoding & metro bbox
│   ├── clip_trajectory.py         # Pluggable cached trajectory backend (ORB VO | LoopMap | DA3)
│   ├── visual_odometry.py         # ORB + essential-matrix monocular VO
│   ├── city_inference.py          # Stage 0 automatic city inference
│   ├── osm_data.py, trajectory_matching.py, fusion.py, graph_filter.py
│   ├── gps_overlay.py, metrics.py, baselines.py, provenance.py
│   └── da3_reconstruction.py, bev_splat_match.py, orienternet_localizer.py, ipm.py, splat.py
├── paper/                         # Camera-ready 8-page IEEE LaTeX manuscript & vector PDF figures
│   ├── main.tex, refs.bib         # IEEEtran manuscript (26 verified refs, mechcheck clean)
│   ├── mechcheck.yaml             # Manuscript verification configuration
│   └── figures/*.pdf              # World map, architecture, error CDFs, calibration, ablations, qualitative routes
├── benchmarks/
│   ├── manifest.json              # Registered benchmark clips, city strings, windows & GT paths
│   ├── preregistered_rules.json   # Pre-registered hypotheses & split freeze records
│   └── test{2..8}_screen/         # Blind unseen-city pre-registration & screening pipelines
├── ground_truth/                  # Audited GPS waypoint tracks (offline scoring only)
├── scripts/                       # `benchmark.py`, `generate_paper_figures.py`, `build_osm_graph_cache.py`, `eval_multilingual_ocr.py`, `export_mapillary_sequence.py`
├── docs/                          # Markdown manuscript mirror, v4/v3/test7/test8 reports, ablations, radar, code map
├── tests/                         # Offline unit & regression test suite (CI: Linux + Windows, Py 3.12–3.15)
└── CITATION.cff                   # Machine-readable software & benchmark citation metadata
```

---

## Documentation Index

| Document | Contents |
|---|---|
| [`paper/main.tex`](paper/main.tex) | Camera-ready 8-page IEEE LaTeX manuscript (`paper/refs.bib`, 6 vector PDF figures in `paper/figures/`, `mechcheck` clean) |
| [`docs/PAPER_METRO_DENSE_V3.md`](docs/PAPER_METRO_DENSE_V3.md) | Markdown companion manuscript (method, blind `test7` & `test8`, ablations, baselines, LoopMap, and `mdv5`/`mdv6` evaluations) |
| [`docs/POST_BLIND_MISS_RECOVERY_2026-12.md`](docs/POST_BLIND_MISS_RECOVERY_2026-12.md) | Post-blind `mdv5` & complete `N = 20` `mdv6` ICLR 2027 evaluations (`15/20 = 75.0%` on `test8`, `71.8 m` median, `Bangkok 22,279 -> 5,183 m`), multilingual OCR sweep, and offline OSM/Mapillary utilities |
| [`docs/metro_dense_v4_all66_2026-12.md`](docs/metro_dense_v4_all66_2026-12.md) | Complete Metro-Dense v4 `65/66` (`98.5%`) scoreboard, `mdv4_test7` `20/20`, and 9-clip LoopMap ablation |
| [`docs/heldout_test8_2026-12.md`](docs/heldout_test8_2026-12.md) | Pre-registered blind 20-unseen-city holdout (`mdv4_test8`: `13/20 <= 200 m`, `16/20 <= 1 km`, `+10/-0`, `p = 0.000977`) and pooled `N = 40` blind replication |
| [`docs/heldout_test7_2026-12.md`](docs/heldout_test7_2026-12.md) | Pre-registered blind 20-unseen-city holdout (`mdv3_test7`: `12/20`, `AUROC 1.000`, `p = 0.000977`) |
| [`docs/ablation_mdv3_all66_2026-12.md`](docs/ablation_mdv3_all66_2026-12.md) | 10-module leave-one-out ablation across all 66 clips (`0` losses) |
| [`docs/baselines_comparison_all66_2026-12.md`](docs/baselines_comparison_all66_2026-12.md) | Head-to-head comparison against 7 external & system baselines (`N = 66`) |
| [`docs/BENCHMARK_COMPONENTS.md`](docs/BENCHMARK_COMPONENTS.md) | Swappable 8-task benchmark architecture (`ocr`, `trajectory`, `vpr_backbone`, `ref_provider`, `sequence_decoder`, `plate_reader`, `geocoder`, `zero_ref_fallback`), 15-line plugin guide, and `benchmark.py sweep` |
| [`docs/RESEARCH_RADAR_2026-12.md`](docs/RESEARCH_RADAR_2026-12.md) | Verified December 2026 survey of 2025-2026 repos plus the ICLR 2027 OpenReview wave targeting remaining failure modes |
| [`docs/code_knowledge.md`](docs/code_knowledge.md) | Codebase architecture map, invariants, and design notes |
| [`docs/LEGACY_AND_OPTIONAL_CHANNELS.md`](docs/LEGACY_AND_OPTIONAL_CHANNELS.md) | Optional 3DGS / BevSplat CUDA notes, OrienterNet / OSMLoc / VGGT-Long notes, and historical 0.1.x logs |
| [`docs/AUDIT-2026-07-02.md`](docs/AUDIT-2026-07-02.md) | Archived historical 2026-07 codebase audit |
| [`CITATION.cff`](CITATION.cff) | Machine-readable CFF 1.2.0 citation metadata |
| [`CHANGELOG.md`](CHANGELOG.md) | Release and milestone history |

---

## Known Limitations

- **Zero-reference / zero-sign coverage ceiling:** If a route lies entirely on roads with zero open street-view imagery (Mapillary, Panoramax, KartaView) *and* has no legible geocodable street/POI signs (e.g., Bangkok `overlay_lc2YfKXCUv8`, a 4× blurred residential alley), visual retrieval and symbolic anchoring have no ground-truth evidence to lock onto.
- **Post-blind vs. blind generalization:** Metro-Dense v4's `20/20` on `test7` was developed after inspecting `test7`'s 8 misses. Fresh single-shot blind certification on 20 unseen cities in `test8` (`d2157fe`, frozen `monocular_osm` tree `e73bed934d86`) confirms **13 / 20 (65.0%) ≤ 200 m** and **16 / 20 (80.0%) ≤ 1 km** (`+10 / -0` vs Ordinary, `p = 0.000977`), pooling with blind `test7` (`12 / 20`) to **25 / 40 (62.5%) ≤ 200 m** (`+20 / -0`, `p = 9.54e-7`).
- **Network / API dependencies on cold runs:** Cold runs query street-view tiles and geocoders (with caching and automatic Photon → Nominatim/Overpass fallbacks); warm clips run fully offline.

---

## Citation & License

If you build on this codebase or benchmark, please cite the repository and manuscript:

```bibtex
@misc{colley2026monocularosmlocalization,
  author       = {Mark Colley},
  title        = {Monocular-OSM-Localization: Worldwide GPS-Free Dashcam-to-OSM Localization via Coarse-to-Fine Street-View Retrieval and Symbolic-VO Alignment},
  year         = {2026},
  howpublished = {\url{https://github.com/M-Colley/Monocular-OSM-Localization}}
}
```

Released under the [MIT License](LICENSE).
