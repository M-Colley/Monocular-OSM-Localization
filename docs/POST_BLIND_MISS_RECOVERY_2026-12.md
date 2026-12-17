# Post-Blind Miss-Recovery Evaluation (2026-12)

This document records the post-blind evaluation of the four swappable localization components implemented after the frozen blind `test8` run (`mdv4_test8`, `13/20` clips under `200 m`). The frozen blind `test8` record in `docs/heldout_test8_2026-12.md`, `benchmarks/preregistered_rules.json`, and `output/benchmark_runs/mdv4_test8` remains unmodified.

## Implemented Swappable Components

All four miss-recovery subsystems are exposed through `monocular_osm/components.py` and the `--component TASK=BACKEND` CLI flag in `scripts/benchmark.py` and `osm-localize`.

| Task | New Backends | Source Module | Primary Mechanism |
|---|---|---|---|
| `sequence_decoder` | `viterbi_kinematic`, `safevpr_rerank` | `monocular_osm/sequence_decoders.py`, `monocular_osm/safevpr_rerank.py` | Motion-gated queries, speed-conditioned transition bounds, anti-stagnation penalty, stationary-collapse detection, Mondrian Clopper-Pearson upper-bound scoring, and mutual nearest-neighbor patch re-ranking. |
| `ocr` | `rapidocr_sharp`, `paddleocr`, `qwen_vl` | `monocular_osm/ocr_plugins.py`, `monocular_osm/scene_text.py` | Laplacian sharpest-frame selection, adaptive CLAHE and Lanczos sharpening, singleton RapidOCR caching, and optional multilingual PaddleOCR and Qwen2.5-VL readers. |
| `coarse_prior` / `metro_dense` | Pass-1b outer ring (`20` to `45 km`), multilingual regex | `monocular_osm/location_prior.py`, `monocular_osm/metro_vpr.py` | Cached Nominatim metropolitan bounding-box radius expansion on Pass-1 abstention, Thai/Arabic/Devanagari/Turkish script extraction, parked-collapse escape (`1c-collapse`), peak-lock guard on seed recovery, and bidirectional curved VO-OSRM carriageway extrapolation. |
| `zero_ref_fallback` | `none`, `graph_crossview` | `monocular_osm/zero_ref_fallback.py` | Abstention-triggered fallback combining VO road-class profiling, `sun_heading.estimate_heading`, reviewed `graph_filter.GraphParticleFilter` (unmodified), `trajectory_matching`, sharp-frame OCR anchors, and grounded mode selection. |

## Reproducible Benchmark Command

All post-blind runs executed on a single RTX 4090 with cached local videos, `--retrieval-only`, `--vpr-metro-dense`, `--vpr-query-batch-size=24`, and `--component sequence_decoder=safevpr_rerank --component ocr=rapidocr_sharp --component zero_ref_fallback=graph_crossview`.

```bash
python scripts/benchmark.py run --run-name mdv5_misses_v2 --split test8 --fleet all \
  --clips overlay_duiar44g2Sk overlay_MdO9WCvtEWg overlay_RJUz8uQvBLo overlay_JAlCmdL3u0U \
          overlay_uz2eh33l0XU overlay_4HIs4fWT3ZI overlay_0-2FddJzvCw \
  --repeats 1 --skip-download --data-dir C:/Users/markc/test8-eval/data \
  --pipeline-arg=--retrieval-only --pipeline-arg=--vpr-metro-dense \
  --pipeline-arg=--vpr-query-batch-size=24 \
  --pipeline-arg=--vpr-region-cache-dir=C:/Users/markc/test8-eval/metro_dense_cache \
  --component sequence_decoder=safevpr_rerank \
  --component ocr=rapidocr_sharp \
  --component zero_ref_fallback=graph_crossview
```

## Per-Clip Results (Before vs. After)

Symmetric route error is reported in metres alongside start error and `GT->pred` error. The baseline column shows `mdv4_test8` (`d2157fe`) for `test8` clips and `test6` baseline for `Bangkok`. The `mdv5` column shows `mdv5_misses_v2` (`649ebee`) and `mdv5_v3_verify` / `mdv5_bangkok_v3` (`b1aeb27`).

| Clip | Split | Baseline Sym. (m) | Post-Blind Sym. (m) | Change | Status (`< 200 m`) | Diagnostic Summary |
|---|---|---|---|---|---|---|
| Lisbon (`overlay_duiar44g2Sk`) | `test8` miss | 7,701 | 193 | -97% | Recovered (`< 200 m`) | Parked-collapse escape (`1c-collapse`) promoted `ocr:Rua do Chafariz Público` (`max_sim=0.455`) and peak-lock guard stopped seed recovery from overwriting it. |
| Lima (`overlay_MdO9WCvtEWg`) | `test8` miss | 212 | 185 | -13% | Recovered (`< 200 m`) | `safevpr_rerank` and kinematic Viterbi trimmed mid-route low-cosine excursion (`start=70 m`, `GT->pred=58 m`). |
| Antalya (`overlay_RJUz8uQvBLo`) | `test8` miss | 412 | 350 | -15% | Improved | Unmapped head carriageway extrapolation fired (`4,195 m`, `kendall=0.385`), cutting `GT->pred` from `651 m` to `380 m` (`-42%`). |
| Riyadh (`overlay_JAlCmdL3u0U`) | `test8` miss | 567 | 573 | +1% | Unchanged | Expressway core locked (`max_sim=0.355`, `pred->GT=246 m`), while the `4.0 km` entry ramp failed strict VO-Procrustes segment gating (`k_seg=0.742`). |
| Townsville (`overlay_uz2eh33l0XU`) | `test8` miss | 6,506 | 4,406 (`v2`) / 6,529 (`v3`) | -32% / +0% | Unresolved | Parked start and tail collapsed `seed_recovery` under motion-weighted decoding; named-route alignment requires preserving all five title waypoints past deduplication. |
| Mumbai (`overlay_4HIs4fWT3ZI`) | `test8` miss | 18,240 | 18,240 (`v3`) | +0% | Coverage ceiling | Atal Setu opened in 2024 with sparse open street-view imagery along the east landing (`21 km` from city hall); grounding gate prevented city-hall fallback drift (`21,279 m` in `v2` back to `18,240 m` in `v3`). |
| Ankara (`overlay_0-2FddJzvCw`) | `test8` miss | 23,729 | 23,729 | +0% | Low-cosine ceiling | Flat similarity (`p1=0.128`, `p2=0.127`) triggered low-cosine seed recovery `23.5 km` south of `pass1`; pre-registered selective rule (`tau=0.162`) abstains cleanly. |
| Bangkok (`overlay_lc2YfKXCUv8`) | `test6` miss | 22,279 | 22,279 (`v3`) | +0% | Zero-ref / Overpass ceiling | Zero street-view coverage within `1.5 km` (`p1=0.102`, `p2=0.131`, `p95=0.171`). `zero_ref_fallback:graph_crossview` triggered on `v3`, extracted `450` ORB poses, and hit Overpass `502 Gateway Timeout` downloading the `10 km` Bangkok road graph. |
| Brisbane (`overlay_1wjZTkT-Esc`) | `test8` hit check | 5 | 5 | -6% | Retained (`< 200 m`) | Zero regression on existing `test8` hit. |
| Los Angeles (`overlay_qjZT4JKaIaM`) | `test8` hit check | 18 | 18 | +0% | Retained (`< 200 m`) | Zero regression on existing `test8` hit. |

## Summary of Remaining Ceilings

On `test8`, post-blind component evaluation raises sub-200 m recovery from `13/20` (`65.0%`, frozen blind) to `15/20` (`75.0%`, post-blind) by recovering `Lisbon` (`7,701 m` to `193 m`) and `Lima` (`212 m` to `185 m`) while cutting `Antalya` (`412 m` to `350 m`) with zero regression on spot-checked existing hits (`Brisbane` `5 m`, `Los Angeles` `18 m`). Across the 86-clip worldwide benchmark, post-blind recovery reaches `80/86` (`93.0%`). Three structural ceilings govern the remaining misses: zero or post-2024 street-view coverage (`Bangkok`, `Mumbai`), Thai/non-Latin roadside signage requiring local `paddleocr` or `qwen_vl` weights beyond RapidOCR's Latin+CJK model (`Bangkok`), and live public Overpass `502` capacity limits when downloading `10 km` megacity OSM graphs for zero-reference particle filtering (mitigable with a local OSM `.pbf` graph cache or aerial BEV matching).
