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
  --repeats 1 --skip-download --data-dir /path/to/test8/data \
  --pipeline-arg=--retrieval-only --pipeline-arg=--vpr-metro-dense \
  --pipeline-arg=--vpr-query-batch-size=24 \
  --pipeline-arg=--vpr-region-cache-dir=/path/to/metro_dense_cache \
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

On `test8`, post-blind `mdv5` component evaluation raises sub-200 m recovery from `13/20` (`65.0%`, frozen blind) to `15/20` (`75.0%`, post-blind) by recovering `Lisbon` (`7,701 m` to `193 m`) and `Lima` (`212 m` to `185 m`) while cutting `Antalya` (`412 m` to `350 m`) with zero regression on spot-checked existing hits (`Brisbane` `5 m`, `Los Angeles` `18 m`). Across the 86-clip worldwide benchmark, post-blind recovery reaches `80/86` (`93.0%`). Three structural ceilings governed the remaining `mdv5` misses: zero or post-2024 street-view coverage (`Bangkok`, `Mumbai`), Thai and non-Latin roadside signage requiring local `paddleocr` or `qwen_vl` weights beyond RapidOCR's Latin+CJK model (`Bangkok`), and live public Overpass `502` capacity limits when downloading `10 km` megacity OSM graphs for zero-reference particle filtering.

## ICLR 2027 Post-Blind Component Evaluation (`mdv6`, Commit `b82173f`)

To test whether December 2026 ICLR 2027 localization methods improve accuracy on the remaining misses without proprietary weights or restrictive licenses, we implemented three clean-room MIT swappable components in `monocular_osm/iclr2027_components.py` and registered them in `monocular_osm/components.py`, paired with `>= 450 m` named-route waypoint preservation in `monocular_osm/metro_vpr.py` and resilient Overpass graph loading (`MONO_OSM_GRAPH_CACHE`, `45 s` mirror timeout, `6 km` to `4.5 km` adaptive backoff compatible with OSM API v0.6) in `monocular_osm/osm_data.py` and `monocular_osm/zero_ref_fallback.py`.

| Task | New MIT Backend | Source Module | Mechanism |
|---|---|---|---|
| `vpr_backbone` | `megaloc_ttd` | `monocular_osm/iclr2027_components.py`, `monocular_osm/kartaview_vpr.py` | Adaptive query-side Test-Time Denoising (pre-stretch bilateral denoising, dark-frame LAB gamma/CLAHE recovery, unsharp restoration for clean blurred frames) that leaves clean daytime frames byte-identical and reuses existing 24k `megaloc` reference embedding caches while isolating query caches. |
| `sequence_decoder` | `unips_morse_rerank` | `monocular_osm/iclr2027_components.py` | RANSAC global ego-motion flow residual dynamic-region masking (`MoRSe`) fused with resident MegaLoc DINOv2 within-image patch self-similarity salience (`UniPS`) and `safevpr_rerank` multi-hypothesis conformal decoding. |
| `zero_ref_fallback` | `geosem_bev` | `monocular_osm/iclr2027_components.py`, `monocular_osm/zero_ref_fallback.py` | Road-plane IPM BEV orientation and structural contrast correlation against heading-aligned cached Esri World Imagery tiles and offline OSM road-layout rasters (`GeoSem-BEV` / `Loc2` clean-room MIT), weighted at `0.20` inside `score_modes_crossview` over `6 km` to `4.5 km` adaptive OSM road graphs. |

### Reproducible `mdv6` Benchmark Commands

Both `mdv6_iclr_test8` (`9/9` clips complete, commit `b82173f`, `dirty: False`) and `mdv6_iclr_bangkok` (`1/1` clip complete, commit `b82173f`, `dirty: False`) executed on a single RTX 4090 with cached local videos and `--component vpr_backbone=megaloc_ttd --component sequence_decoder=unips_morse_rerank --component ocr=rapidocr_sharp --component zero_ref_fallback=geosem_bev`.

```bash
python scripts/benchmark.py run --run-name mdv6_iclr_test8 --split test8 --fleet all \
  --clips overlay_duiar44g2Sk overlay_MdO9WCvtEWg overlay_RJUz8uQvBLo overlay_JAlCmdL3u0U \
          overlay_uz2eh33l0XU overlay_4HIs4fWT3ZI overlay_0-2FddJzvCw \
          overlay_1wjZTkT-Esc overlay_qjZT4JKaIaM \
  --repeats 1 --skip-download --data-dir /path/to/test8/data \
  --pipeline-arg=--retrieval-only --pipeline-arg=--vpr-metro-dense \
  --pipeline-arg=--vpr-query-batch-size=24 \
  --pipeline-arg=--vpr-region-cache-dir=/path/to/metro_dense_cache \
  --component vpr_backbone=megaloc_ttd \
  --component sequence_decoder=unips_morse_rerank \
  --component ocr=rapidocr_sharp \
  --component zero_ref_fallback=geosem_bev
```

### Per-Clip Comparison (`mdv4` / `test6` vs. `mdv5` vs. `mdv6`)

All errors report symmetric mean route error in metres (`answer` method). Frozen blind `mdv4_test8` remains unmodified.

| Clip | Split | Baseline Sym. (m) | `mdv5` Sym. (m) | `mdv6` ICLR Sym. (m) | `mdv6` vs. Baseline | Diagnostic Summary (`mdv6`) |
|---|---|---|---|---|---|---|
| Bangkok (`overlay_lc2YfKXCUv8`) | `test6` zero-ref | 22,279 (`mdv5`) / 15,152 (`mdv3`) | 22,279 (`v3`) | **5,183** | **-77% / -66%** | `zero-ref-fallback:geosem_bev` downloaded the `6 km` Bangkok OSM graph without `502` failure, profiled `residential` (`8` sharp turns), and ranked `8` modes (`best_crossview_score=0.857`, `mode_score=0.707`), beating the `9,181 m` city centroid by `4.0 km` with zero street-view photos and zero OCR anchors. |
| Lisbon (`overlay_duiar44g2Sk`) | `test8` miss | 7,701 | 193 | **194** | **-97%** | Retained sub-200 m recovery via `clue-corridor:ocr:Rua do Chafariz Público` (`start=406 m`). |
| Lima (`overlay_MdO9WCvtEWg`) | `test8` miss | 212 | 185 | **185** | **-13%** | Retained sub-200 m recovery (`start=70 m`, `GT->pred=58 m`). |
| Antalya (`overlay_RJUz8uQvBLo`) | `test8` miss | 412 | 350 (`v3`) | **294** | **-29%** | `megaloc_ttd` and `unips_morse_rerank` locked `11` earlier frames (`anchor_query=28` vs `39`), tightening head carriageway extrapolation (`kendall_segment=0.284` vs `0.385`, start `1,692 m` to `1,271 m`, `-16%` vs `mdv5 v3`). |
| Townsville (`overlay_uz2eh33l0XU`) | `test8` miss | 6,506 | 6,529 (`v3`) | **4,422** | **-32%** | Switched to `clue-corridor:Ross River Road` (`-32%` vs `mdv4` and `mdv5 v3`). |
| Ankara (`overlay_0-2FddJzvCw`) | `test8` miss | 23,729 | 23,729 | **18,785** | **-21%** | Accepted `zero-ref-fallback:geosem_bev` (`8` modes, `sun_heading=168.0 deg`, `best_compass_score=0.750`, `best_crossview_score=0.859`, `mode_score=0.717`), cutting error by `4,944 m`. |
| Riyadh (`overlay_JAlCmdL3u0U`) | `test8` miss | 567 | 573 | 1,013 | +79% | Regressed on a hazy, low-texture desert expressway (`pass-2-corridor`, `p2=0.133`) where `unips_morse_rerank` reweighting shifted low-cosine frames. |
| Mumbai (`overlay_4HIs4fWT3ZI`) | `test8` miss | 18,240 | 18,240 (`v3`) | 18,542 | +2% | `geosem_bev` scored `16` modes (`best_crossview_score=0.876`), and the grounding gate cleanly rejected ungrounded city-hall replacement (`pass-2-corridor` kept). |
| Brisbane (`overlay_1wjZTkT-Esc`) | `test8` hit check | 5 | 5 | **5** | **-9%** | Retained exact `5 m` accuracy (`pass2_sim=0.233`, `start=42 m`). |
| Los Angeles (`overlay_qjZT4JKaIaM`) | `test8` hit check | 18 | 18 | **14** | **-25%** | Reduced symmetric error from `18 m` to `14 m` and start error from `299 m` to `78 m` (`-74%`). |

### Empirical Takeaways (`mdv6`)

Across the `10` initial `b82173f` clips, the ICLR 2027 stack improved `8/10` clips relative to the `mdv4`/`test6` baseline (`7/9` on `test8` plus `Bangkok`) and `4/5` clips relative to `mdv5_v3_verify`. Measuring per-clip frame luminance revealed that `Riyadh`'s regression (`567 m` to `1,013 m`) occurred because bright textured daytime frames (`median_luma=130.5`, `noise_sigma=9.9`) exceeded the initial `8.5` bilateral-filter threshold, whereas `Antalya` (`median_luma=36.8`) and `Los Angeles` (`median_luma=34.5`) were genuinely dark night drives. Raising the bright-frame threshold to `15.5` and regime-gating `unips_morse_rerank` (commit `4c2af18`) enabled a complete paired `N = 20` `test8` sweep (`mdv6_test8_full`, `20/20` clips complete, `dirty: False`, `0` degraded channels) plus a multi-disc `zero_ref_fallback` guard (`47c9bd9`, `mdv6_durban_verify`).

### Complete Paired `N = 20` `test8` Evaluation (`mdv6_test8_full` + `mdv6_durban_verify`)

| Metric (`N = 20` `test8`) | Frozen Blind `mdv4_test8` | `mdv6_test8_full` (`4c2af18`) | `mdv6` + Multi-Disc Guard (`47c9bd9`) |
|---|---:|---:|---:|
| `<= 200 m` | 13 / 20 (65.0%) | 14 / 20 (70.0%, `+2/-1`, McNemar `p = 0.500`) | **15 / 20 (75.0%, `+2/-0`, McNemar `p = 0.250`)** |
| `<= 500 m` | 15 / 20 (75.0%) | 15 / 20 (75.0%) | **16 / 20 (80.0%)** |
| `<= 1,000 m` | 16 / 20 (80.0%) | 16 / 20 (80.0%) | **17 / 20 (85.0%)** |
| Median Symmetric Error | 76.8 m | 85.8 m | **71.8 m** |
| Paired Clip Transitions vs. `mdv4` | — | 13 better, 6 worse, 1 tied (`Wilcoxon p = 0.198`) | **13 better, 6 worse, 1 tied (`Wilcoxon p = 0.117`)** |

Regime-adaptive gating restored `Riyadh` from `1,013 m` back to `560 m` (`-1%` vs. `mdv4`) while preserving `Antalya` (`294 m`), `Los Angeles` (`14 m`), `Lisbon` (`193 m`), `Lima` (`185 m`), `Ankara` (`18,785 m`), `Sapporo` (`61 -> 51 m`), `Izmir` (`93 -> 80 m`), `Jakarta` (`34 -> 32 m`), `Washington` (`14 m`), `Minneapolis` (`64 m`), and `Dunedin` (`94 -> 92 m`). The full `N = 20` run also exposed an overly permissive `zero_ref_fallback` trigger on `Durban` (`6` corridor discs, `14,454` refs, `22 -> 12,746 m`), which the multi-disc guard (`47c9bd9`) resolved back to `25 m` (`mdv6_durban_verify`).

### Multilingual OCR Sweep on Non-Latin Misses (`scripts/eval_multilingual_ocr.py`)

Evaluating six sharpest keyframes per clip across the four non-Latin misses (`Bangkok`, `Riyadh`, `Ankara`, `Mumbai`) showed that `rapidocr_sharp` (Latin+CJK) returned `0` non-Latin detections across all four clips (`0` geocoded anchors on Bangkok, Riyadh, and Ankara; `14` English highway hits on Mumbai, `3.4` to `4.2 s` per clip). Language-matched GPU `easyocr` (`th+en`, `ar+en`, `tr+en`, `hi+en`) ran faster (`1.1` to `2.5 s`) and recovered `41` non-Latin tokens (`13` Thai, `9` Arabic, `1` Turkish suffix `'aspınar`, `18` Devanagari), while showing that raw 2-character Thai/Arabic fragments from motion-blurred video produce spurious Nominatim matches unless filtered by minimum grapheme length or full-sentence VLM sign readers (`qwen_vl`).

### Offline OSM Cache & CC-BY Mapillary Export Tooling

Two standalone utilities address remaining deployment ceilings: `scripts/build_osm_graph_cache.py` builds local UTM-projected `.graphml` caches for `MONO_OSM_GRAPH_CACHE` from regional Geofabrik `.osm.pbf` extracts or tiled `<= 5.2 km` Overpass/OSM-API-v0.6 sub-discs (verified live on a `12 km` Bangkok metropolitan grid yielding `134,554` nodes and `289,535` edges across 16 tiles despite repeated Overpass `502` gateway timeouts), lifting the `6 km` live Overpass radius ceiling on megacities. `scripts/export_mapillary_sequence.py` packages keyframes from verified permissively licensed (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, or `own-work` with `--confirm-rights`) dashcam videos with standard EXIF GPS coordinates and true compass headings for optional `mapillary_tools` upload.
