# Changelog

All notable changes to this project are documented here. This project adheres to
[Semantic Versioning](https://semver.org/); while on `0.x` the public interface
(CLI flags, output schema) may still change between minor versions.

## [Unreleased]

## [0.2.1] — 2026-12-26

### Accuracy-Invariant Pipeline Speedups, Batched ALPR Support, & Manuscript Submission Tooling

- **Accuracy-invariant pipeline speedups (`4d1f216`, `frame_extraction.py`, `scene_text.py`, `kartaview_vpr.py`, `metro_vpr.py`, `plate_anchor.py`):**
  - Switched `extract_frames()` to `cv2.VideoCapture.grab()` on skipped frames and `grab()+retrieve()` on kept frames (`3.25x` faster on 600-frame 720p sparse extraction, pixel-exact).
  - Switched `scene_text._sample_frames()` to monotonic `cap.grab()` advancement for gaps `<= 180` frames (`1.46x` faster, pixel-exact).
  - Replaced `np.load()` warm fingerprint probes with direct `zipfile` scalar reads in `_npz_read_scalar_str()` (`3.19x` faster on 135 MB `.npz` archives).
  - Coalesced contiguous spans in `_global_emb_lookup()` into zero-copy `np.fromfile()` float32 slabs (`1.91x` faster on 4000 x 8448 embeddings) and added `.pin_memory()` before non-blocking CUDA transfers on uint8 batches in `_embed()`.
  - Vectorized `in_dir` updates in `_semimarkov_horizon_hypothesis()` and `_semimarkov_interpolated_track()` and pre-indexed `pois` by normalized token in `_localize_seed_poi_chain_vo()` (`57.2x` faster on 5,000 POIs x 200 OCR clues).
  - Filtered `AzureExecutionProvider` and selected `CUDAExecutionProvider` when available in `plate_anchor._alpr()`.
- **Forward-compatible batched ALPR support (`monocular_osm/plate_anchor.py`):** Added runtime feature detection in `_alpr()` and `_read_prefixes()` so `plate_district_anchor()` passes `detector_batch_size=8` and calls `alpr.predict_batch()` in bounded chunks when supported (e.g., `ankandrew/fast-alpr#53`), while preserving single-frame compatibility with `fast-alpr 0.4.0`.
- **Manuscript submission packaging and Zenodo archival metadata (`scripts/package_paper_submission.py`, `.zenodo.json`, `CITATION.cff`):** Added a deterministic arXiv and double-blind LaTeX source packaging script with standalone `pdflatex` archive verification and added `.zenodo.json` aligned with `CITATION.cff` for one-click GitHub-to-Zenodo DOI archival.
- **Additional upstream OSS contributions:** Merged Python 3.15 wheel support in `colmap/colmap#5441`; submitted Python 3.15 / 3.14 and batched inference PRs in `isl-org/Open3D#7656`, `ankandrew/fast-alpr#53`, and `ankandrew/fast-plate-ocr#110`.

## [0.2.0] — 2026-12-23

### Python 3.14 / 3.15 Support, Camera-Ready 8-Page Paper, & CI Hardening (December 2026)

- **Python 3.14 & 3.15 compatibility (`pyproject.toml`, `requirements.txt`, `monocular_osm/splat.py`, `monocular_osm/doctor.py`, `.github/workflows/tests.yml`):** Made `open3d` a lazy import in `monocular_osm/splat.py` with a byte-compatible binary little-endian NumPy PLY fallback (and optional `[3d]` extra / `python_version < '3.15'` marker until Open3D ships `cp315` wheels), added PEP 440 `scikit-image>=0.27.0rc1` resolution on Python 3.15+, upgraded `actions/upload-artifact` to `v7.0.2` (Node 24), added `benchmarks/build_manifest.py --check` to CI, and expanded the GitHub Actions matrix to Python `3.12`, `3.13`, `3.14`, and `3.15` across Linux and Windows.
- **Verified bibliography and 6-figure camera-ready IEEE manuscript (`paper/main.tex`, `paper/refs.bib`, `scripts/generate_paper_figures.py`):** Verified all 26 citations online via Crossref, OpenAlex, and DBLP (`mechcheck 0.3.1 --profile camera-ready`: `0` errors, `0` warnings, `0` notes), added the vector architecture diagram (`fig_architecture.pdf`) and 3-panel qualitative predicted-vs-GT route figure (`fig_qualitative_routes.pdf`), and balanced the final 8-page IEEE layout.

### Blind `test8` Certification, Swappable 8-Task Component Benchmark, Post-Blind `mdv5` Components, & Paper Artifact Cleanup (December 2026)

- **Strict blind `test8` holdout (`mdv4_test8` vs `ord_test8`, commit `d2157fe`, `dirty: False`):** Frozen Metro-Dense v4 (`monocular_osm` tree `e73bed934d86`) achieved **13/20 (`65.0%`, Wilson 95% CI `43.3–81.9%`) `<= 200 m`** (`13/20 <= 100 m`, `15/20 <= 500 m`, `16/20 <= 1 km`, median `76.8 m`) vs `3/20` (`15.0%`, median `8,391.4 m`) Ordinary (`+10 / -0`, exact one-sided McNemar `p = 0.000977`, Wilcoxon `p = 0.000508`, selective `AUROC = 0.912`). Pooled blind replication (`test7` v3 + `test8` v4, `N = 40` unseen cities across 6 continents) reaches **25/40 (`62.5%`) `<= 200 m`** and **32/40 (`80.0%`) `<= 1 km`** (`+20 / -0` vs Ordinary, `p = 9.54e-7`); pooled `test1`–`test8` (`N = 86`, 80 cities) reaches **78/86 (`90.7%`) `<= 200 m`** (`+60 / -0`, `p = 8.67e-19`). See `docs/heldout_test8_2026-12.md`.
- **Swappable 8-task benchmark architecture (`monocular_osm/components.py`, `scripts/benchmark.py`):** Added plugin registry (`ocr`, `trajectory`, `vpr_backbone`, `ref_provider`, `sequence_decoder`, `plate_reader`, `geocoder`, `zero_ref_fallback`), CLI `--component TASK=BACKEND` / `--component-plugin` / `--list-components`, `scripts/benchmark.py components`, and paired statistical ablation sweeps (`scripts/benchmark.py sweep`). See `docs/BENCHMARK_COMPONENTS.md`.
- **Post-blind `mdv5` miss-recovery components (`sequence_decoders.py`, `safevpr_rerank.py`, `ocr_plugins.py`, `zero_ref_fallback.py`, `metro_vpr.py`, `location_prior.py`):** Added motion-gated CUDA/CPU kinematic Viterbi (`viterbi_kinematic`), SafeVPR Mondrian conformal + patch MNN re-ranking (`safevpr_rerank`), Pass-1b `20–45 km` metropolitan outer-ring expansion (`fetch_metro_bbox`), Thai/Arabic/Devanagari/Turkish script support, Laplacian sharpest-frame OCR (`rapidocr_sharp`, `paddleocr`, `qwen_vl`), parked-collapse promotion (`1c-collapse`) with peak-lock `seed_recovery` guard, and abstention-triggered `zero_ref_fallback=graph_crossview`. Post-blind evaluation recovers `Lisbon` (`7,701 -> 193 m`) and `Lima` (`212 -> 185 m`) and reduces `Antalya` (`412 -> 350 m`) with zero hit regressions (`Brisbane` `5 m`, `Los Angeles` `18 m`), raising post-blind `test8` to `15/20` (`75.0%`) and worldwide coverage to `80/86` (`93.0%`) while keeping all frozen blind `test8` artifacts untouched. See `docs/POST_BLIND_MISS_RECOVERY_2026-12.md`.
- **Camera-ready IEEE LaTeX manuscript, full `N = 20` `mdv6` sweep, multilingual OCR sweep, and offline/Mapillary utilities (`paper/`, `scripts/generate_paper_figures.py`, `scripts/build_osm_graph_cache.py`, `scripts/export_mapillary_sequence.py`, `scripts/eval_multilingual_ocr.py`, `tests/test_tooling_cli.py`):** Added camera-ready two-column IEEE LaTeX manuscript (`paper/main.tex`, `paper/refs.bib`) and data-driven vector PDF figure generator (`fig_world_map.pdf`, `fig_error_cdfs.pdf`, `fig_selective_ablation.pdf`, `fig_component_ablation.pdf`). Refined `megaloc_ttd` bright-frame noise gating (`bright_noise_sigma_thr=15.5`), regime-adaptive `unips_morse_rerank`, parked-VO trimming in `_align_named_route_corridor`, and multi-disc `zero_ref_fallback` guarding; completed full `N = 20` paired `test8` sweep (`mdv6_test8_full`, `4c2af18` + `mdv6_durban_verify`, `47c9bd9`: `15/20 = 75.0% <= 200 m`, `+2/-0`, median `71.8 m`, `Riyadh` restored to `560 m`, `Durban` `25 m`, `13/20` improved over `mdv4_test8`). Added local `.osm.pbf`/tiled `.graphml` cache builder for `MONO_OSM_GRAPH_CACHE`, rights-gated CC-BY EXIF Mapillary sequence exporter, and non-Latin multilingual OCR sweep (`rapidocr_sharp` vs. language-matched `easyocr` across Thai, Arabic, Turkish, and Devanagari).
- **Post-blind `mdv6` ICLR 2027 swappable components (`iclr2027_components.py`, `components.py`, `kartaview_vpr.py`, `metro_vpr.py`, `osm_data.py`, `zero_ref_fallback.py`, `tests/test_iclr2027_components.py`):** Added clean-room MIT implementations of adaptive query-side Test-Time Denoising (`vpr_backbone=megaloc_ttd`, cache-compatible with `megaloc` reference pools), RANSAC ego-flow dynamic masking + resident DINOv2 patch-salience re-ranking (`sequence_decoder=unips_morse_rerank`), and IPM BEV-to-Esri/OSM aerial scoring (`zero_ref_fallback=geosem_bev`), plus `>= 450 m` named-route waypoint preservation and `MONO_OSM_GRAPH_CACHE` / `6 km -> 4.5 km` Overpass adaptive backoff. Across `10` live RTX 4090 clips (`mdv6_iclr_test8` and `mdv6_iclr_bangkok`, commit `b82173f`, `dirty: False`), the ICLR stack improved `8/10` clips over baseline (`Bangkok 22,279 -> 5,183 m`, `Antalya 412 -> 294 m`, `Los Angeles 18 -> 14 m` with start `299 -> 78 m`, `Townsville 6,506 -> 4,422 m`, `Ankara 23,729 -> 18,785 m`, while retaining `Lisbon 194 m`, `Lima 185 m`, and `Brisbane 5 m`, and regressing on `Riyadh 567 -> 1,013 m`). See `docs/POST_BLIND_MISS_RECOVERY_2026-12.md`.
- **Paper-submission cleanup & research radar:** Added `CITATION.cff`, updated `docs/RESEARCH_RADAR_2026-12.md` with the December 2026 ICLR 2027 OpenReview wave, updated `README.md` and `docs/PAPER_METRO_DENSE_V3.md` with portable links and verified benchmark commands, archived `docs/AUDIT-2026-07-02.md`, removed tracked `scratchpad_sweep/` and stale `docs/HANDOVER.md`, and pruned merged PR branches.
- **Upstream OSS contributions:** Merged fixes in `wangqww/BevSplat` (`#5`, `#6`), `plotly/dash` (`#4148`, `#4165`), and `RapidAI/RapidOCR` (`#784`, `#785`); submitted fixes in `pingswept/pysolar` (`#177`, `#178`, `#179`), `RapidAI/RapidOCR` (`#802`), `ByteDance-Seed/Depth-Anything-3` (`#287`), `geopandas/contextily` (`#291`, `#292`), and `ucam-eo/geotessera` (`#471`, `#472`).

### Metro-Dense v4 (`65/66 = 98.5 % <= 200 m`, `20/20` on `test7`), LoopMap Trajectory Backend, & Pre-Registered `test8` (December 2026)

- **Metro-Dense v4 (`75521f0`, frozen `monocular_osm` tree `e73bed934d8693b2dc15704c264c58386d277aa3`):**
  - Added `monocular_osm/clip_trajectory.py` (shared disk-cached top-down ego trajectory module supporting `MONO_OSM_TRAJ_BACKEND=orb|loopmap|auto` with `facebookresearch/loopmap` VGGT-Omega integration) and benchmarked LoopMap vs ORB VO head-to-head on 9 real clips (LoopMap reduces RMS `-22.5 %` to `-44.3 %` on long daytime highways; ORB VO remains `-39.5 %` to `-78.5 %` better in dark night drives, tunnels, forest canopy, and campsites, so `orb` remains the default).
  - Added dashboard/hood-stripped square road crops & anti-dwell Semi-Markov un-camping (`Hyderabad 550.1 -> 94.2 m`), moving-frame interpolation & burst-centered tight clue refinement (`Madrid 18,937 -> 80.4 m`, `Milan 18,403 -> 95.6 m`), exact OSM motorway-crossing sign-spine alignment (`Dallas 11,640 -> 137.9 m`), Unicode-safe HUD filtering + seed-scoped exact local OSM POI chain VO walk (`Fukuoka 3,888 -> 167.8 m`), forward title-order `via-VPR` OSRM alignment (`Istanbul 533.5 -> 165.8 m`, `Christchurch 765.0 -> 186.5 m`), locked-carriageway head/tail extrapolation (`San Antonio 232.9 -> 22.7 m`), Panoramax coarse-grid recursion + KartaView outage circuit-breaker, and cache-first Photon-to-Nominatim/Overpass outage fallback.
  - **Official clean-commit `mdv4_test7` archive (`2bb296c`, `dirty: False`, `0` degraded channels):** **20/20 (`100.0 %`, Wilson 95 % `83.9–100.0 %`) `<= 200 m`** (`15/20 <= 100 m`, `12/20 <= 50 m`, `10/20 <= 25 m`, median **`34.5 m`**, max `186.5 m`; `+8 / -0` vs `mdv3_test7` `p = 0.00391`; `+18 / -0` vs `ord_test7` `p = 3.81e-6`).
  - **Full 66-clip worldwide check (`test1`–`test7`):** **65/66 (`98.5 %`, Wilson 95 % `91.9–99.7 %`) `<= 200 m`** (`100.0 %` of all `65/65` observable clips, **`0` regressions**, median **`28.9 m`**, `+50 / -0` vs ordinary `p = 8.88e-16`; sole miss remains `overlay_lc2YfKXCUv8` Bangkok external 0-ref/0-sign ceiling). See `docs/metro_dense_v4_all66_2026-12.md`.
- **Pre-registered blind `test8` holdout (`2bb296c`, `benchmarks/test8_screen`):** Pre-registered 94 unseen candidate cities across 6 global regions (`0 %` overlap with all 71 manifest cities, `selection_sha256: ab208e7b24e2...`) against frozen tree `e73bed934d86`; YouTube screening halted cleanly on an anti-bot/sign-in gate without bypass and awaits sanctioned video access.

### Pre-registered 20-city blind holdout (`test7`), 66-clip ablations & baselines, and manuscript (December 2026)

- **Pre-registered unseen-city blind holdout (`test7_blind_holdout_2026_12`, commits `225ecd0` / `0f9f240959`, frozen `monocular_osm` tree `18303e0cfe84f15ef89f8ffb195c98143e07eb88`):**
  - Screened 90 unseen cities interleaved round-robin across 6 global regions (`benchmarks/test7_screen/selection_preregistration.json`, `sha256: ea344c9c...`) and registered all **20 QC-passing GPS-overlay videos across 20 distinct unseen cities** (`Madrid`, `Milan`, `Helsinki`, `Barcelona`, `Rome`, `Austin`, `Dallas`, `Boston`, `Las Vegas`, `San Antonio`, `Nagoya`, `Fukuoka`, `Hyderabad`, `Johor Bahru`, `São Paulo`, `Curitiba`, `Abu Dhabi`, `Istanbul`, `Auckland`, `Christchurch`) into `benchmarks/manifest.json` before any localization.
  - Across all 20 blind unseen cities (`dirty: False`, `40/40` runs `rc=0`), frozen **Metro-Dense v3** achieved **12/20 (`60.0 %`, Wilson 95 % `38.7–78.1 %`) `<= 200 m`**, **10/20 (`50.0 %`) `<= 25 m`**, **16/20 (`80.0 %`) `<= 1,000 m`**, and **`34.5 m` median symmetric error** vs **2/20 (`10.0 %`, `3,766.2 m` median)** for the paired ordinary baseline (`+10` gains / `0` losses, exact one-sided McNemar `p = 0.000977`; `17` better / `1` worse / `2` ties at the 10 % band, sign test `p = 0.000072`), including autonomous recovery from Nominatim's `2,475 km` Pará geocode blunder on `São Paulo` (`11.0 m` error) and `56 km` out-of-city recovery on `Boston` (`13.4 m`). Pre-registered selective confidence `tau = 0.162` achieved **`AUROC = 1.000`** (`16/16` confident clips `<= 765 m`, `4/4` abstained clips `> 3.8 km`). See `docs/heldout_test7_2026-12.md`.
- **Pooled 66-clip worldwide benchmark, leave-one-out module ablations & external baselines (`docs/metro_dense_v3_all66_2026-12.md`, `docs/ablation_mdv3_all66_2026-12.md`, `docs/baselines_comparison_all66_2026-12.md`):**
  - Across all **66 held-out clips in 57 cities worldwide (`test1`–`test7`)**, Metro-Dense v3 reaches **57/66 (`86.4 %`, Wilson 95 % `76.1–92.7 %`) `<= 200 m`**, **50/66 (`75.8 %`) `<= 100 m`**, **43/66 (`65.2 %`) `<= 50 m`**, **31/66 (`47.0 %`) `<= 25 m`**, **61/66 (`92.4 %`) `<= 1 km`**, and **`27.8 m` median error** vs **14/65 (`21.5 %`, `1,954.4 m` median)** ordinary (`+42 / -0`, McNemar `p = 2.27e-13`).
  - Added reproducible leave-one-out module ablation and external literature baseline suite (`scripts/ablate_and_baselines_mdv3.py`), confirming strictly positive gains (`+1` to `+19` clips) and **0 losses (`-0`)** across all 10 module ablations, and prepared publication draft `docs/PAPER_METRO_DENSE_V3.md`.

### Metro-Dense v3: 45/46 (`97.8 %`) worldwide `<= 200 m` localization (December 2026)

- **Metro-Dense v3 across all 46 `test1`–`test6` clips (`metro_dense_v3_all46_2026_11`, clean commit `35fb6a3f6d`):**
  - **Hierarchical spatial subsampling & multi-provider resilience (`kartaview_vpr.py`, `net.py`, `osm_data.py`, `poi_clues.py`):** Coarse-first spatial pyramid subsampling (`500 m -> 25 m`), live KartaView v2 API fallback with DNS-outage empty-cache protection, 4-view sky/hood-stripped `"horizon"` query mode, IPv4 `AF_INET` host pinning across Overpass mirrors, and official OSM API v0.6 tiled road-graph fallback.
  - **Multi-hypothesis Pass-2 & VO/OSM fusion (`metro_vpr.py`, `location_prior.py`, `stages/prior.py`, `sun_heading.py`):** Adaptive dark/glare horizon similarity blending, Semi-Markov keyframe DAG and 5-frame Rank-#1 sub-segment burst hypotheses, suburb-scoped and Photon highway-prefix OCR seeds (`dedup_m=8.0`), timestamped co-occurring street+POI intersection anchoring (`Albuquerque` `16,108 -> 68.5 m`), night highway sign-pair OSRM spine + 2-stage VO Procrustes alignment (`Melbourne` `828.0 -> 88.2 m`), start-pinned partial-coverage OSM+VO walk completion (`Bengaluru` `11,896 -> 127.0 m`), segment-level VO-Procrustes named-endpoint bridging (`Glasgow` `422.9 -> 174.5 m`), and deep noise-canyon / displaced-frame boundary clamping (`Mexico City` `382.0 -> 30.1 m`, `Santiago hjkt-LEF4UU` `11,305 -> 113.0 m`).
  - **Official 46-clip leak-free result (`dirty=False`, `provenance consistent: yes` on all 6 splits):** **45/46 (`97.8 %`, Wilson 95 % `88.7–99.6 %`) `<= 200 m`** (`39/46 = 84.8 % <= 100 m`, `32/46 = 69.6 % <= 50 m`, `21/46 = 45.7 % <= 25 m`, median **`27.8 m`** vs `45.8 m` MDv2 and `1,345.9 m` ordinary; **0 losses**; `+11` gains vs MDv2 `McNemar p = 0.000488`, `+32` gains vs ordinary `McNemar p = 2.33e-10`; `test` `7/7`, `test2` `7/7`, `test3` `10/10`, `test4` `6/6`, `test5` `8/8`, `test6` `7/8`). Only `overlay_lc2YfKXCUv8` (`Bangkok`, 0 street-view images within 1.5 km across all 3 providers + 0 legible signs in 4x motion-blurred residential alley) remains beyond the external observability ceiling. See `docs/metro_dense_v3_all46_2026-11.md`.

### Held-out worldwide `test6` certification & Metro-Dense v2 all-38 evaluation (November 2026)

- **Metro-Dense v2 across all 38 `test1`–`test5` clips (`metro_dense_v2_all38_dev_2026_11`, commit `31a6f57` / `aec5008`):**
  - Added low-cosine (`< 0.155`) corroborated-seed corridor recovery for night drives (`Melbourne` `49,603 -> 828 m`), span-adaptive corridor disc scaling (up to 8 discs on `> 7.5 km` highway drives), and open Panoramax/KartaView augmentation.
  - Across all 38 clips (`37` paired): **31/38 (`81.6 %`, Wilson 95 % `66.6–90.8 %`) `<= 200 m`** (all 31 `<= 99.1 m`; `34/38 = 89.5 % <= 500 m`; `36/38 = 94.7 % <= 900 m`; median **`41.2 m`** vs `260.3 m` `dense_24k` and `511.3 m` `ordinary`; **0 losses**; `+12` paired gains vs `dense_24k`, `McNemar p = 0.000244`; `+18` paired gains vs `ordinary`, `McNemar p = 4.0e-6`; `test` `7/7 = 100 %`, `test3` `10/10 = 100 %`). See `docs/metro_dense_v2_all38_2026-11.md`.
- **Blind held-out worldwide `test6` evaluation (`test6_worldwide_2026_11`, commit `29273ac`, tree `75f8e90c`):**
  - Screened 24 global cities across 6 continents and froze all `8` QC-passed clips across `7` countries and `4` continents (`Kuala Lumpur`, `Bangkok`, `Bengaluru`, `Santiago` ×2, `Mexico City / CDMX`, `Toronto`, `Athens`) before any localization (`benchmarks/test6_screen/selection_outcome.json`).
  - Both pre-registered hypotheses hold (`W1` zero losses across 200 m; `W2` **3/8 = 37.5 %** `<= 200 m` in `metro_dense` vs **0/8 = 0.0 %** in `ordinary`, with `4/8 = 50.0 % <= 500 m` and median halved `10,532.8 -> 5,184.1 m`): `Kuala Lumpur` `3,959 -> 15.5 m`, `Athens` `18,272 -> 16.2 m`, `Santiago` `1,954 -> 150.1 m`, and `Mexico City` `GT->pred 127.1 -> 35.5 m`.
  - Pooled across all `46` benchmark clips (`test1`–`test6`): **34/46 (`73.9 %`, Wilson 95 % `59.7–84.4 %`) `<= 200 m`** (`38/46 = 82.6 % <= 500 m`) vs **12/45 (`26.7 %`)** in the ordinary baseline (`+22` net gains, `0` losses, `McNemar p = 2.38e-7`). See `docs/heldout_test6_2026-11.md`.
- **Packaging, diagnostics & upstream OSS fixes:**
  - Updated `pyproject.toml` and `requirements.txt` to `yt-dlp[default]>=2026.10.26` (installing `yt-dlp-ejs` automatically so YouTube EJS-protected streams do not fail with false unavailability), added `yt_dlp_ejs` checking to `monocular_osm/doctor.py`, gated `metro_vpr.py` open-provider Pass-1 replacement on `>= +0.005` similarity gain when Mapillary is already dense, migrated `scripts/probe_city_coverage.py` to `shapely.transform`, and closed Windows file-handle `ResourceWarning`s.

### Unified metro-dense VPR, worldwide Unicode/exonym support & Stage 0 city inference (November 2026)

- **Opt-in unified metro-dense VPR (`--vpr-metro-dense`, commit `d9daa83`):**
  - Searches a full 20 km metropolitan Pass-1 disc (`--vpr-metro-radius`,
    `--vpr-metro-cap 24000`) with C-vectorized 25 m micro-cell deduplication
    (`--vpr-spatial-dedup-m`) so single-traverse suburban streets receive the
    same per-road-km density as multi-traverse downtown corridors, shared across
    clips in `_metro_shared`.
  - Pools uploader-named suburbs (up to 60 km out) and frame seeds
    **additively** into Pass 1 instead of clamping the search to 3 km, decodes
    arbitrary pool sizes (`24k–60k+`) via tiled exact GPU/CPU Viterbi
    (`kartaview_vpr._viterbi_decode_torch`), refines with up to 4 overlapping
    2.5 km Corridor Pass-2 discs (8 m deduplication) unioned with local Pass-1
    references, and automatically augments thin Mapillary regions with open
    Panoramax and KartaView imagery (`--vpr-auto-fallback-sources`).
- **Worldwide script & exonym fairness fixes (`d9daa83`):**
  - Preserves Cyrillic, CJK, Hangul, Arabic, Greek, Hebrew, Devanagari, Thai,
    and Extended-Latin ligatures (`Łódź`, `København`) across
    `osm_gazetteer.py`, `text_anchor.py`, `location_prior.py`, and
    `city_inference.py`, and indexes multilingual OSM name tags (`name:en`,
    `int_name`, `alt_name`).
  - Fixes Nominatim small-polygon extent sizing (`Glasgow` `<4 km` inner-ward
    rank-1 polygon) and expands `benchmark.py:city_fairness_problem` with 50+
    bidirectional exonym/endonym/script groups (`Bucharest` / `Bucuresti`,
    `Belgrade` / `Београд`, `Tokyo` / `東京`, `Seoul` / `서울`, `Cologne` / `Köln`).
- **Stage 0 planet-scale city inference (`--infer-city-from-video`):** optional
  city-free front-end (`monocular_osm/global_geoloc.py`) combining multilingual
  title parsing, StreetCLIP/CLIP zero-shot scoring over 115+ world metros across
  all 6 inhabited continents, and optional Gemma 4 VLM voting.
- **In-sample check (`metro_dense_dev_2026_11`, 14 clips across `test5` + `test4`):**
  both decision hypotheses hold (`0` losses, `+5` paired gains + `+1` unlocked
  exonym gain vs `dense_24k`, paired exact McNemar `p = 0.031`):
  - Within 200 m (13 paired): **1/13** ordinary → **4/13** `dense_24k` → **9/13**
    `metro_dense` (**10/14 = 71.4 %** across all 14 clips, all 10 `<= 56.5 m`;
    median `1,346 m` → `678 m` → **`49.8 m`**; Glasgow `11,085 -> 422.9 m`).
  - Gains across 200 m: Portland `3cT07o9aXyQ` (`9,750 -> 25.6 m`), Portland
    `zsqxTSNLw5A` (`10,501 -> 18.3 m`), Belgrade (`678 -> 32.4 m`), Kansas City
    (`393 -> 56.5 m`), Bucharest `tK7bHJXAJX8` (`351 -> 49.8 m`), plus unlocked
    Bucharest `yd5g7jsWiEM` (`10.5 m`); Calgary tightened `171 -> 14.7 m`.
  - Stays opt-in pending held-out certification on the 6-continent protocol
    scaffolded in `benchmarks/test6_screen/`. See `docs/metro_dense_dev_2026-11.md`.

### Held-out test5: dense pass 1 on new footage (November 2026)

- Eight new clips were selected under a 40-city rule registered before any
  search: Melbourne, Rotterdam, Glasgow, Houston, Calgary, Belgrade and two
  from Portland. The target was 10. The ordinary and dense (24,000-reference)
  pass 1 were then compared (rule `test5_2026_11`).
- Both registered hypotheses hold, on a single clip:
  - No loss across 200 m.
  - Within 200 m: dense 2/8 vs ordinary 1/8. The gain is Calgary, 6,881 to
    171 m.
  - 1 better, 1 worse, 6 tied (sign test p = 0.75). Wilson 95 % intervals:
    dense 7-59 %, ordinary 2-47 %.
- The goal "all within 200 m" is not met on new footage (2/8).
- Wrong-area misses (Houston, Portland, Glasgow) remain. The default is
  unchanged.
- The screen needed five recorded operational amendments for YouTube stream
  access. They are in `benchmarks/test5_screen/`.
- See `docs/heldout_test5_2026-11.md`.

### Dense city-wide pass 1: development check (November 2026)

- New opt-in `--vpr-pass1-cap N` (`4a671a9`, `b66b9ee`) sets the number of
  references in the tokened city-wide pass 1 (default 1,200).
  - Above 6,000 references, descriptors are streamed and no pixel store is
    kept.
  - The exact Viterbi decode then runs in torch on a CUDA GPU. Before, it
    fell back to argmax.
  - Default paths are unchanged.
- Checked in-sample on the 29 runnable test-split clips at 24,000
  references, paired with the default (rule `dense_pass1_dev_2026_11`).
  Both decision hypotheses hold:
  - No clip lost across 200 m.
  - Five gained across 200 m: Sofia 945 to 27 m, Trondheim 207 to 22 m,
    Warsaw 335 to 15 m, Katowice 2,687 to 89 m, Zagreb 272 to 12 m.
  - Within 200 m: 11/29 to 16/29. 16 better, 3 worse, 10 tied (sign test
    p = 0.002). Median 325 to 144 m.
- It is now a candidate for a fresh held-out test (new data needed). It
  stays opt-in.
- See `docs/dense_pass1_dev_2026-11.md`; paired scoring with
  `scripts/compare_paired_arms.py`.

### Coarse-to-fine frontier extension: development check (November 2026)

- Opt-in `--vpr-c2f-extend` (`8581acd`) follows a drive past the 2 km pass-2
  disc. It was checked in-sample on the 19 used clips where its gate fires
  (rule `c2f_extension_dev_2026_11`), paired against each run's own ordinary
  track.
- Both decision hypotheses fail: one clip crosses 200 m the wrong way
  (Budapest 157 to 222 m) and only one crosses the right way (Düsseldorf
  260 to 154 m). The count within 200 m stays 10/19.
- 8 clips better, 3 worse, 8 tied (sign test p = 0.11). It helps when the
  pass-1 area is right (Bern 168 to 20 m), but not on the far misses.
- It stays opt-in and off by default, and is not a held-out candidate.
- See `docs/c2f_extension_dev_2026-11.md`.
- Two pass-1 reference diagnostics (`docs/reference_inputs_2026-11.md`) found
  neither lead strong enough to pre-register:
  - Coverage: misses have only 6-31 % of their route within 50 m of a served
    reference, against 61-62 % for clips that localize. Spreading the 1,200
    references evenly helps some routes and hurts others.
  - Panoramas: they are 87 % of references only in Detroit, and 1-17 %
    elsewhere.
  - Scripts: `scripts/ref_route_coverage.py` and
    `scripts/pass1_camera_types.py`.

### Held-out test4: assisted v4 (November 2026)

- Frozen assisted v4 (`409a959`, 14,400 s CPU, rule `test4_2026_11`) on the
  six test4 clips (five new cities): **1/6** within 200 m (Trondheim
  187.5 m; median 728 m), against 14/15 in-sample (Wilson 3-56 % vs
  70-99 %).
  - It kept the baseline track on all six, so V2 (no harm) holds trivially.
  - It beats the city centre on 4/6 (V3 holds; sign test p = 0.34).
  - The goal "all within 200 m" is not met on test4.
- None of the expanded candidates the policy declined would have crossed
  200 m (post hoc).
- The pooled held-out retrieval-track share is now 13/30 (Wilson 27-61 %).
- `scripts/score_heldout_assisted.py` scores such a run against its rule. It
  checks digests and adds the coverage taxonomy.
- See `docs/heldout_test4_2026-11.md`.

### Metro-ring search and the third held-out set (November 2026)

- `--vpr-metro-ring` (opt-in, off by default): when the retrieval track's
  confidence is below 0.162 it searches a 20 km disc around the city geocode,
  minus the disc already searched, in 4 km cells, and records the ordinary
  track (`metro_ring_retrieval.baseline_track`).
  `scripts/metro_ring_paired.py` scores both answers from one run.
- Held-out `test3` (ten clips, nine new cities; `benchmarks/test3_screen/`,
  rule `test3_2026_11`): the ring and the ordinary track are both within
  200 m on 5/10 (city centre 0/10).
  - The ring improves one clip and worsens two (T1 and T3 fail, T2 holds).
  - It costs about 3 CPU hours per clip where it runs.
  - It is not adopted. See `docs/heldout_test3_2026-11.md`.
- Development check (`metro_ring_dev_2026_11`, in-sample, all 29 used
  clips): ring 20/29 within 200 m against 16/29, no losses, four gains
  (M1 and M2 hold). It no longer gates anything; the ring stays opt-in.
- CI: install open3d's system libraries on Linux; skip torch-only tests when
  torch is absent; make the escape-path test OS-independent.

### Assisted policy: complete result, budget and CPU threads (November 2026)

- The complete fifteen-clip assisted v3 run (`a8add7a`) is scored with its
  reviewed comparison adapter (`5bdae79`): 12/15 dev clips within 200 m,
  median 62 m; all three failures had an `expanded` stage cut off by the
  7,200 s CPU budget. At 14,400 s Atlanta `kxEDNj5L_yQ` goes from 6,024 to
  33 m (13/15, in-sample). See `docs/assisted_fleet_2026-11.md`.
- The complete fifteen-clip assisted v4 run (`409a959`, 16 threads, 14,400 s)
  is within 200 m on 14/15 dev clips (median 43 m; in-sample): the shop-sign
  site check fixes Atlanta `y66ZkRpUh4k` (6,590 to 43 m), and Detroit
  `g5lnpYCk1Ec` still fails (1,387 m). The strict artifact audit passes every
  clip's evidence. See `docs/assisted_fleet_2026-11.md`.
- `--assisted-cpu-threads N` (default 4, as every assisted result so far):
  the torch/BLAS threads of each assisted visual child. MegaLoc descriptors
  are unchanged by it (max abs difference 8.7e-7, identical top-5 neighbours
  on 48 real references) and it is faster: 0.75 s/image at 4 threads, 0.42
  at 16 on a 20-core CPU. The audit now checks the recorded value (4 for runs
  that predate the option) instead of a fixed 4.
- A second held-out split, `test2` (seven clips, six new cities, chosen by a
  fixed YouTube screen recorded in `benchmarks/test2_screen/`), and the
  pre-registered comparison `test2_2026_11`. Assisted v3 (`a8add7a`, 14,400 s)
  is within 200 m on 2/7 test2 clips (dev 13/15). The frozen track
  (`ccd0bbe`) is also 2/7: the policy returned the track's answer on six
  clips and improved Paris from 24,364 to 832 m (H1-H3 hold; no gain within
  200 m). See `docs/heldout_test2_2026-11.md`.
- `scripts/failure_taxonomy.py` and `docs/failure_taxonomy_2026-11.md`: how
  much of each ground-truth route lay inside the discs the track searched,
  over the 29 scored dev/test1/test2 clips. Every clip with at least 75 % of
  its route inside the 2 km fine disc is within 200 m (14/14); six of the
  seven held-out misses are coverage misses (route outside the 8 km pass-1
  disc, or longer than the fine disc), while four of six dev misses are
  appearance misses inside the disc. Diagnostic only; no method changed.
- Audit fix: descriptor receipts in the metadata-union research bundle are
  compared with the declared `kartaview_vpr.py` hash under POSIX and Windows
  path keys alike. Before, Windows runs with receipts failed the check, and runs
  without receipts passed it without comparing anything.

### Experimental all-branch POI component

- Added opt-in `--answer poi` / `--poi-only`, using full-window native video
  VO, 24 stamp-filtered OCR samples, a named-city retail inventory and every
  literal-clue branch. Equal default neighborhoods are 1 km / 500 references,
  with 80 shared query descriptors and fixed raw appearance/distance/bearing.
- The selected POI route requires complete regional retrieval. Missing clues,
  failed regions and exceeded budgets remain unanswered; ordinary VPR/matcher
  outputs are not substituted. Default pipeline behavior is unchanged.
- Dedicated whole-city map inputs and existing regional cache families retain
  source/override provenance. Video/VO/OCR/inventory/map identities, all plans,
  reference IDs and score matrices freeze before separate scoring. Native
  bbox/time guards reject incompatible external or resized inputs.
- POI OCR injects cached PP-OCRv6 small assets explicitly, disables downloads
  and accelerators, and verifies actual CPU providers, ORT thread bounds 2/1
  and recognition/classification batches of four. Warm caches retain verified
  runtime identities; regional retrieval scopes Torch operator threads to four.
  The fixed road grid matches 12.5 m per-segment endpoint-inclusive sampling.
- Normal CLI source `b48a217` completed KITTI 0009 with fresh native OCR/VO,
  an automatic whole-city map and verified copies of the five live-pilot pools.
  An independent input audit preceded offline scoring: 13.32 m symmetric route
  error, 41.07 m start error against the registered 12 waypoints, in 140.33 s.
  Conservative process-tree native peaks sum to 2.551 GB resident /3.743 GB
  private commit. Reference embeddings were cached; this is one development
  clip, with no 15-clip or held-out accuracy claim.

### Independent video-only road-graph filter

- Added opt-in `--answer filter` / `--graph-filter-only`: selects the filter
  route in the console, maps, checkpoint and benchmark while skipping
  retrieval and shape matching. Existing default behavior is retained.
- The profile uses an independent whole-city map, generic 70° intrinsics,
  actual video PTS, road-plane height 1.5 m, 600,000 particles, seed 0,
  two VO workers, approximately 10 Hz sampling and 256 MiB genealogy by
  default. Explicit stride, particle count and other filter knobs are recorded.
- `--graph-filter-map-path` accepts a trusted whole-city database. Provenance
  records its configured/actual path, city/query, scope, cache source and SHA;
  input and override audits remain strict. Hashes bind the file, not its
  acquisition history. Predictions and source bytes freeze before scoring.
- Strict MP4-derived KITTI 0033 filtering localized all five PF seeds on
  one fixed VO estimate: symmetric smoothed-route error 5.02 ± 0.24 m,
  with whole-run online error still 4.36 ± 0.63 km. The normal CLI computed
  fresh VO and reproduced seed 0 bit-for-bit, with 4.83 m selected-route
  error and peak private commit 1,432 MB. Historical calibrated-camera /
  OXTS-time research is labeled separately; fleet accuracy remains unproven.

### Retrieval output and benchmark reliability

- Saved benchmark repeat scores retain full floating-point precision for
  threshold and median decisions. The goal audit rejects a saved error that
  contradicts its threshold flag, including a rounded 200.004 m false pass.
  Display tables keep their existing rounding.
- Assisted baseline and expanded children persist each returned retrieval
  call before starting the next one. Atomic array/metadata publication and
  verified array reuse preserve completed calls if a later call times out.
  Incomplete pairs remain diagnostics; child completion and selection rules
  retain their existing requirements.
- The selected `result.answer` now drives the console position, map links and
  `answer.png`; the fitted `position` stays available as a diagnostic.
- Retrieval tracks are checkpointed atomically before geometry. The new
  `--retrieval-only` path skips VO/Overpass when a track exists, and full runs
  retain it if a later geometry stage fails.
- Decoded frames use a bounded resident cache and lossless temporary storage;
  optional resizing preserves aspect ratio. VO cache validation now includes
  source identity, exact extraction settings, sampled pixels and timestamps.
- Warm Mapillary metadata retains listing losses and a reference snapshot
  fingerprint; legacy listing completeness is explicitly unknown.
- Benchmark comparisons count failed predictions as losses, preserve planned
  but interrupted/missing repeats, and check configuration/environment/model
  consistency. Explicit ablation comparisons use `--allow-config-changes`.
- Added `osm-localize-doctor`, recommended/VPR dependency profiles, a tested
  Windows/Python 3.12 CPU environment lock and fresh-install CI. Python 3.12 is
  now the declared minimum, matching the NumPy requirement.
- Added experimental dense multi-region retrieval and query preprocessing
  variants (`crops`, `aspect`), both opt-in pending measurement. The strict
  `scripts/check_dev_goal.py` audit requires all 15 registered available dev
  clips to meet the 200 m symmetric route-error target; it does not declare
  success from missing, failed, leaked or stale results.
- Added an opt-in municipal retrieval hierarchy (`--vpr-city-cover`): all
  cells get a coarse search, supported cells get a denser search, and the
  baseline remains a candidate. Plans record their boundary fingerprint and
  refuse coverage beyond the 64-cell limit. Accuracy is not yet benchmarked.
- Regional searches share query descriptors within the stage. Road-plane
  grayscale conversion and static-overlay estimation now use bounded storage.

### Reproducible, leak-free evaluation

Every published number should be traceable to a commit, a configuration and a
map snapshot, and comparable against a trivial baseline. A review found that
the 0.1.x GPS-free headline was none of these (one row had no committed source;
rows came from at least two code states; repeated runs of one clip differed by
hundreds of metres), and that guessing the **centre of the named city** beat
the pipeline on 5 of 8 clips. This release builds the machinery to measure
honestly; the re-measured results are in the README.

- **Provenance in every `result.json`**: git commit / branch / dirty flag,
  package and library versions, full config, argv, CUDA availability, VO
  algorithm version, the OSM graph's cache path / creation date / size, which
  retrieval backbone (pinned hub commit) and reference source were *actually*
  used, and whether `MLY_TOKEN` was set — never its value.
- **VO cache versioning.** Cache keys carry `VO_ALGO_VERSION`; trajectories
  written by older code (before the plane-handedness and burned-in-graphics
  fixes) are reported stale and never loaded. The flat-layout fallback that
  could hand one clip *another clip's* trajectory is gone, and the two
  May-2026 Ulm caches that were committed to `data/` are removed.
- **`benchmarks/manifest.json` + `scripts/benchmark.py`**: the committed
  benchmark definition (clips, user-level city strings, analysis windows, GT
  provenance, dev/test split) and a runner that passes the pipeline *only*
  video, city and window — ground truth is applied offline, so leakage is
  impossible by construction (every command is audited before launch, and
  every result's recorded argv/config is re-audited at aggregation, including
  whether the search disc came from the video rather than from GT).
  Repeated runs, a cold-cache option, bootstrap confidence intervals over
  clips, per-clip median/IQR, provenance consistency checks.
- **`monocular_osm/metrics.py`**: two-directional route metrics (start, end,
  GT→prediction, prediction→GT, symmetric mean, Hausdorff, Fréchet) and
  success rates at 25/50/100/250/500/1000 m. The legacy mean route error was
  one-directional, so a prediction that follows the route and then wanders 3 km
  away scored 0.
- **`monocular_osm/baselines.py`**: city centroid, retrieval-prior-only,
  matcher-only, pinned-only and best-of-shortlist oracle — the rows every
  result is compared against.
- **`scripts/ablate.py`**: re-scores channel ablations, the removed shape
  double-count, and leave-one-clip-out conditional-logit fusion offline from
  each run's `fusion_features.json`.
- **`scripts/diagnose_pool_recall.py`** (plus a `walk_observer` hook on the
  matcher): is the true route even in the candidate pool, per stage and walk
  budget?
- **`scripts/golden_pipeline.py`**: behaviour-preservation check for
  refactoring (full default run from warm caches, normalised diff).
- `scripts/fetch_kitti_raw.py`: fetches only the camera frames, OXTS and
  calibration out of KITTI's multi-GB archives with HTTP range requests.

### Measured: benchmark run `v2`, core fleet

Default configuration, `MLY_TOKEN` set (Mapillary + MegaLoc), three reps per
clip with cold retrieval caches, package code `18e65ae`, all 18 reps healthy.
Symmetric mean route error, median over reps:

| Clip | Pipeline | Centre of named city | Retrieval prior alone | Matcher alone |
|---|---|---|---|---|
| Ulm 4K, 0-300 s | 27 m | 445 m | 101 m | 1,219 m |
| London | 83 m | 1,501 m | 191 m | 719 m |
| Berlin, 0-420 s | 3,356 m | 909 m | 3,495 m | 4,058 m |
| KITTI 0009 | 5,346 m | 2,563 m | 5,533 m | 5,830 m |
| KITTI 0033 | 7,094 m | 6,709 m | 7,099 m | 6,921 m |
| Ulm #2 | 7,662 m | 350 m | 7,986 m | 8,406 m |

The pipeline beats the centre of the named city on 2 of 6 clips (sign test
p = 0.69), the retrieval prior alone on 6 of 6 (p = 0.03; by as little as 5 m
where both fail) and the matcher alone on 5 of 6. Repetitions agree to within
150 m (IQR). On the four failing clips
even the best candidate in the matcher's pool, chosen with ground truth, is
2.8–8.2 km off (`scripts/ablate.py`): the failures happen before matching.
comma2k19, Málaga and Boreas were not run (not on the benchmark machine).
Reproduce with `scripts/benchmark.py run --run-name v2 --fleet core --repeats 3
--cold-vpr`, then `aggregate --run-name v2 --offline` and
`scripts/ablate.py --run-name v2`.

### Selective prediction, pre-registered

- **`benchmarks/preregistered_rules.json`** (commit `1841961`) fixes one rule
  before its test data existed: answer with the pipeline only when its
  retrieval confidence (coarse-to-fine pass-2 similarity) is ≥ τ = 0.162,
  otherwise answer the centre of the named city. τ is the midpoint between the
  best losing (0.130) and worst winning (0.194) core rep; on those clips it
  separates perfectly, which is a fit, not evidence. The overlay fleet, which
  played no part in choosing τ, is the test; the hypotheses, the code version
  and the one test value seen beforehand are recorded in the file.
- `scripts/benchmark.py aggregate` scores the rule as `pipeline_selective`
  (read, never fitted), reports coverage and each rep's decision, runs the
  registered H3 test (one-sided Fisher exact) and labels the clips τ was fitted
  on as in-sample. `baselines.retrieval_confidence()` / `pipeline_selective()`.
- **Held-out result: the rule did not transfer.** On the nine overlay clips
  H1 is not supported (selective vs pipeline 4 better / 4 worse / 1 tie), H2
  holds only trivially (it answered on one clip, Atlanta 37 m) and H3 points
  the right way without significance (1/1 vs 4/10 reps beat the centre, Fisher
  p = 0.45). Held-out confidences ran lower (0.117-0.181), so the rule answered
  on 1 of 11 reps. Exploratory: the two clips the pipeline got right had the two
  highest confidences, so the signal ranks but its calibration shifted between
  domains. τ is not re-fitted. Overlay reps: package `4fda123`, CPU retrieval.

### Experiments, October 2026 (`docs/experiments_2026-10.md`)

- **Run v3 (core clips, after the seed fixes):** better than v2 on 5 of 6
  clips, worse on none (`benchmark.py compare`; sign test p = 0.06): Ulm #2
  7,662 -> 142 m, Berlin 3,356 -> 789 m, London 83 -> 18 m; median of clip
  medians 466 m (v2 4,351 m, centre guess 1,205 m). In-sample for the seed
  rule. v3's overlay half exposed a licence-plate seed bug (German district
  codes matched on US footage, sending four clips to Germany), fixed in
  `514b420`; the overlay fleet is re-run as v4.
- **Particle filter on dashcam footage, pre-registered (`graph_filter_dashcam`):
  negative.** With road-plane speed on all 13 dashcam clips it localizes none
  (G1) and beats the pipeline on 4, loses on 9 (G2, p = 0.27). The speed
  profile is informative (corr 0.56-0.92 on 8 clips) but reads 2-30x short on
  dashcams (pitched-up cameras, burned-in stamps in the road band), and the VO
  keeps only 41-87 % of its poses. `scripts/eval_graph_filter_dashcam.py`.
  Post hoc, `plane_speed(horizon="foe", mask_static=True)` (road band below
  the VO's own horizon, burned-in stamps masked; off by default) fixes the scale
  on pitched-up cameras (Ulm 4K 0.50 -> 0.92, London 0.20 -> 0.73) but not
  overall: still no clip localized.
- **Run v4 (overlay clips, all fixes): no improvement held-out.** Better than
  v2 on 2 clips (both Chicago: 3,934 -> 41 m, 8,660 -> 254 m), worse on 6,
  unchanged on 1 (sign test p = 0.29); median of clip medians 6,748 m vs
  4,316 m; beats the centre guess 5/9 in both. The largest loss (Atlanta
  `y66ZkRpUh4k`, 37 m -> 6.7 km) is the business filter rejecting chain-store
  signs read in the video, weak but real evidence for scene text; not re-tuned
  on the test clips. The plate fix works (all four German districts ignored).

- **Where the failures come from.** On the exact v2 reference sets: three of
  the four failing core clips searched a disc that did not contain the route
  (Ulm #2 and Berlin title seeds, KITTI 0033's scene-text seed); on KITTI 0009
  the 1,200 kept Mapillary images (of 425,171 in the disc) lie within 50 m of
  3 % of the route, though the full pool covers 92 %. A spatially stratified
  pick of the same size does not help (the cap is the constraint).
- **SAGE vs MegaLoc** (`scripts/compare_vpr_backbones.py`): on the two clips
  whose references cover the route, SAGE retrieves slightly more often per
  frame but its retrieval centre on Ulm 4K lands 1.85 km off (MegaLoc 60 m);
  no case for a swap.
- **SafeVPR, pre-registered** (`scripts/eval_safevpr.py`, rule
  `safevpr_frame_verification`): with 3-4 % correct frames no threshold can be
  certified at α = 0.10 (S1 untestable, S2 not supported), and its patch score
  ranks worse than the MegaLoc cosine (AUROC 0.77 vs 0.92 held-out; S3 not
  supported). Exploratory: the cosine ranking itself transfers across cities.
- **LingBot-Map** (`scripts/run_lingbot_map.py`; `eval_graph_filter.py`
  variants `vo_lingbot_rel`, `vo_lingbot_plane`, `vo_plane_lingbot_heading`):
  much better heading than the repo's VO on KITTI 0033 (3.2° vs 12.2° median
  error, 4.9 vs 14.1°/min drift) but no metric scale and no speed signal in its
  step lengths (corr 0.01). In the particle filter its own steps fail
  city-wide (0/5); road-plane speed with its heading stays on the right street
  longer (45 % vs 26 % of steps within 10 m city-wide) but localizes 4/5 seeds
  against 5/5 with the VO heading. Not adopted.

### Added

- **`--answer {track,fit,checked}` and `result["answer"]`**: the route the
  method answers with. `result["position"]` stays the trajectory fit;
  `result["vpr_prior"]["track"]` now keeps the retrieval track
  (`[t, lat, lon, sim]` per query frame). New benchmark rows: `vpr_track_only`
  (the track as a route, running median of 5), `track_checked` (the fit
  unless it lies over 250 m from the track) and `answer`.
- **`--vpr-seed-ring`** (off): pass 1 also searches a sparse ring out to a
  coarse seed's own radius. Not adopted by its pre-registered rule (v7: one
  dev clip better, one worse, none crosses to within 200 m).
- `scripts/pass1_coverage.py`: how much of each route a run's archived
  retrieval references cover, per pass.
- `monocular_osm/mvt.py`: point features of a Mapbox Vector Tile, on
  `protobuf` (see Fixed: Mapillary listing).
- Pre-registered rules `seed_ring`, `answer_selection` and
  `test_split_2026_10`, each with its recorded outcome.

- `monocular_osm/fusion.py`: the consensus rule and its weights as one explicit
  module; `--fusion-weights JSON` for ablations; each run writes
  `fusion_features.json` (every candidate's per-channel ranks, penalties and
  route). Two facts the README table hid are now stated and tested: with
  sliding windows off (the default) shape effectively weighs **2.0**, and the
  "aerial" channel re-scores the same trajectory/walk pair the shape fit scored.
- `result["channels"]`: ok / inactive / failed / disabled per channel, with the
  exception text on failure (18 channels used to fail into a `print()` only).
- `result["pinned_position"]`; position routes carry `route_t_sec` (video time
  per point) and keep up to 1000 points (was 50, ~250 m spacing on a 12 km
  clip); hypotheses carry their routes; `osm_around_source` records whether the
  search disc came from the user or the video title.
- CLI parity: `--walks-per-node`, `--scale-recovery-thresh-m`,
  `--scale-recovery-min-inliers`, `--scale-recovery-min-baseline-m`; a test fails
  if any `PipelineConfig` field has no CLI mapping.
- `monocular_osm/geo.py` (pyproj geodesy) and `monocular_osm/net.py`
  (tenacity-based bounded retries).
- `monocular_osm/data/kfz_codes.json`: 698 licence-plate district codes from
  Wikidata (was 311 hand-entered), refreshed by `scripts/update_kfz_codes.py`.
- `result["vpr_prior"]["track_sim_median"]`: the retrieval confidence of the
  final track, recorded on every run (Ulm #2 ran with none, because
  coarse-to-fine was skipped); `vpr_prior.backbone.device` records where the model ran.
- `scripts/benchmark.py run --cold-archive {metadata,full}`.
- **`monocular_osm/plane_speed.py`: metric speed for monocular VO** from the
  road-plane homography and an assumed camera height (RANSAC via
  scikit-image, tracking via OpenCV). Against KITTI OXTS the speed profile
  correlates 0.81-0.88 with the true step (ground flow: 0.44-0.60). With it
  the road-graph particle filter localizes KITTI 0033 on the whole Karlsruhe
  map in 5 of 5 seeds (final ~10 m; unit-step VO 0/5, 8.8 km) with no GPS and
  no retrieval — late in the drive, only if the assumed height is within
  ~20 % (1.2 m: 1/5), and not on drive 0009. `--graph-filter` now uses it by
  default (`--graph-filter-speed {plane,unit}`, `--camera-height-m`);
  `scripts/eval_graph_filter.py` gains `vo_plane`, `vo_plane_rel` and
  `--camera-height-m`. Details: `docs/graph_filter_kitti.md`.

### Changed

- **The answer is the retrieval track by default (`--answer track`).**
  Chosen by the pre-registered `answer_selection` rule on run v6 (15 dev
  clips): within 200 m on 9 clips against 6 for the trajectory fit and 8 for
  the fit checked against the track; median 135 m against 395 m. The fit
  turns a good track into a bad route on some clips (Berlin: 135 m track,
  695 m fit) and refines it on others (London: 22 m fit, 62 m track).

- **`result["matcher_position"]` is now the raw matcher pick.** On any run where
  the scale-locked OCR anchor pin succeeded it used to carry the pinned route
  under `source: "matcher"`, so every "matcher-only" number on sign-rich clips
  was really matcher + pin. The pinned route is `pinned_position`; headline
  selection is unchanged (anchor-primary > pinned > matcher).
- **OCR coarse seeds need two place names inside the named city.** One
  geocoded fragment anywhere within 60 km used to become an 800 m hard gate on
  both retrieval and the road graph; on KITTI 0009 rapidocr read `KA.GC` (a
  plate fragment), the run searched 20 km away and finished 18.3 km off. The
  same clip now finishes 5.3 km off.
- **Title seeds need two place names too.** On Ulm #2 the single title word
  "Napoleon" became an 800 m hard gate centred 8–9 km from the route; all three
  benchmark reps answered 7.7 km off, where the centre of the city is 350 m
  off. Chosen after seeing that clip, so it is a dev-set fix to be judged on
  held-out clips. Of the core fleet it changes only Ulm #2 (Berlin, London and
  Ulm 4K each matched five places).
- Retrieval runs on the CPU (same model) when the GPU has under 4 GB free:
  with another process holding the GPU the model died natively, with no Python
  traceback.
- `PipelineConfig.top_k` defaults to 10 (the CLI default every published run
  used; the Python API silently ran 5).
- Evaluator distances are exact (shapely), not a 10 m densified approximation.
- The position summary prints `Shape fit`, not `Confidence` (it grades fit
  quality, which is not correctness); the JSON keeps `confidence.level` and adds
  `basis: "shape_fit"`.
- A VLM-fallback prior gets district-level (1.5 km), not retrieval-level
  (150 m), trust.
- Library reuse: `skimage.measure.ransac` for the anchor similarity fit (94.7%
  identical on 3000 synthetic cases; where it differs the scale error is lower:
  median 10.3% vs 12.2%); pyproj for all geodesy (distances shift 0.1–0.5%;
  `enu_to_latlon` was up to 0.54 m off at 1.8 km); rapidfuzz for name matching;
  exact shapely anchor distances; a cKDTree radius query for anchor seeding;
  osmnx's own Nominatim throttling instead of an extra sleep.
- `rapidfuzz` and `tenacity` are core dependencies; `fast-alpr` is the `[plates]`
  extra; `pycolmap` (used by one experiment script) is the `[sfm]` extra.
- Licence-plate table: RID was "Rottal-Inn" (now Riedenburg), LOS was "Frankfurt
  (Oder)" (now Beeskow), PM was "Brandenburg an der Havel" (now Bad Belzig).
  Codes of retired plate systems (occupation zones, GDR letters) are dropped so
  they cannot vote for the wrong city.
- GT provenance: KITTI and comma ground truth said "Auto-extracted from a
  burned-in GPS overlay via OCR"; they come from OXTS / the comma INS pose.
- `scripts/run_all_gt.py --blind` is now actually blind (London kept a
  ground-truth-centred disc); non-blind output is labelled GT-SEEDED.

### Fixed

- **The Mapillary reference pool was incomplete everywhere, and empty over
  dense centres.** The pool was listed with the Graph API's bbox search, which
  answers HTTP 500 "Please reduce the amount of data" when a box takes too
  long to scan and silently truncates answers it does give (the same Berlin
  100 m box returned 339, 34 or 22 images by page size; failures down to
  16 m boxes). The fetcher dropped failed boxes without a word: Detroit's 8 km
  disc listed 195,428 images and none within 250 m of the drive, with the
  whole centre empty; even Karlsruhe, with no error at all, listed 498,876 of
  its 836,869. The pool is now read from Mapillary's zoom-14 coverage tiles
  (`mly1_public`, layer `image`; decoded by the new `monocular_osm/mvt.py` on
  `protobuf`, since GDAL's MVT driver refuses tiles over 10 MiB), which list
  every image per ~1.5 km tile: Detroit's disc gives 7,126,059 images in 38 s
  (the Graph search took 22 min for 2.1 M even with box splitting), with an
  image within 50 m of the whole route. Thumbnail URLs are looked up by id
  only for the images kept. The Graph search remains as a fallback (rejected
  boxes now split, other failures retried); lost tiles and URL lookups are
  printed and recorded per pass in `result["vpr_listing"]`. Warm caches keep
  their earlier (incomplete) sample until re-listed.
- **Image retrieval silently never loaded on a fresh machine.** `torch.hub`
  asks on stdin whether to trust the MegaLoc/EigenPlaces repos; an unattended
  run read EOF as "no", so the retrieval channel — the main accuracy lever —
  dropped out with only "VPR unavailable" printed. The repos are now trusted
  explicitly and pinned to commits, a MegaLoc→EigenPlaces fallback is printed,
  and the failure reason is recorded in `result["channels"]`.
- `--skip-download` could analyse a yt-dlp intermediate (`input.temp.mp4`),
  which shares the `.mp4` suffix and is newer than the real file.
- `SimilarityTransform.from_estimate` reports failure with a *falsy* object,
  not `None`; degenerate Procrustes input raised instead of returning the
  inf-residual fallback.
- Sliding-window support counted any walk that crossed or touched a candidate
  (closest approach ≤ 250 m), so in a small search disc every window supported
  every candidate; it now requires ≥ 50% of the window walk within 60 m.
- The sun-heading clock reader imported `easyocr` directly and returned nothing
  on a default install (which ships rapidocr); it uses the shared engine factory.
- A Nominatim error body was cached forever as "not found" (osmnx raises the
  same exception for both); only a genuine "could not geocode" is cached.
- **A full disk poisoned later runs.** `ox.save_graphml` interrupted by a full
  disk left a truncated road-graph cache that every later run of the clip
  loaded and died on. Graph caches are now written to a temporary file and
  renamed; an unreadable cache is moved to `*.corrupt` and refetched.
- Cold benchmark runs archived ~1.2 GB of downloaded reference pixels and
  embeddings per clip and rep and filled the disk after ~50 reps (which then
  disabled retrieval and starved the pagefile: MemoryError, access
  violations). They now keep the reference id/position lists only (~3 %);
  `--cold-archive full` keeps everything.
- One transient Overpass `ConnectTimeout` or YouTube 403 killed runs that had
  already spent minutes on VO and retrieval; downloads and the graph fetch now
  retry with exponential backoff (bounded, announced, transient errors only).

### Added (OCR engine, earlier in this release cycle)

- **`--ocr-engine rapidocr`** — an alternative OCR backend (PP-OCRv6 on
  onnxruntime) behind the existing `OcrReader` Protocol, serving both OCR
  consumers: scene-text anchors and the GPS-overlay stamp reader.

  Measured against easyocr on 320 overlay-fleet frames, both engines seeing
  identical images and the same three preprocessing variants:

  | engine | parse yield | >100 m misreads | ms/img |
  |---|---|---|---|
  | easyocr (GPU) | 92.5% | 4.1% | 354 |
  | **rapidocr** (onnxruntime CPU) | **96.6%** | **3.2%** | 1829 |

  On the 80 frames where PaddleOCR also finished: yield 91.2 / **97.5** / 96.2%
  for easyocr / rapidocr / paddleocr. Median error is a three-way tie
  (7.8 / 8.0 / 8.2 m) and should not be read as accuracy — it is dominated by
  interpolating the 5 s reference across real vehicle motion, not by OCR. Only
  yield and the gross-misread rate carry signal.

  Its gains concentrate on the formats that need the most repair downstream —
  the DOD LS460W DMS clips and the low-contrast ROVE stamp. End to end through
  the repo on `1nF_7l07i-E` (easyocr's weakest clip): 96% of sampled frames
  yielded a fix, with median agreement of 0.0 m against the existing
  reference — the same coordinates, read on more frames.

  **rapidocr is now the default engine.** `pip install -e ".[ocr]"` installs
  it; easyocr moves to its own `[easyocr]` extra. That also makes the OCR
  channel much lighter — rapidocr pulls no torch.

  Whichever engine is requested, a missing backend **falls back to the other
  with a warning** rather than failing the run: OCR is one channel of several,
  and both engines are optional extras, so an install with only one of them
  must still work.

  **Two consequences to be aware of.** Every number published in this repo
  before 2026-08-12 was measured with easyocr — including the overlay fleet's
  `ground_truth/*.json`, which is committed as extracted and is NOT regenerated
  by this change. And because both OCR caches key on the engine, existing
  caches will regenerate on first run under the new default (correct, but it
  costs an OCR pass).

  Both OCR caches — scene-text and the overlay track — now key on the engine,
  so one engine's output can never be served to the other.

  **PaddleOCR was evaluated and rejected**: no accuracy edge over rapidocr,
  38x slower than easyocr (13.6 s/image), and on Windows it only runs with
  `enable_mkldnn=False` (otherwise paddlepaddle raises
  `ConvertPirAttribute2RuntimeAttribute` in its oneDNN path) — which is what
  makes it that slow.

## [0.1.2] — 2026-08-11

### Added


- **`--use-ground-flow-scale`: a real speed profile instead of a constant one.**
  The VO normalises every relative translation to unit length, so the recovered
  trajectory encodes speed as a one-bit moving/stopped flag — our step
  magnitudes have a coefficient of variation of 0.02–0.07 where the true ones
  have 1.0–1.4. That is a **constant-speed assumption imposed on the trajectory
  shape**, which is the one thing `trajectory_matching` scores.
  `monocular_osm/ground_flow_scale.py` measures a per-step length from
  road-plane optical flow and rescales the steps, keeping their directions.

  **The overlay-fleet numbers that used to sit here have been removed.** They
  were measured against ground truth that has since been re-extracted (see
  Unreleased), which moved several clips' analysis windows — one from 555 s to
  275 s once two real edit cuts became visible. The estimator is unchanged; its
  reference is not, so those figures are not re-quotable and need re-measuring.
  The oracle experiment behind the design still holds: substituting *true* step
  lengths for unit ones is worth a large fraction of the remaining shape error.

  Three measured facts shape the design. **Absolute scale is worth exactly
  zero** — a constant 30% error scores 0.0 m, because the matcher's similarity
  fit absorbs any global factor, so `camera_height_m` being a guess costs
  nothing. **The estimate need not be accurate** — corrupting the true lengths
  by 15–30% changes the score by under a metre; freedom from *bias* is what
  matters. And **only the horizon row matters geometrically**, so it is
  self-calibrated per clip from flow consistency rather than assumed. Recovered
  pitches across the fleet range −6.2° to +2.4°, which is why the fixed
  `ipm_scale_pitch_deg` was never going to serve every camera.

  It **abstains rather than guessing**, all-or-nothing: when the tracked
  points disagree about how far the car moved, or the horizon never resolves,
  the trajectory comes back untouched. That fires on 2 of 8 overlay clips and
  1 of 3 core-fleet clips, and no clip is made worse.

  **Also validated on the core fleet**, whose ground truth is hand-labelled or
  from an INS — independent of the estimator, unlike the overlay fleet where
  GT and evaluation share a source. Mean **134.3 → 123.2 m**:

  | clip | base | ground flow | oracle | |
  |---|---|---|---|---|
  | Ulm 4K (960×540 from 4K) | 345.8 | **319.7** | 285.9 | conf 1.00 |
  | KITTI 0009 (**1242×374**) | 17.3 | **9.9** | 10.2 | conf 1.00 |
  | London (720p) | 39.9 | 39.9 | 51.9 | abstained |

  KITTI settles the geometry question: at 3.3:1 the horizon lands at 0.43 of
  frame height, well inside the search band, and the estimate essentially
  reaches the oracle. Nothing about the method assumed 16:9.

  Off by default regardless. Three core clips is a thin basis, and the
  remaining fleet (comma2k19, Málaga, Boreas, Berlin) is untested.

  Costs a second, streaming pass over the video (~2 min per 4-minute clip,
  rolling `stride + 1` frame buffer). That pass is not avoidable: the estimator
  needs the frames *between* the VO's strided ones. Tracking only the strided
  pair — all the pipeline's frame list holds — measurably loses most of the
  benefit (−3.8% versus −9.3%) and regresses a clip.

- **GPS-overlay clip fleet — ground truth with no manual labelling.** Consumer
  dashcams burn the live position into the frame, so a clip with such a stamp
  carries its own ground truth. `scripts/build_overlay_fleet.py` downloads each
  clip's analysis window, OCRs the stamp, reverse-geocodes the midpoint into a
  `--city` string and writes `ground_truth/overlay_<id>.json` — video URL in,
  evaluable ground truth out. The clip list lives in `scripts/overlay_clips.py`;
  adding a clip is one entry.
- **8 new evaluation clips** across four US cities and five camera/overlay
  formats: Chicago day + night (VIOFO A229 Pro), Phoenix/Tempe/Scottsdale (ROVE
  R2-4K), Detroit ×3 (DOD LS460W and YouTube Capture), Atlanta ×2 (WolfBox i07).
  They deliberately probe cases the existing fleet lacks: a night/wet drive
  against a near-identical daytime one, freeway stretches with no turns for the
  shape matcher, and US arterial grids.
- `scripts/run_all_gt.py --overlay` / `--all-fleets` runs the new fleet. It is a
  **separate** fleet: its GT is OCR-derived rather than hand-labelled or INS, so
  folding it into the core 9-clip mean would quietly change the published
  numbers. The sweep reads the index the builder writes, so slugs, video paths
  and GT-derived discs are never maintained by hand.
- `scripts/check_overlay_gt.py` audits auto-extracted ground truth: re-derives
  implied speeds, flags out-and-back detours (what a surviving digit misread
  looks like), and reports the coordinate precision actually present — the floor
  on any error measured against that clip. Non-zero exit, so it can gate a
  rebuild.
- **Edit-cut handling.** `gps_overlay.split_on_discontinuities` /
  `longest_continuous_run` split a track wherever it implies a speed no car
  reaches, and the builder keeps only the longest continuous stretch. Uploaded
  dashcam footage is frequently a compilation — one clip here jumped 19.5 km
  between consecutive samples — and a cut is equally fatal to the VO the ground
  truth is meant to score. The jump filter cannot help: both sides of a cut are
  perfectly valid fixes.
- Extracted tracks are cached beside each video, so re-running the fleet after a
  code change costs no OCR. Keyed on the video's identity, the sampling
  parameters *and* a parser version, so a parser change re-extracts.
- The video-metadata cache moved from `cli.py` into `download.py` next to
  `fetch_video_metadata`, and is now public (`cached_video_metadata`). A fleet
  build makes one metadata request per clip and YouTube answers a burst of them
  with "Sign in to confirm you're not a bot" — which used to strand eight
  fully-downloaded videos on a call none of them needed.
- `scripts/make_gt_from_overlay.py --url` for a single clip, with `--city` now
  optional (the track's midpoint is reverse-geocoded).
- `download_video(..., section=(start, end))` fetches only an analysis window.
- `easyocr` is now declared — `pip install -e ".[ocr]"`. It was imported by
  `monocular_osm/scene_text.py` and `gps_overlay.py` but appeared in no manifest.

### Changed

- Ground-flow scale applies **all-or-nothing** rather than blending at partial
  confidence. Blending was never exercised until the London clip scored 0.46 —
  and it turned a 39.9 m baseline into 45.3 m. Every clip that has ever helped
  scored a flat 1.00, so below the floor the trajectory is handed back
  untouched (core-fleet mean 125.0 → 123.2 m, no clip made worse; the overlay
  fleet is bit-identical, every clip there being already 1.00 or 0.00).
- **Downloads are ~13× faster.** `_format_selector` now prefers mp4/AVC over the
  higher-ranked VP9/webm rendition: measured 925 kB/s vs 71 kB/s on the same
  1080p upload, and cv2's bundled FFmpeg decodes AVC most reliably. The
  codec-agnostic choice remains as the next fallback.
- Node is enabled as a yt-dlp JavaScript runtime when on PATH, clearing the
  "extraction without a JS runtime is deprecated, some formats may be missing"
  warning.
- `gps_overlay.parse_latlon` handles the formats the new fleet actually uses:
  hemisphere-**prefix** DMS (`N42° 20' 18.07"`) as well as suffix, a missing or
  misread degree sign (`W83°` OCR'd as `W838`), and DMS whose punctuation the OCR
  ate entirely (`4222159"N`). A new `normalize_overlay_text` repairs the
  systematic damage — spaced separators, fractions split across detection boxes,
  dropped decimal points — before parsing.
- `extract_gps_track` OCRs each band under three preprocessing variants and takes
  a consensus where two agree. No single variant reads every camera: the native
  band preserves DOD DMS punctuation that upscaling smears, while 2× upscaling
  recovers the decimal point (and sometimes the whole hemisphere letter) on
  VIOFO/WolfBox stamps.

### Fixed

- `--help` crashed for every user. argparse `%`-formats help strings, so a
  literal `61%` made `% o` parse as the `%o` conversion. `tests/test_cli_help_strings.py`
  now checks all 86 help strings by reading `cli.py` as source, so the guard
  works even where the optional heavy dependencies block importing the CLI.


- **Burned-in graphics were blinding the visual odometry.** `_estimate_relative_pose`
  selected its 300 correspondences by *descriptor distance*, and descriptor
  distance is smallest exactly for the pixels that never move — a channel
  watermark, a dashcam's GPS/speed stamp, the dashboard, a hood reflection.
  The stationary guard then took the median over that selection, read 0.00 px
  while the car was doing 65 mph, and voided the pair; the essential matrix,
  when it was fitted at all, was fitted on points that satisfy *every* epipolar
  geometry. Now the motion statistic is the 90th percentile over ALL
  cross-checked matches, expressed as a fraction of focal length rather than in
  pixels, and only correspondences carrying real parallax are fitted.

  The per-clip figures previously quoted here were measured against ground
  truth that has since been re-extracted, so they have been removed rather
  than left looking current. The defect and the fix are unchanged and are
  covered by tests; what needs re-measuring is how much they are worth.

- **The loop-closure detector could fabricate a loop out of uninitialised
  memory.** `cv2.findFundamentalMat` returns `F=None` when RANSAC fails but
  still hands back a mask whose contents are undefined; `_inliers_from_features`
  checked only `mask is not None` and summed it. Measured returns of 2195 and
  1603 from a 40-point input — either clears `min_inliers=30` outright. Four
  guards, which must stay together:
  its exception (degenerate point sets *raise* rather than return, and that
  crash was the only thing preventing a false closure on one clip), the `F is
  None` check, a parallax gate (the 449-inlier "verified loop" on
  `ZhGb8q1kliY` had a median inlier displacement of 0.00 px — zero-disparity
  points are inliers to any fundamental matrix), and a refusal in
  `redistribute_drift` for any closure whose gap exceeds 45% of the arc it
  spans. Not one of the 8 clips is a loop, yet 6 of 8 fired; applying one would
  have folded the trajectory roughly in half. Thresholds are fractions of image
  width so KITTI's 640 px frames are judged like 1080p ones — that is where the
  one documented positive result lives (`--enable-loop-closure`, 144 → 77 m).

- **A run-together DMS parsed 37 km off, and looked fine.** When OCR preserved
  the apostrophe, `4222'59"N` matched greedily as degrees=`422`, and the
  degree-overflow repair truncated to `42` while leaving minutes as `2` —
  yielding 42°2'59" instead of 42°22'59". The resulting ground truth passed
  every plausibility check (smooth legs, 18 km/h mean, sensible turns) while
  sitting 37 km south of the real route. Overflowing degrees have two causes
  needing opposite repairs — digits running together (shift the digit into the
  minutes) versus a degree sign read as a digit, `W83°` → `W838` (drop it) — and
  the discriminator is whether shifting keeps minutes under 60.
- The dropped-decimal-point repair (`W:87 6216` → `W:87.6216`) was eating DMS:
  `N 83 12109"W` became the decimal `83.12109`, losing 1.6 km. The
  run-together-DMS repairs now run first, and the rule refuses a digit run
  closed by a quote.
- `build_overlay_fleet.py` cross-checks the reverse-geocoded city against the
  video title and warns when they disagree. On the clip above this was the
  *only* visible symptom — a township the title never mentions.

## [0.1.0] — 2026-07-24

First tagged release: a monocular, GPS-free video-to-map localizer with an
honest, reproducible benchmark. The pipeline takes a dashcam video plus a city
name and estimates where in that city the drive happened, drawing the route on
the OpenStreetMap road network — no GPS in the video.

### Headline results are GPS-free (deployable), not GT-seeded

The numbers this release reports as its headline are **fully GPS-free**: seeded
only from the city name plus what the pipeline reads off the video
(title/description place names, license-plate district, OCR'd signs), then dense
Mapillary VPR coarse-to-fine. On the 9-clip ground-truth fleet (default config,
`MLY_TOKEN` set):

| Outcome | Clips | GPS-free mean route error |
|---|---|---|
| ✅ Localizes | Málaga, Ulm 4K, Ulm #2 | 30 / 48 / 156 m |
| ⚠️ Right area, coarse | Berlin, London | 1.5 / 2.5 km |
| ❌ Collapses | comma2k19, KITTI 0009, KITTI 0033, Boreas | 5–7 km |

**This is a solid, honest baseline — not a solved problem.** GPS-free
localization works where the footage gives the coarse pass something to grab (a
named place, a legible sign, dense modern Mapillary coverage, a distinctive
streetscape) and fails on self-similar, signal-poor, or old low-res footage — an
input limitation, not an algorithm one. A separate *fine-localization ceiling*
(77 m fleet mean) is reported in the README, but it is GT-seeded (uses a
`--osm-around` location leak) and is explicitly **not** a deployment number.

### The Mapillary key is crucial

Dense street-level VPR against Mapillary imagery is the single biggest accuracy
lever and the one signal that works without a GPS leak. It requires a free
`MLY_TOKEN` (see the README). Without it the pipeline falls back to the sparse,
tokenless KartaView source and GPS-free localization mostly collapses to
kilometre-scale error.

### The best configuration is now the default

The best-performing blind configuration ships on by default, each with a `--no-*`
escape:

- **VPR prior** (`--use-vpr-prior`, on) — MegaLoc retrieval anchor.
- **Mapillary source** (`--vpr-source mapillary`, was `kartaview`) — dense
  references; needs `MLY_TOKEN`.
- **Coarse-to-fine VPR** (`--vpr-coarse-to-fine`, on) — wide pass → tight
  re-fetch for GPS-free runs.
- **Coarse-from-video** (`--coarse-from-video`, on) — seed the search disc from
  the title/description place names.
- **Coarse-from-frames** (`--coarse-from-frames`, on) — seed from license-plate
  district + OCR'd place names.
- **Scale-lock** (`--scale-lock`, on) — span the true route extent.

### Added

- **9-clip GT fleet** across six cities / two continents / four GPS sources: Ulm
  ×2, Berlin, KITTI ×2 (Karlsruhe), comma2k19 (Daly City), London, Málaga,
  Boreas (Vaughan). External adapters in `src/ext_datasets.py`,
  `src/kitti_raw.py`, `src/comma2k19.py`.
- **GPS-free coarse-prior stack**: video title/description place-name geocoding
  (`src/location_prior.py`), license-plate registration-district anchor, and
  OCR place-name seeds, all feeding the search disc when no location is given.
- **`--use-tile3d` skyline channel**: renders open LoD2 CityGML building models
  (Berlin, Baden-Württemberg, Bavaria, NRW) and re-ranks candidates by
  rendered-vs-observed skyline agreement (`src/citygml_lod2.py`,
  `src/tile3d_match.py`); a global OSM-buildings LoD1 fallback
  (`src/osm_buildings3d.py`); optional SegFormer sky segmentation
  (`src/sky_segmentation.py`). Safe but currently inert for the headline; opt-in
  margin-gated tie-breaker available.
- **Union VPR source** (`--vpr-source union`) concatenating Mapillary + KartaView
  + Panoramax references.
- Video metadata now round-trips `fps` and `description`.

### Changed

- Pipeline defaults flipped to the best blind configuration (see above).
- README restructured so the **GPS-free (deployable) results are the headline**,
  with the GT-seeded numbers demoted to a clearly-labeled fine-localization
  ceiling.
- tile3d performance: ~9× faster skyline channel via a mesh spatial grid,
  vectorized projection, and a per-tile parse cache.

### Fixed

- Auto-stride fps-probe asymmetry that made A/B runs diverge.
- Mesh `.npz` cache race + self-heal on corrupt caches.
- Dense-VPR coarse-pass timeout on mega-cities (pass-1 token download cap).

### Known limitations

- GPS-free localization collapses on self-similar suburban grids and old low-res
  footage (4 of 9 fleet clips) — the coarse-localization wall.
- Fine placement is scale/extent-limited on uncalibrated clips; metric scale is
  not recoverable from monocular shape alone.
- Straight-line drives carry no shape information; the window must contain a turn.

[0.1.0]: https://github.com/
