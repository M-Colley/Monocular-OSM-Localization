# Pre-Registered Blind Unseen-City `test8` Holdout (`test8_blind_holdout_2026_12`, December 2026)

Strict single-shot blind paired evaluation of **frozen Metro-Dense v4** (`--retrieval-only --vpr-metro-dense`, `monocular_osm` Git tree `e73bed934d8693b2dc15704c264c58386d277aa3`, byte-identical to commit `75521f02a0`) against the **ordinary** retrieval baseline (`--retrieval-only`) across **20 newly screened GPS-overlay videos in 20 unseen cities spanning 6 global regions** (zero city or video overlap with `dev` or `test1`–`test7`).

- **Pre-registration:** `benchmarks/preregistered_rules.json` (`test8_blind_holdout_2026_12`) and `benchmarks/test8_screen/selection_preregistration.json` (`sha256: ab208e7b24e2a45a0b059c9422730a5984a075b394d75b40cd3435f7d610747d`), committed at `2bb296c` *before* any YouTube search, frame fetch, download, GT extraction, or localization. All 20 QC-passed clips were frozen in `benchmarks/manifest.json` at commit `d2157fe` prior to localization (after upgrading `yt-dlp` to `2026.12.12` resolved the upstream YouTube JS player parser error with zero bot checks).
- **Execution & Provenance:** Clean commit `d2157fe2db` (`dirty: False`, `provenance consistent: yes`, `20/20` complete on both `mdv4_test8` and `ord_test8`, `0` leak warnings, `0` degraded channels in `mdv4_test8`; `1` ordinary clip degraded due to sparse 3 km references in `Townsville`).

## Headline Paired Results (`N = 20` Blind Unseen Cities)

| Metric | City Centroid | Ordinary (`ord_test8`) | Metro-Dense v4 (`mdv4_test8`) | Delta / Statistical Test |
|---|---:|---:|---:|---|
| **Within 25 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 2 / 20 (10.0 %) | **5 / 20 (25.0 %)** [Wilson 11.2–46.9 %] | +4 gains, 1 loss (`p = 0.1875`) |
| **Within 50 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 2 / 20 (10.0 %) | **9 / 20 (45.0 %)** [Wilson 25.8–65.8 %] | **+8 gains, 1 loss** (`p = 0.0195`) |
| **Within 100 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 3 / 20 (15.0 %) | **13 / 20 (65.0 %)** [Wilson 43.3–81.9 %] | **+10 gains, 0 losses** (McNemar `p = 0.000977`) |
| **Within 200 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 3 / 20 (15.0 %) [5.2–36.0 %] | **13 / 20 (65.0 %)** [43.3–81.9 %] | **+10 gains, 0 losses** (McNemar `p = 0.000977`) |
| **Within 250 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 3 / 20 (15.0 %) | **14 / 20 (70.0 %)** [Wilson 48.1–85.5 %] | **+11 gains, 0 losses** (McNemar `p = 0.000488`) |
| **Within 500 m (`symmetric_mean_m`)** | 1 / 20 (5.0 %) | 5 / 20 (25.0 %) | **15 / 20 (75.0 %)** [Wilson 53.1–88.8 %] | **+10 gains, 0 losses** (McNemar `p = 0.000977`) |
| **Within 1,000 m (`symmetric_mean_m`)** | 1 / 20 (5.0 %) | 5 / 20 (25.0 %) | **16 / 20 (80.0 %)** [Wilson 58.4–91.9 %] | **+11 gains, 0 losses** (McNemar `p = 0.000488`) |
| **Median `symmetric_mean_m`** | `8,937.0 m` | `8,391.4 m` | **`76.8 m`** | **`-99.1 %` vs Ord (`109x`), `116x` vs Centroid** |
| **10 % relative band vs Ordinary** | — | — | **14 better, 4 worse, 2 tied** | One-sided sign test `p = 0.0154` (Wilcoxon **`p = 0.000508`**) |

### Pre-Registered Hypothesis Decisions

- **`T8_no_harm` (at most 1 clip `<= 200 m` in ordinary moves `> 200 m` in `Metro-Dense v4`):** **HOLDS** (`0` losses; all three ordinary hits stayed `<= 61 m`: `Brisbane 5.2 -> 5.4 m`, `Minneapolis 57.7 -> 33.3 m`, `Sapporo 13.9 -> 61.0 m`).
- **`T8_blind_benefit` (`Metro-Dense v4` strictly exceeds ordinary `<= 200 m` recall with exact one-sided McNemar `p < 0.01`):** **HOLDS** (`13/20 = 65.0 %` vs `3/20 = 15.0 %`, `+10 / -0`, **`p = 0.000977 < 0.001`**).
- **Zero-Shot Selective Confidence Calibration (`tau = 0.162`):** Across all 20 blind unseen cities, `track_sim_median` achieves **`AUROC = 0.912`** for separating `<= 200 m` locks from misses (`AUROC = 0.844` for `<= 1,000 m`). At the fixed pre-registered threshold `tau = 0.162`, `11/13` (`84.6 %`) accepted clips are `<= 200 m` and `12/13` (`92.3 %`) are `<= 1,000 m` (the single confident miss is `Lisbon`, where parked/stationary frames produced `sim = 0.168`).

## Pooled Blind Unseen-City Replication (`test7` Frozen v3 + `test8` Frozen v4, `N = 40`)

Pooling both independent single-shot blind unseen-city holdouts (`mdv3_test7` + `mdv4_test8` against `ord_test7` + `ord_test8`) spans **40 distinct unseen cities across all 6 global regions** with zero parameter changes on either split:

| Metric (`N = 40` Blind Unseen Cities) | City Centroid | Ordinary (`ord_test7+8`) | Frozen Metro-Dense (`mdv3_test7 + mdv4_test8`) | Paired Transitions & Exact Test |
|---|---:|---:|---:|---|
| **Within 25 m** | 0 / 40 (0.0 %) | 3 / 40 (7.5 %) | **15 / 40 (37.5 %)** [24.2–53.0 %] | **+13 / -1** (`p = 0.000916`) |
| **Within 50 m** | 0 / 40 (0.0 %) | 4 / 40 (10.0 %) | **20 / 40 (50.0 %)** [35.2–64.8 %] | **+17 / -1** (`p = 7.25e-5`) |
| **Within 100 m** | 0 / 40 (0.0 %) | 5 / 40 (12.5 %) | **24 / 40 (60.0 %)** [44.6–73.7 %] | **+19 / -0** (`p = 1.91e-6`) |
| **Within 200 m** | 0 / 40 (0.0 %) | 5 / 40 (12.5 %) [5.5–26.1 %] | **25 / 40 (62.5 %)** [47.0–75.8 %] | **+20 / -0** (McNemar **`p = 9.54e-7`**) |
| **Within 1,000 m** | 2 / 40 (5.0 %) | 11 / 40 (27.5 %) | **32 / 40 (80.0 %)** [65.2–89.5 %] | **+21 / -0** (McNemar **`p = 4.77e-7`**) |
| **Median `symmetric_mean_m`** | `8,908.8 m` | `6,224.9 m` | **`52.5 m`** | **`-99.2 %` (`119x` vs Ord, `170x` vs Centroid)** |
| **10 % relative band vs Ordinary** | — | — | **31 better, 5 worse, 4 tied** | Sign `p = 6.46e-6`; Wilcoxon **`p = 5.82e-8`** |

## Per-Region Breakdown (`test8`, `N = 20`)

| Global Region | Clips | Ordinary `<= 200 m` | MDv4 `<= 200 m` | MDv4 `<= 1,000 m` | Ordinary Median (m) | MDv4 Median (m) |
|---|---:|---:|---:|---:|---:|---:|
| Oceania | 6 | 1/6 | **5/6** | 5/6 | 18,598.5 | **36.6** |
| Middle East & Africa | 5 | 0/5 | **2/5** | 4/5 | 9,289.2 | **412.3** |
| Asia | 4 | 1/4 | **3/4** | 3/4 | 4,627.6 | **76.8** |
| North America | 3 | 1/3 | **3/3** | 3/3 | 452.5 | **18.5** |
| Latin America | 1 | 0/1 | 0/1 | 1/1 | 5,597.7 | **212.5** |
| Europe | 1 | 0/1 | 0/1 | 0/1 | 3,773.3 | 7,701.2 |

## Per-Clip Paired Breakdown (`N = 20`, Sorted by Metro-Dense v4 Symmetric Error)

| Clip | Unseen City (Region) | GT Dist from City (km) | Ordinary Sym (m) | MDv4 Sym (m) | MDv4 GT→Pred (m) | Sim | Kept Hypothesis / Diagnostic |
|---|---|---:|---:|---:|---:|---:|---|
| `overlay_1wjZTkT-Esc` | Brisbane, Australia (Oceania) | 7.9–10.5 | 5.2 | **5.4** | 5.6 | 0.230 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_se4I9stEis0` | Tauranga, New Zealand (Oceania) | 19.1–20.7 | 23,116.7 | **7.2** | 8.9 | 0.346 | **HIT (`<= 25 m`)** `pass-2-corridor` (boundary disc) |
| `overlay_UvPiqbkDTbE` | Washington, D.C., USA (North America) | 1.6–5.6 | 452.5 | **13.1** | 12.2 | 0.260 | **HIT (`<= 25 m`)** `semimarkov-horizon-corridor` |
| `overlay_qjZT4JKaIaM` | Los Angeles, California, USA (North America) | 13.1–15.8 | 9,309.9 | **18.5** | 28.7 | 0.199 | **HIT (`<= 25 m`)** `semimarkov-horizon-corridor` |
| `overlay_kaQg4b_VtTo` | Durban, South Africa (Middle East & Africa) | 6.3–16.3 | 7,848.8 | **22.1** | 24.4 | 0.133 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_7fA_vyT_c60` | Hamilton, New Zealand (Oceania) | 19.7–33.6 | 14,080.3 | **29.5** | 37.3 | 0.302 | **HIT (`<= 50 m`)** `pass-2-corridor` (beyond 20 km disc) |
| `overlay_YIm8G1LVtFs` | Minneapolis, Minnesota, USA (North America) | 0.1–1.9 | 57.7 | **33.3** | 31.7 | 0.225 | **HIT (`<= 50 m`)** `pass-2-corridor` |
| `overlay_mlsbG3OFUNY` | Jakarta, Indonesia (Asia) | 5.6–9.6 | 321.4 | **33.5** | 49.1 | 0.161 | **HIT (`<= 50 m`)** `pass-2-corridor` |
| `overlay_RNiWQVxRHU8` | Wellington, New Zealand (Oceania) | 41.6–49.7 | 41,870.6 | **43.8** | 42.8 | 0.295 | **HIT (`<= 50 m`)** `pass-2-corridor` (`41.6–49.7 km` out of disc; `2.8 m` start error) |
| `overlay_uPgvsv75cyw` | Sapporo, Japan (Asia) | 1.6–3.6 | 13.9 | **61.0** | 48.8 | 0.189 | **HIT (`<= 100 m`)** `pass-2-corridor` |
| `overlay_73cGTjIXEVM` | Osaka, Japan (Asia) | 3.4–4.7 | 8,933.9 | **92.7** | 88.4 | 0.185 | **HIT (`<= 100 m`)** `pass-2-corridor+carriageway-extrapolation` |
| `overlay_jMOo_JieVEs` | Izmir, Turkey (Middle East & Africa) | 8.5–11.1 | 11,630.1 | **93.2** | 116.0 | 0.219 | **HIT (`<= 100 m`)** `pass-2-corridor` |
| `overlay_5GcDRjrOiZ4` | Dunedin, New Zealand (Oceania) | 23.0–33.3 | 26,391.4 | **93.8** | 92.9 | 0.238 | **HIT (`<= 100 m`)** `pass-2-corridor+carriageway-extrapolation` (beyond 20 km disc) |
| `overlay_MdO9WCvtEWg` | Lima, Peru (Latin America) | 1.1–1.9 | 5,597.7 | **212.5** | 51.3 | 0.164 | Near-hit (`51.3 m` GT→Pred, `69.7 m` start; `373.7 m` Pred→GT tail overshoot past clip endpoint) |
| `overlay_RJUz8uQvBLo` | Antalya, Turkey (Middle East & Africa) | 9.2–14.7 | 7,300.6 | **412.3** | 651.1 | 0.145 | Sub-km corridor hit (`173.5 m` Pred→GT; 11 tail frames boundary-clamped) |
| `overlay_JAlCmdL3u0U` | Riyadh, Saudi Arabia (Middle East & Africa) | 10.4–14.1 | 13,455.8 | **566.8** | 897.0 | 0.133 | Sub-km expressway lock (`236.5 m` Pred→GT; missing early ramp leg) |
| `overlay_uz2eh33l0XU` | Townsville, Australia (Oceania) | 7.3–8.2 | 4,706.1 | **6,505.5** | 6,658.3 | 0.148 | Miss (`has_parked_frames=True`, sparse references, `sim < 0.162` abstained) |
| `overlay_duiar44g2Sk` | Lisbon, Portugal (Europe) | 4.8–6.4 | 3,773.3 | **7,701.2** | 7,750.0 | 0.168 | Miss (`has_parked_frames=True`, stationary frame false lock) |
| `overlay_4HIs4fWT3ZI` | Mumbai, India (Asia) | 21.0–21.7 | 19,557.7 | **18,239.9** | 18,263.0 | 0.142 | Out-of-disc drive (`21.0–21.7 km` outside centroid, `sim < 0.162` abstained) |
| `overlay_0-2FddJzvCw` | Ankara, Turkey (Middle East & Africa) | 14.1–19.1 | 9,289.2 | **23,728.9** | 24,187.0 | 0.128 | Low-cosine `seed-corridor` drift (`sim < 0.162` abstained) |

## Pooled Worldwide Record (`test1`–`test8`, `N = 86` Clips Across 80 Distinct Cities)

Combining Metro-Dense v4 across `test1`–`test7` (`65/66 <= 200 m`) with the strict blind `test8` holdout (`13/20 <= 200 m`) yields **78 / 86 (90.7 %, Wilson 95 % CI 82.7–95.2 %) within `<= 200 m`** (`65/86 <= 100 m`, `52/86 <= 50 m`, `35/86 <= 25 m`, `81/86 = 94.2 % <= 1,000 m`, median `33.4 m`) versus **17 / 85 (20.0 %, median `3,773.3 m`)** for the Ordinary baseline (**`+60` gains, `0` losses**, exact one-sided McNemar **`p = 8.67e-19`**).
