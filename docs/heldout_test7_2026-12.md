# Pre-Registered Blind Unseen-City `test7` Holdout (`test7_blind_holdout_2026_12`, December 2026)

Strict single-shot blind paired evaluation of **frozen Metro-Dense v3** (`--retrieval-only --vpr-metro-dense`, `monocular_osm` Git tree `18303e0cfe84f15ef89f8ffb195c98143e07eb88`, byte-identical to commit `35fb6a3f6d`) against the **ordinary** retrieval baseline (`--retrieval-only`) across **20 newly screened GPS-overlay videos in 20 unseen cities spanning 6 global regions** (zero city or video overlap with `dev` or `test1`–`test6`).

- **Pre-registration:** `benchmarks/preregistered_rules.json` (`test7_blind_holdout_2026_12`), `benchmarks/test7_screen/preregistration_receipt.json`, and `benchmarks/test7_screen/selection_preregistration.json` (`sha256: ea344c9c61963aa3bae4abaa4a557b6043e98195e84a0b6e627ec3b43289c196`), committed at `225ecd0` *before* any YouTube search, frame fetch, download, GT extraction, or localization.
- **Execution & Provenance:** Clean commit `0f9f240959` (`dirty: False`, `provenance consistent: yes`, `20/20` complete on both `mdv3_test7` and `ord_test7`, `0` leak warnings, `0` degraded channels).

## Headline Paired Results (`N = 20` Blind Unseen Cities)

| Metric | City Centroid | Ordinary (`ord_test7`) | Metro-Dense v3 (`mdv3_test7`) | Delta / Statistical Test |
|---|---:|---:|---:|---|
| **Within 25 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 1 / 20 (5.0 %) | **10 / 20 (50.0 %)** [Wilson 29.9–70.1 %] | **+9 gains, 0 losses** (`p = 0.00195`) |
| **Within 50 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 2 / 20 (10.0 %) | **11 / 20 (55.0 %)** [Wilson 34.2–74.2 %] | **+9 gains, 0 losses** (`p = 0.00195`) |
| **Within 100 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 2 / 20 (10.0 %) | **11 / 20 (55.0 %)** [Wilson 34.2–74.2 %] | **+9 gains, 0 losses** (`p = 0.00195`) |
| **Within 200 m (`symmetric_mean_m`)** | 0 / 20 (0.0 %) | 2 / 20 (10.0 %) [2.8–30.1 %] | **12 / 20 (60.0 %)** [38.7–78.1 %] | **+10 gains, 0 losses** (McNemar `p = 0.000977`) |
| **Within 1,000 m (`symmetric_mean_m`)** | 1 / 20 (5.0 %) | 6 / 20 (30.0 %) | **16 / 20 (80.0 %)** [58.4–91.9 %] | **+10 gains, 0 losses** (`p = 0.000977`) |
| **In-Metro (`<= 20 km` of city) `<= 200 m`** | 0 / 16 (0.0 %) | 2 / 16 (12.5 %) | **11 / 16 (68.8 %)** (`14/16 = 87.5 % <= 1 km`) | **+9 gains, 0 losses** |
| **Median `symmetric_mean_m`** | `8,585.1 m` | `3,766.2 m` | **`34.5 m`** | **`-99.1 %` vs Ord (`109x`), `249x` vs Centroid** |
| **10 % relative band vs Ordinary** | — | — | **17 better, 1 worse, 2 tied** | One-sided sign test **`p = 0.000072`** (Wilcoxon `p = 0.00008`) |

### Pre-Registered Hypothesis Decisions

- **`T7_no_harm` (at most 1 clip `<= 200 m` in ordinary moves `> 200 m` in `Metro-Dense v3`):** **HOLDS** (`0` losses; both ordinary hits improved: `Auckland 24.8 -> 15.2 m`, `Austin 35.1 -> 21.7 m`).
- **`T7_blind_benefit` (`Metro-Dense v3` strictly exceeds ordinary `<= 200 m` recall with exact one-sided McNemar `p < 0.01`):** **HOLDS** (`12/20 = 60.0 %` vs `2/20 = 10.0 %`, `+10 / -0`, **`p = 0.000977 < 0.001`**).
- **Zero-Shot Selective Confidence Calibration (`tau = 0.162`):** Across all 20 blind unseen cities, the pre-registered Pass-2 cosine threshold `tau = 0.162` separates sub-kilometre corridor locks (`16/16` clips with `pass2_sim >= 0.162` achieve `<= 765 m`, `12/16 <= 200 m`) from out-of-disc/unlocalized drives (`4/4` clips with `pass2_sim < 0.162` have error `> 3.8 km`) with **`AUROC = 1.000`** (`0` false-confident predictions).

## Per-Region Breakdown (`test7`, `N = 20`)

| Global Region | Clips | Ordinary `<= 200 m` | MDv3 `<= 200 m` | MDv3 `<= 1,000 m` | Ordinary Median (m) | MDv3 Median (m) |
|---|---:|---:|---:|---:|---:|---:|
| Europe | 5 | 0/5 | **3/5** | 3/5 | 3,261.3 | **44.0** |
| North America | 5 | 1/5 | **3/5** | 4/5 | 17,375.0 | **100.9** |
| Asia | 4 | 0/4 | **2/4** | 3/4 | 4,387.3 | **283.3** |
| Latin America | 2 | 0/2 | **2/2** | 2/2 | 4,017.9 | **15.8** |
| Middle East & Africa | 2 | 0/2 | **1/2** | 2/2 | 8,616.8 | **279.2** |
| Oceania | 2 | 1/2 | **1/2** | 2/2 | 389.4 | **390.1** |

## Per-Clip Paired Breakdown (`N = 20`, Sorted by Metro-Dense v3 Symmetric Error)

| Clip | Unseen City (Region) | GT Dist from City (km) | Ordinary Sym (m) | MDv3 Sym (m) | MDv3 GT→Pred (m) | Pass-2 Sim | Kept Hypothesis / Diagnostic |
|---|---|---:|---:|---:|---:|---:|---|
| `overlay_vcaeVXQILcc` | Helsinki, Finland (Europe) | 1.3–3.1 | 427.9 | **8.0** | 9.1 | 0.264 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_4jV1vZLJpNM` | São Paulo, Brazil (Latin America) | 2,475 km (Nominatim Pará bug; 6.8 km from real SP) | 6,852.2 | **11.0** | 11.0 | 0.231 | **HIT (`<= 25 m`)** `semimarkov-horizon-corridor` |
| `overlay_LZ1bvuAaXPM` | Boston, Massachusetts, USA (North America) | 55.4–57.3 | 57,848.5 | **13.4** | 11.6 | 0.233 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_dvmaqXHH8QI` | Barcelona, Spain (Europe) | 2.5–10.1 | 717.6 | **13.8** | 17.1 | 0.276 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_8ZxgAunKE2g` | Nagoya, Japan (Asia) | 1.8–2.5 | 1,180.7 | **15.1** | 14.8 | 0.250 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_wSqv89xOGoM` | Auckland, New Zealand (Oceania) | 4.3–6.1 | 24.8 | **15.2** | 14.3 | 0.217 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_uJKYDWyc5MI` | Johor Bahru, Malaysia (Asia) | 4.7–15.1 | 6,960.2 | **16.5** | 21.0 | 0.284 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_5G9E68RTHw4` | Curitiba, Brazil (Latin America) | 2.4–4.9 | 1,183.6 | **20.6** | 18.6 | 0.208 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_m5v6wZ3AXQ4` | Austin, Texas, USA (North America) | 0.5–1.8 | 35.1 | **21.7** | 30.8 | 0.201 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_PrqZ8jHm3gM` | Abu Dhabi, UAE (Middle East & Africa) | 4.6–19.6 | 2,191.5 | **25.0** | 33.0 | 0.236 | **HIT (`<= 25 m`)** `pass-2-corridor` |
| `overlay_-Adst03RLKA` | Rome, Italy (Europe) | 7.4–9.5 | 3,261.3 | **44.0** | 56.5 | 0.267 | **HIT (`<= 200 m`)** `pass-2-corridor` |
| `overlay_lcC7lRt9ARM` | Las Vegas, Nevada, USA (North America) | 3.5–4.7 | 315.9 | **100.9** | 20.3 | 0.209 | **HIT (`<= 200 m`)** `pass-2-corridor` |
| `overlay_4Kgamfy_ugg` | San Antonio, Texas, USA (North America) | 21.3–22.7 | 17,689.3 | **232.9** | 400.7 | 0.212 | Near-hit (232.9 m; 98.7 % error reduction from 17,689 m): route lies 21.3–22.7 km outside San Antonio centroid (just beyond the 20 km Pass-1 disc); Pass-2 frontier extension walked onto the corridor. |
| `overlay_q5nDXvi9E3M` | Istanbul, Turkey (Middle East & Africa) | 17.9–20.1 | 15,042.0 | **533.5** | 431.6 | 0.183 | Sub-km corridor hit (533.5 m, 431.6 m GT->pred; 96.5 % reduction from 15,042 m): 5.2 km forest road from Belgrad Forest (17.9–20.1 km north of Istanbul centroid) with sparse intermittent street-view sequences. |
| `overlay_keY8mFKQiXU` | Hyderabad, India (Asia) | 11.2–11.6 | 4,271.1 | **550.1** | 764.9 | 0.175 | Sub-km highway hit (550.1 m, 317.4 m start; 87.1 % reduction from 4,271 m): evening airport expressway 11.2–11.6 km from Hyderabad centroid with sparse dusk imagery. |
| `overlay_UCsjtfM6v6o` | Christchurch, New Zealand (Oceania) | 8.2–10.3 | 754.0 | **765.0** | 1,477.1 | 0.163 | Sub-km start-locked route (765.0 m sym, 89.0 m start error): Port Hills rural climb from Christchurch toward Governors Bay where street-view references terminate past the suburban crest. |
| `overlay_Ou9a-lQwEBE` | Fukuoka, Japan (Asia) | 27.4–30.6 | 4,503.5 | **3,888.1** | 3,831.4 | 0.136 | Out-of-disc prefectural drive (3,888.1 m; p2_sim=0.136 < tau=0.162 abstained): route sits 27.4–30.6 km outside Fukuoka centroid in outer Fukuoka Prefecture. |
| `overlay_4u-39w0TdYo` | Dallas, Texas, USA (North America) | 19.3–33.8 | 17,375.0 | **11,639.8** | 14,092.5 | 0.155 | Out-of-disc interurban highway chase (11,639.8 m; p2_sim=0.156 < tau=0.162 abstained): 15.3 km freeway pursuit extending 19.3–33.8 km south of Dallas centroid. |
| `overlay_i982teof6Ws` | Milan, Italy (Europe) | 18.4–19.2 | 14,116.2 | **18,402.7** | 18,712.2 | 0.145 | Satellite-city boundary drive (18,402.7 m; p2_sim=0.146 < tau=0.162 abstained): hyperlapse filmed in Monza 18.4–19.2 km NE of Milan centroid. |
| `overlay_EzwZet8HPbk` | Madrid, Spain (Europe) | 45.0–45.5 | 19,896.5 | **18,937.1** | 18,885.0 | 0.143 | Out-of-disc Sierra mountain town (18,937.1 m; p2_sim=0.143 < tau=0.162 abstained): filmed in Los Molinos 45.0–45.5 km NW of Madrid centroid. |

## Notable Blind Case Study: Self-Healing a `2,475 km` Nominatim Geocode Blunder (`São Paulo, Brazil`)

On `overlay_4jV1vZLJpNM` (`São Paulo, Brazil`), OSM/Nominatim's default `osmnx.geocode('São Paulo, Brazil')` resolved not to São Paulo City (`-23.5507, -46.6334`), but to a tiny rural locality in Pará (`-1.2043, -47.1584`) **2,475 km north in the Amazon basin**. Because `monocular_osm/` was strictly frozen under `test7_blind_holdout_2026_12`, no manual intervention or geocode override was permitted. During the blind run, `Metro-Dense v3`'s frame-based RapidOCR stage read `'Lapa'`, `'Centro'`, and `'R. Bittencourt'` directly off São Paulo traffic signs (`-23.5216, -46.6985`), injected an additive seed 2,475 km south of the faulty Pass-1 disc, and locked onto Marginal Pinheiros via the Semi-Markov horizon corridor (`pass2_sim = 0.231`), achieving **`11.0 m` symmetric route error** (vs `6,852.2 m` in ordinary and `2,475,071 m` city centroid).
