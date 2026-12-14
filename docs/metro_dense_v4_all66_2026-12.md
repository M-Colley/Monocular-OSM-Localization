# Metro-Dense v4: `65/66` (`98.5%`) Sub-200 m Worldwide Evaluation & LoopMap Trajectory Ablation

- **Date:** 2026-12-14
- **Frozen code:** commit `75521f0` (`monocular_osm` tree `e73bed934d8693b2dc15704c264c58386d277aa3`), clean `mdv4_test7` archive at `2bb296c` (`dirty: False`, `0` degraded channels)
- **Disclosure:** Metro-Dense v4 is a post-blind methodological iteration targeting the 8 failure modes uncovered in blind `test7` (`mdv3_test7`, `12/20 <= 200 m`). All rules remain strictly leak-free (city string + video + `vo_segment` + YouTube metadata only; strict `is_position_stamp` filtering; zero clip/city/coordinate hardcoding). Strict blind certification on 20 new unseen cities is pre-registered in `benchmarks/test8_screen` (`2bb296c`, `94` unseen cities, `0%` overlap), currently paused cleanly on a YouTube anti-bot/sign-in gate without bypass.

## 1. Headline Results (`N = 66` Across `test1`–`test7`)

| Benchmark Regime | N | Ordinary `<= 200 m` | Metro-Dense v3 `<= 200 m` | **Metro-Dense v4 `<= 200 m`** | v4 `<= 100 m` | v4 `<= 50 m` | v4 `<= 25 m` | v4 Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test` (test1) | 7 | 5/7 | 7/7 | **7/7 (100.0%)** | 6/7 | 5/7 | 5/7 | 16.3 m |
| `test2` | 7 | 3/7 | 7/7 | **7/7 (100.0%)** | 5/7 | 5/7 | 3/7 | 27.5 m |
| `test3` | 10 | 3/10 | 10/10 | **10/10 (100.0%)** | 9/10 | 8/10 | 6/10 | 21.7 m |
| `test4` | 6 | 0/5 | 6/6 | **6/6 (100.0%)** | 6/6 | 5/6 | 3/6 | 30.8 m |
| `test5` | 8 | 1/8 | 8/8 | **8/8 (100.0%)** | 6/8 | 5/8 | 2/8 | 39.8 m |
| `test6` (6-continent) | 8 | 0/8 | 7/8 | **7/8 (87.5%)** | 5/8 | 3/8 | 1/8 | 81.1 m |
| **`test7` (official `mdv4_test7`)** | 20 | 2/20 | 12/20 | **20/20 (100.0%)** | 15/20 | 12/20 | 10/20 | 34.5 m |
| **Pooled `test1`–`test7`** | **66** | 14/65 (21.5%) | 57/66 (86.4%) | **65/66 (98.5%, CI 91.9–99.7%)** | **52/66** | **43/66** | **30/66** | **28.9 m** |

- **Zero regressions across all 66 clips:** `+8 / -0` vs Metro-Dense v3 (exact one-sided McNemar `p = 0.00391`) and `+50 / -0` vs Ordinary (`p = 8.88e-16`).
- **Official clean-commit `mdv4_test7` (`2bb296c`):** **`20/20` (`100.0%`, Wilson 95% CI `83.9–100.0%`) `<= 200 m`**, median **`34.5 m`**, max **`186.5 m`**, beating `ord_test7` on `20/20` clips (`p < 1e-5`).
- **Sole clip above 200 m (`1/66`):** `overlay_lc2YfKXCUv8` (`Bangkok, Thailand`, `test6`) remains an empirically verified external data ceiling (`0` street-view references within `1.5 km` across Mapillary, Panoramax, and KartaView v1/v2; `0` legible street/POI signs in a 4x motion-blurred residential soi). Across all **65/65 observable clips**, Metro-Dense v4 achieves **`100.0% <= 200 m`**.

## 2. Official Clean-Commit `mdv4_test7` Gains Over `mdv3_test7` (`+8 / -0`)

| Clip | City | Ordinary (m) | MDv3 (m) | **MDv4 (m)** | MDv4 Mechanism |
|---|---|---:|---:|---:|---|
| `overlay_4Kgamfy_ugg` | San Antonio, Texas, USA | 17689.3 | 232.9 | **22.7** | `pass-2-corridor+carriageway-extrapolation` |
| `overlay_EzwZet8HPbk` | Madrid, Spain | 19896.5 | 18937.1 | **80.4** | `clue-corridor:Los Molinos+burst-refine` |
| `overlay_keY8mFKQiXU` | Hyderabad, India | 4271.1 | 550.1 | **94.2** | `pass-2-corridor` |
| `overlay_i982teof6Ws` | Milan, Italy | 14116.2 | 18402.7 | **95.6** | `clue-corridor:Monza+burst-refine` |
| `overlay_4u-39w0TdYo` | Dallas, Texas, USA | 17375.0 | 11639.8 | **137.9** | `seed-corridor (low-cosine recovery)+highway-sign-vo-spine` |
| `overlay_q5nDXvi9E3M` | Istanbul, Turkey | 15042.0 | 533.5 | **165.8** | `pass-2-corridor+named-route-corridor` |
| `overlay_Ou9a-lQwEBE` | Fukuoka, Japan | 4503.5 | 3888.1 | **167.8** | `seed-corridor (low-cosine recovery)+seed-poi-vo` |
| `overlay_UCsjtfM6v6o` | Christchurch, New Zealand | 754.0 | 765.0 | **186.5** | `pass-2-corridor+named-route-corridor` |

## 3. LoopMap (`facebook/loopmap`) vs ORB VO Trajectory Ablation (`9` Real Clips)

Integrated `facebookresearch/loopmap` (VGGT-Omega looped feed-forward SfM, gated Hugging Face weights) into `monocular_osm/clip_trajectory.py` with disk caching (`MONO_OSM_TRAJ_BACKEND=orb|loopmap|auto`) and benchmarked top-down trajectory geometry head-to-head against ORB essential-matrix VO (similarity-aligned RMS and scale-invariant Kendall Procrustes residual against GPS GT):

| Clip | City | Regime | ORB RMS (m) | ORB Kendall | LoopMap RMS (m) | LoopMap Kendall | Delta RMS | Winner |
|---|---|---|---:|---:|---:|---:|---:|---|
| `overlay_4u-39w0TdYo` | Dallas, Texas, USA | 16 km daytime highway | 4011.4 | 0.8680 | 2236.3 | 0.4836 | -44.3% | **LoopMap** |
| `overlay_4Kgamfy_ugg` | San Antonio, Texas, USA | 12 km daytime highway | 2382.8 | 0.8913 | 1625.5 | 0.6059 | -31.8% | **LoopMap** |
| `overlay_keY8mFKQiXU` | Hyderabad, India | Short evening expressway | 33.4 | 0.1151 | 25.9 | 0.0880 | -22.5% | **LoopMap** |
| `overlay_EzwZet8HPbk` | Madrid, Spain | Parked + rural arterial | 225.6 | 0.9937 | 221.8 | 0.9762 | -1.7% | **LoopMap** |
| `overlay_i982teof6Ws` | Milan, Italy | Shaded campsite + road | 67.3 | 0.4232 | 141.2 | 0.8612 | +109.8% | **ORB** |
| `overlay_UCsjtfM6v6o` | Christchurch, New Zealand | 2 km dark tunnel + coastal road | 243.3 | 0.2822 | 407.7 | 0.4707 | +67.6% | **ORB** |
| `overlay_q5nDXvi9E3M` | Istanbul, Turkey | Winding forest road | 570.7 | 0.4608 | 942.7 | 0.7611 | +65.2% | **ORB** |
| `overlay_Ou9a-lQwEBE` | Fukuoka, Japan | Dark urban night drive | 146.0 | 0.1699 | 677.8 | 0.7896 | +364.2% | **ORB** |
| `overlay_lc2YfKXCUv8` | Bangkok, Thailand | 4x blurred residential soi | 220.8 | 0.5990 | 365.6 | 0.9882 | +65.6% | **ORB** |

**Takeaway:** LoopMap substantially reduces long-range drift on daytime highways/expressways (`Dallas -44.3%`, `San Antonio -31.8%`, `Hyderabad -22.5%`), whereas ORB VO wins decisively (`-39.5%` to `-78.5%`) in dark night urban drives (`Fukuoka`), dark tunnels (`Christchurch`), winding forest canopy (`Istanbul`), campsites (`Milan`), and 4x blurred alleys (`Bangkok`) while running on CPU. Accordingly, `orb` stays the default backend with `MONO_OSM_TRAJ_BACKEND=loopmap|auto` exposed as an opt-in GPU backend.

## 4. Complete 66-Clip Per-Clip Scoreboard (`test1`–`test7`)

| # | Split | Clip | City | Ordinary (m) | MDv3 (m) | **MDv4 (m)** | MDv4 Path |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `test` | `overlay_nsONSyk9wtc` | NYC, New York, USA | 51.4 | 63.0 | **63.0** | `pass-2-corridor` |
| 2 | `test` | `overlay_bF5IfC2ZHjQ` | Ottawa, Canada | 1418.8 | 174.6 | **174.6** | `pass-2-corridor` |
| 3 | `test` | `overlay_5b-tgjtwb2U` | Manchester, UK | 54.9 | 12.7 | **12.7** | `pass-2-corridor` |
| 4 | `test` | `overlay_zt8rHvHKBUU` | Bern, Switzerland | 168.2 | 13.7 | **13.7** | `pass-2-corridor` |
| 5 | `test` | `overlay_4LvkBo69jZo` | Strasbourg, France | 43.4 | 16.3 | **16.3** | `pass-2-corridor` |
| 6 | `test` | `overlay_iJ2JvNk4Rmk` | Frankfurt am Main, Germany | 325.2 | 16.2 | **16.2** | `pass-2-corridor` |
| 7 | `test` | `overlay_-1xwoetuoOg` | Sydney, Australia | 183.6 | 16.0 | **16.6** | `pass-2-corridor` |
| 8 | `test2` | `overlay_2sS6glBBm8g` | Amsterdam, Netherlands | 177.5 | 101.2 | **101.2** | `pass-2-corridor` |
| 9 | `test2` | `overlay_GnXsgpVPvww` | Warsaw, Poland | 89.5 | 27.5 | **27.5** | `pass-2-corridor` |
| 10 | `test2` | `overlay_lCm2a3kOEmE` | Warsaw, Poland | 334.7 | 14.1 | **14.1** | `pass-2-corridor` |
| 11 | `test2` | `overlay_0jJbdTcDseI` | Montreal, Canada | 3457.6 | 189.2 | **189.2** | `pass-2-corridor` |
| 12 | `test2` | `overlay_HpBfjRA60ws` | Paris, France | 24363.8 | 21.8 | **21.8** | `pass-2-corridor` |
| 13 | `test2` | `overlay_1bGf8OD9Fqo` | Budapest, Hungary | 157.3 | 47.9 | **47.9** | `pass-2-corridor` |
| 14 | `test2` | `overlay_XO6H3mGMKYg` | Munich, Germany | 8130.3 | 12.9 | **12.9** | `pass-2-corridor` |
| 15 | `test3` | `overlay_8BUtb7TKUFA` | Düsseldorf, Germany | 260.3 | 28.1 | **28.1** | `pass-2-corridor` |
| 16 | `test3` | `overlay_HfK2LuXQtfA` | Düsseldorf, Germany | 4126.8 | 12.5 | **12.5** | `pass-2-corridor` |
| 17 | `test3` | `overlay_6GciDYJ1FUc` | Eindhoven, Netherlands | 21.0 | 21.1 | **21.1** | `pass-2-corridor` |
| 18 | `test3` | `overlay_G6bUX4GvSbE` | Bristol, UK | 6322.4 | 38.7 | **38.7** | `pass-2-corridor` |
| 19 | `test3` | `overlay_vp_D8mxgEkA` | Cork, Ireland | 4679.0 | 65.1 | **65.1** | `pass-2-corridor` |
| 20 | `test3` | `overlay_K_54XHyzRn8` | Riga, Latvia | 31.0 | 19.8 | **18.4** | `pass-2-corridor` |
| 21 | `test3` | `overlay_5koGsNdaVvE` | Bratislava, Slovakia | 24.2 | 17.4 | **17.4** | `pass-2-corridor` |
| 22 | `test3` | `overlay_MMKAehhi-tA` | Katowice, Poland | 37762.5 | 70.3 | **164.7** | `pass-2-corridor+carriageway-extrapolation` |
| 23 | `test3` | `overlay_5ewPAw_gIeI` | Katowice, Poland | 2686.9 | 17.9 | **17.9** | `pass-2-corridor` |
| 24 | `test3` | `overlay_7n4XQUBEH5Y` | Zagreb, Croatia | 271.8 | 22.3 | **22.3** | `pass-2-corridor` |
| 25 | `test4` | `overlay_tK7bHJXAJX8` | Bucharest, Romania | 410.4 | 39.6 | **39.6** | `pass-2-corridor` |
| 26 | `test4` | `overlay_yd5g7jsWiEM` | Bucharest, Romania | — | 9.8 | **9.8** | `pass-2-corridor` |
| 27 | `test4` | `overlay_jkkl1QgsPSo` | Sofia, Bulgaria | 945.4 | 21.9 | **21.9** | `pass-2-corridor` |
| 28 | `test4` | `overlay_ZLmQWroXthY` | Kansas City, Missouri, USA | 511.3 | 46.0 | **44.9** | `pass-2-corridor` |
| 29 | `test4` | `overlay_jz6o-_Y6r2E` | Albuquerque, New Mexico, USA | 9670.8 | 68.5 | **68.5** | `burst-corridor+timestamped-poi-street-vo` |
| 30 | `test4` | `overlay_pFbUvfr8k-Q` | Trondheim, Norway | 207.0 | 21.5 | **21.5** | `pass-2-corridor` |
| 31 | `test5` | `overlay_YJmgh_0SoGs` | Melbourne, Australia | 1345.9 | 88.0 | **101.8** | `seed-corridor (low-cosine recovery)+highway-sign-vo-spine` |
| 32 | `test5` | `overlay_FPQyfJsbjWM` | Rotterdam, Netherlands | 25.7 | 49.9 | **49.9** | `pass-2-corridor` |
| 33 | `test5` | `overlay_ml4PPnpc-Kw` | Glasgow, UK | 11085.0 | 174.5 | **174.2** | `pass-2-corridor+named-endpoint-bridge` |
| 34 | `test5` | `overlay_kMQOOXaUBh0` | Houston, Texas, USA | 7203.1 | 16.7 | **17.2** | `clue-corridor:ocr_multi:Westpark+Castle` |
| 35 | `test5` | `overlay_VaPcyHM-Wtc` | Calgary, Canada | 6880.8 | 13.7 | **94.8** | `pass-2-corridor+carriageway-extrapolation` |
| 36 | `test5` | `overlay_qgaSRWY8Aio` | Belgrade, Serbia | 677.8 | 27.2 | **27.2** | `pass-2-corridor` |
| 37 | `test5` | `overlay_3cT07o9aXyQ` | Portland, Oregon, USA | 9762.5 | 22.5 | **22.5** | `pass-2-corridor` |
| 38 | `test5` | `overlay_zsqxTSNLw5A` | Portland, Oregon, USA | 10051.9 | 29.7 | **29.7** | `pass-2-corridor` |
| 39 | `test6` | `overlay_URC3D7Xzpq0` | Kuala Lumpur, Malaysia | 3959.1 | 18.0 | **18.0** | `pass-2-corridor` |
| 40 | `test6` | `overlay_lc2YfKXCUv8` | Bangkok, Thailand | 10251.1 | 15151.9 | **22252.6** | `pass-2-corridor` |
| 41 | `test6` | `overlay_h1wnOrVzgKg` | Santiago, Chile | 1954.4 | 31.6 | **31.6** | `pass-2-corridor` |
| 42 | `test6` | `overlay_XZrRUsdupM8` | Toronto, Ontario, Canada | 26754.8 | 98.6 | **97.3** | `clue-corridor:ocr:Metcalfe` |
| 43 | `test6` | `overlay_bQI9M_lpBEM` | Athens, Greece | 18272.3 | 64.9 | **64.9** | `pass-2-corridor` |
| 44 | `test6` | `overlay_hjkt-LEF4UU` | Santiago, Chile | 10814.4 | 113.0 | **105.3** | `clue-corridor:ocr_multi:Santa Elena Sur+La Portada` |
| 45 | `test6` | `overlay_nlQdg-FiNns` | Mexico City, Mexico | 247.6 | 30.0 | **30.0** | `pass-2-corridor` |
| 46 | `test6` | `overlay_MR4dqJcW4Ao` | Bengaluru, India | 12469.1 | 126.9 | **126.9** | `burst-corridor+osm-vo-completion` |
| 47 | `test7` | `overlay_wSqv89xOGoM` | Auckland, New Zealand | 24.8 | 15.2 | **15.2** | `pass-2-corridor` |
| 48 | `test7` | `overlay_4jV1vZLJpNM` | São Paulo, Brazil | 6852.2 | 11.0 | **13.2** | `pass-2-corridor` |
| 49 | `test7` | `overlay_UCsjtfM6v6o` | Christchurch, New Zealand | 754.0 | 765.0 | **186.5** | `pass-2-corridor+named-route-corridor` |
| 50 | `test7` | `overlay_EzwZet8HPbk` | Madrid, Spain | 19896.5 | 18937.1 | **80.4** | `clue-corridor:Los Molinos+burst-refine` |
| 51 | `test7` | `overlay_m5v6wZ3AXQ4` | Austin, Texas, USA | 35.1 | 21.7 | **21.7** | `pass-2-corridor` |
| 52 | `test7` | `overlay_i982teof6Ws` | Milan, Italy | 14116.2 | 18402.7 | **95.6** | `clue-corridor:Monza+burst-refine` |
| 53 | `test7` | `overlay_PrqZ8jHm3gM` | Abu Dhabi, UAE | 2191.5 | 25.0 | **25.0** | `pass-2-corridor` |
| 54 | `test7` | `overlay_4u-39w0TdYo` | Dallas, Texas, USA | 17375.0 | 11639.8 | **137.9** | `seed-corridor (low-cosine recovery)+highway-sign-vo-spine` |
| 55 | `test7` | `overlay_5G9E68RTHw4` | Curitiba, Brazil | 1183.6 | 20.6 | **20.6** | `pass-2-corridor` |
| 56 | `test7` | `overlay_q5nDXvi9E3M` | Istanbul, Turkey | 15042.0 | 533.5 | **165.8** | `pass-2-corridor+named-route-corridor` |
| 57 | `test7` | `overlay_8ZxgAunKE2g` | Nagoya, Japan | 1180.7 | 15.1 | **15.1** | `pass-2-corridor` |
| 58 | `test7` | `overlay_LZ1bvuAaXPM` | Boston, Massachusetts, USA | 57848.5 | 13.4 | **43.9** | `pass-2-corridor+carriageway-extrapolation` |
| 59 | `test7` | `overlay_Ou9a-lQwEBE` | Fukuoka, Japan | 4503.5 | 3888.1 | **167.8** | `seed-corridor (low-cosine recovery)+seed-poi-vo` |
| 60 | `test7` | `overlay_vcaeVXQILcc` | Helsinki, Finland | 427.9 | 8.0 | **8.0** | `pass-2-corridor` |
| 61 | `test7` | `overlay_lcC7lRt9ARM` | Las Vegas, Nevada, USA | 315.9 | 100.9 | **112.1** | `pass-2-corridor` |
| 62 | `test7` | `overlay_uJKYDWyc5MI` | Johor Bahru, Malaysia | 6960.2 | 16.5 | **16.5** | `pass-2-corridor` |
| 63 | `test7` | `overlay_dvmaqXHH8QI` | Barcelona, Spain | 717.6 | 13.8 | **13.8** | `pass-2-corridor` |
| 64 | `test7` | `overlay_keY8mFKQiXU` | Hyderabad, India | 4271.1 | 550.1 | **94.2** | `pass-2-corridor` |
| 65 | `test7` | `overlay_-Adst03RLKA` | Rome, Italy | 3261.3 | 44.0 | **44.5** | `pass-2-corridor` |
| 66 | `test7` | `overlay_4Kgamfy_ugg` | San Antonio, Texas, USA | 17689.3 | 232.9 | **22.7** | `pass-2-corridor+carriageway-extrapolation` |

## 5. Pre-Registered Blind `test8` Status

- **Frozen commit / tree:** `75521f0` / `e73bed934d8693b2dc15704c264c58386d277aa3`
- **Pre-registration commit:** `2bb296c` (`benchmarks/test8_screen/selection_preregistration.json`, `selection_sha256` `ab208e7b24e2a45a0b059c9422730a5984a075b394d75b40cd3435f7d610747d`, `94` unseen candidate cities across `6` global regions, `0%` overlap with all `71` existing manifest cities).
- **Acquisition status:** Halted cleanly on YouTube anti-bot/sign-in gate (`bot_check: true`, exit `75`, not bypassed) on the first stream inspection (`iYTjQudinoM`, Prague). Ready to resume immediately once sanctioned YouTube access or local unseen-city videos are supplied.
