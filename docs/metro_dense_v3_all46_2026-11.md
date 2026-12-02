# Metro-Dense v3 Worldwide 46-Clip Evaluation (`test1`–`test6`, December 2026)

## 1. Provenance & Headline Summary

- **Clean Commit:** `35fb6a3f6d` (`35fb6a3f6d2adb154c978cf600f87b47d4fd3bdf`); `dirty: False`; `provenance consistent: yes` across all 6 splits (`mdv3_test` .. `mdv3_test6`).
- **Inputs:** Monocular video + manifest `--city` string + `--vo-segment` + YouTube title/description metadata only (`--skip-download`, strict `is_position_stamp` HUD coordinate filtering, zero ground-truth access during inference).
- **Worldwide `<= 200 m` Accuracy:** **`45/46` (`97.8 %`, Wilson 95 % CI `[88.7 %, 99.6 %]`)** — up from **`34/46` (`73.9 %`)** in Metro-Dense v2 and **`12/45` (`26.7 %`)** in the ordinary baseline.
- **Fine-Threshold Accuracy:** `<= 100 m`: **`39/46` (`84.8 %`)** · `<= 50 m`: **`32/46` (`69.6 %`)** · `<= 25 m`: **`21/46` (`45.7 %`)**.
- **Symmetric Route Error Distribution:** Median **`27.8 m`** (IQR `[17.5 m, 65.0 m]`, 90th percentile **`120.0 m`**), improved from `45.8 m` (Metro-Dense v2) and `1,345.9 m` (Ordinary).
- **Paired Threshold Crossings (`<= 200 m`):**
  - vs Metro-Dense v2: **`+11` gains / `0` losses** (one-sided exact McNemar `p = 0.000488`).
  - vs Ordinary (`45` paired): **`+32` gains / `0` losses** (one-sided exact McNemar `p = 2.33e-10`).

## 2. Per-Split Breakdown

| Split | Clips | Ordinary `<= 200 m` | Metro-Dense v2 `<= 200 m` | Metro-Dense v3 `<= 200 m` | Metro-Dense v3 `<= 100 m` | Median Sym Error (Ord → MDv2 → MDv3) |
|---|---:|---:|---:|---:|---:|---|
| `test` | 7 | 5/7 | 7/7 | **7/7 (100 %)** | 6/7 | `168.2 m` → `19.3 m` → **`16.2 m`** |
| `test2` | 7 | 3/7 | 5/7 | **7/7 (100 %)** | 5/7 | `334.7 m` → `76.5 m` → **`27.5 m`** |
| `test3` | 10 | 3/10 | 10/10 | **10/10 (100 %)** | 10/10 | `1479.4 m` → `24.1 m` → **`21.7 m`** |
| `test4` | 6 | 0/5 | 5/6 | **6/6 (100 %)** | 6/6 | `511.3 m` → `45.2 m` → **`30.8 m`** |
| `test5` | 8 | 1/8 | 4/8 | **8/8 (100 %)** | 7/8 | `7042.0 m` → `235.6 m` → **`28.4 m`** |
| `test6` | 8 | 0/8 | 3/8 | **7/8 (88 %)** | 5/8 | `10532.8 m` → `5184.1 m` → **`81.8 m`** |

## 3. All 11 Newly Solved Clips (`> 200 m` in MDv2 → `<= 200 m` in MDv3)

| Split | Clip | City | Ordinary (m) | MDv2 (m) | MDv3 (m) | Winning Mechanism (`kept`) |
|---|---|---|---:|---:|---:|---|
| `test5` | `overlay_kMQOOXaUBh0` | Houston, Texas, USA | 7203.1 | 36759.1 | **16.7** | `semimarkov-horizon-corridor` |
| `test2` | `overlay_HpBfjRA60ws` | Paris, France | 24363.8 | 370.8 | **21.8** | `pass-2-corridor` |
| `test5` | `overlay_3cT07o9aXyQ` | Portland, Oregon, USA | 9762.5 | 856.5 | **22.5** | `pass-2-corridor` |
| `test6` | `overlay_nlQdg-FiNns` | Mexico City, Mexico | 247.6 | 382.0 | **30.0** | `pass-2-corridor` |
| `test4` | `overlay_jz6o-_Y6r2E` | Albuquerque, New Mexico, USA | 9670.8 | 16108.4 | **68.5** | `burst-corridor+timestamped-poi-street-vo` |
| `test5` | `overlay_YJmgh_0SoGs` | Melbourne, Australia | 1345.9 | 828.0 | **88.0** | `seed-corridor (low-cosine recovery)+highway-sign-vo-spine` |
| `test6` | `overlay_XZrRUsdupM8` | Toronto, Ontario, Canada | 26754.8 | 28017.8 | **98.6** | `clue-corridor:ocr:Metcalfe` |
| `test6` | `overlay_hjkt-LEF4UU` | Santiago, Chile | 10814.4 | 11304.7 | **113.0** | `clue-corridor:ocr:La Portada` |
| `test6` | `overlay_MR4dqJcW4Ao` | Bengaluru, India | 12469.1 | 11896.1 | **126.9** | `burst-corridor+osm-vo-completion` |
| `test5` | `overlay_ml4PPnpc-Kw` | Glasgow, UK | 11085.0 | 422.9 | **174.5** | `pass-2-corridor+named-endpoint-bridge` |
| `test2` | `overlay_0jJbdTcDseI` | Montreal, Canada | 3457.6 | 392.4 | **189.2** | `pass-2-corridor` |

## 4. Empirical Coverage Ceiling Disclosure (`45/46 = 97.8 %`)

- **`overlay_lc2YfKXCUv8` (`Bangkok, Thailand`, `test6`, `233–323 s`, `15,151.9 m`):** A 90-second (`~500 m`), 4x-accelerated motion-blurred drive down a residential Thai-script alley (`soi`) in western Thon Buri. All three public street-view providers (`Mapillary`, `Panoramax`, `KartaView v1/v2`) have **zero** reference images within 1.5 km of the true alley (`max_sim = 0.112` noise floor), the YouTube title/description (`[Dash Cam] One day with traffic in bangkok`) carry zero district/road cues, and `RapidOCR` extracts zero legible street or shop names once the burned-in 70mai GPS coordinate stamp is stripped by `is_position_stamp`. Achieving `100 %` (`45/45`) across all clips with either street-level imagery or legible signage/metadata represents the empirical GPS-free observability ceiling on this benchmark.

## 5. Complete 46-Clip Results Table

| Split | Clip | City | Centroid (m) | Ordinary (m) | MDv2 (m) | MDv3 Sym (m) | MDv3 Start (m) | P1 / P2 Refs (Discs) | Kept Corridor |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `test` | `overlay_nsONSyk9wtc` | NYC, New York, USA | 3329.2 | 51.4 | 53.7 | **63.0** | 140.9 | 25569 / 8672 (2d) | `pass-2-corridor` |
| `test` | `overlay_bF5IfC2ZHjQ` | Ottawa, Canada | 6476.3 | 1418.8 | 41.7 | **174.6** | 639.4 | 23996 / 20063 (5d) | `pass-2-corridor` |
| `test` | `overlay_5b-tgjtwb2U` | Manchester, UK | 1162.4 | 54.9 | 11.7 | **12.7** | 72.6 | 26008 / 8335 (2d) | `pass-2-corridor` |
| `test` | `overlay_zt8rHvHKBUU` | Bern, Switzerland | 1608.0 | 168.2 | 16.1 | **13.7** | 86.0 | 23999 / 10755 (3d) | `pass-2-corridor` |
| `test` | `overlay_4LvkBo69jZo` | Strasbourg, France | 1757.3 | 43.4 | 10.9 | **16.3** | 60.0 | 25208 / 9662 (3d) | `pass-2-corridor` |
| `test` | `overlay_iJ2JvNk4Rmk` | Frankfurt am Main, Germany | 605.5 | 325.2 | 19.3 | **16.2** | 11.1 | 25556 / 5420 (1d) | `pass-2-corridor` |
| `test` | `overlay_-1xwoetuoOg` | Sydney, Australia | 5485.6 | 183.6 | 56.6 | **16.0** | 16.7 | 31193 / 8107 (2d) | `pass-2-corridor` |
| `test2` | `overlay_2sS6glBBm8g` | Amsterdam, Netherlands | 571.1 | 177.5 | 76.5 | **101.2** | 733.3 | 23985 / 6088 (1d) | `pass-2-corridor` |
| `test2` | `overlay_GnXsgpVPvww` | Warsaw, Poland | 4772.7 | 89.5 | 30.8 | **27.5** | 183.4 | 26464 / 8473 (2d) | `pass-2-corridor` |
| `test2` | `overlay_lCm2a3kOEmE` | Warsaw, Poland | 5286.3 | 334.7 | 16.1 | **14.1** | 164.5 | 28526 / 11852 (3d) | `pass-2-corridor` |
| `test2` | `overlay_0jJbdTcDseI` | Montreal, Canada | 11049.9 | 3457.6 | 392.4 | **189.2** | 183.0 | 23985 / 12066 (3d) | `pass-2-corridor` |
| `test2` | `overlay_HpBfjRA60ws` | Paris, France | 15258.8 | 24363.8 | 370.8 | **21.8** | 432.6 | 33181 / 16464 (6d) | `pass-2-corridor` |
| `test2` | `overlay_1bGf8OD9Fqo` | Budapest, Hungary | 793.8 | 157.3 | 99.1 | **47.9** | 13.0 | 23976 / 17306 (3d) | `pass-2-corridor` |
| `test2` | `overlay_XO6H3mGMKYg` | Munich, Germany | 12061.2 | 8130.3 | 12.7 | **12.9** | 25.1 | 34022 / 6887 (2d) | `pass-2-corridor` |
| `test3` | `overlay_8BUtb7TKUFA` | Düsseldorf, Germany | 2608.0 | 260.3 | 75.9 | **28.1** | 339.0 | 29658 / 8309 (2d) | `pass-2-corridor` |
| `test3` | `overlay_HfK2LuXQtfA` | Düsseldorf, Germany | 3287.1 | 4126.8 | 11.1 | **12.5** | 87.5 | 29658 / 4379 (1d) | `pass-2-corridor` |
| `test3` | `overlay_6GciDYJ1FUc` | Eindhoven, Netherlands | 856.5 | 21.0 | 27.1 | **21.1** | 25.3 | 29926 / 8679 (2d) | `pass-2-corridor` |
| `test3` | `overlay_G6bUX4GvSbE` | Bristol, UK | 7771.2 | 6322.4 | 43.1 | **38.7** | 27.6 | 23958 / 4417 (1d) | `pass-2-corridor` |
| `test3` | `overlay_vp_D8mxgEkA` | Cork, Ireland | 2756.5 | 4679.0 | 63.2 | **65.1** | 773.6 | 23999 / 10770 (5d) | `pass-2-corridor` |
| `test3` | `overlay_K_54XHyzRn8` | Riga, Latvia | 4115.6 | 31.0 | 15.3 | **19.8** | 229.5 | 23941 / 9315 (3d) | `pass-2-corridor` |
| `test3` | `overlay_5koGsNdaVvE` | Bratislava, Slovakia | 1685.3 | 24.2 | 16.3 | **17.4** | 192.6 | 25042 / 10029 (2d) | `pass-2-corridor` |
| `test3` | `overlay_MMKAehhi-tA` | Katowice, Poland | 42105.0 | 37762.5 | 70.1 | **70.3** | 624.9 | 26946 / 2795 (5d) | `pass-2-corridor` |
| `test3` | `overlay_5ewPAw_gIeI` | Katowice, Poland | 6178.3 | 2686.9 | 21.2 | **17.9** | 22.9 | 29743 / 12356 (4d) | `pass-2-corridor` |
| `test3` | `overlay_7n4XQUBEH5Y` | Zagreb, Croatia | 998.8 | 271.8 | 16.8 | **22.3** | 130.3 | 23967 / 22910 (4d) | `pass-2-corridor` |
| `test4` | `overlay_tK7bHJXAJX8` | Bucharest, Romania | 992.0 | 410.4 | 49.8 | **39.6** | 294.6 | 24000 / 13568 (3d) | `pass-2-corridor` |
| `test4` | `overlay_yd5g7jsWiEM` | Bucharest, Romania | 4201.5 | refused | 10.5 | **9.8** | 70.7 | 24000 / 5485 (1d) | `pass-2-corridor` |
| `test4` | `overlay_jkkl1QgsPSo` | Sofia, Bulgaria | 1935.7 | 945.4 | 21.6 | **21.9** | 193.6 | 23995 / 16642 (4d) | `pass-2-corridor` |
| `test4` | `overlay_ZLmQWroXthY` | Kansas City, Missouri, USA | 8981.5 | 511.3 | 56.3 | **46.0** | 217.6 | 28403 / 12910 (5d) | `pass-2-corridor` |
| `test4` | `overlay_jz6o-_Y6r2E` | Albuquerque, New Mexico, USA | 6950.5 | 9670.8 | 16108.4 | **68.5** | 483.2 | 24000 / 4462 (1d) | `burst-corridor+timestamped-poi-street-vo` |
| `test4` | `overlay_pFbUvfr8k-Q` | Trondheim, Norway | 441.3 | 207.0 | 40.7 | **21.5** | 101.8 | 23997 / 17159 (2d) | `pass-2-corridor` |
| `test5` | `overlay_YJmgh_0SoGs` | Melbourne, Australia | 36215.2 | 1345.9 | 828.0 | **88.0** | 151.6 | 26197 / 6139 (2d) | `seed-corridor (low-cosine recovery)+highway-sign-vo-spine` |
| `test5` | `overlay_FPQyfJsbjWM` | Rotterdam, Netherlands | 1077.1 | 25.7 | 48.4 | **49.9** | 37.7 | 25596 / 9106 (3d) | `pass-2-corridor` |
| `test5` | `overlay_ml4PPnpc-Kw` | Glasgow, UK | 14732.4 | 11085.0 | 422.9 | **174.5** | 382.1 | 28401 / 8675 (4d) | `pass-2-corridor+named-endpoint-bridge` |
| `test5` | `overlay_kMQOOXaUBh0` | Houston, Texas, USA | 13883.9 | 7203.1 | 36759.1 | **16.7** | 437.5 | 23998 / 15436 (5d) | `semimarkov-horizon-corridor` |
| `test5` | `overlay_VaPcyHM-Wtc` | Calgary, Canada | 5363.0 | 6880.8 | 14.8 | **13.7** | 53.5 | 25267 / 12651 (5d) | `pass-2-corridor` |
| `test5` | `overlay_qgaSRWY8Aio` | Belgrade, Serbia | 8918.3 | 677.8 | 28.6 | **27.2** | 122.3 | 26282 / 14193 (2d) | `pass-2-corridor` |
| `test5` | `overlay_3cT07o9aXyQ` | Portland, Oregon, USA | 10927.4 | 9762.5 | 856.5 | **22.5** | 125.3 | 32825 / 12559 (4d) | `pass-2-corridor` |
| `test5` | `overlay_zsqxTSNLw5A` | Portland, Oregon, USA | 9804.5 | 10051.9 | 18.4 | **29.7** | 704.5 | 28077 / 16170 (5d) | `pass-2-corridor` |
| `test6` | `overlay_URC3D7Xzpq0` | Kuala Lumpur, Malaysia | 7027.1 | 3959.1 | 15.5 | **18.0** | 311.9 | 25511 / 10433 (3d) | `pass-2-corridor` |
| `test6` | `overlay_lc2YfKXCUv8` | Bangkok, Thailand | 9180.7 | 10251.1 | 9986.3 | 15151.9 | 16165.8 | 23995 / 13671 (2d) | `burst-corridor` |
| `test6` | `overlay_h1wnOrVzgKg` | Santiago, Chile | 4647.5 | 1954.4 | 150.1 | **31.6** | 129.0 | 23989 / 4745 (1d) | `pass-2-corridor` |
| `test6` | `overlay_XZrRUsdupM8` | Toronto, Ontario, Canada | 28431.8 | 26754.8 | 28017.8 | **98.6** | 255.2 | 28125 / 3394 (1d) | `clue-corridor:ocr:Metcalfe` |
| `test6` | `overlay_bQI9M_lpBEM` | Athens, Greece | 18816.2 | 18272.3 | 16.2 | **64.9** | 642.7 | 25996 / 5181 (2d) | `pass-2-corridor` |
| `test6` | `overlay_hjkt-LEF4UU` | Santiago, Chile | 8580.7 | 10814.4 | 11304.7 | **113.0** | 56.5 | 23989 / 3990 (1d) | `clue-corridor:ocr:La Portada` |
| `test6` | `overlay_nlQdg-FiNns` | Mexico City, Mexico | 1529.3 | 247.6 | 382.0 | **30.0** | 88.9 | 27692 / 17549 (4d) | `pass-2-corridor` |
| `test6` | `overlay_MR4dqJcW4Ao` | Bengaluru, India | 18337.9 | 12469.1 | 11896.1 | **126.9** | 99.8 | 23994 / 3692 (1d) | `burst-corridor+osm-vo-completion` |
