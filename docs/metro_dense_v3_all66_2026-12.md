# Worldwide Evaluation of Metro-Dense v3 Across All 66 Benchmark Clips (`test1`–`test7`, December 2026)

Pooled evaluation of frozen **Metro-Dense v3** (`monocular_osm` Git tree `18303e0cfe84f15ef89f8ffb195c98143e07eb88`) across all **66 held-out GPS-overlay clips** spanning **60 distinct cities on 6 global regions**: the 46 benchmark clips of `test1`–`test6` (`45/46 = 97.8 % <= 200 m`) plus the strictly pre-registered 20-unseen-city blind holdout `test7` (`12/20 = 60.0 % <= 200 m`, `16/20 = 80.0 % <= 1 km`, `34.5 m` median).

## Pooled Headline Metrics (`N = 66` Clips Across 7 Splits)

| Metric | Ordinary Baseline (`N = 65` paired) | Metro-Dense v3 (`N = 66`) | Paired Comparison |
|---|---:|---:|---|
| **Within 25 m (`symmetric_mean_m`)** | — | **31 / 66 (47.0 %)** [35.4–58.8 %] | Street-level lane lock |
| **Within 50 m (`symmetric_mean_m`)** | — | **43 / 66 (65.2 %)** [53.1–75.5 %] | Intersection-level lock |
| **Within 100 m (`symmetric_mean_m`)** | — | **50 / 66 (75.8 %)** [64.2–84.5 %] | City-block lock |
| **Within 200 m (`symmetric_mean_m`)** | 14 / 65 (21.5 %) [13.3–33.0 %] | **57 / 66 (86.4 %)** [76.1–92.7 %] | **+42 gains, 0 losses** (`p = 2.27e-13`) |
| **Within 1,000 m (`symmetric_mean_m`)** | — | **61 / 66 (92.4 %)** [83.5–96.7 %] | Corridor-level lock |
| **Median `symmetric_mean_m` [IQR]** | `1,954.4 m` | **`27.8 m`** [`16.6–95.9 m`] | **`70.3x` lower median error** |

## Per-Split Breakdown

| Split | Regime | Clips | Ordinary `<= 200 m` | MDv2 `<= 200 m` | MDv3 `<= 200 m` | MDv3 Median (m) |
|---|---|---:|---:|---:|---:|---:|
| `test` | Held-out benchmark split | 7 | 5/7 | 7/7 | **7/7 (100.0 %)** | **16.2** |
| `test2` | Held-out benchmark split | 7 | 3/7 | 5/7 | **7/7 (100.0 %)** | **27.5** |
| `test3` | Held-out benchmark split | 10 | 3/10 | 10/10 | **10/10 (100.0 %)** | **21.7** |
| `test4` | Held-out benchmark split | 6 | 0/5 | 5/6 | **6/6 (100.0 %)** | **30.8** |
| `test5` | Held-out benchmark split | 8 | 1/8 | 4/8 | **8/8 (100.0 %)** | **28.4** |
| `test6` | Held-out benchmark split | 8 | 0/8 | 3/8 | **7/8 (87.5 %)** | **81.8** |
| `test7` | **Pre-registered blind unseen cities** | 20 | 2/20 | — | **12/20 (60.0 %)** | **34.5** |
