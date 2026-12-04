# External Literature & System Baselines Comparison (`N=66`, splits: `test, test2, test3, test4, test5, test6, test7`)

| Method | `<= 25 m` | `<= 50 m` | `<= 100 m` | `<= 200 m` (95% CI) | Median (m) | p90 (m) | MDv3 Gains/Losses (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| City-Centroid Prior (0-Vision Nominatim Geocode) | 0/66 (0.0%) | 0/66 (0.0%) | 0/66 (0.0%) | **0/66 (0.0%)** [0.0–5.5%] | 6327.3 | 25479.3 | +57/-0 (0.00e+00) |
| OrienterNet BEV (±96 m Canvas Upper Bound @ City Centroid) | 0/66 (0.0%) | 0/66 (0.0%) | 0/66 (0.0%) | **0/66 (0.0%)** [0.0–5.5%] | 6205.8 | 25349.7 | +57/-0 (0.00e+00) |
| Ordinary Monocular-OSM (VO Road-Graph Shape + Sparse Priors) | 3/66 (4.5%) | 7/66 (10.6%) | 10/66 (15.2%) | **14/66 (21.2%)** [13.1–32.5%] | 1954.4 | 17563.6 | +43/-0 (0.00e+00) |
| MegaLoc Global Top-1 Spatial Mode (AnyLoc/MegaLoc Point Prior) | 0/66 (0.0%) | 0/66 (0.0%) | 0/66 (0.0%) | **2/66 (3.0%)** [0.8–10.4%] | 900.2 | 16700.9 | +55/-0 (0.00e+00) |
| MegaLoc Per-Frame Argmax + Median Smooth (No Sequence DP) | 0/66 (0.0%) | 0/66 (0.0%) | 1/66 (1.5%) | **4/66 (6.1%)** [2.4–14.6%] | 2172.4 | 16095.2 | +53/-0 (0.00e+00) |
| MegaLoc + Metro Topological Viterbi (24k Pass-1 Only) | 6/66 (9.1%) | 20/66 (30.3%) | 34/66 (51.5%) | **38/66 (57.6%)** [45.6–68.8%] | 88.0 | 27542.6 | +19/-0 (2.00e-06) |
| Metro-Dense v2 (2-Pass Coarse-to-Fine VPR, N=46) | 17/46 (37.0%) | 25/46 (54.3%) | 33/46 (71.7%) | **34/46 (73.9%)** [59.7–84.4%] | 45.8 | 10645.5 | +11/-0 (4.88e-04) |
| Metro-Dense v3 (Ours — Full Hybrid VPR + Symbolic-VO) | 31/66 (47.0%) | 43/66 (65.2%) | 50/66 (75.8%) | **57/66 (86.4%)** [76.1–92.7%] | 27.8 | 541.8 | — |
