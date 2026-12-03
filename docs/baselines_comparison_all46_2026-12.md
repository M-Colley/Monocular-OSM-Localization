# External Literature & System Baselines Comparison (`N=46`, splits: `test, test2, test3, test4, test5, test6`)

| Method | `<= 25 m` | `<= 50 m` | `<= 100 m` | `<= 200 m` (95% CI) | Median (m) | p90 (m) | MDv3 Gains/Losses (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| City-Centroid Prior (0-Vision Nominatim Geocode) | 0/46 (0.0%) | 0/46 (0.0%) | 0/46 (0.0%) | **0/46 (0.0%)** [0.0–7.7%] | 5324.6 | 16798.3 | +45/-0 (0.00e+00) |
| OrienterNet BEV (±96 m Canvas Upper Bound @ City Centroid) | 0/46 (0.0%) | 0/46 (0.0%) | 0/46 (0.0%) | **0/46 (0.0%)** [0.0–7.7%] | 5199.7 | 16681.9 | +45/-0 (0.00e+00) |
| Ordinary Monocular-OSM (VO Road-Graph Shape + Sparse Priors) | 2/46 (4.3%) | 5/46 (10.9%) | 8/46 (17.4%) | **12/46 (26.1%)** [15.6–40.3%] | 1345.9 | 11915.5 | +33/-0 (0.00e+00) |
| MegaLoc Global Top-1 Spatial Mode (AnyLoc/MegaLoc Point Prior) | 0/46 (0.0%) | 0/46 (0.0%) | 0/46 (0.0%) | **2/46 (4.3%)** [1.2–14.5%] | 873.5 | 12115.5 | +43/-0 (0.00e+00) |
| MegaLoc Per-Frame Argmax + Median Smooth (No Sequence DP) | 0/46 (0.0%) | 0/46 (0.0%) | 1/46 (2.2%) | **3/46 (6.5%)** [2.2–17.5%] | 2071.4 | 8045.5 | +42/-0 (0.00e+00) |
| MegaLoc + Metro Topological Viterbi (24k Pass-1 Only) | 5/46 (10.9%) | 15/46 (32.6%) | 26/46 (56.5%) | **29/46 (63.0%)** [48.6–75.5%] | 72.6 | 13308.5 | +16/-0 (1.50e-05) |
| Metro-Dense v2 (2-Pass Coarse-to-Fine VPR, N=46) | 17/46 (37.0%) | 25/46 (54.3%) | 33/46 (71.7%) | **34/46 (73.9%)** [59.7–84.4%] | 45.8 | 10645.5 | +11/-0 (4.88e-04) |
| Metro-Dense v3 (Ours — Full Hybrid VPR + Symbolic-VO) | 21/46 (45.7%) | 32/46 (69.6%) | 39/46 (84.8%) | **45/46 (97.8%)** [88.7–99.6%] | 27.8 | 120.0 | — |
