# Metro-Dense v3: Worldwide Sub-200 m Monocular Dashcam Localization from OpenStreetMap and Open Street-Level Imagery

> **Manuscript Companion (December 2026)** — Camera-ready 8-page IEEE LaTeX source & vector PDF figures: [`paper/main.tex`](../paper/main.tex) | Target Venues: *IEEE Robotics and Automation Letters (RA-L) / ICRA / IROS / CVPR*  
> **Code & Frozen Benchmark Provenance:** `monocular_osm` Git tree `18303e0cfe84f15ef89f8ffb195c98143e07eb88` (v3) and `e73bed934d8693b2dc15704c264c58386d277aa3` (v4) | Pre-registration: [preregistered_rules.json](../benchmarks/preregistered_rules.json) (`test7_blind_holdout_2026_12`, `test8_blind_holdout_2026_12`)

---

## Abstract

Localizing an uncalibrated monocular dashcam video within an entire metropolitan area (`20–60 km` span) using only public OpenStreetMap (OSM) data and crowd-sourced street-level imagery remains an open challenge: local Bird's-Eye-View (BEV) neural matchers such as OrienterNet require an initial prior within `±100 m`, while standard visual place recognition (VPR) collapses under downtown sampling bias, suburban coverage gaps, nighttime/glare degradation, and unmapped residential corridors. We present **Metro-Dense v3**, a hybrid hierarchical VPR, symbolic scene-text, and visual-odometry (VO) road-graph localization system that bridges city-scale ambiguity down to street-level route precision without GPS priors or proprietary maps. Metro-Dense v3 introduces: (1) coarse-first hierarchical spatial subsampling (`500 m → 25 m`) across a `20 km` metropolitan pool augmented with open providers (Mapillary, Panoramax, KartaView v2) and additive suburb/OCR seeds; (2) sky/hood-stripped horizon DINOv2 embeddings coupled with a heading-consistent Semi-Markov corridor decoder; (3) suburb-scoped and corroborated multilingual OCR street/highway clues; (4) OSRM highway sign-pair spines and co-occurring street–POI intersection walks aligned via 2-stage Kendall Procrustes VO; (5) start-locked OSM road-graph VO completion and named-endpoint Procrustes bridging across unmapped road segments; and (6) displaced-frame similarity-canyon clamping. Across our `46`-clip multi-continent benchmark (`test1`–`test6`), Metro-Dense v3 localizes **`45/46` (`97.8%`) routes within `<= 200 m`** (`27.8 m` median symmetric error; `0` regressions vs. `12/45 = 26.7%` ordinary baseline, McNemar $p = 2.33 \times 10^{-10}$), failing only on a single Bangkok alley with zero street-view imagery across all providers. Crucially, on a strictly **pre-registered, frozen-code blind holdout of `20` newly screened videos across `20` unseen cities on `6` global regions (`test7`)**, Metro-Dense v3 achieves **`12/20` (`60.0%`) `<= 200 m`**, **`10/20` (`50.0%`) `<= 25 m`**, and **`16/20` (`80.0%`) `<= 1 km`** with a **`34.5 m` median error** versus **`2/20` (`10.0%`, `3,766.2 m` median)** for the paired baseline (`+10 / -0`, exact McNemar $p = 9.77 \times 10^{-4}$), while its pre-registered cosine confidence gate ($\tau = 0.162$) separates sub-kilometre corridor locks (`16/16`) from out-of-disc drives (`4/4`) with **`AUROC = 1.000`**. Pooled across all **`N = 66` clips in `57` cities worldwide**, Metro-Dense v3 reaches **`57/66` (`86.4%`) `<= 200 m`**, **`61/66` (`92.4%`) `<= 1 km`**, and **`27.8 m` median route error** (`+42 / -0` vs. ordinary, $p = 2.27 \times 10^{-13}$), with leave-one-out ablations confirming strictly positive gains (`+1` to `+19` clips, `0` losses) from every module.

---

## 1. Introduction

Given an arbitrary consumer dashcam clip and only the name of the city (e.g., `"Nagoya, Japan"`, `"Boston, Massachusetts, USA"`, or `"São Paulo, Brazil"`), can an autonomous system recover the vehicle's metric trajectory on OpenStreetMap within `200 m` anywhere in the world—without GNSS, camera intrinsics, LiDAR, or proprietary Google Street View databases?

Existing approaches leave a wide **scale gap** between *coarse global retrieval* and *fine metric alignment*:
1. **Local Neural BEV-to-OSM Registration** (OrienterNet [1], BevSplat): achieves `2–15 m` metric accuracy when initialized inside a `192 × 192 m` (`±96 m`) map canvas, but exhibits `0%` convergence when initialized at a city centroid (`5–30 km` away).
2. **Global Point-Based VPR** (CosPlace [2], EigenPlaces [3], AnyLoc [4], MegaLoc [5]): excels on curated downtown benchmarks, yet fails in unconstrained city-wide dashcam localization for four structural reasons:
   - *Spatial sampling collapse:* naive API fetches cap out on multi-traverse downtown freeways, starving single-traverse residential streets `8–20 km` away.
   - *Perceptual aliasing & illumination shift:* sky/hood glare, nighttime driving, and repetitive highway barriers drop single-frame cosine similarities into the noise floor (`0.11–0.15`).
   - *Partial or zero crowd-sourced coverage:* outside Western city centers, crowd-sourced street-view sequences frequently terminate mid-route or vanish altogether on suburban arterials.
   - *Geographic framing & geocoder ambiguity:* uploads named after a metropolis are often filmed in satellite municipalities `20–57 km` from the city hall—or suffer catastrophic city-geocoder homonyms (e.g., Nominatim resolving `"São Paulo, Brazil"` to a rural hamlet in Pará `2,475 km` away in the Amazon).

We close this metropolitan scale gap with **Metro-Dense v3**, a leak-free, single-GPU localization architecture validated across **`66` real-world GPS-stamped dashcam clips spanning `57` distinct cities across Europe, North America, Asia, Latin America, Middle East & Africa, and Oceania**.

### Summary of Contributions
1. **Unified Hierarchical VPR + Symbolic-VO Architecture:** Seven complementary, zero-regression modules combining coarse-first `20 km` multi-provider VPR, horizon-cropped multi-view scoring, Semi-Markov topological decoding, corroborated multilingual scene-text anchoring, and Kendall Procrustes VO road-graph completion/bridging.
2. **Pre-Registered Unseen-City Blind Generalization (`test7`, `N = 20`):** Prior to any video search, download, or localization, we cryptographically froze the `monocular_osm` codebase (`18303e0c`) and city-screening protocol (`sha256: ea344c9c...`), evaluating `20` unseen cities once without tuning: `60.0% <= 200 m` (`50.0% <= 25 m`, `80.0% <= 1 km`, `34.5 m` median) vs. `10.0%` (`3,766.2 m` median) baseline ($p = 9.77 \times 10^{-4}$), and `AUROC = 1.000` selective abstention at pre-registered $\tau = 0.162$.
3. **Complete `N = 66` Ablation & External Baselines Suite:** Head-to-head evaluation against 7 external/system baselines and 10 leave-one-out module ablations across all `66` clips, proving every module contributes net gains with **zero regressions (`-0`)**.
4. **Empirical Observability Ceiling & Self-Healing Case Analysis:** Exact physical characterization of out-of-disc (`>20 km`) vs. zero-coverage ceilings, plus demonstration of autonomous recovery from a `2,475 km` Nominatim city-centroid failure (`São Paulo` localized to **`11.0 m`**).

---

## 2. Related Work

- **Visual Place Recognition (VPR) & Sequence SLAM:** NetVLAD [6], CosPlace [2], EigenPlaces [3], AnyLoc [4], and MegaLoc [5] learn discriminative global descriptors (DINOv2-SALAD / BoQ aggregations). SeqSLAM [7] and topological hidden Markov / Viterbi decoders [8] enforce temporal smoothness over fixed reference graphs. Unlike curated street-view benchmarks where every query has a dense database match within `25 m`, crowd-sourced Mapillary/KartaView/Panoramax databases over `1,200+ km²` metropolitan areas are highly anisotropic, requiring hierarchical spatial deduplication, multi-provider fusion, and frontier expansion.
- **Cross-View & Map-Based Localization:** OrienterNet [1] projects monocular features into a metric BEV grid matched against vector OSM tiles, achieving meter-level accuracy within a `±96 m` local search window. Pure trajectory-shape matching on OSM road graphs (Brubaker et al. [9], Floros et al. [10]) aligns monocular VO turns to road topology without imagery, but suffers combinatorial ambiguity on grid networks (`NYC`, `Chicago`, `Phoenix`) and scale drift on straight arterials. Metro-Dense v3 unifies topological VPR, scene-text anchors, and metric VO–OSM shape matching so each modality resolves the failure modes of the others.
- **Scene-Text & Symbolic Geolocation:** Reading street signs and storefront POIs has been studied inside small known maps [11]. At metropolitan scale, raw OCR produces massive false positives (directional signs naming distant cities, brand chains with 50+ branches, license-plate fragments). Our corroboration rules—suburb-scoped street lookup, co-occurring street+POI graph walks, and timestamped highway town-pair spines—eliminate uncorroborated single-token false gates.

---

## 3. Problem Formulation

An input submission consists solely of:
1. A monocular RGB video stream $\mathcal{V} = \{(I_k, t_k)\}_{k=1}^{K}$ over an evaluation window $[t_{\text{start}}, t_{\text{end}}]$ (typically `60–600 s`),
2. A user-level city string $C$ (verified fair: $C$ or its native endonym must appear in the upload's public title/description), and
3. Optional public upload metadata $(M_{\text{title}}, M_{\text{desc}})$.

**Strict Zero-Leakage Invariant:** No GPS metadata, no ground-truth bounding disc (`--osm-around`), no ground-truth route length (`--estimated-length-m`), and no burned-in dashboard coordinate stamps (`is_position_stamp` stripped before any text consumer) ever enter the pipeline (`assert_leak_free` enforced on every invocation).

Given predicted polyline $\hat{P} = \{(\hat{\phi}_m, \hat{\lambda}_m)\}_{m=1}^{M}$ and ground-truth GPS polyline $G = \{(\phi_n, \lambda_n)\}_{n=1}^{N}$ resampled at `10 m` arc-length intervals ($\tilde{P}, \tilde{G}$), our primary metric is the **symmetric mean route error**:

$$
E_{\text{sym}}(\hat{P}, G) = \frac{1}{2|\tilde{G}|}\sum_{g \in \tilde{G}} \min_{p \in \tilde{P}} d_{\text{geo}}(g, p) + \frac{1}{2|\tilde{P}|}\sum_{p \in \tilde{P}} \min_{g \in \tilde{G}} d_{\text{geo}}(p, g)
$$

where $d_{\text{geo}}$ is WGS-84 geodesic distance in metres. A clip succeeds at threshold $\delta \in \{25, 50, 100, 200, 1000\}\text{ m}$ iff $E_{\text{sym}}(\hat{P}, G) \le \delta$.

---

## 4. Method: Metro-Dense v3 Architecture

```mermaid
flowchart TD
    A["Input: Dashcam Video + City Name C"] --> B["Stage 1: Coarse-First 20 km Multi-Provider Pool\n(Mapillary + Panoramax + KartaView v2, 500m->25m Pyramid)"]
    A --> C["Frame RapidOCR + Metadata Suburb Seeds\n(GPS Stamps Stripped, Extent-Adaptive Discs)"]
    C --> B
    B --> D["Stage 2: Multi-View + Sky/Hood-Stripped Horizon MegaLoc\n& Tiled Exact GPU Viterbi (Pass 1)"]
    D --> E["Stage 3: Multi-Hypothesis Pass-2 Corridor Pool\n(Pass-1 Track + Semi-Markov Horizon + 5-Frame Burst + Scoped OCR + Frontier Ext)"]
    E --> F{"Corridor Lock & Coverage Gate"}
    F -- "Dense Continuous Lock" --> I["Stage 5: Displaced-Frame Similarity-Canyon Clamp"]
    F -- "Night Highway Sign Pair" --> G["Stage 4a: OSRM Sign-Pair Spine + 2-Stage Kendall VO"]
    F -- "Street + POI Co-Occurrence" --> H["Stage 4b: Bidirectional OSM Graph VO Walk"]
    F -- "Partial Map / Named Endpoint" --> J["Stage 4c: Start-Locked OSM VO Completion & Endpoint Bridge"]
    G --> I
    H --> I
    J --> I
    I --> K["Output Route + Calibrated Confidence (tau = 0.162)"]
```

### 4.1 Coarse-First Hierarchical Spatial Pyramid & Multi-Provider Augmentation (Idea 1)
To cover a `20 km` metropolitan radius ($\sim 1{,}256\text{ km}^2$) under a `24,000`-reference budget without downtown collapse, we replace flat `25 m` spatial deduplication with a coarse-first spatial pyramid over radii $r \in \{500, 200, 100, 50, 25\}\text{ m}$. References are greedily admitted from coarsest to finest tier, guaranteeing every mapped suburban arterial receives at least one anchor every `500 m` before downtown corridors densify to `25 m`. Uploader-named suburbs/landmarks (resolved up to `60 km` out with OSM polygon extent-adaptive radii up to `9.5 km`, `cap = 4,500`) and corroborated frame-OCR place seeds are merged **additively** into the Pass-1 pool rather than clamping the search disc. Whenever primary Mapillary coverage is sparse (`< 300` refs) or Pass-1 median cosine falls below `0.160`, open **Panoramax** and **KartaView v2** pools are automatically queried and merged if they expand sparse coverage or raise median track cosine by $\ge +0.005$.

### 4.2 Sky/Hood-Stripped Horizon Embeddings & Semi-Markov Corridor Decoding (Ideas 2 & 2b)
Low-sun glare, large dashboard hoods, and nighttime skies corrupt full-frame global descriptors. For each sampled query frame $q \in \{1,\dots,Q\}$ ($Q \le 80$), we extract both a standard 3-crop lateral perspective ensemble $\mathbf{e}_q^{\text{std}}$ and a 4-view **horizon-band** ensemble $\mathbf{e}_q^{\text{hor}}$ cropped strictly to vertical road/facade band $y \in [0.22H, 0.72H]$. Under dark or high-glare conditions, similarities blend adaptively:

$$
S_{q,j} = (1 - \alpha_q)\,\langle \mathbf{e}_q^{\text{std}}, \mathbf{r}_j \rangle + \alpha_q\,\langle \mathbf{e}_q^{\text{hor}}, \mathbf{r}_j \rangle
$$

On the `24k–35k` Pass-1 pool, we run tiled exact GPU Viterbi decoding under physical transition speed bounds:

$$
\hat{z}_{1:Q} = \arg\max_{z_{1:Q}} \sum_{q=1}^{Q} S_{q, z_q} - \sum_{q=2}^{Q} \psi\!\left(d_{\text{geo}}(x_{z_{q-1}}, x_{z_q}), \Delta t_q\right)
$$

When single-step transitions get trapped at unmapped gaps or glare bursts, a **Semi-Markov keyframe DAG** over top-$K$ horizon candidates (`K = 48` per subsampled keyframe) enforces multi-step heading consistency along road corridors, proposing an independent Pass-2 corridor hypothesis alongside a **5-frame Rank-#1 burst detector** that captures brief (`30–45 s`) mapped entries into otherwise unmapped districts.

### 4.3 Suburb-Scoped OCR Clues & Frontier Extension (Idea 3)
Pass-2 densifies up to `8` overlapping corridor discs (`r = 2,500–3,000 m`, `8 m` deduplication) along the Pass-1 track, Semi-Markov track, and corroborated **OCR street/highway clues** (requiring multi-frame repetition, known suburb scoping when outer municipalities are named, or multi-sign highway prefix corroboration via Photon). If a decoded Pass-2 track presses within `450 m` of the union of fetched discs (`>= 3` frontier frames), **Corridor Frontier Extension** iteratively fetches continuation discs along the heading vector so `8–16 km` highway drives never clip at disc boundaries.

### 4.4 Symbolic–VO Road-Graph Fusion & Unmapped Corridor Completion (Ideas 4, 5, 6)
When visual cosine remains weak or street-view imagery covers only a fraction of the drive, three geometric-symbolic stages engage:
1. **Night Highway Sign-Pair OSRM Spine + VO (Idea 4):** Timestamped pairs of roadside town/exit signs $(A, t_A), (B, t_B)$ consistent with highway travel (`15–38 m/s`) query an OSRM motorway polyline, extrapolated over $[t_{\text{start}}, t_{\text{end}}]$ via 2-stage similarity Kendall Procrustes alignment of monocular optical-flow VO.
2. **Co-Occurring Street + POI Intersection Walk (Idea 5):** When an OSM street suffix and a named retail/landmark POI co-occur within `25 s` (`<= 450 m`), road-graph walks through that intersection are scored jointly by bidirectional VO shape error and Pass-1 VPR cosine.
3. **Partial-Coverage OSM+VO Completion & Named-Endpoint Bridging (Idea 6):** When early frames lock cleanly (`peak >= 0.25`) before entering an unmapped zone, start-restricted OSM road-graph walks (`<= 350 m` of locked VPR anchors) complete the unmapped trajectory via VO turn matching. Conversely, when an upload names a terminal landmark (`450 m` OSM ring) beyond street-view coverage, shortest-path road-graph candidates from stable VPR anchors are filtered by global (`<= 0.42`) and segment (`<= 0.25`) Kendall Procrustes VO error.

### 4.5 Displaced-Frame Similarity-Canyon Clamping & Selective Confidence (Idea 7)
Stationary fade-in/fade-out boundaries or mid-route tunnels produce similarity canyons ($S_q < 0.145$) where unconstrained argmax/Viterbi drifts `1–10 km` off-corridor. Idea 7 measures displacement solely across **moving** frames ($\ge 25\text{ m}$ step), clamping low-similarity prefix/suffix tails (`< 0.165`) and interpolating across interior canyons anchored at both ends (`>= 0.185`). Finally, the pre-registered Pass-2 median cosine threshold $\tau = 0.162$ serves as a zero-parameter selective abstention gate.

---

## 5. Experimental Setup & Pre-Registered Blind Protocol

### 5.1 Dataset Composition (`N = 66` Held-Out Clips Across `57` Cities)
All `66` evaluation clips belong to the `overlay` fleet ([manifest.json](../benchmarks/manifest.json)): Dashcam uploads with burned-in GPS coordinates extracted offline into ground-truth polylines (`12–121` timestamped fixes per clip) and strictly masked/stripped from all pipeline text channels:
- **Benchmark Splits `test1`–`test6` (`N = 46` clips, `37` cities):** Incrementally collected multi-continent splits spanning Europe, North America, Asia, Latin America, and Oceania ([metro_dense_v3_all46_2026-11.md](metro_dense_v3_all46_2026-11.md)). *Disclosure:* While zero GT coordinates or clip-specific constants ever entered the codebase, `Metro-Dense v3`'s architectural modules were designed after observing failure modes across `test1`–`test6`.
- **Pre-Registered Unseen-City Blind Holdout `test7` (`N = 20` clips, `20` unseen cities, `6` global regions):** To eliminate any adaptive overfitting concern, we registered rule `test7_blind_holdout_2026_12` in [preregistered_rules.json](../benchmarks/preregistered_rules.json) and committed `selection_preregistration.json` (`sha256: ea344c9c...`, commit `225ecd0`) **before** executing a single YouTube query or downloading any frame:
  - `90` candidate cities unseen in `dev` and `test1`–`test6`, interleaved round-robin across **Europe (5)**, **North America (5)**, **Asia (4)**, **Latin America (2)**, **Middle East & Africa (2)**, and **Oceania (2)** (`max_per_city = 1`, `target = 20`).
  - Automated QC (`benchmarks/test7_screen/drive.py`) accepted the first `20` videos passing deterministic GPS-stamp continuity checks (`>= 10` fixes, `>= 500 m` path, `< 50 m/s` jump check).
  - `monocular_osm/` remained **100% byte-frozen** at tree `18303e0cfe84f15ef89f8ffb195c98143e07eb88` (`dirty: False`, commit `0f9f240959`) throughout all `40` blind runs (`20` `mdv3_test7` + `20` `ord_test7`).

---

## 6. Main Results & Unseen-City Blind Generalization

### Table 1: Performance Across Benchmark Regimes (`test1`–`test6`, Blind `test7`, and Pooled `N = 66`)

| Evaluation Split / Regime | Clips ($N$) | Cities | Ordinary `<= 200 m` | MDv3 `<= 25 m` | MDv3 `<= 50 m` | MDv3 `<= 100 m` | MDv3 `<= 200 m` [Wilson 95% CI] | MDv3 `<= 1 km` | Ord Med (m) | MDv3 Med (m) | Paired Gains / Losses ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test1`–`test6`** (6 multi-continent splits) | 46 | 37 | 12/45 (26.7%) | 21/46 (45.7%) | 32/46 (69.6%) | 39/46 (84.8%) | **45/46 (97.8%)** [88.7–99.6%] | 45/46 (97.8%) | 1,345.9 | **27.8** | **+32 / -0** ($2.33 \times 10^{-10}$) |
| **`test7` Blind Holdout** (All 20 unseen cities) | 20 | 20 | 2/20 (10.0%) | **10/20 (50.0%)** | **11/20 (55.0%)** | **11/20 (55.0%)** | **12/20 (60.0%)** [38.7–78.1%] | **16/20 (80.0%)** | 3,766.2 | **34.5** | **+10 / -0** ($9.77 \times 10^{-4}$) |
| ↳ *`test7` In-Metro Subset (`<= 20 km` of city)* | *16* | *16* | *2/16 (12.5%)* | *9/16 (56.2%)* | *10/16 (62.5%)* | *11/16 (68.8%)* | ***11/16 (68.8%)*** *[44.4–85.8%]* | ***14/16 (87.5%)*** | *2,726.4* | ***21.2*** | ***+9 / -0*** ($1.95 \times 10^{-3}$) |
| ↳ *`test7` Selective Confident (`pass2_sim >= 0.162`)* | *16* | *16* | *2/16 (12.5%)* | *10/16 (62.5%)* | *11/16 (68.8%)* | *11/16 (68.8%)* | ***12/16 (75.0%)*** *[50.5–89.8%]* | ***16/16 (100.0%)*** | *2,726.4* | ***21.2*** | ***+10 / -0*** (`AUROC = 1.000`) |
| **Pooled Worldwide Total (`test1`–`test7`)** | **66** | **57** | **14/65 (21.5%)** | **31/66 (47.0%)** | **43/66 (65.2%)** | **50/66 (75.8%)** | **57/66 (86.4%)** [76.1–92.7%] | **61/66 (92.4%)** | **1,954.4** | **27.8** | **+42 / -0** ($2.27 \times 10^{-13}$) |

### Key Findings on Blind Unseen Cities (`test7`)
1. **109× Median Error Reduction & Zero Regressions:** On untouched `test7` videos, Metro-Dense v3 reduces median symmetric error from `8,585.1 m` (city centroid) and `3,766.2 m` (ordinary) to **`34.5 m`**—improving `18/20` clips (`17` wins / `1` loss / `2` ties at the 10% band, sign-test $p = 7.2 \times 10^{-5}$, Wilcoxon log-ratio $p = 8.0 \times 10^{-5}$) with **zero losses across `200 m`** (`Auckland 24.8 → 15.2 m`, `Austin 35.1 → 21.7 m`).
2. **Half of All Blind Unseen Cities Localized Within `<= 25 m`:** Ten unseen cities across all 6 global regions locked onto the exact road lane (`<= 25 m`): `Helsinki` (`8.0 m`), `São Paulo` (`11.0 m`), `Boston` (`13.4 m`), `Barcelona` (`13.8 m`), `Nagoya` (`15.1 m`), `Auckland` (`15.2 m`), `Johor Bahru` (`16.5 m`), `Curitiba` (`20.6 m`), `Austin` (`21.7 m`), and `Abu Dhabi` (`25.0 m`), followed by `Rome` (`44.0 m`) and `Las Vegas` (`100.9 m`, `20.3 m` GT→pred).
3. **Perfect Zero-Shot Selective Calibration (`AUROC = 1.000` at $\tau = 0.162$):** Every single blind clip with `pass2_sim >= 0.162` (`16/16`, `0.163–0.284`) localized within `<= 765 m` (`12/16 <= 200 m`, `13/16 <= 250 m`), whereas all `4/4` clips with `pass2_sim < 0.162` (`0.136–0.156`) were genuine out-of-disc/intercity misses (`> 3.8 km`).

---

## 7. External Literature & System Baselines (`N = 66`)

Table 2 compares Metro-Dense v3 head-to-head against prior-free, local BEV, global point-retrieval, frame-wise VPR, sequence-VPR, and road-graph shape baselines across all `66` clips ([baselines_comparison_all66_2026-12.md](baselines_comparison_all66_2026-12.md)).

| Method / Baseline Family | `<= 25 m` | `<= 50 m` | `<= 100 m` | `<= 200 m` [Wilson 95% CI] | Median (m) | p90 (m) | MDv3 Gains / Losses ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| City-Centroid Prior (0-Vision Nominatim Geocode) | 0/66 (0.0%) | 0/66 (0.0%) | 0/66 (0.0%) | **0/66 (0.0%)** [0.0–5.5%] | 6,327.3 | 25,479.3 | +57 / -0 ($<10^{-16}$) |
| OrienterNet BEV (`±96 m` Oracle Canvas Bound @ Centroid) [1] | 0/66 (0.0%) | 0/66 (0.0%) | 0/66 (0.0%) | **0/66 (0.0%)** [0.0–5.5%] | 6,205.8 | 25,349.7 | +57 / -0 ($<10^{-16}$) |
| MegaLoc Global Top-1 Spatial Mode (AnyLoc/MegaLoc Point Prior) [4,5] | 0/66 (0.0%) | 0/66 (0.0%) | 0/66 (0.0%) | **2/66 (3.0%)** [0.8–10.4%] | 900.2 | 16,700.9 | +55 / -0 ($<10^{-16}$) |
| MegaLoc Per-Frame Argmax + Median Smooth (No Sequence DP) [5] | 0/66 (0.0%) | 0/66 (0.0%) | 1/66 (1.5%) | **4/66 (6.1%)** [2.4–14.6%] | 2,172.4 | 16,095.2 | +53 / -0 ($<10^{-15}$) |
| Ordinary Monocular-OSM (VO Road-Graph Shape + Sparse VPR) [9] | 3/66 (4.5%) | 7/66 (10.6%) | 10/66 (15.2%) | **14/66 (21.2%)** [13.1–32.5%] | 1,954.4 | 17,563.6 | +43 / -0 ($1.14 \times 10^{-13}$) |
| MegaLoc + Metro Topological Viterbi (`24k` Pass-1 Only) [5,8] | 6/66 (9.1%) | 20/66 (30.3%) | 34/66 (51.5%) | **38/66 (57.6%)** [45.6–68.8%] | 88.0 | 27,542.6 | +19 / -0 ($2.00 \times 10^{-6}$) |
| Metro-Dense v2 (2-Pass Coarse-to-Fine VPR, $N=46$) | 17/46 (37.0%) | 25/46 (54.3%) | 33/46 (71.7%) | **34/46 (73.9%)** [59.7–84.4%] | 45.8 | 10,645.5 | +11 / -0 ($4.88 \times 10^{-4}$) |
| **Metro-Dense v3 (Ours — Full Hybrid VPR + Symbolic–VO)** | **31/66 (47.0%)** | **43/66 (65.2%)** | **50/66 (75.8%)** | **57/66 (86.4%)** [76.1–92.7%] | **27.8** | **541.8** | — |

> [!IMPORTANT]
> **Bridging Global VPR to Local Neural BEV Matchers:** Even an *oracle* local BEV matcher inside OrienterNet's `±96 m` city-centroid tile achieves `0/66` (`6,205.8 m` median) because real urban/suburban drives occur a median `6.3 km` from city hall. Conversely, cascading OrienterNet's `±96 m` canvas onto **Metro-Dense v3** places **`50/66` (`75.8%`)** of worldwide clips directly inside OrienterNet's sub-`100 m` metric convergence basin (`57/66 = 86.4%` within a `±200 m` tile).

---

## 8. Leave-One-Out Module Ablation Study (`N = 66` and `N = 46`)

To verify that every component of Metro-Dense v3 is necessary and non-harmful, we disabled each module one at a time across all `66` clips ([ablation_mdv3_all66_2026-12.md](ablation_mdv3_all66_2026-12.md); `46`-clip breakdown in [ablation_mdv3_all46_2026-12.md](ablation_mdv3_all46_2026-12.md)).

| Leave-One-Out Variant | `N=46` `<=200m` | `N=66` `<= 25 m` | `N=66` `<= 50 m` | `N=66` `<= 100 m` | `N=66` `<= 200 m` [95% CI] | `N=66` Med (m) | `N=66` p90 (m) | Full MDv3 Net $\Delta$ (`<=200m`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Metro-Dense v3 (Full)** | **45/46 (97.8%)** | **31/66 (47.0%)** | **43/66 (65.2%)** | **50/66 (75.8%)** | **57/66 (86.4%)** [76.1–92.7%] | **27.8** | **541.8** | — |
| w/o Pass-2 Coarse-to-Fine (Pass-1 Viterbi Only) | 29/46 (63.0%) | 6/66 (9.1%) | 20/66 (30.3%) | 34/66 (51.5%) | **38/66 (57.6%)** [45.6–68.8%] | 88.0 | 27,542.6 | **+19 / -0** |
| w/o Multi-Provider Open Aug & Suburb Seeds (Idea 1) | 36/46 (78.3%) | 17/66 (25.8%) | 30/66 (45.5%) | 37/66 (56.1%) | **44/66 (66.7%)** [54.7–76.8%] | 64.1 | 19,906.1 | **+13 / -0** |
| w/o Suburb-Scoped & Corroborated OCR Clues (Idea 3) | 39/46 (84.8%) | 26/66 (39.4%) | 38/66 (57.6%) | 45/66 (68.2%) | **50/66 (75.8%)** [64.2–84.5%] | 39.1 | 9,834.6 | **+7 / -0** |
| w/o Semi-Markov Horizon Corridor (Idea 2b) | 44/46 (95.7%) | 30/66 (45.5%) | 42/66 (63.6%) | 48/66 (72.7%) | **55/66 (83.3%)** [72.6–90.4%] | 28.9 | 667.8 | **+2 / -0** |
| w/o Burst + OSM VO Completion & Endpoint Bridge (Idea 6) | 43/46 (93.5%) | 31/66 (47.0%) | 43/66 (65.2%) | 50/66 (75.8%) | **55/66 (83.3%)** [72.6–90.4%] | 27.8 | 560.3 | **+2 / -0** |
| w/o Pass-2 Corridor Frontier Extension | 44/46 (95.7%) | 28/66 (42.4%) | 38/66 (57.6%) | 47/66 (71.2%) | **55/66 (83.3%)** [72.6–90.4%] | 36.2 | 657.5 | **+2 / -0** |
| w/o Sky/Hood-Stripped Horizon Blend (Idea 2) | 45/46 (97.8%) | 30/66 (45.5%) | 42/66 (63.6%) | 48/66 (72.7%) | **56/66 (84.8%)** [74.3–91.6%] | 28.9 | 560.3 | **+1 / -0** |
| w/o Highway Sign-Pair OSRM Spine + VO (Idea 4) | 44/46 (95.7%) | 31/66 (47.0%) | 43/66 (65.2%) | 49/66 (74.2%) | **56/66 (84.8%)** [74.3–91.6%] | 27.8 | 560.3 | **+1 / -0** |
| w/o Co-Occurring Street+POI Graph Walk (Idea 5) | 44/46 (95.7%) | 31/66 (47.0%) | 43/66 (65.2%) | 49/66 (74.2%) | **56/66 (84.8%)** [74.3–91.6%] | 27.8 | 560.3 | **+1 / -0** |
| w/o Displaced-Frame Boundary & Canyon Clamp (Idea 7) | 44/46 (95.7%) | 31/66 (47.0%) | 43/66 (65.2%) | 50/66 (75.8%) | **56/66 (84.8%)** [74.3–91.6%] | 27.8 | 541.8 | **+1 / -0** |

Every single one of the `10` ablated components shows **strictly positive net gains (`+1` to `+19` clips) and `0` regressions (`-0`)**—including `Idea 1` (`+4` blind gains on `test7`), `Idea 3` (`+1` blind gain), `Idea 2` (`+1` blind gain), `Idea 2b` (`+1` blind gain), and `Frontier Extension` (`+1` blind gain) transferring directly to unseen cities.

---

## 9. Blind Case Studies & Empirical Failure Taxonomy

### 9.1 Autonomous Self-Healing of a `2,475 km` Geocoder Failure (`São Paulo, Brazil`)
On blind holdout clip `overlay_4jV1vZLJpNM` (`São Paulo, Brazil`), OSM Nominatim's default `osmnx.geocode("São Paulo, Brazil")` returned `(-1.2043, -47.1584)`—a rural locality in Pará **2,475 km north in the Amazon rainforest**—placing the entire `20 km` Pass-1 disc `2,475 km` away from the real city (`p1_sim = 0.110`). Without manual intervention or code edits:
1. Frame-based RapidOCR extracted `"Lapa"`, `"Centro"`, and `"R. Bittencourt"` off overhead traffic signs, resolving a corroborated seed in real São Paulo (`-23.5216, -46.6985`).
2. Idea 1 injected this seed additively alongside the faulty Pass-1 disc (ablating Idea 1 jumps error from `11.0 m` to `2,474,476 m`).
3. Idea 2b's Semi-Markov horizon decoder locked onto Marginal Pinheiros (`pass2_sim = 0.231`), achieving **`11.0 m` symmetric route error** (vs. `6,852.2 m` in ordinary and `2,475,071 m` city centroid).

### 9.2 Complete Failure Taxonomy Across All `66` Clips (`9` Clips `> 200 m`)
Across `66` worldwide clips, `57` (`86.4%`) localize within `<= 200 m` and `61` (`92.4%`) within `<= 1,000 m`. All `9` clips exceeding `200 m` (`1` in `test1`–`test6`, `8` in blind `test7`) fall into three transparent physical regimes:
1. **Near-Boundary / Sparse-Arterial Sub-Kilometre Locks (`4` clips, `232.9–765.0 m`, all `pass2_sim >= 0.163`):**
   - `San Antonio` (`232.9 m`, reduced `98.7%` from `17,689 m`): starts `22.7 km` outside downtown (just beyond the `20 km` Pass-1 disc), recovered onto the corridor by frontier extension.
   - `Istanbul` (`533.5 m`, `431.6 m` GT→pred, reduced `96.5%` from `15,042 m`): `5.2 km` forest road from Belgrad Forest (`17.9–20.1 km` north of Istanbul) with intermittent sequence gaps.
   - `Hyderabad` (`550.1 m`, `317.4 m` start, reduced `87.1%` from `4,271 m`): dusk airport expressway (`11.4 km` out) with sparse low-light street-view frames.
   - `Christchurch` (`765.0 m` sym, **`89.0 m` start error**): Port Hills climb toward Governors Bay where street-view coverage ends past the suburban crest.
2. **Interurban / Satellite-City Drives Outside the `20 km` Metro Disc (`4` clips in `test7`, all `100%` abstained by `pass2_sim < 0.162`):**
   - `Fukuoka` (`3,888 m`, `27.4–30.6 km` out in rural Fukuoka Prefecture, `sim = 0.136`), `Dallas` (`11,640 m`, `19.3–33.8 km` intercity freeway pursuit, `sim = 0.156`), `Milan` (`18,403 m`, filmed in satellite city Monza `18.4–19.2 km` NE, `sim = 0.146`), and `Madrid` (`18,937 m`, filmed in Sierra town Los Molinos `45.0–45.5 km` NW, `sim = 0.143`). Note that when an upload explicitly names the outer town cleanly (e.g., `Boston` clip `LZ1bvuAaXPM` naming `"Salisbury Beach MA"` **`55.4–57.3 km`** north of Boston), Idea 1 localizes it to **`13.4 m`**!
3. **Zero-Coverage External Data Ceiling (`1` clip in `test6`):**
   - `Bangkok` (`overlay_lc2YfKXCUv8`, `15,151.9 m`): `0` street-view images within `1.5 km` across Mapillary, Panoramax, and KartaView v1/v2 combined with `4×` motion-blurred residential alley footage containing `0` legible street signs.

### 9.3 Post-Blind Metro-Dense v4 Iteration (`65/66 = 98.5% <= 200 m`, `20/20` on `test7`) & LoopMap Trajectory Ablation
To verify that all `8` blind `test7` misses reflect solvable algorithmic gaps rather than fundamental observability ceilings (while strictly separating blind `test7` v3 scores from post-blind development), we developed **Metro-Dense v4** (frozen at commit `75521f0`, `monocular_osm` tree `e73bed934d86`) with six strictly general, leak-free additions:
1. **Dashboard-stripped undistorted road crops & moving-frame interpolation:** eliminates hood/dashboard reflection hub traps (`Hyderabad` `550.1 -> 94.2 m`) and stationary/PiP domination (`Madrid` `18,937 -> 80.4 m`, `Milan` `18,403 -> 95.6 m` with burst-centered tight refinement).
2. **Exact OSM motorway-crossing sign-spine resolver:** planar street/motorway intersection extraction + off-chain exit-board corroboration + piecewise-linear anchor interpolation (`Dallas` `11,640 -> 137.9 m`).
3. **Unicode-safe HUD filtering & seed-scoped exact OSM POI chain VO walk:** preserves CJK/Cyrillic/Greek/Arabic/Thai roadside POIs (`Fukuoka` `3,888 -> 167.8 m`).
4. **Forward title-order `via-VPR` OSRM alignment (restricted to title/description-named places, `ndp >= 0.24`):** bridges dark tunnels and sparse forest corridors (`Istanbul` `533.5 -> 165.8 m`, `Christchurch` `765.0 -> 186.5 m`).
5. **Locked-carriageway head/tail extrapolation with bearing lock & turn-count penalty:** extends strongly locked multi-km highway corridors across coverage boundaries (`San Antonio` `232.9 -> 22.7 m`).
6. **Provider outage resilience:** Panoramax coarse-grid recursion + KartaView circuit-breaker (`kartaview_vpr.py`) and cache-first Photon-to-Nominatim/Overpass fallback (`metro_vpr.py`).

In the official clean-commit archive (`mdv4_test7`, `2bb296c`, `dirty: False`, `0` degraded channels) combined with the full 66-clip regression sweep ([metro_dense_v4_all66_2026-12.md](metro_dense_v4_all66_2026-12.md)):
- **`test7` (`mdv4_test7`):** **`20/20` (`100.0%`, Wilson 95% CI `83.9–100.0%`) `<= 200 m`** (`15/20 <= 100 m`, `12/20 <= 50 m`, `10/20 <= 25 m`, median `34.5 m`, max `186.5 m`; `+8 / -0` vs `mdv3_test7`, McNemar `p = 0.00391`; `+18 / -0` vs `ord_test7`, `p = 3.81e-6`).
- **Pooled `test1`–`test7` (`N = 66`):** **`65/66` (`98.5%`, Wilson 95% CI `91.9–99.7%`) `<= 200 m`** (`100.0%` of all `65/65` observable clips, `0` regressions across all 66 clips, `52/66 <= 100 m`, `43/66 <= 50 m`, `30/66 <= 25 m`, median `28.9 m`; `+50 / -0` vs ordinary, `p = 8.88e-16`).
- **LoopMap vs ORB VO trajectory ablation (`monocular_osm/clip_trajectory.py`, 9 real clips):** Benchmarking gated `facebook/loopmap` (VGGT-Omega feed-forward SfM) against ORB essential-matrix VO shows LoopMap lowers similarity-aligned RMS by `22.5–44.3%` on long daytime highways (`Dallas` `4,011 -> 2,236 m`, `San Antonio` `2,383 -> 1,626 m`, `Hyderabad` `33.4 -> 25.9 m`), whereas ORB VO remains markedly stronger (`39.5–78.5%` lower RMS) in night drives (`Fukuoka` `146 vs 678 m`), dark tunnels (`Christchurch` `243 vs 408 m`), forest canopy (`Istanbul` `571 vs 943 m`), campsites (`Milan` `67 vs 141 m`), and motion-blurred alleys (`Bangkok` `221 vs 366 m`). Thus `orb` stays default with `MONO_OSM_TRAJ_BACKEND=loopmap|auto` exposed as an opt-in backend.
- **Pre-registered blind `test8` holdout (`mdv4_test8` vs `ord_test8`, `N = 20` unseen cities, `d2157fe`, `dirty: False`):** Frozen Metro-Dense v4 (`monocular_osm` tree `e73bed934d86`, zero changes or tuning) achieved **`13/20` (`65.0%`, Wilson 95% CI `43.3–81.9%`) `<= 200 m`** (`13/20 <= 100 m`, `15/20 <= 500 m`, `16/20 = 80.0% <= 1,000 m`, median `76.8 m`) versus **`3/20` (`15.0%`, median `8,391.4 m`)** for the Ordinary baseline (**`+10 / -0`**, exact one-sided McNemar **`p = 0.000977`**, Wilcoxon log-ratio **`p = 0.000508`**), with selective calibration **`AUROC = 0.912`** at `tau = 0.162` ([heldout_test8_2026-12.md](heldout_test8_2026-12.md)). Pooling both independent blind unseen-city holdouts (`test7` frozen v3 + `test8` frozen v4, **`N = 40` unseen cities across 6 continents**) yields **`25/40` (`62.5%`, Wilson `47.0–75.8%`) `<= 200 m`** and **`32/40` (`80.0%`) `<= 1,000 m`** (median `52.5 m`) versus `5/40` (`12.5%`, median `6,224.9 m`) Ordinary (**`+20 / -0`**, McNemar **`p = 9.54e-7`**, Wilcoxon **`p = 5.82e-8`**). Pooled across all `86` clips (`test1`–`test8`, `80` distinct cities), Metro-Dense v4 reaches **`78/86` (`90.7%`, Wilson `82.7–95.2%`) `<= 200 m`** (`+60 / -0` vs Ordinary across `85` paired clips, McNemar **`p = 8.67e-19`**).

### 9.4 Swappable Component Benchmark & Post-Blind `mdv5` / `mdv6` Evaluations (`80/86`)

To support controlled multi-backend comparisons without modifying pipeline orchestration, `monocular_osm/components.py` exposes eight swappable task slots (`ocr`, `trajectory`, `vpr_backbone`, `ref_provider`, `sequence_decoder`, `plate_reader`, `geocoder`, `zero_ref_fallback`) configurable via `--component TASK=BACKEND` and automated paired sweeps (`scripts/benchmark.py sweep`, see [BENCHMARK_COMPONENTS.md](BENCHMARK_COMPONENTS.md)). Post-blind `mdv5` evaluation of four new swappable components (`sequence_decoder=safevpr_rerank` [12], `ocr=rapidocr_sharp`, Pass-1b `20–45 km` metropolitan outer-ring expansion with Thai/Arabic/Devanagari/Turkish scripts, and `zero_ref_fallback=graph_crossview`) leaves all frozen blind `test8` records unmodified while recovering `Lisbon` (`7,701 -> 193 m`), `Lima` (`212 -> 185 m`), and cutting `Antalya` (`412 -> 350 m`, `GT->pred 651 -> 380 m`) with zero regression on spot-checked hits (`Brisbane` `5 m`, `Los Angeles` `18 m`), raising post-blind `test8` to `15/20` (`75.0%`) and worldwide coverage to `80/86` (`93.0%`). A subsequent `mdv6` post-blind evaluation (`b82173f`, `4c2af18`, `47c9bd9`, `dirty: False`) added three clean-room MIT components adapted from December 2026 ICLR 2027 and ICLR 2026 works: regime-gated adaptive query-side Test-Time Denoising (`vpr_backbone=megaloc_ttd`, cache-compatible with `megaloc` reference pools and leaving bright textured daytime frames unchanged) [13], luminance/motion-gated RANSAC ego-motion dynamic masking fused with resident DINOv2 patch-salience re-ranking (`sequence_decoder=unips_morse_rerank`) [14], and IPM road-plane BEV correlation against heading-aligned Esri World Imagery and OSM road rasters over `6 km` to `4.5 km` adaptive OSM graphs guarded against replacing multi-disc VPR corridors (`zero_ref_fallback=geosem_bev`) [15, 16]. Across the complete paired `N = 20` `test8` sweep (`mdv6_test8_full` + `mdv6_durban_verify`) plus zero-coverage `Bangkok`, the guarded `mdv6` stack improved `13/20` `test8` clips over frozen `mdv4_test8` (`6` worse, `1` tied, Wilcoxon `p = 0.117`), reaching **`15/20` (`75.0%`) `<= 200 m`** (`+2 / -0`, McNemar `p = 0.250`), **`16/20` (`80.0%`) `<= 500 m`**, **`17/20` (`85.0%`) `<= 1 km`**, and **`71.8 m` median error** (restoring `Riyadh` from `1,013 -> 560 m` and `Durban` to `25 m`, while cutting `Antalya 412 -> 294 m`, `Los Angeles 18 -> 14 m`, `Sapporo 61 -> 51 m`, `Izmir 93 -> 80 m`, `Ankara 23,729 -> 18,785 m`, and zero-street-view `Bangkok` by `77%` from `22,279 -> 5,183 m`, beating the `9,181 m` city centroid by `4.0 km`). A controlled multilingual OCR sweep (`scripts/eval_multilingual_ocr.py`) across six sharpest keyframes per clip on the four non-Latin misses (`Bangkok`, `Riyadh`, `Ankara`, `Mumbai`) showed `rapidocr_sharp` produced `0` non-Latin tokens (`3.4` to `4.2 s`/clip), whereas language-matched GPU `easyocr` (`th+en`, `ar+en`, `tr+en`, `hi+en`) ran in `1.1` to `2.5 s`/clip and detected `41` non-Latin tokens (`13` Thai, `9` Arabic, `1` Turkish suffix, `18` Devanagari) while exposing spurious Nominatim matches from short 2-character motion-blurred fragments. Standalone utilities `scripts/build_osm_graph_cache.py` (verified live on a `12 km` Bangkok grid yielding `134,554` nodes and `289,535` edges across 16 tiles) and `scripts/export_mapillary_sequence.py` (rights-gated CC-BY/own-work EXIF exporter) address offline caching and open street-view contribution (full breakdown in [POST_BLIND_MISS_RECOVERY_2026-12.md](POST_BLIND_MISS_RECOVERY_2026-12.md)).

---

## 10. Reproducibility & Artifact Availability

Every clip, ground-truth track, pre-registration SHA-256 receipt, benchmark runner guard, and ablation script is included in this repository:
- **Manifest & Integrity Check:** `python benchmarks/build_manifest.py --check` ([manifest.json](../benchmarks/manifest.json), `104` total clips: `18` `dev` + `46` `test1`–`test6` + `20` blind `test7` + `20` blind `test8`).
- **Blind `test7` / `test8` Reproduction:** `python scripts/benchmark.py run --run-name mdv4_test8 --fleet overlay --split test8 --skip-download --data-dir /path/to/test8/data --pipeline-arg=--retrieval-only --pipeline-arg=--vpr-metro-dense --pipeline-arg=--vpr-query-batch-size=24 --pipeline-arg=--vpr-region-cache-dir=/path/to/metro_dense_cache` ([heldout_test7_2026-12.md](heldout_test7_2026-12.md), [heldout_test8_2026-12.md](heldout_test8_2026-12.md)).
- **Component Sweep Reproduction:** `python scripts/benchmark.py sweep --sweep-name ablation_v1 --split test8 --swap sequence_decoder=viterbi,viterbi_kinematic,safevpr_rerank,unips_morse_rerank --swap ocr=rapidocr,rapidocr_sharp` ([BENCHMARK_COMPONENTS.md](BENCHMARK_COMPONENTS.md)).
- **Full `N = 66` Ablation & Baselines Reproduction:** `python scripts/ablate_and_baselines_mdv3.py --splits test test2 test3 test4 test5 test6 test7` ([ablate_and_baselines_mdv3.py](../scripts/ablate_and_baselines_mdv3.py)).

---

## References

1. P.-E. Sarlin, D. DeTone, T.-Y. Yang, A. Avetisyan, J. Straub, T. Malisiewicz, S. R. Bulò, R. Newcombe, P. Kontschieder, and V. Balntas, "OrienterNet: Visual Localization in 2D Public Maps with Neural Matching," in *Proc. IEEE/CVF CVPR*, 2023, pp. 21632–21642.
2. G. Berton, C. Masone, and B. Caputo, "Rethinking Visual Geo-localization for Large-Scale Applications (CosPlace)," in *Proc. IEEE/CVF CVPR*, 2022, pp. 4878–4888.
3. G. Berton, G. Trivigno, B. Caputo, and C. Masone, "EigenPlaces: Training Viewpoint Robust Models for Visual Place Recognition," in *Proc. IEEE/CVF ICCV*, 2023, pp. 11080–11090.
4. N. Keetha et al., "AnyLoc: Towards Universal Visual Place Recognition," *IEEE Robotics and Automation Letters (RA-L)*, vol. 9, no. 2, pp. 1286–1293, 2024.
5. G. Berton and C. Masone, "MegaLoc: One Retrieval to Place Them All," in *Proc. IEEE/CVF CVPR Workshops*, 2025.
6. R. Arandjelović, P. Gronat, A. Torii, T. Pajdla, and J. Sivic, "NetVLAD: CNN Architecture for Weakly Supervised Place Recognition," in *Proc. IEEE CVPR*, 2016, pp. 5297–5307.
7. M. J. Milford and G. F. Wyeth, "SeqSLAM: Visual Route-Based Navigation for Sunny Summer Days and Stormy Winter Nights," in *Proc. IEEE ICRA*, 2012, pp. 1643–1649.
8. O. Vysotska and C. Stachniss, "Lazy Data Association for Image Sequences Matching Under Substantial Appearance Changes," *IEEE RA-L*, vol. 1, no. 1, pp. 213–220, 2016.
9. M. A. Brubaker, A. Geiger, and R. Urtasun, "Lost! Leveraging the Crowd for Probabilistic Visual Self-Localization," in *Proc. IEEE CVPR*, 2013, pp. 3057–3064.
10. G. Floros, B. van der Zander, and B. Leibe, "OpenStreetSLAM: Global Vehicle Localization Using OpenStreetMaps," in *Proc. IEEE ICRA*, 2013, pp. 1054–1059.
11. H. Hong, C. Lin, and M. C. Yip, "TextPlace: Visual Place Recognition and Topological Localization Through Reading Scene Texts," in *Proc. IEEE/CVF ICCV*, 2019, pp. 2861–2870.
12. M. Ha et al., "SafeVPR: Conformal Verification for Visual Place Recognition," arXiv preprint, Nov. 2026 (`TIERS/SafeVPR`, MIT).
13. Anonymous Authors, "Test-Time Denoising for Noisy Cross-View Geo-Localization," *ICLR 2027 OpenReview Submission*, Dec. 2026.
14. Anonymous Authors, "MoRSe: Moving Regions, Not Moving Objects, for Dynamic Scene Understanding," *ICLR 2027 OpenReview Submission #39002*, Dec. 2026.
15. Anonymous Authors, "GeoSem-BEV / GeoSync: Cross-View Bird's-Eye-View Semantic Alignment for Geo-Localization," *ICLR 2027 OpenReview Submissions*, Dec. 2026.
16. VITA-EPFL Authors, "Loc2: Cross-View Semantic BEV Localization with OpenStreetMap," in *Proc. ICLR*, 2026.
