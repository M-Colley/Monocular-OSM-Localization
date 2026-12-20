# Research Radar: 2025-2026 Models and Repositories for Error Reduction (December 2026)

This document catalogs verified open-source repositories and 2025-2026 papers targeting the remaining error modes observed in the strict blind unseen-city holdout (`test8`: `13/20 <= 200 m`, `16/20 <= 1 km`, median `76.8 m`; plus `Bangkok` `0`-ref coverage ceiling in `test6`). Every GitHub repository star count, SPDX license, and push date below was verified live via the GitHub API on 2026-12-17.

## Remaining Error Modes Targeted

| Failure Mode | Representative Clips | Root Cause | Best Benchmark Swap Slot |
|---|---|---|---|
| **Zero-ref or sparse-ref streets** | `Bangkok` (22 km, 0 refs in 1.5 km), `Mumbai` (18.2 km), `Riyadh` (567 m), `Antalya` (412 m) | Street-view retrieval lacks coverage along the driven road or misses a sparse segment | `ref_provider`, cross-view BEV/OSM head |
| **Parked-frame false locks** | `Lisbon` (7.7 km), `Townsville` (6.5 km) | Global cosine similarity locks onto visually generic static scenes when `has_parked_frames=True` | `sequence_decoder` (geometric/conformal verification) |
| **Out-of-disc drives (>20 km from city hall)** | `Mumbai` (21.7 km from centroid) | Drive starts outside the Pass-1 20 km metropolitan search disc | Worldwide VLM coarse prior / `geocoder` |
| **Low-cosine corridor drift** | `Ankara` (23.7 km, `sim=0.128`) | Weak global descriptor discriminability under viewpoint/lighting mismatch and Turkish signage | `vpr_backbone`, `ocr` |
| **Dark / night / tunnel VO drift** | `Fukuoka`, `Christchurch`, `Istanbul` | LoopMap degraded on dark/tunnel clips while ORB drifts on long daytime highways | `trajectory` |
| **Endpoint tail overshoot** | `Lima` (212.5 m, GT-to-Pred `51.3 m`, Pred-to-GT `373.7 m`) | Locked street track extends past the true route endpoint | `sequence_decoder` (boundary trimming / graph HMM) |

---

## Verified Candidate Repositories by Benchmark Task

### 1. Visual Place Recognition Backbones (`--component vpr_backbone=<name>`)

| Repository | Paper / Venue | License | Stars | Last Push | Target Failure Mode & Integration Value |
|---|---|---|---:|---|---|
| [`gmberton/VPR-methods-evaluation`](https://github.com/gmberton/VPR-methods-evaluation) | Unified VPR wrapper (15+ SOTA models) | MIT | 208 | 2026-08-13 | Fastest path to benchmark `MegaLoc`, `BoQ`, `EDTformer`, `SuperVLAD`, `CricaVPR`, `DINO-Mix`, and `QAA` through one `vpr_backbone` adapter. |
| [`Lu-Feng/SelaVPRplusplus`](https://github.com/Lu-Feng/SelaVPRplusplus) | SelaVPR++ (T-PAMI 2025) | MIT | 37 | 2026-02-08 | MultiConv-adapted frozen vision foundation backbone with compact global + local features; strong on viewpoint and illumination shifts (`Ankara`, `Riyadh`). |
| [`chenshunpeng/FoL`](https://github.com/chenshunpeng/FoL) | Focus on Local / FoL++ (AAAI 2025 / arXiv 2026) | Apache-2.0 | 56 | 2026-09-17 | Reliability-weighted region filtering suppresses dynamic traffic, sky, and parked occlusions (`Lisbon`, `Townsville`). |
| [`Tong-Jin01/EDTformer`](https://github.com/Tong-Jin01/EDTformer) | EDTformer | MIT | 36 | 2025-11-25 | Decoder-based DINOv2 aggregation with strong cross-domain generalization; directly loadable via `torch.hub`. |
| [`amaralibey/bag-of-queries`](https://github.com/amaralibey/bag-of-queries) | BoQ (CVPR 2024) | MIT | 201 | 2025-03-16 | Learnable query aggregation on DINOv2; low-effort complementary ensemble partner to MegaLoc. |
| [`facebookresearch/dinov3`](https://github.com/facebookresearch/dinov3) | DINOv3 (Meta AI, Aug 2025) | Custom (DINOv3 License) | 11,941 | 2026-11-02 | Gram-anchored dense patch features remove ViT dense degradation; check commercial license terms before bundling. |

*(License note: `serizba/salad` is `GPL-3.0`, so prefer MIT/Apache-2.0 backbones above for permissive distribution.)*

### 2. Geometric Verification and Conformal Re-Ranking (`--component sequence_decoder=<name>`)

| Repository | Paper / Venue | License | Stars | Last Push | Target Failure Mode & Integration Value |
|---|---|---|---:|---|---|
| [`TIERS/SafeVPR`](https://github.com/TIERS/SafeVPR) | SafeVPR (arXiv Nov 2026) | MIT | 5 | 2026-11-05 | **Highest priority for parked/low-cosine false locks.** Replaces raw global cosine with frozen-ViT mutual-nearest-neighbour patch matching plus Mondrian conformal FDR bounds, cleanly rejecting spurious locks (`Lisbon`, `Townsville`, `Ankara`). |
| [`gmberton/vismatch`](https://github.com/gmberton/vismatch) | Unified wrapper of 50+ matchers | BSD-3-Clause | 963 | 2026-11-24 | Single BSD-licensed Python interface to run conditional geometric verification (LightGlue, RoMa, LoMa, GIM) on top-K ambiguous VPR candidates. |
| [`davnords/LoMa`](https://github.com/davnords/LoMa) | LoMa (ECCV 2026 Oral) | MIT | 527 | 2026-11-17 | Modern local feature matcher outperforming LightGlue on wide baselines and cross-domain pairs; strong fast re-ranker for `Antalya` and `Riyadh`. |
| [`Parskatt/romav2`](https://github.com/Parskatt/romav2) | RoMa v2 (2026) | MIT (code) | 808 | 2026-08-30 | Dense pixel matcher with calibrated certainty map for night/extreme viewpoint verification; invoke conditionally when median cosine falls below `0.18`. |
| [`xuelunshen/gim`](https://github.com/xuelunshen/gim) | GIM (ICLR 2024 Spotlight) | MIT | 917 | 2025-08-03 | Trained on in-the-wild internet videos, matching the exact dashcam domain of this benchmark. |

### 3. Monocular Trajectory and Feed-Forward SfM (`--component trajectory=<name>`)

| Repository | Paper / Venue | License | Stars | Last Push | Target Failure Mode & Integration Value |
|---|---|---|---:|---|---|
| [`facebookresearch/map-anything`](https://github.com/facebookresearch/map-anything) | MapAnything (Meta RL, 2025-2026) | Apache-2.0 | 4,093 | 2026-12-12 | Universal metric feed-forward 3D reconstruction with native metric scale tokens; actively maintained through Dec 2026 with permissive Apache-2.0 license. |
| [`nv-tlabs/vipe`](https://github.com/nv-tlabs/vipe) | ViPE: Video Pose Engine (NVIDIA, 2025-2026) | Apache-2.0 | 2,246 | 2026-12-11 | Dedicated long-video camera pose estimation engine built for in-the-wild videos; directly targets long highway and curved urban trajectories. |
| [`yyfz/Pi3`](https://github.com/yyfz/Pi3) | Pi3 (ICLR 2026) | BSD-3-Clause | 2,305 | 2026-11-18 | Permutation-equivariant visual geometry eliminates reference-frame failure when frame 0 is parked, dark, or blurred (`Lisbon`, `Fukuoka`). |
| [`MIT-SPARK/VGGT-SLAM`](https://github.com/MIT-SPARK/VGGT-SLAM) | VGGT-SLAM / 2.0 (2025-2026) | BSD-2-Clause | 1,215 | 2026-06-29 | Keyframe factor-graph SLAM on `SL(4)` corrects 15-DoF projective drift on unbounded drives without camera calibration. |
| [`DengKaiCQ/VGGT-Long`](https://github.com/DengKaiCQ/VGGT-Long) | VGGT-Long (2025-2026) | Custom (upstream VGGT) | 924 | 2026-12-02 | Chunked overlapping alignment + loop closure for kilometer-scale driving sequences; verify upstream VGGT license before distribution. |

### 4. Multilingual Scene-Text OCR and Road-Sign Reading (`--component ocr=<name>`)

| Repository | Paper / Venue | License | Stars | Last Push | Target Failure Mode & Integration Value |
|---|---|---|---:|---|---|
| [`PaddlePaddle/PaddleOCR`](https://github.com/PaddlePaddle/PaddleOCR) | PP-OCRv5/v6 + PaddleOCR-VL (0.9B) | Apache-2.0 | 94,577 | 2026-12-03 | Adds 0.9B VLM sign parsing and script-aware recognition across 100+ scripts (Arabic in `Riyadh`, Turkish in `Ankara`/`Antalya`, Devanagari in `Mumbai`, Thai in `Bangkok`). |
| [`QwenLM/Qwen3-VL`](https://github.com/QwenLM/Qwen3-VL) | Qwen3-VL (Alibaba, 2026) | Apache-2.0 | 20,347 | 2026-01-30 | Small variants (2B/4B) combine spatial sign grounding with semantic directional-vs-local classification, replacing fragile regex heuristics on cluttered highway gantries. |
| [`datalab-to/surya`](https://github.com/datalab-to/surya) | Surya (90+ languages) | Apache-2.0 (code) | 21,686 | 2026-12-17 | Strong multi-script OCR drop-in candidate for non-Latin road signs; check model-weight license terms per checkpoint. |
| [`deepseek-ai/DeepSeek-OCR-2`](https://github.com/deepseek-ai/DeepSeek-OCR-2) | DeepSeek-OCR 2 (2026) | Apache-2.0 | 3,605 | 2026-02-03 | High-throughput visual-token OCR model with Apache-2.0 weights. |
| [`lightonai/LightOnOCR`](https://github.com/lightonai/LightOnOCR) | LightOnOCR-3 (2026) | Apache-2.0 | 102 | 2026-10-08 | Compact end-to-end grounded OCR with Apache-2.0 weights and client. |

### 5. Worldwide Map-Augmented VLM Coarse Priors (Out-of-Disc Recovery)

| Repository | Paper / Venue | License | Stars | Last Push | Target Failure Mode & Integration Value |
|---|---|---|---:|---|---|
| [`AMAP-ML/Thinking-with-Map`](https://github.com/AMAP-ML/Thinking-with-Map) | Thinking with Map (ACL 2026 Findings) | Apache-2.0 | 179 | 2026-10-30 | Reinforced parallel map-augmented geolocalization agent querying map tools iteratively; directly addresses drives >20 km outside city centroids (`Mumbai`, `Wellington`). |
| [`ekonwang/GeoVista`](https://github.com/ekonwang/GeoVista) | GeoVista (2026) | Apache-2.0 | 281 | 2026-11-12 | Agentic zoom-and-search visual geolocalization loop; extracts fine sign crops when global retrieval fails. |
| [`Applied-Machine-Learning-Lab/GeoRanker`](https://github.com/Applied-Machine-Learning-Lab/GeoRanker) | GeoRanker (2026) | Apache-2.0 | 23 | 2026-06-24 | Distance-aware VLM candidate ranker that scores spatial relationships among top coarse hypotheses. |

### 6. Cross-View Ground-to-OSM and Ground-to-Satellite Localization (Zero-Ref Coverage Ceiling)

| Repository | Paper / Venue | License | Stars | Last Push | Target Failure Mode & Integration Value |
|---|---|---|---:|---|---|
| [`WHU-USI3DV/OSMLoc`](https://github.com/WHU-USI3DV/OSMLoc) | OSMLoc (Information Fusion 2026) | None listed (check with authors) | 88 | 2026-06-27 | Single-image and sequential MCL ground-to-OSM localization fusing foundation visual features with depth-guided BEV and OSM vector semantics; attacks `Bangkok` (`0` street-view refs). |
| [`facebookresearch/OrienterNet`](https://github.com/facebookresearch/OrienterNet) | OrienterNet (CVPR 2023) | Custom (CC-BY-NC weights) | 586 | 2026-10-29 | Already wired via `--use-orienternet`; useful as fine metric refinement head inside the 160 m window once Pass-2 locks (`Lima`, `Antalya`). |
| [`wangqww/BevSplat`](https://github.com/wangqww/BevSplat) | BevSplat (NeurIPS 2025/2026) | Research code | — | 2026 | Ground-to-satellite Gaussian BEV matcher; already wired via `--enable-bev-splat` (upstream PRs `#5` and `#6` merged). |

*(License note: `vita-epfl/FG2`, `tudelft-iv/CCVPE`, and `lipefree/cross-view-fusion` are `GPL-3.0`, and `WHU-USI3DV/OSMLoc` currently has no `LICENSE` file.)*

---

## Recommended Implementation Priority (Highest Error Reduction per Engineering Day)

1. **Conditional Geometric + Conformal Verification (`SafeVPR` + `vismatch`/`LoMa`) in `sequence_decoder`:** Targets `Lisbon` (7.7 km), `Townsville` (6.5 km), `Ankara` (23.7 km), and `Lima` tail overshoot (`212.5 m`) without touching street-view download cost. Runs only when top-1 cosine is ambiguous (`< 0.20`) or `has_parked_frames=True`.
2. **Multilingual OCR Upgrade (`PaddleOCR-VL` / `PP-OCRv5` or `Qwen3-VL-2B` on low-cosine clips) in `ocr`:** Targets Arabic (`Riyadh`), Turkish (`Antalya`, `Ankara`), Devanagari (`Mumbai`), and Thai (`Bangkok`) signage where Latin-tuned RapidOCR yields sparse or corrupted tokens.
3. **Permissive Feed-Forward Trajectory Swap (`nv-tlabs/vipe`, `yyfz/Pi3`, `MIT-SPARK/VGGT-SLAM`) in `trajectory`:** Directly benchmarks whether permutation-equivariant (`Pi3`) or `SL(4)` factor-graph (`VGGT-SLAM`) trajectories retain LoopMap's `-22%` to `-44%` highway gains without LoopMap's night/tunnel regressions.
4. **Adaptive Multi-VPR Backbone Ensemble (`SelaVPR++` / `FoL` / `EDTformer` via `VPR-methods-evaluation`) in `vpr_backbone`:** Benchmarks whether region-filtered or adapted foundation descriptors lift recall on sparse/noisy corridors (`Antalya`, `Riyadh`, `Ankara`).
5. **Map-Augmented VLM Coarse Seed (`Thinking-with-Map` / `GeoVista`) as Stage-0 fallback:** Fires only when Pass-1 median cosine falls below `0.155`, expanding search beyond the 20 km disc (`Mumbai`).

---

## ICLR 2027 OpenReview Wave (December 2026 Reviews)

ICLR 2027 reviews released in late 2026 surfaced several directly applicable cross-view, test-time robust, and global-prior localization methods. Statuses below reflect live OpenReview records as of 2026-12-20; code availability and permissive licenses must be verified at camera-ready release before vendoring.

| Work | Status / Venue | Core Mechanism | Target Benchmark Slot & Failure Mode |
|---|---|---|---|
| **GeoSync** (`OpenReview #49558`) | Active ICLR 2027 submission | Jointly learns satellite retrieval and fine-grained localization from one shared cross-view representation. | `zero_ref_fallback`: unifies coarse satellite search and fine pose alignment for zero-street-view corridors (`Bangkok`, `Mumbai`). |
| **GeoSem-BEV** (*Geometry-Semantic Constrained BEV Representation Learning*) | Active ICLR 2027 submission | Constrains ground-to-satellite BEV matching with 3D radial depth, vertical height, and semantic supervision. | `zero_ref_fallback`: reduces residential alley and repetitive highway cross-view ambiguity (`Bangkok`, `Riyadh`). |
| **Test-Time Denoising for Noisy Cross-View Geo-Localization** | Active ICLR 2027 submission | Training-free plug-and-play frozen pretrained denoiser prepended to existing CVGL encoders at inference time. | `vpr_backbone` / `zero_ref_fallback`: mitigates motion blur, rain, and night sensor noise (`Bangkok`, `Antalya`, `Ankara`). |
| **RAFMa** (*Retrieval-Augmented Flow Matching*, `OpenReview #50721`) | Active ICLR 2027 submission | Iterative global coordinate refinement via flow matching conditioned on retrieved references (SOTA on OSV-5M). | Stage-0 / `geocoder` coarse prior: recovers out-of-disc drives beyond 20 km (`Mumbai`). |
| **DIG: X Marks the Spot** (*Diffusion for Image Geolocalization*) | Active ICLR 2027 submission | Latent diffusion in Location Autoencoder representation space for database-free global geolocalization. | Stage-0 coarse prior when street-view references are absent (`Bangkok`, `Mumbai`). |
| **Cross-View World Models (XVWM)** | Active ICLR 2027 submission | Cross-view prediction objective aligning egocentric video frames to overhead map state. | `zero_ref_fallback`: multi-frame temporal grounding directly on aerial tiles without street-level photos. |
| **Geo-Embed / GeoMEB** | Active ICLR 2027 submission | Instruction-conditioned urban multimodal embeddings spanning 45 geospatial tasks. | `vpr_backbone` / `zero_ref_fallback`: unified street-to-satellite representation candidate. |
| **MoRSe** (*Moving Regions, Not Moving Objects*, `OpenReview #39002`) | Active ICLR 2027 submission | Two-frame RGB encoder predicting dynamic-scene masks under ego camera motion. | `vpr_backbone` / `trajectory`: masks dense traffic and parked occlusions (`Lisbon`, `Townsville`, `Bangkok`). |
| **GeoGuesser Bench** (UC Berkeley) | Active ICLR 2027 submission | Interactive VLM agent benchmark over offline Street View environments. | Related-work benchmark positioning for active VLM localization vs passive dashcam trajectory localization. |
| **Loc²** ([`vita-epfl/Loc2`](https://github.com/vita-epfl/Loc2)) | Published ICLR 2026 (`AGPL-3.0`) | Depth-lifted local feature matching and scale-aware Procrustes alignment between ground and aerial images. | Reference baseline for fine 3-DoF aerial refinement (note `AGPL-3.0` license; keep external to MIT core). |

*(Note: Two ICLR 2027 VPR submissions inspected during the review window, **UniPS** `#1167` and **SceneMoE-VPR**, are currently marked `Withdrawn` on OpenReview. UniPS's training-free patch self-similarity weighting remains a clean algorithmic idea compatible with our MIT `safevpr_rerank` patch matcher without importing external code.)*
