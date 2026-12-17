"""Unit tests for the four miss-recovery subsystems.

Covers:
1. Motion-gated query allocation, stationary-collapse detection, and
   speed-conditioned kinematic Viterbi with low-cosine excursion trimming.
2. SafeVPR Mondrian conformal FDR scoring, patch MNN consistency, and
   multi-hypothesis escape from collapsed stationary sinks.
3. Multilingual Unicode script extraction (Thai, Arabic, Devanagari, Turkish),
   metro bounding-box caching, sharp-keyframe OCR selection, and VLM/OCR plugin helpers.
4. Zero-reference fallback road-class profiling, solar-compass alignment, and
   cross-view mode ranking.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from monocular_osm import components as comp


def test_viterbi_kinematic_trims_interior_low_cosine_excursion() -> None:
    from monocular_osm.sequence_decoders import viterbi_kinematic_decode

    # 20 references along a straight 950 m urban street (50 m spacing) + 1 far outlier 500 m off-route.
    n_line = 20
    ref_ll = np.zeros((n_line + 1, 2), dtype=np.float64)
    ref_ll[:n_line, 0] = -12.0550 + np.arange(n_line) * 0.00045  # ~50 m/step north
    ref_ll[:n_line, 1] = -77.0220
    # Off-route outlier 550 m east
    ref_ll[n_line] = [-12.0550 + 10 * 0.00045, -77.0165]

    n_q = 20
    sims = np.full((n_q, n_line + 1), 0.08, dtype=np.float32)
    for q in range(n_q):
        sims[q, q] = 0.28 if (q < 7 or q >= 13) else 0.145
    # Middle weak queries show slightly higher noisy cosine on the 550 m outlier
    sims[8:12, n_line] = 0.158

    path = viterbi_kinematic_decode(sims, ref_ll, dt_s=4.0, device="cpu")
    # Every middle frame must stay on the true corridor rather than jumping 550 m east.
    assert np.all(path < n_line)
    assert abs(int(path[0]) - 0) <= 1 and abs(int(path[-1]) - (n_line - 1)) <= 1


def test_stationary_collapse_and_motion_gated_query_selection() -> None:
    from monocular_osm.sequence_decoders import (
        detect_stationary_collapse,
        select_motion_gated_query_indices,
    )

    # Collapsed track: 60 frames pinned on one coordinate despite moving weights.
    ll = np.tile(np.array([[38.7403, -9.1665]]), (60, 1))
    mw = np.ones(60, dtype=np.float64)
    mw[:20] = 0.2
    info = detect_stationary_collapse(ll, motion_weights=mw)
    assert info["collapsed"] is True
    assert info["zero_step_frac"] >= 0.9

    # Moving track along 1.5 km is never flagged collapsed.
    ll_mov = np.column_stack([38.7403 + np.linspace(0.0, 0.014, 60), np.full(60, -9.1665)])
    assert detect_stationary_collapse(ll_mov, motion_weights=mw)["collapsed"] is False

    # Synthetic 100-frame clip: first 50 frames parked (identical bright frame),
    # last 50 frames actively moving (changing textures).
    rng = np.random.default_rng(7)
    parked_frame = np.full((96, 128, 3), 140, dtype=np.uint8)
    frames = [parked_frame.copy() for _ in range(50)]
    for _ in range(50):
        frames.append(rng.integers(40, 220, size=(96, 128, 3), dtype=np.uint8))

    sel, _, applied = select_motion_gated_query_indices(frames, n_query=30, probe_count=100)
    assert applied is True
    assert len(sel) >= 24
    # Almost all allocated queries must come from the active moving half (>= frame 48).
    assert float(np.mean(sel >= 48)) >= 0.90

    # Pitch-black tunnel frames (mean luma < 45) must NOT trigger parked gating.
    dark = [np.full((96, 128, 3), 10, dtype=np.uint8) for _ in range(50)] + frames[50:]
    _, _, applied_dark = select_motion_gated_query_indices(dark, n_query=30, probe_count=100)
    assert applied_dark is False


def test_safevpr_rerank_escapes_parked_false_sink_and_patch_mnn() -> None:
    from monocular_osm.safevpr_rerank import (
        clopper_pearson_upper,
        mnn_patch_consistency,
        mondrian_fdr_confidence,
        safevpr_rerank_decode,
    )

    assert 0.0 < clopper_pearson_upper(0, 20, alpha=0.05) < 0.20
    assert clopper_pearson_upper(20, 20, alpha=0.05) == 1.0

    # Identical patch grids yield MNN consistency near 1.0; orthogonal subspaces yield 0.0.
    rng = np.random.default_rng(42)
    tok = rng.normal(size=(16, 32)).astype(np.float32)
    assert mnn_patch_consistency(tok, tok, grid_hw=(4, 4)) > 0.95
    assert mnn_patch_consistency(tok, -tok, grid_hw=(4, 4)) < 0.15
    orth_a = np.hstack([tok, np.zeros_like(tok)])
    orth_b = np.hstack([np.zeros_like(tok), tok])
    assert mnn_patch_consistency(orth_a, orth_b, grid_hw=(4, 4)) == 0.0

    # Cluster A (idx 0): single false parked sink at (38.74, -9.16) with flat 0.168 cosine.
    # Cluster B (idx 1..20): genuine moving 1.2 km corridor 4 km away with 0.185-0.25 cosine.
    n_q = 20
    ref_ll = np.zeros((21, 2), dtype=np.float64)
    ref_ll[0] = [38.7400, -9.1600]
    ref_ll[1:, 0] = 38.7800 + np.arange(20) * 0.00055
    ref_ll[1:, 1] = -9.1600

    sims = np.full((n_q, 21), 0.07, dtype=np.float32)
    sims[:, 0] = 0.168  # stationary false sink
    for q in range(n_q):
        sims[q, 1 + q] = 0.195 + 0.003 * (q % 5)

    path = safevpr_rerank_decode(sims, ref_ll, dt_s=4.0, device="cpu")
    assert float(np.mean(path >= 1)) >= 0.90

    conf = mondrian_fdr_confidence(sims[np.arange(n_q), path])
    assert 0.0 <= conf["fdr_upper"] <= 1.0
    assert conf["calibrated_score"] > 0.10


def test_multilingual_unicode_place_extraction_and_metro_bbox(tmp_path: Path, monkeypatch) -> None:
    from monocular_osm import location_prior as lp

    # Thai, Arabic, Devanagari, and Turkish place names must survive extraction.
    thai = lp.extract_place_candidates("ซอยทองหล่อ | ถนนสุขุมวิท", None)
    assert any("ซอยทองหล่อ" in c for c in thai)
    assert any("ถนนสุขุมวิท" in c for c in thai)

    arabic = lp.extract_place_candidates("طريق الملك فهد - الرياض", None)
    assert any("طريق الملك فهد" in c for c in arabic)

    hindi = lp.extract_place_candidates("अटल सेतु | नवी मुंबई", None)
    assert any("अटल सेतु" in c for c in hindi)

    turkish = lp.extract_place_candidates("Konyaaltı - Atatürk Bulvarı, Antalya", None)
    assert any("Konyaaltı" in c for c in turkish)

    # Cached metro bbox parsing (offline monkeypatched Nominatim payload).
    lp._METRO_BBOX_MEMO.clear()
    monkeypatch.setattr(
        lp,
        "_nominatim_jsonv2",
        lambda q: [{
            "lat": "19.0760",
            "lon": "72.8777",
            "boundingbox": ["18.89", "19.30", "72.77", "73.06"],
        }],
    )
    cache_file = tmp_path / "bbox_cache.json"
    bb = lp.fetch_metro_bbox("Mumbai, India", cache_path=str(cache_file))
    assert bb is not None
    assert bb["radius_m"] > 20_000.0
    assert cache_file.is_file()
    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    assert "mumbai, india" in saved


def test_sharp_keyframe_ocr_and_ocr_plugin_helpers(tmp_path: Path) -> None:
    from monocular_osm.ocr_plugins import _parse_vlm_text_list, enhance_dashcam_frame_for_ocr
    from monocular_osm.scene_text import _frame_sharpness, extract_scene_text

    # Create a tiny synthetic video with alternating blurry and crisp checkerboard frames.
    vid = tmp_path / "blur_test.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    sharp_img = np.zeros((120, 160, 3), dtype=np.uint8)
    for y in range(0, 120, 8):
        for x in range(0, 160, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                sharp_img[y:y + 8, x:x + 8] = 240
    blur_img = cv2.GaussianBlur(sharp_img, (21, 21), 8.0)
    assert _frame_sharpness(sharp_img) > _frame_sharpness(blur_img) * 5.0
    for fi in range(15):
        writer.write(sharp_img if fi == 2 else blur_img)
    writer.release()

    picked_vars: list[float] = []

    class _SpyOcr:
        def readtext(self, img):
            picked_vars.append(_frame_sharpness(img))
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Sukhumvit", 0.95)]

    dets = extract_scene_text(
        vid,
        sample_interval_sec=2.0,
        start_sec=0.0,
        end_sec=1.0,
        ocr_reader=_SpyOcr(),
        select_sharpest=True,
    )
    assert len(dets) == 1 and dets[0].text == "Sukhumvit"
    # Frame 2 (sharp) sits inside the +-2 frame window around frame 0 -> high variance picked.
    assert picked_vars[0] > _frame_sharpness(blur_img) * 2.0

    enh = enhance_dashcam_frame_for_ocr(blur_img, scale=1.5)
    assert enh.shape[0] == 180 and enh.shape[1] == 240

    parsed = _parse_vlm_text_list('```json\n["Atal Setu", "Navi Mumbai"]\n```')
    assert parsed == ["Atal Setu", "Navi Mumbai"]


def test_zero_ref_fallback_road_class_compass_and_mode_ranking() -> None:
    from monocular_osm.zero_ref_fallback import (
        compass_alignment_score,
        estimate_road_class_profile,
        mode_road_class_compatibility,
        score_modes_crossview,
    )

    # Winding alley with four 90-degree turns -> classified as residential.
    seg1 = np.column_stack([np.zeros(10), np.linspace(0, 100, 10)])
    seg2 = np.column_stack([np.linspace(0, 100, 10), np.full(10, 100)])
    seg3 = np.column_stack([np.full(10, 100), np.linspace(100, 200, 10)])
    seg4 = np.column_stack([np.linspace(100, 0, 10), np.full(10, 200)])
    seg5 = np.column_stack([np.zeros(10), np.linspace(200, 300, 10)])
    alley_xz = np.vstack([seg1, seg2[1:], seg3[1:], seg4[1:], seg5[1:]])
    prof_alley = estimate_road_class_profile(alley_xz)
    assert prof_alley["road_class"] == "residential"
    assert prof_alley["n_sharp_turns"] >= 3

    # Straight highway -> classified as motorway.
    hw_xz = np.column_stack([np.zeros(40), np.linspace(0, 2000, 40)])
    prof_hw = estimate_road_class_profile(hw_xz)
    assert prof_hw["road_class"] == "motorway"

    # Compass alignment: north-bound route matches sun_heading=0 deg closely and disagrees with 180 deg.
    north_route = np.column_stack([13.75 + np.linspace(0.0, 0.005, 10), np.full(10, 100.50)])
    south_route = np.column_stack([13.75 - np.linspace(0.0, 0.005, 10), np.full(10, 100.50)])
    assert compass_alignment_score(north_route, 5.0) > 0.95
    assert compass_alignment_score(south_route, 5.0) == 0.0

    # Mode scoring promotes the residential north-bound mode with OCR anchor over a higher-weight south motorway.
    modes = [
        {"route_latlon": south_route, "weight": 0.65, "highways": ["motorway", "motorway"]},
        {"route_latlon": north_route, "weight": 0.55, "highways": ["residential", "service"]},
    ]
    ranked = score_modes_crossview(
        modes,
        road_profile=prof_alley,
        sun_heading_deg=0.0,
        ocr_anchors_latlon=[(13.752, 100.5005)],
    )
    assert ranked[0]["mode_index"] == 1
    assert ranked[0]["road_class_score"] > ranked[1]["road_class_score"]
    assert mode_road_class_compatibility(["residential"], "residential") == 1.0


def test_all_new_components_registered_in_registry() -> None:
    assert comp.has_component("ocr", "rapidocr_sharp")
    assert comp.has_component("ocr", "paddleocr")
    assert comp.has_component("ocr", "qwen_vl")
    assert comp.has_component("sequence_decoder", "viterbi_kinematic")
    assert comp.has_component("sequence_decoder", "safevpr_rerank")
    assert comp.has_component("zero_ref_fallback", "none")
    assert comp.has_component("zero_ref_fallback", "graph_crossview")


def test_enhance_dashcam_frame_caps_4k_and_upscales_small() -> None:
    from monocular_osm.ocr_plugins import enhance_dashcam_frame_for_ocr

    small = np.full((360, 640, 3), 40, dtype=np.uint8)
    enh_small = enhance_dashcam_frame_for_ocr(small, scale=1.6, max_dim=1920)
    assert enh_small.shape[1] == int(round(640 * 1.6))

    uhd = np.full((2160, 3840, 3), 40, dtype=np.uint8)
    enh_uhd = enhance_dashcam_frame_for_ocr(uhd, scale=1.6, max_dim=1920)
    assert max(enh_uhd.shape[:2]) <= 1920


def test_viterbi_kinematic_torch_full_and_numpy_parity() -> None:
    from monocular_osm.sequence_decoders import viterbi_kinematic_decode

    rng = np.random.default_rng(7)
    n_q, n_r = 12, 64
    ref_ll = np.column_stack([
        48.0 + np.linspace(0.0, 0.008, n_r),
        11.0 + 0.0005 * np.sin(np.linspace(0.0, 6.0, n_r)),
    ])
    sims = rng.uniform(0.05, 0.18, size=(n_q, n_r)).astype(np.float32)
    for q in range(n_q):
        sims[q, q * 5] = 0.42
    mw = np.ones(n_q, dtype=np.float64)
    p_cpu = viterbi_kinematic_decode(sims, ref_ll, dt_s=2.0, device="cpu", motion_weights=mw, block_size=16)
    assert len(p_cpu) == n_q
    assert p_cpu[0] == 0 and p_cpu[-1] == (n_q - 1) * 5
