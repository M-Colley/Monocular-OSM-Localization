"""Offline unit tests for clean-room MIT ICLR 2027 localization components."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from monocular_osm import components as comp
from monocular_osm import iclr2027_components as iclr
from monocular_osm import kartaview_vpr as kv
from monocular_osm import osm_data
from monocular_osm import zero_ref_fallback as zrf


def _make_textured_scene(h: int = 180, w: int = 320, *, brightness: float = 1.0) -> np.ndarray:
    """Create a deterministic high-contrast synthetic street scene (BGR uint8)."""
    img = np.full((h, w, 3), int(145 * brightness), dtype=np.uint8)
    for x in range(16, w, 32):
        cv2.rectangle(img, (x, 20), (x + 14, h - 25), (int(60 * brightness), int(95 * brightness), int(185 * brightness)), -1)
    for y in range(24, h - 20, 28):
        cv2.line(img, (0, y), (w - 1, y), (int(230 * brightness), int(225 * brightness), int(215 * brightness)), 2)
    return img


def test_registry_exposes_iclr2027_components() -> None:
    assert comp.has_component("vpr_backbone", "megaloc_ttd")
    assert comp.has_component("sequence_decoder", "unips_morse_rerank")
    assert comp.has_component("zero_ref_fallback", "geosem_bev")
    assert comp.get_component("vpr_backbone", "megaloc_ttd").license == "MIT"
    assert comp.get_component("sequence_decoder", "unips_morse_rerank").license == "MIT"
    assert comp.get_component("zero_ref_fallback", "geosem_bev").license == "MIT"


def test_ttd_preserves_clean_frame_and_recovers_dark_noisy_or_blurry() -> None:
    clean = _make_textured_scene(brightness=1.0)
    clean_stats = iclr.frame_degradation_stats(clean)
    assert clean_stats["mean_luma"] >= 75.0
    assert clean_stats["noise_sigma"] <= 8.5
    assert clean_stats["lap_var"] >= 55.0
    out_clean = iclr.test_time_denoise_frame(clean)
    assert np.array_equal(out_clean, clean)

    rng = np.random.default_rng(7)
    dark_base = _make_textured_scene(brightness=0.22)
    noisy_dark = np.clip(dark_base.astype(np.float32) + rng.normal(0.0, 16.0, dark_base.shape), 0, 255).astype(np.uint8)
    in_stats = iclr.frame_degradation_stats(noisy_dark)
    out_dark = iclr.test_time_denoise_frame(noisy_dark)
    out_stats = iclr.frame_degradation_stats(out_dark)
    assert out_stats["mean_luma"] > in_stats["mean_luma"] + 15.0
    assert out_stats["noise_sigma"] < in_stats["noise_sigma"]

    blurry = cv2.GaussianBlur(clean, (15, 15), 4.0)
    blur_in = iclr.frame_degradation_stats(blurry)
    blur_out = iclr.frame_degradation_stats(iclr.test_time_denoise_frame(blurry))
    assert blur_in["lap_var"] < 55.0
    assert blur_out["lap_var"] > blur_in["lap_var"]


def test_morse_static_mask_separates_ego_shift_from_moving_foreground() -> None:
    rng = np.random.default_rng(42)
    bg = rng.integers(30, 225, size=(160, 280, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (5, 5), 1.0)
    # Pure uniform translation (static world under ego motion): almost all pixels stay static.
    shifted = np.roll(bg, shift=2, axis=1)
    mask_static, frac_static = iclr.compute_morse_static_mask(bg, shifted, grid_hw=(8, 8))
    assert mask_static.shape == (8, 8)
    assert frac_static >= 0.85

    # Inject a strongly moving foreground block in the bottom-right quadrant while background is static.
    f0 = bg.copy()
    f1 = bg.copy()
    cv2.rectangle(f0, (160, 85), (230, 140), (245, 245, 245), -1)
    cv2.rectangle(f1, (195, 85), (265, 140), (245, 245, 245), -1)
    mask_dyn, frac_dyn = iclr.compute_morse_static_mask(f0, f1, grid_hw=(8, 8))
    assert frac_dyn < frac_static
    assert float(np.mean(mask_dyn[4:, 4:])) < float(np.mean(mask_dyn[:3, :3]))

    seq_w = iclr.compute_morse_sequence_weights([bg, shifted, f0, f1], min_weight=0.30)
    assert seq_w.shape == (4,)
    assert np.all((seq_w >= 0.30) & (seq_w <= 1.0))


def test_unips_patch_salience_and_cross_image_similarity() -> None:
    # 20 identical repetitive sky/asphalt patches + 4 unique orthogonal landmark patches.
    d = 32
    bg_vec = np.zeros(d, dtype=np.float32)
    bg_vec[0] = 1.0
    tokens = np.tile(bg_vec, (24, 1))
    for i in range(4):
        v = np.zeros(d, dtype=np.float32)
        v[5 + i * 4] = 1.0
        tokens[20 + i] = v

    weights, qual = iclr.unips_patch_salience_weights(tokens, beta=4.0)
    assert weights.shape == (24,)
    assert np.isclose(float(np.sum(weights)), 1.0, atol=1e-5)
    assert 0.0 <= qual <= 1.0
    assert float(np.mean(weights[20:])) > float(np.mean(weights[:20])) * 5.0

    desc = iclr.unips_weighted_second_moment_descriptor(tokens, weights=weights)
    assert desc.shape == (2 * d,)
    assert np.isclose(float(np.linalg.norm(desc)), 1.0, atol=1e-5)

    # Matching salient landmark patch set scores much higher than mismatched landmark set.
    tokens_same = tokens.copy()
    tokens_diff = np.tile(bg_vec, (24, 1))
    for i in range(4):
        v = np.zeros(d, dtype=np.float32)
        v[24 + i] = 1.0
        tokens_diff[20 + i] = v
    sim_match = iclr.unips_cross_image_similarity(tokens, tokens_same, beta=4.0)
    sim_mismatch = iclr.unips_cross_image_similarity(tokens, tokens_diff, beta=4.0)
    assert sim_match > sim_mismatch + 0.30


def test_unips_morse_rerank_decode_recovers_linear_corridor() -> None:
    n_q, n_r = 8, 24
    # Corridor A (indices 0..7) moves smoothly north; decoy B (indices 8..23) is 2 km east.
    ref_ll = np.zeros((n_r, 2), dtype=np.float64)
    for i in range(n_q):
        ref_ll[i] = [48.1000 + i * 0.0005, 11.5000]
    for j in range(n_q, n_r):
        ref_ll[j] = [48.1000 + (j - n_q) * 0.0002, 11.5300]

    sims = np.full((n_q, n_r), 0.08, dtype=np.float32)
    for i in range(n_q):
        sims[i, i] = 0.28
    # Single-frame noisy spike at decoy ref 14 on frame 3.
    sims[3, 14] = 0.40

    frames = [_make_textured_scene(120, 200) for _ in range(n_q)]
    path, dec_name = kv._run_sequence_decoder(
        sims, ref_ll, 4.0, decoder="unips_morse_rerank", device="cpu", query_frames=frames,
    )
    assert dec_name == "unips_morse_rerank"
    assert path.shape == (n_q,)
    assert int(np.sum(path == np.arange(n_q))) >= 7


def test_megaloc_ttd_shares_megaloc_weights_and_isolates_query_cache() -> None:
    prev = (kv._MODEL, kv._MODEL_NAME, kv._MODEL_REQUESTED, kv._MODEL_DEVICE)
    try:
        dummy_model = mock.MagicMock()
        dummy_model.device = "cpu"
        kv._MODEL = dummy_model
        kv._MODEL_NAME = "megaloc"
        kv._MODEL_REQUESTED = "megaloc"
        kv._MODEL_DEVICE = "cpu"

        frames = [_make_textured_scene(96, 128)]
        key_base = kv._query_cache_key(frames, [0], "cpu", "warp", "megaloc")
        resolved = kv._resolve_backbone("megaloc_ttd", "cpu")
        assert resolved == "megaloc"
        assert kv._MODEL_REQUESTED == "megaloc_ttd"
        assert kv.backbone_info()["name"] == "megaloc_ttd"
        assert kv.backbone_info()["resolved_weights"] == "megaloc"

        key_ttd = kv._query_cache_key(frames, [0], "cpu", "warp", "megaloc")
        assert key_ttd != key_base
    finally:
        kv._MODEL, kv._MODEL_NAME, kv._MODEL_REQUESTED, kv._MODEL_DEVICE = prev


def test_score_route_geosem_bev_offline_with_mocked_aerial_patch() -> None:
    # Vertical road frame + mocked vertical road satellite patch -> finite score in [0, 1].
    frame = _make_textured_scene(180, 320)
    sat = np.full((256, 256, 3), 120, dtype=np.uint8)
    cv2.rectangle(sat, (108, 0), (148, 256), (70, 70, 70), -1)
    cv2.line(sat, (128, 0), (128, 256), (240, 240, 240), 2)
    route = np.array([
        [13.7563, 100.5018],
        [13.7573, 100.5018],
        [13.7583, 100.5018],
        [13.7593, 100.5018],
    ], dtype=np.float64)

    with mock.patch.object(iclr, "_fetch_esri_patch", return_value=sat):
        score = iclr.score_route_geosem_bev(route, [frame, frame, frame, frame], allow_network=True)
    assert 0.0 < score <= 1.0


def test_zero_ref_score_rebalances_with_satellite_scorer_and_backoff(tmp_path: Path) -> None:
    route_a = np.array([[13.75, 100.50], [13.76, 100.50]], dtype=np.float64)
    route_b = np.array([[13.75, 100.50], [13.75, 100.51]], dtype=np.float64)
    modes = [
        {"route_latlon": route_a, "weight": 0.50, "highways": ["residential"]},
        {"route_latlon": route_b, "weight": 0.50, "highways": ["residential"]},
    ]
    ranked = zrf.score_modes_crossview(
        modes,
        road_profile={"road_class": "residential"},
        satellite_scorer=lambda r: 0.90 if np.allclose(r, route_b) else 0.10,
    )
    assert ranked[0]["mode_index"] == 1
    assert ranked[0]["crossview_score"] == pytest.approx(0.90)
    assert ranked[0]["combined_score"] > ranked[1]["combined_score"] + 0.14

    # Verify adaptive radius backoff (6000 m -> 4500 m) when Overpass returns transient 502.
    tried_radii: list[float] = []

    def fake_fetch(city, cache_path=None, *, network_type="drive", around=None):
        tried_radii.append(float(around[2]))
        if float(around[2]) > 5000.0:
            raise RuntimeError("502 Bad Gateway")
        return None

    vo_xz = np.column_stack([np.zeros(20), np.linspace(0, 100, 20)])
    vo_ts = np.linspace(0.0, 20.0, 20)
    with mock.patch("monocular_osm.clip_trajectory.clip_trajectory", return_value=(vo_xz, vo_ts, "orb")), \
         mock.patch("monocular_osm.osm_data.fetch_city_graph", side_effect=fake_fetch), \
         mock.patch("monocular_osm.sun_heading.estimate_heading", return_value={"available": False}), \
         mock.patch("monocular_osm.scene_text.extract_scene_text", return_value=[]):
        out = zrf.run_zero_ref_geosem_bev(
            tmp_path / "dummy.mp4",
            "Bangkok, Thailand",
            (13.7563, 100.5018),
            tmp_path,
            search_radius_m=6000.0,
        )
    assert out is None
    assert tried_radii == [6000.0, 4500.0]


def test_osm_data_env_graph_cache_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import networkx as nx

    g = nx.MultiDiGraph()
    g.graph["crs"] = "EPSG:32647"
    g.add_node(1, x=660000.0, y=1520000.0)
    g.add_node(2, x=660100.0, y=1520000.0)
    g.add_edge(1, 2, 0, length=100.0, highway="residential")
    cached_file = tmp_path / "bangkok_6000m.graphml"
    osm_data.save_graphml_atomic(g, cached_file)

    monkeypatch.setenv("MONO_OSM_GRAPH_CACHE", str(tmp_path))
    with mock.patch.object(osm_data, "_download_graph", side_effect=AssertionError("should not hit network")):
        road = osm_data.fetch_city_graph("Bangkok, Thailand", around=(13.7563, 100.5018, 6000.0))
    assert len(road.polylines) == 1
