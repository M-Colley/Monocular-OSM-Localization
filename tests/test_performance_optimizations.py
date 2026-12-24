"""Regression & invariance tests for the accuracy-invariant pipeline speedups."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from monocular_osm import kartaview_vpr as kv
from monocular_osm import location_prior as lp
from monocular_osm import mvt
from monocular_osm import plate_anchor as pa
from monocular_osm.fast_frame_extract import extract_frames_fast
from monocular_osm.frame_extraction import extract_frames
from monocular_osm.scene_text import _sample_frames as _sample_ocr_frames
from monocular_osm.stages import prior as prior_stage


def _build_multilayer_mvt() -> bytes:
    """Create a valid MVT tile with large non-point layers plus an ``image`` layer."""
    tile = mvt.Tile()

    seq = tile.layers.add()
    seq.version = 2
    seq.name = "sequence"
    seq.extent = 4096
    seq.keys.append("id")
    for k in range(40):
        v = seq.values.add()
        v.string_value = f"seq_{k}"
        f = seq.features.add()
        f.type = 2  # LINESTRING
        f.tags.extend([0, k])
        f.geometry.extend([9, 10, 10, 18, 20, 20, 40, 40])

    img = tile.layers.add()
    img.version = 2
    img.name = "image"
    img.extent = 4096
    img.keys.append("id")
    for k in range(5):
        v = img.values.add()
        v.uint_value = 1000 + k
        f = img.features.add()
        f.type = 1  # POINT
        f.tags.extend([0, k])
        px = 100 + k * 200
        py = 200 + k * 150
        f.geometry.extend([9, px << 1, py << 1])

    return tile.SerializeToString()


def test_mvt_wire_layer_filter_matches_full_parse() -> None:
    raw = _build_multilayer_mvt()
    layer_bytes = mvt._extract_layer_bytes(raw, b"image")
    assert layer_bytes is not None
    assert len(layer_bytes) < len(raw)
    assert mvt._extract_layer_bytes(raw, b"missing_layer") is None

    vals, ll = mvt.decode_points(raw, "image", 14, 8642, 5672)
    assert vals == [1000, 1001, 1002, 1003, 1004]
    assert ll.shape == (5, 2)
    assert np.all(np.isfinite(ll))

    empty_v, empty_ll = mvt.decode_points(raw, "nonexistent", 14, 8642, 5672)
    assert empty_v == [] and empty_ll.shape == (0, 2)


def test_horizon_query_cache_keeps_10_8mb_descriptor(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    embed_calls = {"n": 0}

    def fake_embed(device, imgs, *, batch_size=24, prepare=None):
        embed_calls["n"] += 1
        # 80 queries * 4 views = 320 rows * 8448 dims * 4 bytes = 10.81 MB (> old 10 MB cap)
        n = len(imgs)
        v = torch.ones((n, 8448), dtype=torch.float32)
        return torch.nn.functional.normalize(v, dim=1)

    monkeypatch.setattr(kv, "_embed", fake_embed)
    frames = [np.zeros((32, 48, 3), dtype=np.uint8) for _ in range(80)]
    q_idx = np.arange(80)
    ref_emb = torch.nn.functional.normalize(torch.ones((10, 8448), dtype=torch.float32), dim=1)
    q_cache: dict = {}

    s1 = kv._query_similarities(
        frames, q_idx, ref_emb, "cpu", mode="horizon", batch_size=24,
        query_cache=q_cache, model_name="megaloc",
    )
    s2 = kv._query_similarities(
        frames, q_idx, ref_emb, "cpu", mode="horizon", batch_size=24,
        query_cache=q_cache, model_name="megaloc",
    )
    assert embed_calls["n"] == 1
    assert np.allclose(s1, s2)


def test_embed_uint8_fast_path_matches_cpu_prep(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    imgs = rng.integers(0, 256, size=(4, 512, 512, 3), dtype=np.uint8)

    monkeypatch.setattr(kv, "_MEAN", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
    monkeypatch.setattr(kv, "_STD", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))
    monkeypatch.setattr(kv, "_NORM_DEVICE_CACHE", {})
    # Linear pooling identity stub so any preprocessing difference shows up directly.
    monkeypatch.setattr(kv, "_MODEL", lambda x: x.mean(dim=(2, 3)))

    fast = kv._embed("cpu", imgs, batch_size=2)
    legacy = kv._embed("cpu", [kv._prep(imgs[i]) for i in range(len(imgs))], batch_size=2)
    assert torch.allclose(fast, legacy, atol=1e-6)


def test_streaming_pipeline_preserves_order_and_reuses_global_photo_cache(
    tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    fetched: list[str] = []

    def fake_fetch(sess, ref):
        rid = str(ref["id"])
        fetched.append(rid)
        # Deliberately invert sleep times so later refs finish earlier out-of-order.
        if rid.endswith("0"):
            time.sleep(0.03)
        val = int(rid.split("_")[-1])
        return np.full((512, 512, 3), val, dtype=np.uint8)

    def fake_embed(device, arr, *, batch_size=24, prepare=None):
        # Deterministic descriptor encoding the pixel fill value.
        vals = arr[:, 0, 0, 0].astype(np.float32)
        out = np.stack([vals, vals + 1.0, vals + 2.0, vals + 3.0], axis=1)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return torch.from_numpy(out)

    monkeypatch.setattr(kv, "_fetch_ref_pixels", fake_fetch)
    monkeypatch.setattr(kv, "_embed", fake_embed)

    gdir = str(tmp_path / "_global_emb")
    refs1 = [
        {"id": f"p_{i}", "lat": 48.0 + i * 0.001, "lon": 10.0, "url": f"https://img/{i}"}
        for i in range(6)
    ]
    e1, xy1 = kv._embed_refs_streaming(
        refs1, "cpu", str(tmp_path / "disc1"), model_name="fake",
        batch_size=2, global_emb_dir=gdir, id_prefix="mapillary",
    )
    assert e1.shape == (6, 4)
    assert np.allclose(xy1[:, 0], [48.0 + i * 0.001 for i in range(6)])
    assert len(fetched) == 6

    # Overlapping disc2 shares p_3, p_4, p_5 and adds p_6, p_7.
    fetched.clear()
    refs2 = [
        {"id": f"p_{i}", "lat": 48.0 + i * 0.001, "lon": 10.0, "url": f"https://img/{i}"}
        for i in range(3, 8)
    ]
    e2, xy2 = kv._embed_refs_streaming(
        refs2, "cpu", str(tmp_path / "disc2"), model_name="fake",
        batch_size=2, global_emb_dir=gdir, id_prefix="mapillary",
    )
    assert set(fetched) == {"p_6", "p_7"}
    assert e2.shape == (5, 4)
    assert torch.allclose(e1[3:6], e2[0:3], atol=1e-6)
    assert np.allclose(xy2[:, 0], [48.0 + i * 0.001 for i in range(3, 8)])


def test_viterbi_torch_full_and_tiled_match_exactly() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    n_q, n_r = 25, 160
    sims = rng.uniform(0.05, 0.35, size=(n_q, n_r)).astype(np.float32)
    ref_xy = np.column_stack([
        48.4 + rng.uniform(-0.02, 0.02, size=n_r),
        10.0 + rng.uniform(-0.02, 0.02, size=n_r),
    ])
    p_full = kv._viterbi_decode_torch(sims, ref_xy, 4.0, device="cpu", block_size=2048)
    p_tiled = kv._viterbi_decode_torch(sims, ref_xy, 4.0, device="cpu", block_size=32)
    p_np = kv._viterbi_decode(sims, ref_xy, 4.0)
    assert np.array_equal(p_full, p_np)
    assert np.array_equal(p_tiled, p_np)


def test_plate_anchor_cache_and_german_gate(tmp_path: Path, monkeypatch) -> None:
    vpath = tmp_path / "clip.mp4"
    vpath.write_bytes(b"fake-video-bytes")
    cpath = tmp_path / "plate_anchor_cache.json"

    calls = {"sample": 0, "alpr": 0}

    def fake_sample(vp, every_sec, max_frames):
        calls["sample"] += 1
        return [object(), object()]

    class _FakeAlpr:
        def predict(self, img):
            calls["alpr"] += 1
            txt = "UL-AB 123" if calls["alpr"] == 1 else "UL-CD 456"
            return [SimpleNamespace(ocr=SimpleNamespace(text=txt, confidence=0.95))]

    monkeypatch.setattr(pa, "_sample_frames", fake_sample)
    monkeypatch.setattr(pa, "_alpr", lambda: _FakeAlpr())

    a1 = pa.plate_district_anchor(
        str(vpath), geocode_fn=lambda q: (48.4, 9.99), cache_path=cpath
    )
    assert a1 is not None and a1.code == "UL" and calls["sample"] == 1

    # Second call hits disk cache without invoking video sampling or ALPR.
    a2 = pa.plate_district_anchor(
        str(vpath), geocode_fn=lambda q: (48.4, 9.99), cache_path=cpath
    )
    assert a2 == a1 and calls["sample"] == 1

    # Geographic gate skips German-only Kfz scanning for non-German cached cities.
    (tmp_path / "geocode_cache.json").write_text(
        json.dumps({"Tokyo, Japan": [35.6762, 139.6503], "Ulm, Germany": [48.4011, 9.9876]}),
        encoding="utf-8",
    )
    assert prior_stage._city_may_use_german_plates("Tokyo, Japan", tmp_path) is False
    assert prior_stage._city_may_use_german_plates("Ulm, Germany", tmp_path) is True


def test_location_prior_geocode_memoizes_hits_and_misses(monkeypatch) -> None:
    monkeypatch.setattr(lp, "_GEOCODE_MEMO", {})
    calls = {"n": 0}

    def fake_nom(query: str):
        calls["n"] += 1
        if "miss" in query:
            return []
        return [{"lat": "48.4", "lon": "9.99", "name": "Ulm", "category": "place", "type": "city", "place_rank": 16}]

    monkeypatch.setattr(lp, "_nominatim_jsonv2", fake_nom)
    assert lp._default_geocode("Ulm, Germany")["name"] == "Ulm"
    assert lp._default_geocode("ulm, germany")["name"] == "Ulm"
    assert lp._default_geocode("missing place") is None
    assert lp._default_geocode("missing place") is None
    assert calls["n"] == 2


def test_frame_extraction_grab_matches_stride_sample_count(tmp_path: Path) -> None:
    vp = tmp_path / "grab_test.mp4"
    writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (96, 64))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write mp4v on this platform")
    for i in range(60):
        writer.write(np.full((64, 96, 3), (i * 3 % 256, 20, 40), dtype=np.uint8))
    writer.release()

    out_fast = extract_frames_fast(vp, stride=2, max_frames=30, start_sec=0.0, end_sec=2.0, sample_count=6)
    out_ref = extract_frames(vp, stride=2, max_frames=30, start_sec=0.0, end_sec=2.0, sample_count=6)
    try:
        assert len(out_fast.frames) == len(out_ref.frames) == 6
        assert out_fast.timestamps == out_ref.timestamps
        for a, b in zip(out_fast.frames, out_ref.frames):
            assert np.array_equal(a, b)
    finally:
        out_fast.close()
        out_ref.close()


def _write_synthetic_clip(
    path: Path, n_frames: int = 90, size: tuple[int, int] = (160, 120), fps: float = 30.0
) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write mp4v on this platform")
    for i in range(n_frames):
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[:, :, 0] = (i * 3) % 256
        img[:, :, 1] = (i * 5 + 40) % 256
        img[:, :, 2] = (i * 7 + 80) % 256
        cv2.putText(img, str(i), (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(img)
    writer.release()


def test_extract_frames_grab_retrieve_matches_dense_read(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    _write_synthetic_clip(vid, n_frames=90, fps=30.0)

    out_sparse = extract_frames(vid, stride=3, start_sec=0.0, end_sec=3.0, sample_count=8)
    out_dense = extract_frames(vid, stride=3, start_sec=0.0, end_sec=3.0, sample_count=None)
    try:
        assert len(out_sparse.frames) == 8
        assert len(out_dense.frames) == 30
        keep = np.linspace(0, len(out_dense.frames) - 1, 8).astype(int)
        for k_out, k_ref in enumerate(keep):
            assert np.array_equal(out_sparse.frames[k_out], out_dense.frames[int(k_ref)])
            assert abs(out_sparse.timestamps[k_out] - out_dense.timestamps[int(k_ref)]) < 1e-6
    finally:
        out_sparse.close()
        out_dense.close()


def test_scene_text_sample_frames_monotonic_grab_matches_seek(tmp_path: Path) -> None:
    vid = tmp_path / "ocr_clip.mp4"
    _write_synthetic_clip(vid, n_frames=90, fps=30.0)

    sampled = list(_sample_ocr_frames(vid, start_sec=0.0, end_sec=3.0, interval_sec=0.5))
    assert len(sampled) == 6

    cap = cv2.VideoCapture(str(vid))
    try:
        for i, (ts, frame) in enumerate(sampled):
            expected_idx = i * 15
            cap.set(cv2.CAP_PROP_POS_FRAMES, expected_idx)
            ok, ref_frame = cap.read()
            assert ok
            assert abs(ts - expected_idx / 30.0) < 1e-6
            assert np.array_equal(frame, ref_frame)
    finally:
        cap.release()


def test_npz_read_scalar_str_reads_fingerprint_and_handles_missing(tmp_path: Path) -> None:
    npz_path = tmp_path / "cache.npz"
    np.savez(
        npz_path,
        request_fingerprint=np.array("deadbeef0123456789"),
        emb=np.zeros((4, 8), dtype=np.float32),
    )
    assert kv._npz_read_scalar_str(str(npz_path), "request_fingerprint") == "deadbeef0123456789"
    assert kv._npz_read_scalar_str(str(npz_path), "missing_key") is None
    assert kv._npz_read_scalar_str(str(tmp_path / "nonexistent.npz"), "request_fingerprint") is None


def test_global_emb_lookup_coalesced_contiguous_and_gapped_reads(tmp_path: Path) -> None:
    store_dir = str(tmp_path / "global_emb")
    rng = np.random.default_rng(42)
    items = [(f"mly:{i}", rng.standard_normal(64).astype(np.float32)) for i in range(40)]
    kv._global_emb_store(store_dir, items)

    subset_ids = [f"mly:{i}" for i in [*range(12), *range(18, 25), 35, 39]] + ["mly:missing"]
    found = kv._global_emb_lookup(store_dir, subset_ids)
    expected = {k: v for k, v in items if k in subset_ids}
    assert set(found.keys()) == set(expected.keys())
    for k, arr in expected.items():
        assert np.array_equal(found[k], arr)
