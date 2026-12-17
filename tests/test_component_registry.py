"""Tests for the swappable benchmark component registry, CLI flags, and sweep runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from monocular_osm import components as comp


def test_builtin_tasks_and_defaults_registered() -> None:
    grouped = comp.list_components()
    assert set(grouped) == set(comp.COMPONENT_TASKS)
    for task in comp.COMPONENT_TASKS:
        default_name = comp.default_component_name(task)
        spec = comp.get_component(task, default_name)
        assert spec.task == task
        assert spec.name == default_name
        assert spec.default is True
        assert spec.builtin is True


def test_task_aliases_and_unknown_errors() -> None:
    assert comp.canonical_task("traj") == "trajectory"
    assert comp.canonical_task("vpr") == "vpr_backbone"
    assert comp.canonical_task("decoder") == "sequence_decoder"
    assert comp.canonical_task("source") == "ref_provider"
    assert comp.canonical_task("plate") == "plate_reader"
    assert comp.canonical_task("geocode") == "geocoder"
    with pytest.raises(ValueError, match="unknown component task"):
        comp.canonical_task("nonexistent_task")
    with pytest.raises(ValueError, match="unknown ocr component"):
        comp.get_component("ocr", "nonexistent_ocr")


def test_parse_component_overrides_and_table() -> None:
    parsed = comp.parse_component_overrides(["ocr=none", "traj=loopmap", "decoder=argmax"])
    assert parsed == {
        "ocr": "none",
        "trajectory": "loopmap",
        "sequence_decoder": "argmax",
    }
    table = comp.format_components_table("ocr")
    assert "`rapidocr`" in table
    assert "`easyocr`" in table
    assert "`none`" in table
    with pytest.raises(ValueError, match="TASK=BACKEND"):
        comp.parse_component_overrides(["ocr"])


def test_load_plugin_file_and_callable_hook(tmp_path: Path) -> None:
    plugin_file = tmp_path / "demo_swap_plugin.py"
    plugin_file.write_text(
        "from monocular_osm.components import component, register_component\n"
        "@component('ocr', 'demo_file_ocr', description='Demo OCR', license='MIT')\n"
        "def make_ocr():\n"
        "    class _R:\n"
        "        def readtext(self, image):\n"
        "            return [([[0, 0], [10, 0], [10, 10], [0, 10]], 'Main St', 0.99)]\n"
        "    return _R()\n"
        "def extra_hook():\n"
        "    register_component('geocoder', 'demo_file_geo', lambda q: (48.4, 10.0), license='MIT')\n",
        encoding="utf-8",
    )
    try:
        comp.load_plugin(str(plugin_file))
        assert comp.has_component("ocr", "demo_file_ocr")
        reader = comp.get_component("ocr", "demo_file_ocr").factory()
        assert reader.readtext(None)[0][1] == "Main St"

        comp.load_plugin(f"{plugin_file}:extra_hook")
        assert comp.has_component("geocoder", "demo_file_geo")
        assert comp.get_component("geocoder", "demo_file_geo").factory("Ulm") == (48.4, 10.0)
    finally:
        comp.unregister_component("ocr", "demo_file_ocr")
        comp.unregister_component("geocoder", "demo_file_geo")


def test_ocr_swap_none_and_custom() -> None:
    from monocular_osm.scene_text import _default_reader

    null_reader = _default_reader(("en",), False, engine="none")
    assert null_reader.readtext(np.zeros((8, 8, 3), dtype=np.uint8)) == []

    class _DummyOcr:
        def readtext(self, image):
            return [([[1, 1], [9, 1], [9, 9], [1, 9]], "Bahnhofstrasse", 0.91)]

    with comp.temporary_component("ocr", "dummy_ocr", lambda: _DummyOcr(), version="0.1"):
        reader = _default_reader(("en",), False, engine="dummy_ocr")
        dets = reader.readtext(np.zeros((8, 8, 3), dtype=np.uint8))
        assert len(dets) == 1 and dets[0][1] == "Bahnhofstrasse"


def test_trajectory_swap_and_cache_isolation(tmp_path: Path, monkeypatch) -> None:
    from monocular_osm import clip_trajectory as ct

    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"fake-video-bytes")
    monkeypatch.setenv("MONO_OSM_TRAJ_CACHE", str(tmp_path / "traj_cache"))

    calls: list[tuple] = []

    def _custom_traj(video_path: Path, start_sec: float, end_sec: float | None):
        calls.append((Path(video_path).name, start_sec, end_sec))
        ts = np.linspace(0.0, 20.0, 15)
        xz = np.column_stack([np.zeros(15), ts * 5.0])
        return xz, ts

    with comp.temporary_component("trajectory", "custom_sfm", _custom_traj, version="2"):
        used, reason = ct.resolve_backend("custom_sfm")
        assert used == "custom_sfm" and reason is None

        out1 = ct.clip_trajectory(fake_video, 0.0, 20.0, backend="custom_sfm")
        assert out1 is not None
        xz1, ts1, backend1 = out1
        assert backend1 == "custom_sfm"
        assert xz1.shape == (15, 2) and ts1.shape == (15,)
        assert len(calls) == 1

        # Second call hits disk cache under custom_sfm key.
        with comp.active_components(trajectory="custom_sfm"):
            out2 = ct.clip_trajectory(fake_video, 0.0, 20.0)
        assert out2 is not None and out2[2] == "custom_sfm"
        assert len(calls) == 1


def test_sequence_decoder_swap_in_vpr_and_metro(monkeypatch) -> None:
    from monocular_osm import kartaview_vpr as kv
    from monocular_osm import metro_vpr as mv

    sims = np.array([
        [0.10, 0.90, 0.20, 0.30],
        [0.80, 0.15, 0.25, 0.10],
        [0.12, 0.14, 0.88, 0.11],
        [0.05, 0.06, 0.07, 0.95],
    ], dtype=np.float32)
    ref_xy = np.array([
        [48.4000, 9.9900],
        [48.4010, 9.9910],
        [48.4020, 9.9920],
        [48.4030, 9.9930],
    ], dtype=np.float64)

    def _reverse_top(sim_mat, latlon, dt_s):
        return np.argmin(sim_mat, axis=1).astype(np.int32)

    with comp.temporary_component("sequence_decoder", "min_sim_test", _reverse_top, version="test"):
        path, name = kv._run_sequence_decoder(sims, ref_xy, 4.0, decoder="min_sim_test")
        assert name == "min_sim_test"
        assert np.array_equal(path, np.array([0, 3, 3, 0], dtype=np.int32))

        with comp.active_components(sequence_decoder="min_sim_test"):
            m_path, m_name = mv._decode_exact(sims, ref_xy, 4.0, "cpu")
        assert m_name == "min_sim_test"
        assert np.array_equal(m_path, path)

        # Argmax built-in swap works cleanly too.
        a_path, a_name = kv._run_sequence_decoder(sims, ref_xy, 4.0, decoder="argmax")
        assert a_name == "argmax"
        assert np.array_equal(a_path, np.array([1, 0, 2, 3], dtype=np.int32))


def test_ref_provider_swap() -> None:
    from monocular_osm import kartaview_vpr as kv

    sample = [{"id": "custom1", "lat": 48.40, "lon": 9.99, "url": "https://example.invalid/1.jpg"}]
    with comp.temporary_component(
        "ref_provider",
        "local_mock",
        lambda center, radius_m, cache_dir, cap: sample,
        version="1",
    ):
        refs = kv._fetch_refs_for("local_mock", (48.4, 9.99), 1000.0, None, 50, None)
        assert refs == sample


def test_vpr_backbone_swap_switches_resident_model(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from monocular_osm import kartaview_vpr as kv

    monkeypatch.setattr(kv, "_MODEL", None)
    monkeypatch.setattr(kv, "_MODEL_NAME", None)
    monkeypatch.setattr(kv, "_MODEL_REQUESTED", None)
    monkeypatch.setattr(kv, "_MODEL_DEVICE", None)

    class _TinyBackbone(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            return torch.ones((x.shape[0], self.dim), dtype=torch.float32, device=x.device)

    with comp.temporary_component(
        "vpr_backbone", "tiny_a", lambda device: _TinyBackbone(16), version="a1", meta={"dim": 16}
    ), comp.temporary_component(
        "vpr_backbone", "tiny_b", lambda device: _TinyBackbone(32), version="b1", meta={"dim": 32}
    ):
        assert kv._resolve_backbone("tiny_a", "cpu") == "tiny_a"
        assert kv.backbone_info()["name"] == "tiny_a"
        assert kv.backbone_info()["version"] == "a1"
        assert kv._MODEL.dim == 16

        # Switching to a second backbone in the same process reloads cleanly.
        assert kv._resolve_backbone("tiny_b", "cpu") == "tiny_b"
        assert kv.backbone_info()["name"] == "tiny_b"
        assert kv._MODEL.dim == 32


def test_plate_reader_and_geocoder_swaps() -> None:
    from monocular_osm import location_prior as lp
    from monocular_osm import plate_anchor as pa

    assert pa.plate_district_anchor("nonexistent.mp4", backend="none") is None
    sentinel = pa.PlateAnchor(
        lat=48.4, lon=9.99, radius_m=5000.0, code="UL", district="Ulm",
        votes=5, total_unique=5, margin=5.0, tally={"UL": 5},
    )
    with comp.temporary_component("plate_reader", "stub_plate", lambda video_path: sentinel):
        with comp.active_components(plate_reader="stub_plate"):
            assert pa.plate_district_anchor("any.mp4") == sentinel

    with comp.active_components(geocoder="offline"):
        assert lp._default_geocode("Ulm, Germany") is None

    table = {
        "Ulm, Germany": (48.4011, 9.9876),
        "Minster, Ulm, Germany": (48.3985, 9.9920),
        "Donauturm, Ulm, Germany": (48.3970, 9.9950),
    }
    with comp.temporary_component("geocoder", "stub_geo", lambda q: table.get(q)):
        with comp.active_components(geocoder="stub_geo"):
            res = lp.resolve_coarse_prior("Ulm, Germany", "Minster to Donauturm", None, min_places=2)
    assert res is not None
    assert set(res[3]) == {"Minster", "Donauturm"}


def test_cli_list_components_and_provenance_recording(capsys, tmp_path: Path, monkeypatch) -> None:
    from monocular_osm import cli
    from monocular_osm.pipeline import PipelineConfig
    from monocular_osm.provenance import collect_provenance

    monkeypatch.setattr(sys, "argv", ["osm-localize", "--list-components"])
    cli.main()
    out = capsys.readouterr().out
    assert "`ocr`" in out and "`trajectory`" in out and "`sequence_decoder`" in out

    cfg = PipelineConfig(
        url="local",
        city="Ulm, Germany",
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "out",
        ocr_engine="none",
        traj_backend="loopmap",
        vpr_backbone="eigenplaces",
        vpr_decoder="argmax",
        plate_backend="none",
        geocoder_backend="offline",
    )
    assert cfg.vpr_viterbi is False
    prov = collect_provenance(cfg)
    assert prov["components"]["ocr"]["name"] == "none"
    assert prov["components"]["trajectory"]["name"] == "loopmap"
    assert prov["components"]["vpr_backbone"]["name"] == "eigenplaces"
    assert prov["components"]["sequence_decoder"]["name"] == "argmax"
    assert prov["components"]["plate_reader"]["name"] == "none"
    assert prov["components"]["geocoder"]["name"] == "offline"


def test_benchmark_swap_matrix_leaderboard_and_health(capsys) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark as bm

    # Intentional backbone/source swaps are not marked degraded.
    assert bm.degraded_reasons(
        {"vpr_status": "ok", "vpr_source": "panoramax", "requested_vpr_source": "panoramax",
         "vpr_backbone": "eigenplaces", "requested_vpr_backbone": "eigenplaces"},
        token_set=True,
    ) == []
    # Unintended fallback from requested megaloc to eigenplaces is still flagged.
    reasons = bm.degraded_reasons(
        {"vpr_status": "ok", "vpr_source": "mapillary", "requested_vpr_source": "mapillary",
         "vpr_backbone": "eigenplaces", "requested_vpr_backbone": "megaloc"},
        token_set=True,
    )
    assert any("eigenplaces" in r for r in reasons)

    swept, combos = bm.parse_swap_matrix(
        ["ocr=rapidocr,none", "decoder=viterbi,argmax"],
        fixed={"trajectory": "orb"},
    )
    assert swept == ["ocr", "sequence_decoder"]
    assert len(combos) == 4
    assert combos[0] == {"trajectory": "orb", "ocr": "rapidocr", "sequence_decoder": "viterbi"}
    assert bm.variant_run_name("ablation", combos[1], swept) == "ablation__ocr-rapidocr__sequence_decoder-argmax"

    def _fake_summary(errs: dict[str, float], wall: float) -> dict:
        clips = {}
        reps = []
        for cid, err in errs.items():
            clips[cid] = {
                "name": cid, "fleet": "overlay", "city": "Ulm, Germany",
                "gt_n_waypoints": 10, "gt_waypoints_sha256": "abc123", "vo_segments": ["0:100"],
                "methods": {
                    "answer": {"symmetric_mean_m": {"median": err, "q25": err, "q75": err}},
                    "city_centroid": {"symmetric_mean_m": {"median": 5000.0}},
                },
            }
            reps.append({"clip": cid, "rep": 0, "wall_s": wall})
        return {"clips": clips, "reps": reps, "provenance": {}, "run_config": {"config": {}}}

    variants = [
        {"run_name": "sw__ocr-rapidocr", "components": {"ocr": "rapidocr"}},
        {"run_name": "sw__ocr-none", "components": {"ocr": "none"}},
    ]
    summaries = {
        "sw__ocr-rapidocr": _fake_summary({"c1": 40.0, "c2": 120.0, "c3": 350.0}, 15.0),
        "sw__ocr-none": _fake_summary({"c1": 80.0, "c2": 500.0, "c3": 600.0}, 12.0),
    }
    board = bm.build_swap_leaderboard("sw", variants, summaries, method="answer")
    assert board["rows"][0]["pass_200_n"] == 2
    assert board["rows"][1]["pass_200_n"] == 1
    assert board["rows"][1]["vs_baseline"]["worse"] == 3
    md = bm.render_swap_leaderboard(board)
    assert "Component Swap Leaderboard" in md
    assert "`sw__ocr-rapidocr`" in md
    assert "`sw__ocr-none`" in md

    assert bm.main(["components", "--task", "ocr", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "ocr" in payload and any(item["name"] == "rapidocr" for item in payload["ocr"])
