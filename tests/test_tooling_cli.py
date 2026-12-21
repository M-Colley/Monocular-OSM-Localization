"""Offline unit tests for OSM graph cache builder and Mapillary CC-BY sequence exporter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest import mock

import cv2
import networkx as nx
import numpy as np
from PIL import Image
import pytest

from monocular_osm import iclr2027_components as iclr
from monocular_osm import osm_data


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_osm_graph_cache_tiling_and_offline_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script("build_osm_graph_cache")
    assert mod.slugify_city("Bangkok, Thailand") == "bangkok"
    assert len(mod.plan_disc_tiles(13.7525, 100.4935, 5000.0)) == 1
    tiles = mod.plan_disc_tiles(13.7525, 100.4935, 12000.0, max_tile_radius_m=5200.0)
    assert len(tiles) >= 4
    assert all(r <= 5200.0 for _, _, r in tiles)

    g = nx.MultiDiGraph()
    g.graph["crs"] = "epsg:4326"
    g.add_node(1, x=100.4935, y=13.7525)
    g.add_node(2, x=100.4945, y=13.7535)
    g.add_edge(1, 2, 0, length=150.0, highway="residential")

    with mock.patch.object(mod, "_download_graph", return_value=g):
        sized, generic = mod.build_cache(
            city="Bangkok, Thailand",
            output_dir=tmp_path,
            radius_m=6000.0,
            center=(13.7525, 100.4935),
        )
    assert sized.name == "bangkok_6000m.graphml"
    assert sized.is_file() and generic.is_file()

    monkeypatch.setenv("MONO_OSM_GRAPH_CACHE", str(tmp_path))
    with mock.patch.object(osm_data, "_download_graph", side_effect=AssertionError("network must not run")):
        road = osm_data.fetch_city_graph("Bangkok, Thailand", around=(13.7525, 100.4935, 6000.0))
    assert len(road.polylines) == 1


def test_export_mapillary_sequence_enforces_rights_and_writes_gps_exif(tmp_path: Path) -> None:
    mod = _load_script("export_mapillary_sequence")
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(40):
        frame = np.full((120, 160, 3), (40 + i * 3, 110, 180), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    track_path = tmp_path / "track.json"
    # Points spaced ~15 m apart moving due north; middle duplicate at 0 m spacing must be skipped.
    track_data = {
        "points": [
            {"t_sec": 0.0, "lat": 48.4000, "lon": 9.9900},
            {"t_sec": 0.5, "lat": 48.4000, "lon": 9.9900},
            {"t_sec": 1.2, "lat": 48.40015, "lon": 9.9900},
            {"t_sec": 2.4, "lat": 48.40030, "lon": 9.9900},
        ]
    }
    track_path.write_text(json.dumps(track_data), encoding="utf-8")

    # Must refuse without --confirm-rights.
    with pytest.raises(PermissionError):
        mod.export_sequence(
            video_path=vid_path,
            track_path=track_path,
            out_dir=tmp_path / "blocked",
            license_id="CC-BY-4.0",
            confirm_rights=False,
        )

    # Must refuse non-permissive license strings.
    with pytest.raises(ValueError):
        mod.export_sequence(
            video_path=vid_path,
            track_path=track_path,
            out_dir=tmp_path / "blocked2",
            license_id="All-Rights-Reserved",
            confirm_rights=True,
        )

    out_dir = tmp_path / "exported"
    manifest = mod.export_sequence(
        video_path=vid_path,
        track_path=track_path,
        out_dir=out_dir,
        license_id="CC-BY-4.0",
        confirm_rights=True,
        min_spacing_m=10.0,
        min_interval_s=1.0,
        mask_bottom_frac=0.10,
    )
    assert manifest["n_selected_frames"] == 3
    assert manifest["n_written_frames"] == 3
    assert (out_dir / "mapillary_export_manifest.json").is_file()

    # Verify written EXIF GPS IFD round-trips cleanly through Pillow.
    img0 = Image.open(out_dir / "frame_00000.jpg")
    assert img0.size == (160, 108)  # 10% bottom HUD crop applied
    exif = img0.getexif()
    assert "CC-BY-4.0" in str(exif.get(0x010E, ""))
    gps_ifd = exif.get_ifd(0x8825)
    assert gps_ifd[1] == "N"
    assert gps_ifd[3] == "E"
    assert gps_ifd[16] == "T"
    assert float(gps_ifd[17]) == pytest.approx(0.0, abs=1.5)


def test_ttd_bright_textured_daytime_frame_stays_byte_identical() -> None:
    # Crisp bright scene with Immerkaer noise ~10 (foliage/asphalt texture) must NOT be blurred.
    rng = np.random.default_rng(123)
    bright = np.clip(140.0 + rng.normal(0.0, 16.0, (180, 320, 3)), 0, 255).astype(np.uint8)
    st = iclr.frame_degradation_stats(bright)
    assert st["mean_luma"] >= 100.0
    assert 8.5 < st["noise_sigma"] < 15.5
    out = iclr.test_time_denoise_frame(bright)
    assert np.array_equal(out, bright)
