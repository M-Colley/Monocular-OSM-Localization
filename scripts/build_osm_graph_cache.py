#!/usr/bin/env python3
"""Build local UTM-projected OSM ``.graphml`` caches for ``MONO_OSM_GRAPH_CACHE``.

Eliminates live public Overpass 502 timeouts and radius ceilings (for example,
megacities such as Bangkok or Mumbai) by generating local ``<city_slug>_<R>m.graphml``
caches from either:

1. A local Geofabrik ``.osm.pbf`` extract (using ``pyrosm`` or ``osmium`` when
   installed, completely offline), or
2. Tiled official Overpass / OSM API v0.6 sub-disc fetches (automatically
   splitting radii ``> 6000 m`` into overlapping ``<= 5200 m`` tiles so both
   Overpass mirrors and OSM API v0.6 succeed reliably).

Usage
-----
    python scripts/build_osm_graph_cache.py --city "Bangkok, Thailand" --radius-m 12000
    python scripts/build_osm_graph_cache.py --city "Bangkok, Thailand" --radius-m 15000 \
        --pbf /data/thailand-latest.osm.pbf --output-dir data/osm_graph_cache
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import networkx as nx
import osmnx as ox

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monocular_osm.geo import degree_half_extent  # noqa: E402
from monocular_osm.osm_data import _download_graph, save_graphml_atomic  # noqa: E402


def slugify_city(place: str) -> str:
    """Match ``osm_data.fetch_city_graph``'s ``MONO_OSM_GRAPH_CACHE`` slug rule."""
    return "".join(
        ch if ch.isalnum() else "_" for ch in place.split(",")[0].strip().lower()
    ).strip("_")


def plan_disc_tiles(
    lat: float,
    lon: float,
    radius_m: float,
    *,
    max_tile_radius_m: float = 5200.0,
) -> list[tuple[float, float, float]]:
    """Cover a circle of ``radius_m`` using overlapping discs of ``<= max_tile_radius_m``."""
    r = float(radius_m)
    if r <= float(max_tile_radius_m):
        return [(float(lat), float(lon), r)]
    # Grid of overlapping square-inscribed discs covering [-r, +r]^2.
    step_m = 1.25 * float(max_tile_radius_m)
    n_grid = max(2, int(math.ceil((2.0 * r) / step_m)))
    dlat, dlon = degree_half_extent(lat, lon, r)
    offsets = [
        -1.0 + (2.0 * i + 1.0) / float(n_grid) for i in range(n_grid)
    ]
    tile_r = min(float(max_tile_radius_m), max(2500.0, (r / float(n_grid)) * 1.55))
    tiles: list[tuple[float, float, float]] = []
    for oy in offsets:
        for ox_f in offsets:
            if math.hypot(ox_f, oy) <= 1.25:
                tiles.append((float(lat) + oy * dlat, float(lon) + ox_f * dlon, float(tile_r)))
    return tiles or [(float(lat), float(lon), float(max_tile_radius_m))]


def build_graph_from_pbf(
    pbf_path: Path,
    center: tuple[float, float],
    radius_m: float,
    *,
    network_type: str = "drive",
) -> nx.MultiDiGraph:
    """Extract a driving road MultiDiGraph around ``center`` from a local ``.osm.pbf``."""
    pbf_path = Path(pbf_path)
    if not pbf_path.is_file():
        raise FileNotFoundError(f"PBF extract not found: {pbf_path}")
    clat, clon = float(center[0]), float(center[1])
    dlat, dlon = degree_half_extent(clat, clon, float(radius_m))
    bbox = [clon - dlon, clat - dlat, clon + dlon, clat + dlat]

    # Prefer pyrosm when installed (returns OSMnx-compatible MultiDiGraph directly).
    try:
        from pyrosm import OSM  # type: ignore[import-not-found]

        osm = OSM(str(pbf_path), bounding_box=bbox)
        nodes, edges = osm.get_network(nodes=True, network_type="driving" if network_type == "drive" else network_type)
        g = osm.to_graph(nodes, edges, graph_type="networkx")
        if not isinstance(g, nx.MultiDiGraph):
            g = nx.MultiDiGraph(g)
        return g
    except ImportError:
        pass

    # Secondary offline option: pyosmium streaming XML writer -> ox.graph_from_xml.
    try:
        import osmium  # type: ignore[import-not-found]
        import tempfile

        class _BBoxFilter(osmium.SimpleHandler):
            def __init__(self, writer: Any, min_lon: float, min_lat: float, max_lon: float, max_lat: float):
                super().__init__()
                self.writer = writer
                self.bbox = (min_lon, min_lat, max_lon, max_lat)
                self.keep_nodes: set[int] = set()

            def node(self, n: Any) -> None:
                if n.location.valid():
                    if self.bbox[0] <= n.location.lon <= self.bbox[2] and self.bbox[1] <= n.location.lat <= self.bbox[3]:
                        self.keep_nodes.add(n.id)
                        self.writer.add_node(n)

            def way(self, w: Any) -> None:
                if "highway" in w.tags and any(nd.ref in self.keep_nodes for nd in w.nodes):
                    self.writer.add_way(w)

        with tempfile.TemporaryDirectory(prefix="pbf-crop-") as tmpdir:
            out_osm = Path(tmpdir) / "crop.osm"
            writer = osmium.SimpleWriter(str(out_osm))
            try:
                handler = _BBoxFilter(writer, bbox[0], bbox[1], bbox[2], bbox[3])
                handler.apply_file(str(pbf_path), locations=True)
            finally:
                writer.close()
            return ox.graph_from_xml(out_osm, simplify=True, retain_all=True)
    except ImportError as exc:
        raise ImportError(
            "Local .osm.pbf extraction requires `pyrosm` (`pip install pyrosm`) "
            "or `osmium` (`pip install osmium`). Omit --pbf to build via tiled Overpass / OSM API v0.6."
        ) from exc


def build_graph_tiled_online(
    place: str,
    center: tuple[float, float],
    radius_m: float,
    *,
    network_type: str = "drive",
    max_tile_radius_m: float = 5200.0,
) -> nx.MultiDiGraph:
    """Download and merge overlapping sub-discs into one WGS84 driving MultiDiGraph."""
    tiles = plan_disc_tiles(center[0], center[1], radius_m, max_tile_radius_m=max_tile_radius_m)
    subgraphs: list[nx.MultiDiGraph] = []
    for idx, tile in enumerate(tiles, start=1):
        print(f"[osm-cache] tile {idx}/{len(tiles)}: center=({tile[0]:.4f}, {tile[1]:.4f}) r={tile[2]:.0f} m")
        g_tile = _download_graph(place, network_type, tile)
        if g_tile is not None and len(g_tile.nodes) > 0:
            subgraphs.append(g_tile)
    if not subgraphs:
        raise RuntimeError(f"failed to download any OSM road tiles for {place!r}")
    if len(subgraphs) == 1:
        return subgraphs[0]
    merged = nx.compose_all(subgraphs)
    if "crs" not in merged.graph:
        merged.graph["crs"] = "epsg:4326"
    return merged


def resolve_center(city: str, lat: float | None, lon: float | None) -> tuple[float, float]:
    if lat is not None and lon is not None:
        return float(lat), float(lon)
    from monocular_osm.location_prior import _default_geocode, _latlon

    pt = _latlon(_default_geocode(city))
    if pt is None:
        raise RuntimeError(f"Could not geocode city {city!r}; pass --lat and --lon explicitly.")
    return float(pt[0]), float(pt[1])


def build_cache(
    *,
    city: str,
    output_dir: Path,
    radius_m: float = 12000.0,
    center: tuple[float, float] | None = None,
    pbf_path: Path | None = None,
    network_type: str = "drive",
    overwrite: bool = False,
    slug: str | None = None,
) -> tuple[Path, Path]:
    """Build and atomically save UTM-projected ``<slug>_<R>m.graphml`` and ``<slug>.graphml``."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    eff_slug = (slug or slugify_city(city)).strip()
    if not eff_slug:
        raise ValueError(f"empty city slug for {city!r}")
    sized_path = out_root / f"{eff_slug}_{int(round(float(radius_m)))}m.graphml"
    generic_path = out_root / f"{eff_slug}.graphml"
    if sized_path.is_file() and not overwrite:
        print(f"[osm-cache] existing cache retained: {sized_path}")
        return sized_path, generic_path

    eff_center = center or resolve_center(city, None, None)
    if pbf_path is not None:
        raw_g = build_graph_from_pbf(Path(pbf_path), eff_center, float(radius_m), network_type=network_type)
    else:
        raw_g = build_graph_tiled_online(city, eff_center, float(radius_m), network_type=network_type)

    proj_g = ox.project_graph(raw_g)
    save_graphml_atomic(proj_g, sized_path)
    save_graphml_atomic(proj_g, generic_path)
    print(
        f"[osm-cache] saved {len(proj_g.nodes)} nodes, {len(proj_g.edges)} edges "
        f"-> {sized_path} (set MONO_OSM_GRAPH_CACHE={out_root.resolve()})"
    )
    return sized_path, generic_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build local UTM-projected OSM .graphml caches for MONO_OSM_GRAPH_CACHE."
    )
    parser.add_argument("--city", required=True, help="City name (e.g. 'Bangkok, Thailand').")
    parser.add_argument("--lat", type=float, default=None, help="Optional center latitude override.")
    parser.add_argument("--lon", type=float, default=None, help="Optional center longitude override.")
    parser.add_argument("--slug", default=None, help="Optional output filename slug override.")
    parser.add_argument("--radius-m", type=float, default=12000.0, help="Road-graph radius in metres (default 12000).")
    parser.add_argument("--pbf", type=Path, default=None, help="Optional local Geofabrik .osm.pbf extract.")
    parser.add_argument("--network-type", default="drive", help="OSMnx network type (default drive).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "osm_graph_cache",
        help="Output cache directory for MONO_OSM_GRAPH_CACHE.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild even if target .graphml exists.")
    args = parser.parse_args(argv)

    center = (args.lat, args.lon) if (args.lat is not None and args.lon is not None) else None
    build_cache(
        city=args.city,
        output_dir=args.output_dir,
        radius_m=float(args.radius_m),
        center=center,
        pbf_path=args.pbf,
        network_type=args.network_type,
        overwrite=bool(args.overwrite),
        slug=args.slug,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
