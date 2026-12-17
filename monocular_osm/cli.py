"""CLI entry point: video + city -> WGS84 position of the video.

Installed as the ``osm-localize`` console script; also runnable as
``python -m monocular_osm.cli`` or, from a checkout, ``python main.py``::

    osm-localize --video clip.mp4 --city "Ulm, Germany"   # local video file
    osm-localize --url ... --city ...                     # YouTube clip
    osm-localize                                           # default Ulm demo clip

The selected answer (lat/lon, route and map links) is printed at the end of
the run and written to output/<slug>/result.json under "answer". The
trajectory fit is retained under "position" for diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .city_inference import guess_city_from_title, slugify_submission
from .download import (
    DownloadError,
    VideoMetadata,
    fetch_video_metadata,
    load_cached_metadata,
    local_video_metadata,
    metadata_cache_path,
    write_cached_metadata,
)
from .pipeline import PipelineConfig, run_pipeline


def _reconfigure_stdio() -> None:
    """Force UTF-8, line-buffered stdout/stderr (Windows cp1252 guard).

    Avoids a crash when printing emoji/umlauts to a cp1252 console and
    makes every print() land immediately in redirected log files. Called
    at the start of :func:`main`; the root ``main.py`` shim also runs it
    before importing this module, so ``python main.py`` keeps its old
    import-time behaviour.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


DEFAULT_URL = "https://www.youtube.com/watch?v=ULl8s4qydrk"
DEFAULT_CITY = "Ulm, Germany"


def _parse_fusion_weights(text: str) -> dict:
    """argparse type for --fusion-weights: a JSON object of known names."""
    import json

    from .fusion import FusionWeights

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    try:
        FusionWeights.from_overrides(data)
    except (ValueError, TypeError) as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return {str(k): float(v) for k, v in data.items()}


def _parse_segment(s: str) -> tuple[float, float | None]:
    a, _, b = s.partition(":")
    start = float(a) if a else 0.0
    end = float(b) if b else None
    return start, end


# Frame budget that auto-stride aims for. ~4800 frames of 720p BGR is
# ~13 GB resident — comfortable on this 64 GB machine, and a frame count
# the VO stage is known to handle. Auto-stride scales the temporal
# sampling with the analyzed duration instead of silently truncating it.
_TARGET_FRAME_BUDGET = 4800
_NOMINAL_FPS = 30.0


def _auto_frame_stride(duration_sec: float | None, fps: float | None = None) -> int:
    """Pick a frame stride that keeps ~_TARGET_FRAME_BUDGET frames.

    7 min @30fps -> 3 (the historical default), 10 min -> 4, 15 min -> 6.
    ``fps`` is the source's real frame rate when known — a 60 fps upload
    at the nominal-30 assumption would get double the intended frame
    budget (~26 GB resident at 720p) and a 2x-denser VO baseline than
    the tuned default. Open-ended segments (duration None) fall back to
    the historical 3. Never below 3: smaller strides give a too-short VO
    baseline at urban speed and triple memory for no shape benefit.
    """
    if duration_sec is None or duration_sec <= 0:
        return 3
    if fps is None or fps <= 0:
        fps = _NOMINAL_FPS
    import math
    return max(3, math.ceil(duration_sec * fps / _TARGET_FRAME_BUDGET))


def _probe_video_fps(path: Path) -> float | None:
    """The container's frame rate, or None when unreadable."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 0.0
        finally:
            cap.release()
        return fps if fps > 0 else None
    except Exception:
        return None


# --- Metadata cache: lets --skip-download re-runs work fully offline ------
# The implementation lives next to fetch_video_metadata in download.py, since
# the fleet builder (scripts/build_overlay_fleet.py) needs the same guarantee.
# These names are kept as thin aliases so this module's call sites and tests
# read unchanged.

_metadata_cache_path = metadata_cache_path
_load_cached_metadata = load_cached_metadata
_write_cached_metadata = write_cached_metadata


def _resolve_city(explicit_city: str | None, url: str, title: str | None) -> str:
    if explicit_city:
        return explicit_city
    guessed = guess_city_from_title(title)
    if guessed:
        return guessed
    if url == DEFAULT_URL:
        return DEFAULT_CITY
    raise ValueError(
        "Could not infer a city from the video title; pass --city explicitly."
    )


def _validate_input_args(
    videos: list[Path] | None,
    urls: list[str] | None,
    city: str | None,
    *,
    infer_city: bool = False,
) -> None:
    """Reject invalid --video / --url / --city combinations.

    Local files have no title metadata worth trusting for city
    inference, so --video makes --city mandatory unless
    --infer-city-from-video (Stage 0 visual geolocation) is enabled.
    """
    if videos and urls:
        raise ValueError("Pass either --video or --url, not both.")
    if videos and not city and not infer_city:
        raise ValueError(
            "--city is required when using --video "
            "(e.g. --city 'Ulm, Germany'), or pass --infer-city-from-video."
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", nargs="+", type=Path, default=None,
                   help="One or more local video files (mutually exclusive with "
                        "--url; requires --city)")
    p.add_argument("--url", nargs="+", default=None,
                   help="One or more YouTube URLs (default: the Ulm demo clip)")
    p.add_argument("--video-path", type=Path, default=None,
                   help="Exact local video for one --url with --skip-download; "
                        "retains the URL's cached uploader metadata and cache identity")
    p.add_argument("--city", default=None,
                   help="City the video was filmed in, as 'City, Country' "
                        "(e.g. 'Ulm, Germany'). Required with --video unless "
                        "--infer-city-from-video is set; inferred from the video "
                        "title for URLs when omitted.")
    p.add_argument("--infer-city-from-video", action="store_true",
                   help="Stage 0 planet-scale city inference: when --city is omitted "
                        "(or cannot be inferred from the title), estimate the city "
                        "visually across world metros via StreetCLIP/CLIP (+ optional VLM).")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("output"))
    p.add_argument("--max-frames", type=int, default=None,
                   help="Cap on frames sampled from the video. Default: no cap — "
                        "the analyzed segment bounds the count.")
    p.add_argument("--frame-stride", type=int, default=None,
                   help="Take every Nth frame. Default: auto — picked so the "
                        "analyzed segment yields ~4800 frames (7 min -> 3, "
                        "10 min -> 4, 15 min -> 6).")
    p.add_argument("--frame-memory-mb", type=float, default=512.0,
                   help="Resident decoded-frame budget in MiB (default 512). "
                        "Long clips spill losslessly to temporary disk storage.")
    p.add_argument("--frame-max-width", type=int, default=None,
                   help="Optionally resize sampled frames to this maximum width; "
                        "preserves aspect ratio. Default: original resolution.")
    p.add_argument("--retrieval-only", action="store_true",
                   help="With --answer track, finish after retrieval produces a "
                        "track, skipping VO, Overpass and geometry. Without a "
                        "track, the full pipeline is the fallback.")
    p.add_argument("--vpr-multi-region", action="store_true",
                   help="Experimental: search places named in video metadata "
                        "as separate regions with independent reference budgets.")
    p.add_argument("--vpr-city-cover", action="store_true",
                   help="Experimental: cover the named municipality with local "
                        "search cells, then densify visually supported cells. "
                        "Use --vpr-region-cache-dir for larger reference pools.")
    p.add_argument("--vpr-city-coarse-cap", type=int, default=250,
                   help="Reference budget per coarse municipality cell (default 250).")
    p.add_argument("--vpr-city-fine-regions", type=int, default=3,
                   help="Maximum coarse cells to densify (default 3).")
    p.add_argument("--vpr-city-cell-selector", choices=("decoded", "raw-votes"), default="decoded",
                   help="Coarse-cell shortlist rule: existing decoded-track support "
                        "(default) or experimental raw similarity votes")
    p.add_argument("--vpr-metro-ring", action=argparse.BooleanOptionalAction, default=False,
                   help="Experimental: when the retrieval track's confidence is below the "
                        "pre-registered selective threshold (0.162), also search the city's "
                        "surroundings in cells, out to --vpr-metro-radius around its geocode.")
    p.add_argument("--vpr-metro-radius", type=float, default=20000.0,
                   help="Outer radius of the metro-ring search in metres (default 20000).")
    p.add_argument("--vpr-c2f-extend", action=argparse.BooleanOptionalAction, default=False,
                   help="Experimental: when the start or end of the coarse-to-fine track runs "
                        "along its disc's rim, follow the drive with overlapping discs and merge "
                        "the regional tracks.")
    p.add_argument("--vpr-c2f-extend-max", type=int, default=6,
                   help="Maximum extra discs for --vpr-c2f-extend (default 6).")
    p.add_argument("--vpr-pass1-cap", type=int, default=None,
                   help="Experimental: references kept in the tokened city-wide pass-1 "
                        "disc (default 1200). Above 6000 they are embedded in streamed "
                        "chunks and the sequence decode needs a CUDA GPU.")
    p.add_argument("--vpr-metro-dense", action=argparse.BooleanOptionalAction, default=False,
                   help="Unified metro-scale VPR: search the full metropolitan disc "
                        "(--vpr-metro-radius, default 20 km) with spatial micro-cell "
                        "deduplication, additive title/frame seeds, and multi-disc "
                        "corridor Pass-2 refinement.")
    p.add_argument("--vpr-metro-cap", type=int, default=24000,
                   help="Reference budget for the metro-dense Pass-1 disc (default 24000).")
    p.add_argument("--vpr-spatial-dedup-m", type=float, default=25.0,
                   help="Spatial micro-cell deduplication step in metres for metro-dense "
                        "Pass 1 (default 25.0; 0 disables).")
    p.add_argument("--vpr-corridor-radius", type=float, default=2500.0,
                   help="Radius in metres of each corridor Pass-2 disc (default 2500).")
    p.add_argument("--vpr-corridor-max-discs", type=int, default=4,
                   help="Maximum overlapping corridor discs along the Pass-1 track (default 4).")
    p.add_argument("--vpr-corridor-cap", type=int, default=2500,
                   help="Reference budget per corridor Pass-2 disc (default 2500).")
    p.add_argument("--vpr-auto-fallback-sources", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Automatically augment thin primary VPR regions with open "
                        "Panoramax and KartaView imagery in metro-dense mode (default on).")
    p.add_argument("--vpr-region-cap", type=int, default=6,
                   help="Maximum retrieval regions including the original search "
                        "region (default 6).")
    p.add_argument("--vpr-region-cache-dir", type=Path, default=None,
                   help="Optional cache root for additional regional references, "
                        "e.g. a drive with more free space. Original caches stay in data-dir.")
    p.add_argument("--vpr-query-mode", choices=["warp", "crops", "aspect"], default="warp",
                   help="Query preprocessing: original square warp, three square "
                        "crops, or aspect-preserving patch resize (default warp).")
    p.add_argument("--vpr-batch-size", "--vpr-query-batch-size",
                   dest="vpr_query_batch_size", type=int, default=4,
                   help="Maximum reference/query images embedded together (default 4); "
                        "smaller batches reduce inference memory.")
    p.add_argument("--video-title", default=None,
                   help="Optional uploader title for a local video or metadata override.")
    p.add_argument("--video-description", default=None,
                   help="Optional uploader description for a local video or metadata override.")
    p.add_argument(
        "--analyze-minutes",
        type=float,
        default=None,
        help="Analyze the first N minutes of the video (shorthand for "
             "--vo-segment 0:N*60; takes precedence over it). Longer windows "
             "cover more turns but accumulate more monocular VO drift.",
    )
    p.add_argument(
        "--vo-segment",
        default="0:420",
        help="Seconds 'start:end' of video to use for VO (default 0:420 = 7 min). "
             "~400s is the sweet spot before monocular VO drift degrades shape quality; "
             "a straight-line trajectory has no shape and cannot be localized.",
    )
    p.add_argument("--top-k", type=int, default=10,
                   help="Matcher candidates passed to the fusion channels.")
    p.add_argument("--walks-per-node", type=int, default=40,
                   help="Walk-enumeration budget per start node. Larger values "
                        "let the matcher generate routes with more turns at a "
                        "runtime cost; measure recall with "
                        "scripts/diagnose_pool_recall.py.")
    p.add_argument("--graph-filter", action="store_true",
                   help="EXPERIMENTAL, off by default: also run the road-graph particle "
                        "filter (monocular_osm/graph_filter.py) on the visual odometry and "
                        "store its route in result['filter_position'] (never the headline). "
                        "For independent whole-city video-only filtering use --answer filter. "
                        "See docs/graph_filter_kitti.md; its confidence is not calibrated.")
    p.add_argument("--graph-filter-speed", choices=("plane", "unit"), default="plane",
                   help="Step lengths for --graph-filter: 'plane' = metric, from the road "
                        "plane and --camera-height-m (falls back to 'unit' when the road "
                        "is not visible); 'unit' = the VO's unit steps.")
    p.add_argument("--camera-height-m", type=float, default=1.5,
                   help="Assumed camera height above the road for --graph-filter-speed "
                        "plane (a typical windscreen dashcam is 1.2-1.7 m). It sets a "
                        "global scale only, which the filter's scale state absorbs.")
    p.add_argument("--graph-filter-particles", type=int, default=None,
                   help="Particle count: default 200000 for the companion channel, "
                        "600000 for --answer filter.")
    p.add_argument("--graph-filter-map-path", type=Path, default=None,
                   help="Existing whole-city driving GraphML for the filter; never refetched "
                        "if this explicit file is missing or invalid. Filter-only mode otherwise "
                        "loads a dedicated named-city cache, independent of retrieval discs.")
    p.add_argument("--graph-filter-path-budget-mb", type=float, default=None,
                   help="Genealogy memory budget in MiB (filter-only default 256); "
                        "does not change the particle modes.")
    p.add_argument("--graph-filter-target-hz", type=float, default=10.0,
                   help="Video sampling rate for --answer filter when --frame-stride is omitted "
                        "(default 10 Hz, limited by the video's own FPS).")
    p.add_argument("--graph-filter-seed", type=int, default=0,
                   help="Random seed for --graph-filter.")
    p.add_argument("--graph-filter-vpr", action="store_true",
                   help="With --graph-filter: also feed the per-frame retrieval positions "
                        "to the filter as noisy absolute observations (untested on real "
                        "data beyond synthetic checks).")
    p.add_argument("--fusion-weights", type=_parse_fusion_weights, default=None,
                   metavar="JSON",
                   help="Override consensus-fusion weights for ablation, e.g. "
                        "'{\"sliding\": 0}'. Names: shape, sliding, turn, "
                        "anchor_gated, anchor_ungated, aerial, tile3d "
                        "(monocular_osm/fusion.py). Default: the published weights.")
    p.add_argument("--scale-recovery-thresh-m", type=float, default=150.0,
                   help="RANSAC inlier threshold (m) for the anchor similarity fit.")
    p.add_argument("--scale-recovery-min-inliers", type=int, default=3,
                   help="Minimum anchor inliers for the anchor similarity fit.")
    p.add_argument("--scale-recovery-min-baseline-m", type=float, default=250.0,
                   help="Minimum world extent (m) the inlier anchors must span.")
    p.add_argument(
        "--estimated-length-m",
        type=float,
        default=None,
        help="Approximate driven distance in meters; tunes OSM walk enumeration. "
             "Default: derived from the analyzed segment duration at urban "
             "average speed (~20 km/h). A prior far from the true route length "
             "badly distorts the shape match — only override when you know "
             "the actual distance.",
    )
    p.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="Subsample candidate start nodes (>=2 speeds up at cost of recall).",
    )
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--no-splat", action="store_true",
                   help="skip building/rendering the sparse splat point cloud")
    p.add_argument("--no-aerial", action="store_true",
                   help="skip the OSM-patch ORB feature match channel")
    p.add_argument("--use-tile3d", action="store_true",
                   help="enable the 3D-tile skyline channel: fetch the open "
                        "LoD2 CityGML city model (Berlin/Baden-Wuerttemberg, "
                        "auto-detected from the graph location) and re-rank "
                        "candidates by rendered-vs-observed skyline agreement. "
                        "Open data only; Google 3D Tiles is ToS-prohibited "
                        "for this use (see monocular_osm/citygml_lod2.py).")
    p.add_argument("--tile3d-source", default="auto",
                   choices=["auto", "berlin", "bw", "nrw", "bavaria", "osm"],
                   help="building-model source for --use-tile3d (default: "
                        "auto — official open LoD2 where it exists "
                        "(berlin/nrw=dl-de/zero-2.0, bw=dl-de/by-2.0, "
                        "bavaria=CC BY 4.0), else the WORLDWIDE 'osm' LoD1 "
                        "extrusion from OSM building heights, ODbL)")
    p.add_argument("--tile3d-samples", type=int, default=16,
                   help="frames sampled along the route for the tile3d "
                        "skyline comparison (clamped to >= 1)")
    p.add_argument("--tile3d-max-tiles", type=int, default=80,
                   help="cap on fetched LoD2 km-tiles; if candidates extend "
                        "beyond the fetched coverage the channel deactivates "
                        "rather than mis-score them, so raise this for "
                        "city-wide blind runs")
    p.add_argument("--tile3d-tiebreak", action="store_true",
                   help="(experiment) let a clearly discriminative tile3d "
                        "skyline channel promote its top candidate over the "
                        "shape pick. Triple-gated (score margin + tight "
                        "skyline error + winner already high on shape), so it "
                        "no-ops where skylines don't discriminate. Helps dense "
                        "high-rise (Berlin), inert on uniform mid-rise (Ulm).")
    p.add_argument("--tile3d-adaptive", action="store_true",
                   help="uncertainty-aware fusion: scale the tile3d weight by "
                        "how discriminative its skyline scores are (self-mutes "
                        "on uniform mid-rise, full weight in dense high-rise) "
                        "instead of a fixed 0.4.")
    p.add_argument("--tile3d-refine", action="store_true",
                   help="metric placement refinement: after selection, "
                        "optimize a small rigid transform of the anchored "
                        "route to best align its rendered skyline with the "
                        "video (LoD-Loc-style). Attacks the absolute-placement "
                        "residual an anchor leaves; no-op-safe.")
    p.add_argument("--tile3d-skyseg", action="store_true",
                   help="use a Cityscapes SegFormer to segment the observed "
                        "sky/skyline instead of the Lab-smoothness heuristic "
                        "(robust to night/glare/occlusion; needs transformers "
                        "+ a one-off model download).")
    p.add_argument("--splat-max-pairs", type=int, default=80,
                   help="cap on frame pairs used to triangulate the splat")
    p.add_argument("--use-da3", action="store_true",
                   help="run Depth Anything 3 (CUDA) for a dense reconstruction")
    p.add_argument("--use-da3-trajectory", action="store_true",
                   help="use Depth Anything 3's globally-consistent camera path as the "
                        "trajectory fed to the shape matcher, instead of monocular VO "
                        "(needs CUDA). DA3 is metric and multi-frame-consistent, so it "
                        "has far less accumulated drift than frame-to-frame VO — the "
                        "dominant error source on long clips. VO is still used for the "
                        "splat/IPM renders.")
    p.add_argument("--da3-keyframes", type=int, default=32,
                   help="number of keyframes to feed DA3 (must fit in GPU memory)")
    p.add_argument("--use-mapanything-trajectory", action="store_true",
                   help="EXPERIMENTAL (does NOT improve accuracy — see below). Use "
                        "MapAnything (3DV'26) as the matcher's trajectory via "
                        "submap-stitching (monocular_osm/mapanything_trajectory.py): short "
                        "high-overlap windows reconstructed feed-forward then chained "
                        "by a scale-guarded Sim(3). It recovers the metric scale a "
                        "single pass collapses and fits the trajectory SHAPE better "
                        "than VO (219 vs 258 m global-fit RMS on Ulm), but end-to-end "
                        "it localized WORSE (final start err 1400 vs 664 m on the Ulm "
                        "GT clip): a lower-drift path doesn't fix candidate SELECTION, "
                        "which is the real bottleneck. Kept as a research toggle. Needs "
                        "the mapanything package + GPU + ~9GB weights; no-op if missing.")
    p.add_argument("--openvo-trajectory", type=Path, default=None,
                   help="path to a precomputed OpenVO (CVPR'26) trajectory (KITTI 3x4 "
                        "poses .txt) to feed the shape matcher instead of VO. OpenVO is "
                        "intrinsic-free metric dashcam VO with lower drift than our VO "
                        "(196 vs 241 m global-fit RMS on Ulm). Tests whether a better "
                        "trajectory improves end-to-end OSM selection.")
    p.add_argument("--vggt-long-trajectory", type=Path, default=None,
                   help="Use a VGGT-Long camera_poses.txt (flattened 4x4 C2W "
                        "rows; 12-col KITTI rows also accepted) as the matcher "
                        "trajectory. ~30%% lower shape RMS than OpenVO on KITTI "
                        "0033 (148.6 vs 211.0 m) but flag-gated: better shape "
                        "has not implied better end-to-end before "
                        "(MapAnything). Takes precedence over staged OpenVO.")
    p.add_argument("--no-openvo-default", action="store_true",
                   help="disable the default of auto-using a staged OpenVO trajectory "
                        "(<data_dir>/openvo_trajectory.txt) as the matcher input; force "
                        "the built-in monocular VO instead.")
    p.add_argument("--full-splat", action="store_true",
                   help="render the splat (sparse and/or DA3) as anisotropic "
                        "alpha-blended Gaussians instead of isotropic disks. "
                        "Pure CPU; adds a few seconds. Produces *_topdown_hq.png.")
    p.add_argument("--full-splat-scale", type=float, default=1.4,
                   help="size multiplier for anisotropic Gaussians (raise for sparse clouds)")
    p.add_argument("--full-splat-opacity", type=float, default=0.55,
                   help="per-Gaussian opacity in the anisotropic top-down render")
    p.add_argument("--train-3dgs", action="store_true",
                   help="run a full gradient-descent 3DGS fit on top of the "
                        "DA3 reconstruction (requires --use-da3, CUDA, and "
                        "`pip install gsplat`). Produces splat_3dgs.ply.")
    p.add_argument("--train-3dgs-iters", type=int, default=2000,
                   help="number of optimization iterations for --train-3dgs")
    p.add_argument("--enable-ipm", action="store_true",
                   help="render an inverse-perspective-mapped road-plane BEV")
    p.add_argument("--ipm-height", type=float, default=1.4,
                   help="dashcam height above road (meters)")
    p.add_argument("--ipm-pitch", type=float, default=6.0,
                   help="dashcam downward tilt (degrees)")
    p.add_argument("--enable-sliding-window", action="store_true",
                   help="re-score full-route candidates by support across trajectory windows")
    p.add_argument("--sliding-window-size", type=int, default=64,
                   help="window size in resampled trajectory points for sliding-window matching")
    p.add_argument("--sliding-window-step", type=int, default=32,
                   help="step size in resampled trajectory points for sliding-window matching")
    p.add_argument("--embedding-sources", nargs="*",
                   choices=("osm", "geotessera", "esri", "satellite"), default=[],
                   help="optional deep embedding retrieval sources to compare against the "
                        "top-down query. 'esri'/'satellite' = real RGB orthoimagery "
                        "(recommended for IPM↔satellite comparison).")
    p.add_argument("--embedding-model", default="resnet18",
                   help="deep image embedding model used for retrieval: 'resnet18' (offline, "
                        "ImageNet) or 'dinov2_vits14'/'dinov2_vitb14'/'dinov2_vitl14' "
                        "(cross-domain VPR backbone, downloads weights on first use).")
    p.add_argument("--geotessera-year", type=int, default=2024,
                   help="GeoTessera embedding year when geotessera retrieval is enabled")
    p.add_argument("--enable-ocr-anchor", action="store_true",
                   help="OCR scene text (signs/POIs) and geocode it into absolute "
                        "position anchors that seed enumeration and re-rank "
                        "candidates. The one channel that injects absolute "
                        "geographic info from the video. Needs easyocr + network "
                        "geocoding (both cached after first run).")
    p.add_argument("--ocr-super-res", action="store_true",
                   help="Upscale + sharpen frames before OCR (monocular_osm/scene_text._upscale_sharpen) "
                        "to recover legible street/place names from low-res signage. On London "
                        "720p it ~doubled high-confidence detections and recovered geocodable "
                        "names (Holborn, Bloomsbury, Euston) the original missed. Pair with "
                        "--enable-ocr-anchor.")
    p.add_argument("--ocr-sample-interval-sec", type=float, default=6.0,
                   help="Seconds between frames sampled for OCR (default 6).")
    p.add_argument("--no-osm-gazetteer", dest="use_osm_gazetteer",
                   action="store_false",
                   help="Disable the local OSM gazetteer anchor source (on by "
                        "default): fuzzy-matches OCR text against named OSM "
                        "features (POIs, transit stops) in the graph area — "
                        "offline, free, additive. It recovered 2 sub-300 m "
                        "anchors on London where Nominatim found none.")
    p.set_defaults(use_osm_gazetteer=True)
    p.add_argument("--classify-signs", action="store_true",
                   help="Classify each OCR anchor's sign as here vs direction "
                        "(Gemma 4) and drop directional signs, which name "
                        "places elsewhere and geocode off-route (the London "
                        "'Holborn' failure). GPU; needs ~9.5 GB free VRAM.")
    p.add_argument("--ocr-min-confidence", type=float, default=0.5,
                   help="Min OCR confidence for a detection to be geocoded (default 0.5).")
    p.add_argument("--ocr-video", type=Path, default=None,
                   help="Separate (higher-res, e.g. 4K) video used for OCR only; "
                        "VO/matching stay on the main video. Lets a 4K source feed "
                        "street-plate OCR without re-running VO at 4K.")
    p.add_argument("--no-scale-recovery", action="store_true",
                   help="Disable anchor-based metric scale recovery / georeferencing "
                        "(ideas 1+2). On by default; auto-declines when anchors are "
                        "too sparse/noisy for a reliable fit.")
    p.add_argument("--use-ipm-scale", action="store_true",
                   help="Estimate route length from ground-plane optical flow (idea 3). "
                        "Off by default — needs camera calibration to be reliable.")
    p.add_argument("--scale-lock", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Lock the matcher's alignment scale to the metric length prior "
                        "instead of a free Procrustes scale, so the localized route "
                        "spans the true extent (fixes route compression / the far-end "
                        "tail error). ON by default (best config); --no-scale-lock to disable.")
    p.add_argument("--osm-around", default=None,
                   help="Bound the OSM graph to a disc 'lat,lon,radius_m' instead of "
                        "the whole named city. Required for mega-cities (e.g. London) "
                        "where fetching the full place is infeasible.")
    p.add_argument("--coarse-from-video", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="GPS-free coarse prior: when --osm-around is not given, derive "
                        "the search disc from the place names the uploader wrote in the "
                        "video title/description (geocoded; monocular_osm/location_prior.py). Far "
                        "tighter than the city centroid — the deployable seed for drives "
                        "the title actually names. ON by default; no-op when --osm-around "
                        "is given or no place resolves. --no-coarse-from-video to disable.")
    p.add_argument("--coarse-from-frames", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="GPS-free coarse prior from the video FRAMES (used when no disc "
                        "and no title prior): license-plate registration district + "
                        "legible place names read by OCR, geocoded to bound the search "
                        "near the drive. Fast/deterministic; ON by default, no-op if "
                        "nothing resolves. --no-coarse-from-frames to disable.")
    p.add_argument("--coarse-from-vlm", action="store_true",
                   help="Also try a VLM scene-read as a coarse seed when plate+OCR find "
                        "nothing (implies --coarse-from-frames). Off by default: loading "
                        "the VLM adds minutes and can time out over a whole city.")
    p.add_argument("--use-vpr-prior", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Blind coarse-location prior via Visual Place Recognition on "
                        "street imagery (--vpr-source) + MegaLoc retrieval (EigenPlaces "
                        "is the offline fallback if MegaLoc's hub fetch fails; "
                        "monocular_osm/kartaview_vpr.py). Shape-INDEPENDENT — the fix for the "
                        "selection wall; 3-31 m to route on all GT clips with Mapillary. "
                        "Used as a re-rank centre + the anchor-primary placement prior; "
                        "runs with or without --osm-around. (Gating the OSM graph to the "
                        "prior was refuted by experiment, so there is no gate knob.) "
                        "Needs requests + model weights; no-op if unavailable.")
    p.add_argument("--vpr-search-radius", type=float, default=3000.0,
                   help="Radius (m) around the city centre to fetch VPR reference "
                        "photos for --use-vpr-prior (default 3000).")
    p.add_argument("--vpr-cap", type=int, default=1500,
                   help="Max VPR reference photos fetched+embedded per clip "
                        "(default 1500). The fetch uniform-subsamples to this "
                        "cap, so a low cap thins dense areas; raise it to "
                        "densify retrieval-bound starts (cold-cache refetch).")
    p.add_argument("--vpr-coarse-to-fine", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Two-pass VPR: after pass 1 over the (wide) coarse-prior "
                        "disc, re-fetch a TIGHT disc around the resulting centre "
                        "and re-run VPR, re-centring the OSM graph tight too. "
                        "ON by default; no-op when --osm-around gives a tight disc. "
                        "Lets a coarse deployable prior (city/OCR/VLM, no GT) "
                        "reach GT-seeded accuracy where pass 1 lands within "
                        "~1 km. Fires only when pass 1 was wider than 1.2x the "
                        "tight radius (which is itself floored by the route-"
                        "length prior), so GT-seeded tight runs are untouched.")
    p.add_argument("--vpr-seed-ring", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="When a coarse seed (title place names, plate district) "
                        "is wider than --vpr-search-radius, also search a sparse "
                        "outer ring of references out to the seed radius (max "
                        "8 km), keeping the dense core set unchanged.")
    p.add_argument("--answer", choices=["fit", "track", "checked", "filter", "poi", "assisted"], default="track",
                   help="Route written to result['answer']: the retrieval track "
                        "itself (default; the fit when retrieval found nothing), the "
                        "trajectory fit (result['position']), or the fit checked "
                        "against the track (replaced by the track when they disagree "
                        "by over 250 m). Chosen by the pre-registered "
                        "answer_selection rule on the dev clips. 'filter' runs only video VO "
                        "and the independent whole-city road-graph filter; skips retrieval/matching. "
                        "'poi' is an EXPERIMENTAL all-branch literal-POI component; no fallback answer.")
    p.add_argument("--graph-filter-only", action="store_const", const="filter", dest="answer",
                   help="Alias for --answer filter; saves and selects the independent filter route.")
    p.add_argument("--poi-only", action="store_const", const="poi", dest="answer",
                   help="Alias for --answer poi; EXPERIMENTAL video OCR + city POIs + neighborhood imagery.")
    p.add_argument("--assisted-only", action="store_const", const="assisted", dest="answer",
                   help="EXPERIMENTAL fixed input-only assisted policy with isolated component runs.")
    p.add_argument("--assisted-cpu-threads", type=int, default=4,
                   help="CPU threads per assisted visual child for torch/BLAS (default 4, as every "
                        "assisted result so far). More threads give the same retrieval descriptors "
                        "faster (0.75 s/image at 4, 0.42 at 16 on a 20-core CPU).")
    p.add_argument("--assisted-profile", choices=["v1", "v2", "v3", "v4"], default="v1",
                   help="Versioned assisted experiment: v2 uses all OCR regions in one weak-motion image decode; "
                        "v3 preserves v1 stages and adds an experimental full-support metadata reference-mean decode.")
    p.add_argument("--runtime-budget-s", type=float, default=None,
                   help="Overall assisted wall budget; inherits the benchmark deadline when present.")
    p.add_argument("--runtime-finalization-reserve-s", type=float, default=120.,
                   help="Assisted budget reserved for mandatory Answer/audit/freeze publication (default120s).")
    p.add_argument("--runtime-cleanup-reserve-s", type=float, default=10.,
                   help="Assisted budget reserved for stopping owned child processes (default10s).")
    p.add_argument("--poi-radius-m", type=float, default=1000.0,
                   help="EXPERIMENTAL POI neighborhood radius for every literal branch (default 1000 m).")
    p.add_argument("--poi-ref-cap", type=int, default=500,
                   help="EXPERIMENTAL equal reference cap per POI branch (default 500); no branch pruning.")
    p.add_argument("--poi-map-path", type=Path, default=None,
                   help="Existing whole-city driving GraphML for the POI component; a trusted city-map database.")
    p.add_argument("--poi-inventory-dir", type=Path, default=None,
                   help="Shared city retail-inventory cache; default is poi_inventory beside submission data folders.")
    p.add_argument("--vpr-c2f-radius", type=float, default=2000.0,
                   help="Tight second-pass disc radius (m) for "
                        "--vpr-coarse-to-fine (default 2000).")
    p.add_argument("--vpr-source",
                   default="mapillary",
                   help="VPR reference imagery source (default mapillary; built-ins: "
                        "kartaview, mapillary, panoramax, union, or any custom "
                        "ref_provider registered via --component-plugin).")
    p.add_argument("--vpr-backbone", default="megaloc",
                   help="VPR global descriptor backbone (default megaloc; built-ins: "
                        "megaloc, eigenplaces, or any custom vpr_backbone registered "
                        "via --component-plugin).")
    p.add_argument("--sequence-decoder", default="viterbi",
                   help="Temporal VPR sequence decoder (default viterbi; built-ins: "
                        "viterbi, argmax, or any custom sequence_decoder registered "
                        "via --component-plugin).")
    p.add_argument("--traj-backend", default=None,
                   help="Monocular camera trajectory backend (default None -> "
                        "MONO_OSM_TRAJ_BACKEND or orb; built-ins: orb, loopmap, da3, "
                        "auto, or any custom trajectory backend registered via "
                        "--component-plugin).")
    p.add_argument("--plate-backend", default="fast_alpr",
                   help="License-plate district reader backend (default fast_alpr; "
                        "built-ins: fast_alpr, none, or any custom plate_reader).")
    p.add_argument("--geocoder-backend", default="nominatim",
                   help="Place-name geocoder backend for title/OCR priors (default "
                        "nominatim; built-ins: nominatim, offline, or any custom geocoder).")
    p.add_argument("--zero-ref-fallback", default="none",
                   help="Abstention-triggered zero-street-view fallback (default none; "
                        "built-ins: none, graph_crossview, or any custom zero_ref_fallback).")
    p.add_argument("--component", action="append", default=[], metavar="TASK=BACKEND",
                   help="Swap a registered benchmark component by task name, repeatable "
                        "(for example --component ocr=easyocr --component trajectory=loopmap). "
                        "Overrides the matching individual flag.")
    p.add_argument("--component-plugin", action="append", default=[], metavar="MODULE_OR_PATH",
                   help="Python file or importable module registering custom benchmark "
                        "components via monocular_osm.components (repeatable).")
    p.add_argument("--list-components", action="store_true",
                   help="Print all registered swappable benchmark tasks and backends, then exit.")
    p.add_argument("--vpr-two-pass", action="store_true",
                   help="Match at both the VO scale and a scale pinned to the "
                        "VPR track extent, keeping whichever candidates better "
                        "explain the full VPR track. Fixes candidate SHAPE "
                        "where the VO scale is wrong (London mean 355->76 m), "
                        "but the anchor placement's own scale retry + "
                        "orientation refine now reach the same headline "
                        "without the second matching pass (A/B 2026-07-04: "
                        "identical on London/Ulm/comma) — so off by default. "
                        "Needs --use-vpr-prior.")
    p.add_argument("--no-vpr-viterbi", action="store_true",
                   help="Disable the Viterbi sequence decode of the VPR track "
                        "(fall back to per-frame argmax retrieval). The decode "
                        "is on by default: it transformed the weak clips "
                        "(0009 mean 80->36 m, 0033 pins unlocked) for a small "
                        "London cost (start 31->51 m); fleet mean 109.6->90.2 m.")
    p.add_argument("--use-vpr-sequence", action="store_true",
                   help="EXPERIMENTAL: score candidates against the per-frame VPR track "
                        "(sequence-median distance at matched arc fractions) instead of "
                        "the centroid-only distance. Untested on GT; off by default.")
    p.add_argument("--use-plate-anchor", action="store_true",
                   help="Blind coarse-location prior from license-plate REGISTRATION "
                        "DISTRICTS (monocular_osm/plate_anchor.py): read the EU plate region prefix "
                        "(UL, M, B...) across the clip, vote, geocode the modal district, "
                        "and re-rank candidates by proximity to it (a wrong-district "
                        "guard, not a hard gate). Shape-INDEPENDENT; 0.4 km from GT on "
                        "Ulm. Privacy: only the district code (shared by 1000s of cars) is "
                        "used, never full plates. Needs fast-alpr; no-op if no district "
                        "emerges.")
    p.add_argument("--use-vlm-anchor", action="store_true",
                   help="VLM (Gemma 4, multimodal) district/landmark prior (monocular_osm/vlm_anchor.py): "
                        "reads frames -> infers district + reads street/shop/landmark names -> "
                        "geocodes -> feeds the anchor-primary path. A COVERAGE FALLBACK, used "
                        "only when VPR finds no references. Needs the gemma-4-E4B-it weights.")
    p.add_argument("--use-sun-heading", action="store_true",
                   help="Recover an ABSOLUTE camera heading from the sun (monocular_osm/sun_heading.py) "
                        "to pin the matcher's free rotation. Activates only if the clip carries "
                        "a capture time (container metadata or a burned-in dashcam clock) AND "
                        "the sun is in view; otherwise a graceful no-op. The astronomy is exact; "
                        "needs pysolar+timezonefinder. Reported in result.json['sun_heading'].")
    p.add_argument("--ground-truth", nargs="*", default=[],
                   help="known street names traversed by the video (e.g. Neutorstrasse Olgastrasse)")
    p.add_argument("--ground-truth-waypoints", type=Path, default=None,
                   help="JSON file with timestamped GPS fixes along the true route "
                        "(see ground_truth/ for the schema). Enables metric "
                        "start/route error reporting per candidate.")
    p.add_argument("--vo-workers", type=int, default=None,
                   help="Threads for parallel VO pose estimation. Defaults to "
                        "min(cpu_count, 12). Pass 1 to force sequential.")
    p.add_argument("--enable-bev-splat", action="store_true",
                   help="run the BevSplat (NeurIPS'25) cross-view localization channel "
                        "as an additional aerial matcher. Requires a local clone of "
                        "https://github.com/wangqww/BevSplat with built CUDA extensions "
                        "plus the published checkpoints; without them the channel "
                        "renders the satellite tiles only.")
    p.add_argument("--bev-splat-weights", type=Path, default=None,
                   help="Path to BevSplat checkpoint (.pth). Weights live at the "
                        "authors' OneDrive share — see README BevSplat section.")
    p.add_argument("--bev-splat-repo-path", type=Path, default=None,
                   help="Path to a local clone of https://github.com/wangqww/BevSplat "
                        "with its CUDA extensions built (pano_feature_gaussian/ and "
                        "feature_gaussian/ both pip install -e .).")
    p.add_argument("--bev-splat-model-module", default="models.models_kitti_nips",
                   help="Which Python module inside the BevSplat repo provides the "
                        "`Model` class. Default models.models_kitti_nips matches the "
                        "KITTI_*.pth checkpoints; use models.models_kitti_vfa for an "
                        "extension-free import smoke test.")
    p.add_argument("--bev-splat-source", choices=("esri", "satellite", "geotessera", "osm"),
                   default="esri",
                   help="Satellite tile source for BevSplat. Defaults to 'esri' "
                        "(real RGB orthoimagery — matches BevSplat's KITTI training "
                        "domain). 'geotessera' uses satellite-derived PCA false-colour "
                        "(non-discriminative across inner-city tiles); 'osm' uses the "
                        "schematic raster (domain-mismatched but offline).")
    p.add_argument("--bev-splat-tile-size", type=int, default=512,
                   help="BevSplat satellite tile side length in pixels (KITTI default: 512).")
    p.add_argument("--bev-splat-half-extent-m", type=float, default=60.0,
                   help="BevSplat satellite tile half-side in metres.")
    p.add_argument("--ipm-scale-height", type=float, default=1.4,
                   help="Camera height (m) for --use-ipm-scale metric scale (default 1.4).")
    p.add_argument("--ipm-scale-pitch", type=float, default=1.5,
                   help="Camera downward pitch (deg) for --use-ipm-scale. The sensitive "
                        "knob: ~1-2 deg for a near-horizontal dashcam (default 1.5).")
    p.add_argument("--enable-loop-closure", action="store_true",
                   help="Detect a route that returns near its start and redistribute "
                        "VO drift so the loop closes (monocular_osm/loop_closure.py). Pair with "
                        "--use-ipm-scale; closing at a wrong scale doesn't help.")
    p.add_argument("--ocr-engine",
                   default="rapidocr",
                   help="OCR backend for scene text and GPS-overlay stamps "
                        "(default rapidocr: PP-OCRv6 on onnxruntime; built-ins: "
                        "rapidocr, easyocr, none, or any custom ocr component "
                        "registered via --component-plugin).")
    p.add_argument("--use-ground-flow-scale", action="store_true",
                   help="Replace the VO's unit-length steps with per-step lengths "
                        "measured from road-plane optical flow "
                        "(monocular_osm/ground_flow_scale.py). A unit step is a "
                        "CONSTANT-SPEED assumption imposed on the trajectory shape; "
                        "measured 107.4 -> 98.0 m on the overlay fleet and "
                        "134.3 -> 123.2 m on the core fleet (Ulm, KITTI, London), "
                        "against oracle ceilings of 77.6 and 116.0. Costs a second "
                        "streaming pass over the video (~2 min per 4-minute clip). "
                        "All-or-nothing: footage whose road plane it cannot model "
                        "is left exactly as-is, so no clip measured so far is made "
                        "worse.")
    p.add_argument("--use-vggt-gating", action="store_true",
                   help="Run VGGT (feed-forward, drift-free poses) to gate enumeration "
                        "to the area its trajectory selects, then let the loop-closed VO "
                        "geometry pick within it. Needs the vggt package + GPU + ~5GB "
                        "weights; no-op if unavailable. Best with --enable-loop-closure "
                        "--use-ipm-scale.")
    p.add_argument("--vggt-keyframes", type=int, default=64,
                   help="Keyframes fed to VGGT (default 64; wider baselines = cleaner poses).")
    p.add_argument("--use-orienternet", action="store_true",
                   help="Refine the shape-matched position with OrienterNet (neural "
                        "BEV->OSM matching + sequential fusion) — the metric localization "
                        "head, ~2 m on KITTI. Needs third_party/OrienterNet + GPU + weights.")
    p.add_argument("--orienternet-keyframes", type=int, default=10)
    p.add_argument("--orienternet-tile-m", type=float, default=160.0,
                   help="OrienterNet OSM tile half-extent (m); size to the coarse error.")
    p.add_argument("--bev-fusion-cap", type=int, default=5,
                   help="How many top-by-geometry candidates the BevSplat "
                        "appearance rank may reorder (default 5). Raise it when "
                        "geometry ranks the true route deep (see bench_matching).")
    return p


def main() -> None:
    _reconfigure_stdio()
    p = build_arg_parser()
    args = p.parse_args()
    from .components import (
        active_components,
        format_components_table,
        get_component,
        load_plugins,
        parse_component_overrides,
    )
    try:
        loaded_plugin_specs = tuple(load_plugins(args.component_plugin))
    except Exception as error:
        p.error(f"failed to load --component-plugin: {error}")
    if args.list_components:
        print(format_components_table())
        return
    try:
        comp_overrides = parse_component_overrides(args.component)
    except ValueError as error:
        p.error(str(error))

    ocr_engine = comp_overrides.get("ocr", args.ocr_engine)
    traj_backend = comp_overrides.get("trajectory", args.traj_backend)
    vpr_backbone = comp_overrides.get("vpr_backbone", args.vpr_backbone)
    vpr_source = comp_overrides.get("ref_provider", args.vpr_source)
    vpr_decoder = comp_overrides.get(
        "sequence_decoder",
        "argmax" if args.no_vpr_viterbi and args.sequence_decoder == "viterbi" else args.sequence_decoder,
    )
    plate_backend = comp_overrides.get("plate_reader", args.plate_backend)
    geocoder_backend = comp_overrides.get("geocoder", args.geocoder_backend)
    zero_ref_fallback = comp_overrides.get("zero_ref_fallback", args.zero_ref_fallback)
    try:
        get_component("ocr", ocr_engine)
        if traj_backend is not None:
            get_component("trajectory", traj_backend)
        get_component("vpr_backbone", vpr_backbone)
        get_component("ref_provider", vpr_source)
        get_component("sequence_decoder", vpr_decoder)
        get_component("plate_reader", plate_backend)
        get_component("geocoder", geocoder_backend)
        get_component("zero_ref_fallback", zero_ref_fallback)
    except ValueError as error:
        p.error(str(error))
    vpr_viterbi = (not args.no_vpr_viterbi) and (vpr_decoder != "argmax")

    from .runtime_budget import RuntimeBudget
    try:
        runtime_budget = RuntimeBudget.from_config(args) if args.answer == "assisted" else None
    except ValueError as error:
        p.error(str(error))
    try:
        _validate_input_args(args.video, args.url, args.city,
                             infer_city=args.infer_city_from_video)
    except ValueError as e:
        p.error(str(e))

    if args.video_path is not None:
        if args.video or not args.url or len(args.url) != 1 or not args.skip_download:
            p.error("--video-path requires exactly one --url and --skip-download; do not combine it with --video")
        if not args.video_path.is_file():
            p.error(f"local video not found: {args.video_path}")

    osm_around = None
    if args.osm_around:
        try:
            la, lo, rad = (float(x) for x in args.osm_around.split(","))
            osm_around = (la, lo, rad)
        except ValueError:
            p.error("--osm-around must be 'lat,lon,radius_m' (e.g. 51.52,-0.13,2500)")

    if args.analyze_minutes is not None:
        start, end = 0.0, args.analyze_minutes * 60.0
    else:
        start, end = _parse_segment(args.vo_segment)
    duration = (end - start) if end is not None else None
    results = []
    metadata_errors: list[str] = []

    # Build the submission list from either local files or URLs. Each
    # entry is (metadata, local_path); local_path is None for URLs.
    submissions: list[tuple[VideoMetadata, Path | None]] = []
    if args.video:
        for path in args.video:
            try:
                submissions.append((local_video_metadata(path), Path(path)))
            except DownloadError as e:
                metadata_errors.append(f"{path}: {e}")
    else:
        for url in (args.url or [DEFAULT_URL]):
            # --skip-download promises an offline re-run: prefer cached
            # metadata over the yt-dlp network fetch when available.
            metadata = (
                _load_cached_metadata(args.data_dir, url)
                if args.skip_download else None
            )
            if metadata is not None:
                print(f"Using cached metadata for {url} (--skip-download)")
                submissions.append((metadata, args.video_path))
                continue
            if args.video_path is not None:
                metadata_errors.append(f"{url}: --video-path requires cached URL metadata in {args.data_dir}")
                continue
            try:
                metadata = fetch_video_metadata(url)
            except DownloadError as e:
                metadata_errors.append(f"{url}: {e}")
                continue
            _write_cached_metadata(args.data_dir, url, metadata)
            submissions.append((metadata, None))

    for metadata, local_path in submissions:
        effective_title = metadata.title if args.video_title is None else args.video_title
        effective_description = (getattr(metadata, "description", None)
                                 if args.video_description is None else args.video_description)
        city_guess = None
        if args.video:
            city = args.city
        else:
            try:
                city = _resolve_city(args.city, metadata.url, effective_title)
            except ValueError:
                if not args.infer_city_from_video:
                    raise
                city = None
        if not city and args.infer_city_from_video:
            from .global_geoloc import infer_city_worldwide
            probe_vid = local_path
            if probe_vid is None:
                from .pipeline import pick_cached_input
                slug_hint = slugify_submission(metadata.video_id, metadata.title, None,
                                               fallback_seed=metadata.url)
                for cand_dir in sorted(args.data_dir.glob(f"{slug_hint}*")):
                    probe_vid = pick_cached_input(cand_dir)
                    if probe_vid is not None:
                        break
            city_guess = infer_city_worldwide(
                video_path=probe_vid,
                title=effective_title if not args.video else args.video_title,
                start_sec=start,
                end_sec=end,
                use_vlm=bool(args.coarse_from_vlm or args.use_vlm_anchor),
            )
            if city_guess is None:
                p.error("Stage 0 --infer-city-from-video could not determine a city; "
                        "pass --city explicitly.")
            city = city_guess.city
            print(f"[stage0] worldwide city inference: {city!r} "
                  f"(conf={city_guess.confidence:.3f}, method={city_guess.method})")
        submission_slug = slugify_submission(
            metadata.video_id,
            metadata.title,
            city,
            fallback_seed=metadata.url,
        )

        # GPS-free COARSE prior: when no GT-seeded --osm-around is given,
        # derive a search disc from the places the uploader NAMED in the
        # title / description (monocular_osm/location_prior.py) — far tighter than the
        # city centroid, which is what the deployable coarse pass otherwise
        # gets. Behaves exactly like --osm-around but is sourced from the
        # video, not from ground truth.
        sub_osm_around = osm_around
        osm_around_source = "user" if osm_around is not None else None
        if sub_osm_around is None and args.coarse_from_video and args.answer not in {"filter", "poi"}:
            from .location_prior import resolve_coarse_prior
            # Two corroborating place names, as for OCR seeds: one title word
            # becomes an 800 m hard gate on retrieval and the road graph, and
            # on Ulm #2 the single name "Napoleon" put all three benchmark
            # runs 7.7 km off (the city centre is 350 m off).
            from .stages.length_prior import _auto_estimated_length_m
            seed_dur = duration or getattr(metadata, "duration", None)
            with active_components(geocoder=geocoder_backend):
                prior = resolve_coarse_prior(city, effective_title,
                                             effective_description,
                                             min_places=2,
                                             route_length_m=(_auto_estimated_length_m(seed_dur)
                                                             if seed_dur else None))
            if prior is not None:
                plat, plon, prad, places = prior
                sub_osm_around = (plat, plon, prad)
                osm_around_source = "video_title"
                print(f"[coarse] video-named prior {plat:.5f},{plon:.5f} "
                      f"r={prad:.0f} m from: {', '.join(places[:5])}")
            else:
                print("[coarse] no place names in title/description; "
                      "falling back to city centroid")

        # Auto stride uses the source's REAL fps when a local/cached file
        # can be probed (a 60 fps upload must not get double the frame
        # budget). On a FIRST --url run the file isn't downloaded yet, so
        # fall back to the fps the extractor reported in the metadata
        # before dropping to the nominal 30 — otherwise a 60 fps clip gets
        # half the intended stride (2x the VO cost) and a VO cache no
        # --skip-download rerun can reuse.
        frame_stride = args.frame_stride
        if frame_stride is None and args.answer != "filter":
            probe = local_path
            if probe is None:
                # Same pick the pipeline uses to choose the analyzed file, so
                # the probed fps matches the file actually analyzed.
                from .pipeline import pick_cached_input
                probe = pick_cached_input(args.data_dir / submission_slug)
            fps = _probe_video_fps(probe) if probe is not None else None
            if fps is None:
                fps = getattr(metadata, "fps", None) if not args.video else None
            frame_stride = _auto_frame_stride(duration, fps=fps)

        cfg = PipelineConfig(
            url=metadata.url,
            city=city,
            data_dir=args.data_dir / submission_slug,
            output_dir=args.output_dir / submission_slug,
            max_frames=args.max_frames,
            frame_stride=frame_stride,
            frame_memory_mb=args.frame_memory_mb,
            frame_max_width=args.frame_max_width,
            retrieval_only=args.retrieval_only,
            vo_start_sec=start,
            vo_end_sec=end,
            top_k=args.top_k,
            walks_per_node=args.walks_per_node,
            graph_filter=args.graph_filter,
            graph_filter_particles=args.graph_filter_particles,
            graph_filter_seed=args.graph_filter_seed,
            graph_filter_vpr=args.graph_filter_vpr,
            graph_filter_speed=args.graph_filter_speed,
            graph_filter_map_path=args.graph_filter_map_path,
            graph_filter_path_budget_mb=args.graph_filter_path_budget_mb,
            graph_filter_target_hz=args.graph_filter_target_hz,
            poi_radius_m=args.poi_radius_m,
            poi_ref_cap=args.poi_ref_cap,
            poi_map_path=args.poi_map_path,
            poi_inventory_dir=args.poi_inventory_dir,
            camera_height_m=args.camera_height_m,
            fusion_weights=args.fusion_weights,
            scale_recovery_thresh_m=args.scale_recovery_thresh_m,
            scale_recovery_min_inliers=args.scale_recovery_min_inliers,
            scale_recovery_min_baseline_m=args.scale_recovery_min_baseline_m,
            estimated_length_m=args.estimated_length_m,
            skip_download=args.skip_download,
            sample_every=args.sample_every,
            enable_splat=not args.no_splat,
            enable_aerial_match=not args.no_aerial,
            use_tile3d=args.use_tile3d,
            tile3d_source=args.tile3d_source,
            tile3d_samples=args.tile3d_samples,
            tile3d_max_tiles=args.tile3d_max_tiles,
            tile3d_tiebreak=args.tile3d_tiebreak,
            tile3d_adaptive=args.tile3d_adaptive,
            tile3d_refine=args.tile3d_refine,
            tile3d_skyseg=args.tile3d_skyseg,
            splat_max_pairs=args.splat_max_pairs,
            enable_da3=args.use_da3,
            use_da3_trajectory=args.use_da3_trajectory,
            use_mapanything_trajectory=args.use_mapanything_trajectory,
            openvo_trajectory_path=args.openvo_trajectory,
            prefer_openvo_trajectory=not args.no_openvo_default,
            vggt_long_trajectory_path=args.vggt_long_trajectory,
            da3_keyframes=args.da3_keyframes,
            enable_full_splat=args.full_splat,
            full_splat_scale=args.full_splat_scale,
            full_splat_opacity=args.full_splat_opacity,
            enable_train_3dgs=args.train_3dgs,
            train_3dgs_iters=args.train_3dgs_iters,
            enable_ipm=args.enable_ipm,
            ipm_camera_height_m=args.ipm_height,
            ipm_pitch_deg=args.ipm_pitch,
            enable_sliding_window=args.enable_sliding_window,
            sliding_window_size=args.sliding_window_size,
            sliding_window_step=args.sliding_window_step,
            embedding_sources=tuple(args.embedding_sources),
            embedding_model=args.embedding_model,
            geotessera_year=args.geotessera_year,
            enable_ocr_anchor=args.enable_ocr_anchor,
            use_ocr_super_res=args.ocr_super_res,
            ocr_sample_interval_sec=args.ocr_sample_interval_sec,
            ocr_min_confidence=args.ocr_min_confidence,
            ocr_video_path=args.ocr_video,
            use_osm_gazetteer=args.use_osm_gazetteer,
            classify_signs=args.classify_signs,
            enable_scale_recovery=not args.no_scale_recovery,
            use_ipm_scale=args.use_ipm_scale,
            scale_lock=args.scale_lock,
            osm_around=sub_osm_around,
            osm_around_source=osm_around_source,
            coarse_from_frames=args.coarse_from_frames or args.coarse_from_vlm,
            coarse_from_vlm=args.coarse_from_vlm,
            use_vpr_prior=args.use_vpr_prior,
            vpr_source=vpr_source,
            vpr_backbone=vpr_backbone,
            vpr_decoder=vpr_decoder,
            use_vpr_sequence=args.use_vpr_sequence,
            vpr_viterbi=vpr_viterbi,
            traj_backend=traj_backend,
            plate_backend=plate_backend,
            geocoder_backend=geocoder_backend,
            zero_ref_fallback=zero_ref_fallback,
            component_plugins=loaded_plugin_specs,
            vpr_two_pass_scale=args.vpr_two_pass,
            use_plate_anchor=args.use_plate_anchor,
            use_vlm_anchor=args.use_vlm_anchor,
            vpr_search_radius_m=args.vpr_search_radius,
            vpr_ref_cap=args.vpr_cap,
            vpr_query_mode=args.vpr_query_mode,
            vpr_query_batch_size=args.vpr_query_batch_size,
            vpr_coarse_to_fine=args.vpr_coarse_to_fine,
            vpr_c2f_radius_m=args.vpr_c2f_radius,
            vpr_seed_ring=args.vpr_seed_ring,
            vpr_multi_region=args.vpr_multi_region,
            vpr_region_cap=args.vpr_region_cap,
            vpr_region_cache_dir=args.vpr_region_cache_dir,
            vpr_city_cover=args.vpr_city_cover,
            vpr_city_coarse_cap=args.vpr_city_coarse_cap,
            vpr_city_fine_regions=args.vpr_city_fine_regions,
            vpr_city_cell_selector=args.vpr_city_cell_selector,
            vpr_metro_ring=args.vpr_metro_ring,
            vpr_metro_radius_m=args.vpr_metro_radius,
            vpr_c2f_extend=args.vpr_c2f_extend,
            vpr_c2f_extend_max=args.vpr_c2f_extend_max,
            vpr_pass1_cap=args.vpr_pass1_cap,
            vpr_metro_dense=args.vpr_metro_dense,
            vpr_metro_cap=args.vpr_metro_cap,
            vpr_spatial_dedup_m=args.vpr_spatial_dedup_m,
            vpr_corridor_radius_m=args.vpr_corridor_radius,
            vpr_corridor_max_discs=args.vpr_corridor_max_discs,
            vpr_corridor_cap=args.vpr_corridor_cap,
            vpr_auto_fallback_sources=args.vpr_auto_fallback_sources,
            infer_city_from_video=args.infer_city_from_video,
            video_title=effective_title,
            video_description=effective_description,
            answer=args.answer,
            assisted_profile=args.assisted_profile,
            assisted_cpu_threads=args.assisted_cpu_threads,
            runtime_budget_s=args.runtime_budget_s,
            runtime_deadline_monotonic_s=runtime_budget.deadline if runtime_budget is not None else None,
            runtime_finalization_reserve_s=args.runtime_finalization_reserve_s,
            runtime_cleanup_reserve_s=args.runtime_cleanup_reserve_s,
            use_sun_heading=args.use_sun_heading,
            ground_truth_streets=tuple(args.ground_truth),
            ground_truth_waypoints=args.ground_truth_waypoints,
            enable_bev_splat=args.enable_bev_splat,
            bev_splat_weights=args.bev_splat_weights,
            bev_splat_repo_path=args.bev_splat_repo_path,
            bev_splat_model_module=args.bev_splat_model_module,
            bev_splat_source=args.bev_splat_source,
            bev_splat_tile_size=args.bev_splat_tile_size,
            bev_splat_half_extent_m=args.bev_splat_half_extent_m,
            bev_fusion_cap=args.bev_fusion_cap,
            enable_loop_closure=args.enable_loop_closure,
            use_ground_flow_scale=args.use_ground_flow_scale,
            ocr_engine=ocr_engine,
            use_vggt_gating=args.use_vggt_gating,
            vggt_keyframes=args.vggt_keyframes,
            use_orienternet=args.use_orienternet,
            orienternet_keyframes=args.orienternet_keyframes,
            orienternet_tile_m=args.orienternet_tile_m,
            ipm_scale_camera_height_m=args.ipm_scale_height,
            ipm_scale_pitch_deg=args.ipm_scale_pitch,
            vo_workers=args.vo_workers,
            video_path=local_path,
        )
        print(f"\n=== Submission: {metadata.title or metadata.url} ===")
        print(f"    city={city!r}  data_dir={cfg.data_dir}  output_dir={cfg.output_dir}")
        result = run_pipeline(cfg)
        if city_guess is not None:
            result["city_inference"] = city_guess.to_dict()
            res_path = cfg.output_dir / "result.json"
            if res_path.is_file():
                from .stages.report import _write_result_json
                _write_result_json(res_path, result)
        result["video_title"] = metadata.title
        result["submission_slug"] = submission_slug
        results.append(result)

    # Write the batch summary BEFORE raising on metadata errors: one
    # bad/offline URL must not suppress the summary of the runs that
    # succeeded.
    if len(results) > 1:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        batch_result = args.output_dir / "batch_results.json"
        with batch_result.open("w", encoding="utf-8") as f:
            json.dump({"results": results}, f, indent=2)
        print(f"\nWrote batch summary to {batch_result}")

    if metadata_errors:
        raise SystemExit(
            "Failed to inspect one or more videos:\n- " + "\n- ".join(metadata_errors)
        )


if __name__ == "__main__":
    main()
