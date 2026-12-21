#!/usr/bin/env python3
"""Export GPS-geotagged keyframes from CC-BY or user-owned dashcam videos for Mapillary.

Strictly enforces permissive licensing (``CC-BY-4.0``, ``CC-BY-SA-4.0``,
``CC0-1.0``, or ``own-work``) plus explicit ``--confirm-rights`` before writing
or uploading any frames. Computes WGS84 travel bearings, writes standard EXIF
GPS IFD metadata (latitude, longitude, true compass heading, capture timestamp,
and license attribution) via Pillow without third-party EXIF dependencies, and
optionally invokes ``mapillary_tools process_and_upload`` when ``--upload`` is
explicitly requested.

Usage
-----
    python scripts/export_mapillary_sequence.py \
      --video my_drive.mp4 --track gps_track.json --out-dir out/mly_seq \
      --license CC-BY-4.0 --confirm-rights --min-spacing-m 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monocular_osm.geo import LocalFrame, geodesic_distance_m  # noqa: E402

ALLOWED_LICENSES = ("CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "own-work")


def load_track_points(track_path: Path) -> list[tuple[float, float, float]]:
    """Load ``[(t_sec, lat, lon), ...]`` from overlay JSON, ``result.json``, or list JSON."""
    raw = json.loads(Path(track_path).read_text(encoding="utf-8"))
    pts: list[tuple[float, float, float]] = []

    if isinstance(raw, dict):
        if isinstance(raw.get("points"), list):
            rows = raw["points"]
        elif isinstance((raw.get("vpr_prior") or {}).get("track"), list):
            rows = raw["vpr_prior"]["track"]
        elif isinstance((raw.get("answer") or {}).get("track"), list):
            rows = raw["answer"]["track"]
        else:
            rows = []
    elif isinstance(raw, list):
        rows = raw
    else:
        rows = []

    for idx, row in enumerate(rows):
        if isinstance(row, dict):
            lat = row.get("lat")
            lon = row.get("lon")
            t_sec = row.get("t_sec", row.get("time_sec", row.get("t", float(idx))))
        elif isinstance(row, (list, tuple)) and len(row) >= 3:
            t_sec, lat, lon = row[0], row[1], row[2]
        else:
            continue
        if lat is None or lon is None or t_sec is None:
            continue
        lat_f, lon_f, t_f = float(lat), float(lon), float(t_sec)
        if math.isfinite(lat_f) and math.isfinite(lon_f) and math.isfinite(t_f):
            pts.append((t_f, lat_f, lon_f))

    pts.sort(key=lambda r: r[0])
    return pts


def select_spaced_keyframes(
    points: list[tuple[float, float, float]],
    *,
    min_spacing_m: float = 8.0,
    min_interval_s: float = 1.0,
) -> list[dict[str, float]]:
    """Sample non-stationary track points with WGS84 compass bearing in ``[0, 360)``."""
    if not points:
        return []
    kept: list[tuple[float, float, float]] = []
    for t_s, lat, lon in points:
        if not kept:
            kept.append((t_s, lat, lon))
            continue
        pt, plat, plon = kept[-1]
        if (t_s - pt) < float(min_interval_s):
            continue
        if float(geodesic_distance_m(plat, plon, lat, lon)) < float(min_spacing_m):
            continue
        kept.append((t_s, lat, lon))

    out: list[dict[str, float]] = []
    n = len(kept)
    for i, (t_s, lat, lon) in enumerate(kept):
        if n >= 2:
            if i < n - 1:
                _, nlat, nlon = kept[i + 1]
                lf = LocalFrame(lat, lon)
                dx, dy = lf.to_xy(nlat, nlon)
            else:
                _, plat, plon = kept[i - 1]
                lf = LocalFrame(plat, plon)
                dx, dy = lf.to_xy(lat, lon)
            bearing = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        else:
            bearing = 0.0
        out.append({
            "t_sec": round(float(t_s), 3),
            "lat": round(float(lat), 7),
            "lon": round(float(lon), 7),
            "bearing_deg": round(float(bearing), 2),
        })
    return out


def _deg_to_dms_rationals(deg_abs: float) -> tuple[IFDRational, IFDRational, IFDRational]:
    d = int(deg_abs)
    rem_m = (deg_abs - d) * 60.0
    m = int(rem_m)
    s = (rem_m - m) * 60.0
    return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(int(round(s * 10000)), 10000))


def build_gps_exif(
    lat: float,
    lon: float,
    bearing_deg: float,
    *,
    capture_utc: dt.datetime,
    license_id: str,
    source_label: str = "",
) -> Image.Exif:
    """Construct a Pillow ``Image.Exif`` object carrying standard GPS and license tags."""
    exif = Image.Exif()
    ts_str = capture_utc.strftime("%Y:%m:%d %H:%M:%S")
    desc = f"License: {license_id}" + (f" | Source: {source_label}" if source_label else "")
    exif[0x010E] = desc  # ImageDescription
    exif[0x0131] = "Monocular-OSM-Localization Mapillary Sequence Exporter"  # Software
    exif[0x0132] = ts_str  # DateTime
    exif[0x8298] = license_id  # Copyright

    gps_ifd: dict[int, Any] = {
        0: bytes([2, 3, 0, 0]),  # GPSVersionID
        1: "N" if lat >= 0.0 else "S",  # GPSLatitudeRef
        2: _deg_to_dms_rationals(abs(float(lat))),  # GPSLatitude
        3: "E" if lon >= 0.0 else "W",  # GPSLongitudeRef
        4: _deg_to_dms_rationals(abs(float(lon))),  # GPSLongitude
        16: "T",  # GPSImgDirectionRef (True north)
        17: IFDRational(int(round((float(bearing_deg) % 360.0) * 100)), 100),  # GPSImgDirection
    }
    exif[0x8825] = gps_ifd  # GPSInfo IFD pointer
    return exif


def export_sequence(
    *,
    video_path: Path,
    track_path: Path,
    out_dir: Path,
    license_id: str,
    confirm_rights: bool,
    min_spacing_m: float = 8.0,
    min_interval_s: float = 1.0,
    mask_bottom_frac: float = 0.0,
    start_utc: dt.datetime | None = None,
    source_label: str = "",
    dry_run: bool = False,
    jpeg_quality: int = 92,
) -> dict[str, Any]:
    """Extract and EXIF-geotag keyframes from a permissively licensed dashcam video."""
    if license_id not in ALLOWED_LICENSES:
        raise ValueError(
            f"Unsupported license {license_id!r}; allowed permissive licenses: {', '.join(ALLOWED_LICENSES)}"
        )
    if not confirm_rights:
        raise PermissionError(
            "Refusing to export or upload without explicit --confirm-rights confirming "
            "that the footage is own-work or permissively licensed (CC-BY / CC0)."
        )
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    points = load_track_points(Path(track_path))
    keyframes = select_spaced_keyframes(
        points, min_spacing_m=float(min_spacing_m), min_interval_s=float(min_interval_s)
    )
    if not keyframes:
        raise ValueError(f"No valid GPS track points found in {track_path}")

    base_utc = start_utc or dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    out_dir = Path(out_dir)
    manifest: dict[str, Any] = {
        "video": str(video_path),
        "track": str(track_path),
        "license": license_id,
        "rights_confirmed": True,
        "dry_run": bool(dry_run),
        "n_selected_frames": len(keyframes),
        "min_spacing_m": float(min_spacing_m),
        "mask_bottom_frac": float(mask_bottom_frac),
        "frames": [],
    }
    if dry_run:
        manifest["frames"] = keyframes
        return manifest

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        for idx, kf in enumerate(keyframes):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(kf["t_sec"]) * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            if 0.0 < float(mask_bottom_frac) < 0.45:
                h = bgr.shape[0]
                bgr = bgr[: int(round(h * (1.0 - float(mask_bottom_frac)))), :]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            frame_utc = base_utc + dt.timedelta(seconds=float(kf["t_sec"]))
            exif = build_gps_exif(
                kf["lat"],
                kf["lon"],
                kf["bearing_deg"],
                capture_utc=frame_utc,
                license_id=license_id,
                source_label=source_label or video_path.name,
            )
            fname = f"frame_{idx:05d}.jpg"
            fpath = out_dir / fname
            img.save(fpath, format="JPEG", quality=int(jpeg_quality), exif=exif.tobytes())
            sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            manifest["frames"].append({**kf, "file": fname, "sha256": sha})
    finally:
        cap.release()

    manifest["n_written_frames"] = len(manifest["frames"])
    (out_dir / "mapillary_export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def run_mapillary_upload(out_dir: Path, *, user_name: str, organization_key: str | None = None) -> int:
    """Invoke ``mapillary_tools process_and_upload`` on an exported geotagged directory."""
    exe = shutil.which("mapillary_tools")
    if not exe:
        raise FileNotFoundError(
            "mapillary_tools CLI not found on PATH; install with `pip install mapillary_tools` "
            "and authenticate once via `mapillary_tools authenticate`."
        )
    cmd = [exe, "process_and_upload", str(out_dir), "--user_name", str(user_name)]
    if organization_key:
        cmd.extend(["--organization_key", str(organization_key)])
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export EXIF-geotagged keyframes from CC-BY or user-owned dashcam videos for Mapillary."
    )
    parser.add_argument("--video", type=Path, required=True, help="Local dashcam .mp4 video.")
    parser.add_argument("--track", type=Path, required=True, help="GPS track JSON or pipeline result.json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination directory for geotagged JPEGs.")
    parser.add_argument(
        "--license",
        required=True,
        choices=ALLOWED_LICENSES,
        help="Verified permissive license for the source footage.",
    )
    parser.add_argument(
        "--confirm-rights",
        action="store_true",
        help="Required confirmation that the uploader holds rights or CC-BY/CC0 license to publish frames.",
    )
    parser.add_argument("--min-spacing-m", type=float, default=8.0, help="Minimum spacing in metres (default 8 m).")
    parser.add_argument("--min-interval-s", type=float, default=1.0, help="Minimum time step in seconds (default 1 s).")
    parser.add_argument(
        "--mask-bottom-frac",
        type=float,
        default=0.0,
        help="Optional bottom fraction [0, 0.45) to crop out dashboard or GPS HUD overlays.",
    )
    parser.add_argument("--source-label", default="", help="Optional attribution label written into EXIF ImageDescription.")
    parser.add_argument("--dry-run", action="store_true", help="Plan keyframes without writing image files.")
    parser.add_argument("--upload", action="store_true", help="Upload exported directory via mapillary_tools.")
    parser.add_argument("--user-name", default=None, help="Mapillary username (required with --upload).")
    parser.add_argument("--organization-key", default=None, help="Optional Mapillary organization key.")
    args = parser.parse_args(argv)

    manifest = export_sequence(
        video_path=args.video,
        track_path=args.track,
        out_dir=args.out_dir,
        license_id=args.license,
        confirm_rights=bool(args.confirm_rights),
        min_spacing_m=float(args.min_spacing_m),
        min_interval_s=float(args.min_interval_s),
        mask_bottom_frac=float(args.mask_bottom_frac),
        source_label=args.source_label,
        dry_run=bool(args.dry_run),
    )
    print(
        f"[mapillary-export] license={manifest['license']} selected={manifest['n_selected_frames']} "
        f"written={manifest.get('n_written_frames', 0)} out_dir={args.out_dir}"
    )
    if args.upload:
        if args.dry_run:
            raise SystemExit("Cannot combine --upload with --dry-run.")
        if not args.user_name:
            raise SystemExit("--upload requires --user-name.")
        return run_mapillary_upload(
            args.out_dir, user_name=args.user_name, organization_key=args.organization_key
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
