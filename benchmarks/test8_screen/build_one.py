"""Build and QC one test8 unseen-city screen pass onto C:/Users/markc/test8-eval/data (never localizes)."""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
for _t in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_t] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
DATA_DIR = "C:/Users/markc/test8-eval/data"


def screen_pass(vid: str) -> dict:
    rows = json.loads((HERE / "screen_results.json").read_text(encoding="utf-8"))
    passes = [r for r in rows if r.get("id") == vid and r.get("ok")]
    assert passes, f"{vid} has no screen pass"
    return passes[-1]


def _ocr_frame_chunk(args_tuple):
    import os
    for _t in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_t] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import cv2
    cv2.setNumThreads(1)
    from monocular_osm.gps_overlay import (
        GpsFix, _AGREE_M, _consensus, _geodesic_m, _read_fix,
    )
    from monocular_osm.scene_text import RapidOcrReader, _upscale_sharpen
    frames_chunk, region, variants, min_confidence = args_tuple
    reader = RapidOcrReader(params={
        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    })
    out = []
    for t_sec, orig_h, base_crop in frames_chunk:
        read = []
        for _name, frac, scale in variants:
            if region == "bottom":
                rows = max(1, orig_h - int(orig_h * (1.0 - frac)))
                sub = base_crop[-rows:, :]
            elif region == "top":
                rows = max(1, int(orig_h * frac))
                sub = base_crop[:rows, :]
            else:
                sub = base_crop
            band = sub if scale <= 1.0 else _upscale_sharpen(sub, scale)
            ll = _read_fix(reader, band, min_confidence)
            if ll is not None:
                read.append(ll)
                if len(read) >= 2 and _geodesic_m(GpsFix(0.0, *read[0]), GpsFix(0.0, *read[1])) <= _AGREE_M:
                    break
        if read:
            lat, lon = _consensus(read)
            out.append((float(t_sec), float(lat), float(lon)))
    return out


def _fast_extract_gps_track(
    video_path, *, sample_interval_sec=2.0, start_sec=0.0, end_sec=None,
    region="bottom", languages=("en",), min_confidence=0.2, ocr_reader=None,
    use_gpu=True, frame_reader=None, max_jump_m=400.0, variants=None,
    cache_path=None, engine="rapidocr",
):
    import concurrent.futures
    from monocular_osm.gps_overlay import (
        GpsFix, _VARIANTS, _crop_region, _load_track_cache, _reject_jumps, _track_cache_signature,
    )
    from monocular_osm.scene_text import _sample_frames

    variants = variants or _VARIANTS
    sig = _track_cache_signature(
        video_path, sample_interval_sec, start_sec, end_sec, region,
        min_confidence, max_jump_m, variants, engine,
    )
    if cache_path is not None:
        cached = _load_track_cache(Path(cache_path), sig)
        if cached is not None:
            return cached

    max_frac = max(float(f) for (_n, f, _s) in variants)
    frames = [
        (float(t_sec), int(image.shape[0]), _crop_region(image, region, max_frac).copy())
        for (t_sec, image) in (frame_reader or _sample_frames)(
            video_path, start_sec, end_sec, sample_interval_sec
        )
    ]
    n_workers = min(4, max(1, len(frames) // 16))
    chunks = [frames[i::n_workers] for i in range(n_workers)]
    raw_tuples = []
    if n_workers <= 1:
        raw_tuples = _ocr_frame_chunk((frames, region, variants, min_confidence))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_ocr_frame_chunk, [(c, region, variants, min_confidence) for c in chunks]):
                raw_tuples.extend(part)
    raw_tuples.sort(key=lambda x: x[0])
    raw = [GpsFix(t, la, lo) for (t, la, lo) in raw_tuples]
    track = _reject_jumps(raw, max_jump_m)
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(
            json.dumps(
                {"signature": sig, "fixes": [{"t_sec": f.t_sec, "lat": f.lat, "lon": f.lon} for f in track]},
                indent=1,
            ),
            encoding="utf-8",
        )
    return track


def main(vid: str) -> int:
    import socket
    import cv2
    import build_overlay_fleet as b
    import check_overlay_gt as q
    from overlay_clips import OverlayClip

    socket.setdefaulttimeout(60)
    cv2.setNumThreads(4)
    b.extract_gps_track = _fast_extract_gps_track

    receipt = json.loads((HERE / "preregistration_receipt.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((HERE / "selection_preregistration.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == receipt["selection_sha256"]

    row = screen_pass(vid)
    clip = OverlayClip(
        video_id=vid,
        region=row["region"],
        window=(0.0, 600.0),
        split="test8",
        city_override=row["registered_city"],
        overlay=f"GPS coordinate stamp ({row['region']})",
        note=(
            f"test8 blind unseen-city screen pass ({row.get('continent_region')}): "
            f"{row['city']} query {row['query']!r} rank {row['rank']}. No localization used."
        ),
    )

    out = HERE / "build_attempts"
    out.mkdir(exist_ok=True)
    private = Path("C:/Users/markc/test8-eval/private_qc_logs")
    private.mkdir(parents=True, exist_ok=True)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    attempt = 1
    while (out / f"{vid}_{attempt:02d}.json").exists() or (private / f"{vid}_{attempt:02d}.log").exists():
        attempt += 1
    log_path = private / f"{vid}_{attempt:02d}.log"

    args = SimpleNamespace(
        data_dir=DATA_DIR, max_height=1080, interval=5.0, cpu=True, no_cache=False,
        min_fixes=12, max_kmh=160.0, waypoints=20, out_dir="ground_truth", prefix="overlay_",
    )
    result = {
        "id": vid,
        "pool_city": row["city"],
        "city": clip.city_override,
        "title": row.get("title"),
        "region": row["region"],
        "query": row["query"],
        "rank": row["rank"],
        "continent_region": row.get("continent_region"),
        "split": "test8",
        "attempt": attempt,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selection_sha256": receipt["selection_sha256"],
        "localization_executed": False,
        "new_labels_restricted_to_data_qc": True,
    }
    code = 1
    with log_path.open("x", encoding="utf-8") as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                built = b._build(clip, args)
                if built is None:
                    result.update(status="GT_BUILD_DECLINED", available=False)
                else:
                    ok, problems, _stats = q.check(ROOT / built["gt_path"])
                    enough = built["span_km"] >= 0.5
                    vpath = Path(built["video_path"])
                    vpath_abs = vpath if vpath.is_absolute() else (ROOT / vpath)
                    result.update(
                        video_path=built["video_path"],
                        gt_path=built["gt_path"],
                        slug=built["slug"],
                        vo_segment=built["vo_segment"],
                        osm_around=built["osm_around"],
                        n_fixes=built["n_fixes"],
                        n_dropped=built["n_dropped"],
                        span_km=round(built["span_km"], 3),
                        plausibility_passed=ok,
                        route_at_least_500m=enough,
                    )
                    cap = cv2.VideoCapture(str(vpath_abs))
                    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    cap.release()
                    result["download_duration_s"] = count / fps if fps > 0 else None
                    if ok and enough:
                        b._write_index([built], ROOT / "ground_truth/overlay_fleet.json")
                        result.update(status="AVAILABLE_GT_QC_PASSED", available=True)
                        code = 0
                    else:
                        (ROOT / built["gt_path"]).unlink(missing_ok=True)
                        log.write(repr(problems) + "\n")
                        result.update(status="GT_QC_FAILED", available=False)
        except Exception as exc:
            text = str(exc).casefold()
            bot = any(k in text for k in ("not a bot", "sign in to confirm", "verify you are human", "429", "too many requests"))
            result.update(
                status="UNVERIFIED_INFRASTRUCTURE",
                available=False,
                exception_type=type(exc).__name__,
                bot_check=bot,
            )
            log.write(type(exc).__name__ + ": " + str(exc) + "\n")
            code = 75

    result["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    result["qc_log_sha256"] = hashlib.sha256(log_path.read_bytes()).hexdigest()
    with (out / f"{vid}_{attempt:02d}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
