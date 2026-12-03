"""Pre-registered 20-city unseen-city road-video screen for split=test7 (never localizes).

Verifies ``selection_preregistration.json`` against ``preregistration_receipt.json``,
enforces ``max_per_city=1`` across 90 unseen cities (zero overlap with dev/test1-test6),
checks 1080p stream frames at 25/50/75 % for readable GPS coordinate stamps within 45 km
of the city geocode, and stops immediately (exit 75) on any anti-bot/sign-in gate.

Exit codes:
  0 = found a PASS candidate ready for build_one.py
  1 = advanced cleanly without a pass on this step
  2 = target (20 QC-passed clips) met or fixed pool exhausted
  75 = anti-bot gate or transient network error (halt cleanly)
"""
from __future__ import annotations

from collections import Counter
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

for _t in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_t] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "scripts", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from monocular_osm.geo import geodesic_distance_m  # noqa: E402
from monocular_osm.gps_overlay import _prepare_band, parse_latlon  # noqa: E402
from monocular_osm.scene_text import RapidOcrReader  # noqa: E402

PREREG_PATH = HERE / "selection_preregistration.json"
RECEIPT_PATH = HERE / "preregistration_receipt.json"
RESULTS_PATH = HERE / "screen_results.json"
BUILD_DIR = HERE / "build_attempts"
SNAPSHOTS_DIR = HERE / "queries"
PRIVATE_DIR = Path("E:/claude-scoring/test7/private_screen_evidence")
GEOCODE_CACHE_PATH = Path("E:/claude-scoring/test7/geocode_cache.json")

SECTION_FORMAT = (
    "bv*[height<=1080][ext=mp4][protocol=https]/bv*[height<=1080][protocol=https]/"
    "bv*[height<=1080][ext=mp4]/bv*[height<=1080]"
)

BOT_RE = re.compile(
    r"sign in to confirm|not a bot|verify you are human|http error 429|too many requests|captcha",
    re.I,
)

EXCLUDE_RE = re.compile(
    r"time[\s-]?lapse|timelaps|zeitraffer|acc[ée]l[ée]r[ée]|"
    r"hyper[\s-]?lapse|sped[\s-]?up|speed\s*up|\b[2-9]x\b|\b10x\b|"
    r"rear[\s-]?cam|rear[\s-]?view|rear\s+camera|backwards|"
    r"\bflying\b|\bflight\b|aircraft|drone|helicopter|"
    r"\btrain\b|\btram\b|railway|metro\s+line|subway|"
    r"\bwalk(?:ing)?\b|cycling|bicycle|"
    r"gta\s*5|assetto\s*corsa|euro\s*truck|simulator|beamng|forza|flight\s*sim",
    re.I,
)

GLOBAL_ROAD_RE = re.compile(
    r"dash\s*cam|dashboard\s*cam(?:era)?|driv(?:e|ing)|driveassist|\bcar\b|road|"
    r"motorway|highway|autobahn|expressway|freeway|parkway|tollway|turnpike|ring\s*road|bypass|"
    r"viofo|70mai|garmin|nextbase|rove|thinkware|blackvue|ddpai|vantrue|mivue|wolfbox|navman|rexing|"
    r"autofahrt|conduite|conduciendo|manejando|dirigindo|rodovia|autopista|avenida|"
    r"ドラレコ|ドライブレコーダー|行車記錄器|行車紀錄器|블랙박스|주행|قيادة|נהיגה",
    re.I,
)


def load_verified_prereg() -> dict:
    raw = PREREG_PATH.read_bytes().replace(b"\r\n", b"\n")
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    actual = hashlib.sha256(raw).hexdigest()
    if actual != rec["selection_sha256"]:
        raise RuntimeError("selection_preregistration.json SHA256 mismatch with receipt")
    return json.loads(raw.decode("utf-8"))


def registered_city(city: str, display: str) -> str:
    return (display + city[city.index(","):]) if "," in city else display


def is_road_title(title: str, road_terms: list[str]) -> bool:
    if not title or EXCLUDE_RE.search(title):
        return False
    folded = title.casefold()
    return any(t.casefold() in folded for t in road_terms) or bool(GLOBAL_ROAD_RE.search(title))


def match_city_key(title: str, keys: list[list[str]]) -> list[str] | None:
    if not title:
        return None
    folded = title.casefold()
    for key, display in keys:
        k_fold = key.casefold()
        has_cjk = any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in k_fold)
        if has_cjk:
            if k_fold in folded:
                return [key, display]
        elif re.search(rf"(?<!\w){re.escape(k_fold)}(?!\w)", folded):
            return [key, display]
    return None


def passed_city_counts() -> tuple[Counter, set[str]]:
    counts: Counter = Counter()
    passed_ids: set[str] = set()
    if not BUILD_DIR.is_dir():
        return counts, passed_ids
    for p in sorted(BUILD_DIR.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") == "AVAILABLE_GT_QC_PASSED" and rec.get("id") not in passed_ids:
            passed_ids.add(rec["id"])
            counts[rec["pool_city"]] += 1
    return counts, passed_ids


def geocode_city(q: str) -> tuple[float, float] | None:
    GEOCODE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(GEOCODE_CACHE_PATH.read_text(encoding="utf-8")) if GEOCODE_CACHE_PATH.exists() else {}
    if q in cache:
        v = cache[q]
        return (float(v[0]), float(v[1])) if v else None
    # Check committed repo geocode caches first
    for snap_rel in ("data/geocode_cache.json", "benchmarks/geocode_snapshot.json"):
        sp = ROOT / snap_rel
        if sp.exists():
            blob = json.loads(sp.read_text(encoding="utf-8"))
            if q in blob:
                ent = blob[q]
                coords = (float(ent["lat"]), float(ent["lon"])) if isinstance(ent, dict) else (float(ent[0]), float(ent[1]))
                cache[q] = [coords[0], coords[1]]
                GEOCODE_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                return coords
    coords = None
    try:
        import osmnx as ox
        lat, lon = ox.geocode(q)
        coords = (float(lat), float(lon))
    except Exception:
        try:
            nom_url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(q)}&format=jsonv2&limit=3"
            req = urllib.request.Request(nom_url, headers={"User-Agent": "MonocularOSMLocalization/1.0"})
            items = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
            if items:
                coords = (float(items[0]["lat"]), float(items[0]["lon"]))
        except Exception:
            pass
    if coords is None:
        try:
            url = f"https://photon.komoot.io/api/?q={urllib.parse.quote(q)}&limit=8"
            req = urllib.request.Request(url, headers={"User-Agent": "MonocularOSMLocalization/1.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
            feats = data.get("features") or []
            city_feats = [
                f for f in feats
                if (f.get("properties") or {}).get("osm_value") in ("city", "town", "administrative", "state")
                or (f.get("properties") or {}).get("type") in ("city", "district")
            ]
            pick = (city_feats or feats)[0] if feats else None
            if pick:
                lon, lat = pick["geometry"]["coordinates"]
                coords = (float(lat), float(lon))
        except Exception:
            coords = None
    if coords is not None:
        cache[q] = [coords[0], coords[1]]
        GEOCODE_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return coords


def ytdlp_call(args: list[str], timeout: int = 120) -> tuple[int, str, str]:
    time.sleep(4.5)
    js = ["--js-runtimes", "node"] if shutil.which("node") else []
    proc = subprocess.run(
        [sys.executable, "-m", "yt_dlp", *js, *args],
        capture_output=True,
        timeout=timeout,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


def read_stamp(img, reader: RapidOcrReader):
    # Check native 1.0x band first on bottom & top (90%+ of 1080p stamps parse here),
    # then 2.0x and 3.0x upscales for smaller corner fonts.
    for frac, scale in ((0.18, 1.0), (0.18, 2.0), (0.10, 3.0)):
        for region in ("bottom", "top"):
            band = _prepare_band(img, region, frac, scale)
            texts = [str(t) for (_b, t, c) in reader.readtext(band) if float(c) >= 0.3]
            for cand in [" ".join(texts), *texts]:
                ll = parse_latlon(cand)
                if ll:
                    return region, ll
    return None


def inspect_three_frames(vid: str, duration: float, reader: RapidOcrReader) -> tuple[list[dict], int, bool]:
    """Return (fixes, n_frames_read, bot_check)."""
    cap = None
    for attempt in range(2):
        try:
            rc, out, err = ytdlp_call(["-g", "-f", SECTION_FORMAT, f"https://www.youtube.com/watch?v={vid}"], timeout=90)
        except subprocess.TimeoutExpired:
            continue
        if BOT_RE.search(err):
            return [], 0, True
        stream_url = out.strip().splitlines()[0] if (rc == 0 and out.strip()) else None
        if stream_url:
            cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                break
            cap.release()
            cap = None
        if attempt == 0:
            time.sleep(3.0)
    if cap is None:
        return [], 0, False

    fixes: list[dict] = []
    n_read = 0
    for idx_f, frac in enumerate((0.25, 0.50, 0.75)):
        # Under the >=2-of-3 rule, if frames 0 and 1 were read with 0 fixes, frame 2 cannot reach 2.
        if idx_f == 2 and n_read == 2 and len(fixes) == 0:
            break
        t = int(duration * frac)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, img = cap.read()
        if ok and img is not None:
            n_read += 1
            got = read_stamp(img, reader)
            if got:
                fixes.append({"t": t, "region": got[0], "lat": got[1][0], "lon": got[1][1]})
    cap.release()
    return fixes, n_read, False


def save_rows(rows: list[dict]) -> None:
    RESULTS_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    cv2.setNumThreads(2)
    sel = load_verified_prereg()
    city_counts, passed_ids = passed_city_counts()
    if len(passed_ids) >= int(sel["target"]):
        print(f"target met: {len(passed_ids)}/{sel['target']}", flush=True)
        return 2

    rows = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else []
    manifest_clips = json.loads((ROOT / "benchmarks/manifest.json").read_text(encoding="utf-8"))["clips"]
    from overlay_clips import CLIPS as EXISTING_OVERLAY_CLIPS

    excluded_vids = (
        {c["video"].get("url", "").split("v=")[-1] for c in manifest_clips}
        | {c.video_id for c in EXISTING_OVERLAY_CLIPS}
        | {
            r["id"] for r in rows
            if r.get("id") and r.get("status") in ("PASS", "SCREEN_NOT_PASSED", "FRAMES_UNREADABLE")
        }
    )
    done_queries = {(r["city"], r["query"]) for r in rows if r.get("query_complete")}

    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    reader: RapidOcrReader | None = None

    # Operational amendment 01: re-evaluate n_near from saved private_screen_evidence
    # for any candidate with >=2 parsed stamps and n_near==0 due to Photon locality drift.
    amend01_checked = {r["id"] for r in rows if r.get("amendment") == "operational_amendment_01"}
    for r in list(rows):
        vid = r.get("id")
        if (
            vid
            and vid not in amend01_checked
            and r.get("status") == "SCREEN_NOT_PASSED"
            and int(r.get("n_sections_read") or 0) >= int(sel["min_section_fixes"])
            and int(r.get("n_near") or 0) == 0
            and city_counts[r["city"]] < int(sel["max_per_city"])
        ):
            ev_path = PRIVATE_DIR / f"{vid}.json"
            centre = geocode_city(r["city"])
            if ev_path.exists() and centre is not None:
                fixes = json.loads(ev_path.read_text(encoding="utf-8")).get("fixes") or []
                near = [
                    f for f in fixes
                    if geodesic_distance_m(centre[0], centre[1], f["lat"], f["lon"]) < float(sel["near_radius_m"])
                ]
                passed = len(near) >= int(sel["min_section_fixes"])
                recheck = {
                    **r,
                    "n_near": len(near),
                    "ok": passed,
                    "status": "PASS" if passed else "SCREEN_NOT_PASSED",
                    "amendment": "operational_amendment_01",
                }
                rows.append(recheck)
                save_rows(rows)
                print(json.dumps(recheck, ensure_ascii=True), flush=True)
                if passed:
                    return 0

    for entry in sel["city_order"]:
        city = entry["city"]
        creg = entry["region"]
        if city_counts[city] >= int(sel["max_per_city"]):
            continue
        keys = entry["title_keys"]
        centre = None
        city_seen = excluded_vids | {r["id"] for r in rows if r.get("city") == city and r.get("id")}

        for query in entry["queries"]:
            if city_counts[city] >= int(sel["max_per_city"]):
                break
            if (city, query) in done_queries:
                continue

            snap_hash = hashlib.sha256(f"{city}::{query}".encode("utf-8")).hexdigest()[:16]
            snap_path = SNAPSHOTS_DIR / f"{snap_hash}.json"
            if not snap_path.exists():
                try:
                    rc, out, err = ytdlp_call(
                        ["--flat-playlist", "-J", f"ytsearch{sel['results_per_query']}:{query}"],
                        timeout=150,
                    )
                except subprocess.TimeoutExpired:
                    rows.append({
                        "city": city, "continent_region": creg, "query": query, "id": None,
                        "status": "UNVERIFIED_INFRASTRUCTURE", "bot_check": False,
                        "query_complete": False, "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    })
                    save_rows(rows)
                    return 75
                if rc != 0:
                    is_bot = bool(BOT_RE.search(err))
                    rows.append({
                        "city": city, "continent_region": creg, "query": query, "id": None,
                        "status": "UNVERIFIED_INFRASTRUCTURE", "bot_check": is_bot,
                        "query_complete": False, "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    })
                    save_rows(rows)
                    return 75
                snap_path.write_text(
                    json.dumps(json.loads(out), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            entries = json.loads(snap_path.read_text(encoding="utf-8")).get("entries") or []
            for rank, e in enumerate(entries):
                vid = e.get("id")
                title = e.get("title") or ""
                duration = float(e.get("duration") or 0)
                if not vid or vid in city_seen:
                    continue
                city_seen.add(vid)

                key = match_city_key(title, keys)
                eligible = bool(
                    sel["min_duration_s"] <= duration <= sel["max_duration_s"]
                    and is_road_title(title, sel["multilingual_road_terms"])
                    and key is not None
                )
                row = {
                    "city": city,
                    "continent_region": creg,
                    "id": vid,
                    "title": title,
                    "duration_s": duration,
                    "query": query,
                    "rank": rank,
                    "eligible": eligible,
                    "ok": False,
                    "matched_key": key,
                    "registered_city": registered_city(city, key[1]) if key else None,
                }
                if not eligible:
                    row["status"] = "TITLE_OR_DURATION_INELIGIBLE"
                    rows.append(row)
                    save_rows(rows)
                    continue

                if centre is None:
                    centre = geocode_city(city)
                    if centre is None:
                        print(f"geocode unavailable for {city}", flush=True)
                        return 75
                if reader is None:
                    reader = RapidOcrReader(params={
                        "EngineConfig.onnxruntime.intra_op_num_threads": 6,
                        "EngineConfig.onnxruntime.inter_op_num_threads": 2,
                    })

                fixes, n_read, bot = inspect_three_frames(vid, duration, reader)
                if bot:
                    row.update(status="UNVERIFIED_INFRASTRUCTURE", bot_check=True)
                    rows.append(row)
                    save_rows(rows)
                    return 75

                near = [
                    f for f in fixes
                    if geodesic_distance_m(centre[0], centre[1], f["lat"], f["lon"]) < float(sel["near_radius_m"])
                ]
                passed = len(near) >= int(sel["min_section_fixes"])
                status = (
                    "PASS" if passed
                    else ("FRAMES_UNREADABLE" if n_read == 0 else "SCREEN_NOT_PASSED")
                )
                evidence = {"fixes": fixes}
                ev_sha = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
                (PRIVATE_DIR / f"{vid}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

                row.update(
                    n_frames_read=n_read,
                    n_sections_read=len(fixes),
                    n_near=len(near),
                    ok=passed,
                    region=fixes[0]["region"] if fixes else None,
                    status=status,
                    screen_evidence_sha256=ev_sha,
                )
                rows.append(row)
                save_rows(rows)
                excluded_vids.add(vid)
                print(json.dumps(row, ensure_ascii=True), flush=True)
                if passed:
                    return 0

            rows.append({
                "city": city,
                "continent_region": creg,
                "query": query,
                "id": None,
                "query_complete": True,
                "n_results": len(entries),
            })
            save_rows(rows)
            done_queries.add((city, query))

    print("fixed test7 unseen-city pool exhausted", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
