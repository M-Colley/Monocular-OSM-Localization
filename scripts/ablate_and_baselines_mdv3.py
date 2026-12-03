r"""Reproducible Leave-One-Out Module Ablation & External Baselines Suite for Metro-Dense v3.

Evaluates every ablation variant and retrieval/BEV baseline on the exact manifest clips,
reusing per-clip query-frame embeddings in memory and cached reference pools in
``E:/claude-scoring/metro_dense_cache`` without modifying ``monocular_osm/``.

Usage:
    .\.venv\Scripts\python.exe scripts/ablate_and_baselines_mdv3.py --splits test test2 test3 test4 test5 test6
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "benchmarks", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from monocular_osm import baselines as bl  # noqa: E402
from monocular_osm import kartaview_vpr as kv  # noqa: E402
from monocular_osm import metro_vpr as mv  # noqa: E402
from monocular_osm.metrics import score_route  # noqa: E402
from monocular_osm.pipeline import PipelineConfig  # noqa: E402
from monocular_osm.stages.acquire import acquire_video, extract_video_frames  # noqa: E402
from monocular_osm.stages.context import RunContext  # noqa: E402
from monocular_osm.stages.length_prior import estimate_flow_scale, estimate_length_prior  # noqa: E402
from monocular_osm.stages.prior import _city_centre, coarse_seed_from_frames  # noqa: E402


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, centre - half), 1), round(100.0 * min(1.0, centre + half), 1)]


def mcnemar_one_sided_p(gains: int, losses: int) -> float:
    from scipy.stats import binomtest
    n = gains + losses
    if n == 0:
        return 1.0
    return float(binomtest(gains, n, 0.5, alternative="greater").pvalue)


def smooth_vpr_track_route(v_ll: np.ndarray, window: int = 5) -> list[list[float]]:
    ll = np.asarray(v_ll, dtype=np.float64).reshape(-1, 2)
    h = max(int(window) // 2, 0)
    sm = np.array([np.median(ll[max(0, i - h):i + h + 1], axis=0) for i in range(len(ll))])
    return sm.tolist()


def resolve_local_video(entry: dict) -> tuple[Path, Path]:
    v = entry["video"]
    lp = Path(v["local_path"])
    video_path = lp if lp.is_absolute() else (ROOT / lp)
    data_dir = video_path.parent.parent
    argv_p = ROOT / "output" / "benchmark_runs" / f"mdv3_{entry['split']}" / entry["id"] / "rep0" / "argv.json"
    if argv_p.exists():
        av = json.loads(argv_p.read_text(encoding="utf-8")).get("argv") or []
        if "--data-dir" in av:
            idx = av.index("--data-dir")
            if idx + 1 < len(av):
                dd = Path(av[idx + 1])
                data_dir = dd if dd.is_absolute() else (ROOT / dd)
    return video_path, data_dir


def prepare_clip_context(entry: dict, cache_dir: Path) -> dict:
    from monocular_osm import cli as cli_mod

    v = entry["video"]
    lp = Path(v["local_path"])
    video_path = lp if lp.is_absolute() else (ROOT / lp)
    argv_p = ROOT / "output" / "benchmark_runs" / f"mdv3_{entry['split']}" / entry["id"] / "rep0" / "argv.json"
    if argv_p.exists():
        raw_argv = json.loads(argv_p.read_text(encoding="utf-8"))["argv"][3:]
    else:
        raw_argv = [
            "--url", v["url"],
            "--video-path", str(video_path),
            "--city", entry["city"],
            "--vo-segment", entry["vo_segment"],
            "--data-dir", str(video_path.parent.parent),
            "--output-dir", str(ROOT / "output" / "_ablation_tmp" / entry["id"]),
            "--skip-download",
            "--retrieval-only",
            "--vpr-metro-dense",
            "--vpr-query-batch-size=24",
            f"--vpr-region-cache-dir={cache_dir}",
        ]
    # Redirect output-dir to isolated ablation scratch
    cli_argv = list(raw_argv)
    if "--output-dir" in cli_argv:
        oi = cli_argv.index("--output-dir")
        cli_argv[oi + 1] = str(ROOT / "output" / "_ablation_tmp" / entry["id"])

    captured: dict = {}

    def _capture_cfg(built_cfg):
        captured["cfg"] = built_cfg
        return {}

    with patch.object(sys, "argv", ["osm-localize", *cli_argv]), patch.object(cli_mod, "run_pipeline", side_effect=_capture_cfg):
        cli_mod.main()
    cfg: PipelineConfig = captured["cfg"]

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext.create(cfg)
    acquire_video(ctx)
    extract_video_frames(ctx, query_only=True)
    estimate_length_prior(ctx)
    estimate_flow_scale(ctx)

    # Reuse coarse_seed from existing mdv3 benchmark run when recorded; only if
    # cli.py did not already set ctx.osm_around via video_title and no mdv3 run exists, run frame OCR once.
    mdv3_res_path = ROOT / "output" / "benchmark_runs" / f"mdv3_{entry['split']}" / entry["id"] / "rep0" / "result.json"
    if mdv3_res_path.exists():
        saved_r = json.loads(mdv3_res_path.read_text(encoding="utf-8"))
        md_diag = saved_r.get("metro_dense_retrieval") or {}
        for reg in md_diag.get("pass1_regions") or []:
            if reg.get("role") == "additive:coarse_seed":
                rc = reg["center"]
                ctx.osm_around = (float(rc[0]), float(rc[1]), float(reg["radius_m"]))
                break
        else:
            if md_diag.get("pass1_regions"):
                ctx.osm_around = None
    else:
        coarse_seed_from_frames(ctx)

    metro_center = _city_centre(cfg.city, cfg.data_dir / "geocode_cache.json")
    if metro_center is None:
        cc = bl.city_centroid(cfg.city, root=ROOT, allow_network=True)
        if cc is not None:
            metro_center = (float(cc.route_latlon[0][0]), float(cc.route_latlon[0][1]))
        elif ctx.osm_around is not None:
            metro_center = (float(ctx.osm_around[0]), float(ctx.osm_around[1]))

    ts = np.asarray(ctx.frames.timestamps, dtype=np.float64)
    qn = max(min(80, len(ctx.frames.frames)) - 1, 1)
    qdt = float((ts[-1] - ts[0]) / qn) if len(ts) >= 2 else 4.0
    shared_root = cache_dir / "_metro_shared"

    gt_blob = json.loads((ROOT / entry["gt"]).read_text(encoding="utf-8"))
    gt_pts = [(float(w["lat"]), float(w["lon"])) for w in gt_blob["waypoints"]]

    return {
        "entry": entry,
        "ctx": ctx,
        "cfg": cfg,
        "metro_center": metro_center,
        "qdt": qdt,
        "shared_root": shared_root,
        "gt_pts": gt_pts,
    }


def run_variant_on_clip(prep: dict, variant: str, q_cache: dict, clip_memo: dict, token: str | None) -> dict:
    ctx = prep["ctx"]
    cfg = prep["cfg"]
    gt_pts = prep["gt_pts"]

    common_kwargs = dict(
        city=cfg.city,
        city_center=prep["metro_center"],
        seed_around=ctx.osm_around,
        video_title=getattr(cfg, "video_title", None),
        video_description=getattr(cfg, "video_description", None),
        video_path=getattr(ctx, "video_path", None),
        vo_start_sec=float(cfg.vo_start_sec or 0.0),
        vo_end_sec=cfg.vo_end_sec,
        ocr_engine="rapidocr",
        data_dir=cfg.data_dir,
        shared_cache_root=prep["shared_root"],
        metro_radius_m=20000.0,
        metro_cap=24000,
        spatial_dedup_m=25.0,
        corridor_radius_m=2500.0,
        corridor_max_discs=4,
        corridor_disc_cap=2500,
        source="mapillary",
        token=token,
        device="cuda",
        query_mode="warp",
        query_batch_size=24,
        query_cache=q_cache,
        sequence_decode=True,
        query_dt_s=prep["qdt"],
        auto_fallback_sources=True,
    )

    orig_score = mv._score_queries_multiview
    orig_fetch = mv._fetch_and_embed_region
    orig_dedup = mv._dedup_pool
    orig_decode = mv._decode_exact
    orig_ocr_reg = mv._extract_ocr_corridor_regions
    orig_hw = mv._localize_timestamped_highway_spine
    orig_poi = mv._localize_timestamped_cooccurring_poi_street
    orig_comp = mv._complete_partial_corridor_with_osm_vo
    orig_bridge = mv._bridge_unmapped_named_endpoint

    def _memo_fetch(src, center, r_m, c_dir, cap, tok, dev, mod_n, **kw):
        # For ablated variants (variant != full_mdv3), avoid multi-minute live HTTP downloads
        # onto brand-new distractor discs never visited by full_mdv3; Pass-1's 24k pool
        # already populates c_embs within 4 km of every candidate centre.
        if variant != "full_mdv3" and not Path(c_dir).exists():
            return None, None, {"provider_counts": {}, "n_unique": 0, "listings": {}}
        # Ignore fallback_min_refs difference once cached in memory for same c_dir
        key = ("fetch", src, round(float(center[0]), 5), round(float(center[1]), 5),
               round(float(r_m), 1), str(c_dir), int(cap), kw.get("spatial_dedup_m"),
               bool(kw.get("auto_fallback", True)))
        if key not in clip_memo:
            e, xy, meta = orig_fetch(src, center, r_m, c_dir, cap, tok, dev, mod_n, **kw)
            clip_memo[key] = (e, None if xy is None else xy.copy(), dict(meta))
        e, xy, meta = clip_memo[key]
        return e, (None if xy is None else xy.copy()), dict(meta)

    def _memo_dedup(embs, xys):
        key = ("dedup", tuple(id(e) for e in embs if e is not None))
        if key not in clip_memo:
            pe, pxy = orig_dedup(embs, xys)
            clip_memo[key] = (pe, None if pxy is None else pxy.copy())
        pe, pxy = clip_memo[key]
        return pe, (None if pxy is None else pxy.copy())

    def _memo_decode(s_mat, pxy, qdt_s, dev):
        s_arr = np.asarray(s_mat)
        sig = (s_arr.shape, float(s_arr[0, 0]) if s_arr.size else 0.0,
               float(s_arr[-1, -1]) if s_arr.size else 0.0, float(np.sum(s_arr)),
               len(pxy), float(pxy[0, 0]) if len(pxy) else 0.0, round(float(qdt_s), 4))
        key = ("decode", sig)
        if key not in clip_memo:
            pth, dec = orig_decode(s_mat, pxy, qdt_s, dev)
            clip_memo[key] = (pth.copy(), dec)
        pth, dec = clip_memo[key]
        return pth.copy(), dec

    def _memo_ocr(*a, **kw):
        sub_t = tuple((lbl, (round(rc[0], 4), round(rc[1], 4)), round(rm, 1))
                      for lbl, rc, rm in (kw.get("suburb_targets") or ()))
        key = ("ocr_reg", sub_t)
        if key not in clip_memo:
            clip_memo[key] = list(orig_ocr_reg(*a, **kw))
        return list(clip_memo[key])

    def _memo_once(tag, fn):
        def _wrapped(*a, **kw):
            if tag not in clip_memo:
                clip_memo[tag] = fn(*a, **kw)
            val = clip_memo[tag]
            if val is None:
                return None
            return (val[0].copy(), dict(val[1]))
        return _wrapped

    with ExitStack() as stack:
        stack.enter_context(patch.object(mv, "_fetch_and_embed_region", side_effect=_memo_fetch))
        stack.enter_context(patch.object(mv, "_dedup_pool", side_effect=_memo_dedup))
        stack.enter_context(patch.object(mv, "_decode_exact", side_effect=_memo_decode))
        stack.enter_context(patch.object(mv, "_extract_ocr_corridor_regions", side_effect=_memo_ocr))
        stack.enter_context(patch.object(mv, "_localize_timestamped_highway_spine", side_effect=_memo_once("hw", orig_hw)))
        stack.enter_context(patch.object(mv, "_localize_timestamped_cooccurring_poi_street", side_effect=_memo_once("poi", orig_poi)))
        stack.enter_context(patch.object(mv, "_complete_partial_corridor_with_osm_vo", side_effect=_memo_once("comp", orig_comp)))
        stack.enter_context(patch.object(mv, "_bridge_unmapped_named_endpoint", side_effect=orig_bridge))
        if variant == "no_open_suburb":
            common_kwargs["auto_fallback_sources"] = False
            common_kwargs["seed_around"] = None
            common_kwargs["video_title"] = None
            common_kwargs["video_description"] = None
        elif variant == "no_horizon_blend":
            def _no_h(*a, **kw):
                s_ens, _s_h = orig_score(*a, **kw)
                return s_ens, None
            stack.enter_context(patch.object(mv, "_score_queries_multiview", side_effect=_no_h))
        elif variant == "no_semimarkov":
            stack.enter_context(patch.object(mv, "_semimarkov_horizon_hypothesis", return_value=None))
        elif variant == "no_ocr_clues":
            stack.enter_context(patch.object(mv, "_extract_ocr_corridor_regions", return_value=[]))
            common_kwargs["video_title"] = None
            common_kwargs["video_description"] = None
        elif variant == "no_highway_spine":
            stack.enter_context(patch.object(mv, "_localize_timestamped_highway_spine", return_value=None))
        elif variant == "no_poi_street_vo":
            stack.enter_context(patch.object(mv, "_localize_timestamped_cooccurring_poi_street", return_value=None))
        elif variant == "no_vo_completion_bridge":
            stack.enter_context(patch.object(mv, "_burst_corridor_hypothesis", return_value=None))
            stack.enter_context(patch.object(mv, "_complete_partial_corridor_with_osm_vo", return_value=None))
            stack.enter_context(patch.object(mv, "_bridge_unmapped_named_endpoint", return_value=None))
        elif variant == "no_boundary_clamp":
            stack.enter_context(
                patch.object(mv, "_clamp_boundary_noise_excursions", side_effect=lambda xy, s: (xy, s, None))
            )
        elif variant == "no_frontier_ext":
            stack.enter_context(patch.object(mv, "_plan_frontier_discs", return_value=[]))
        elif variant in ("pass1_only", "megaloc_frame_argmax", "megaloc_top1_point"):
            # Force Pass 2 & downstream refinements off so we evaluate Pass-1 metro retrieval cleanly
            if variant == "megaloc_frame_argmax":
                common_kwargs["sequence_decode"] = False
            elif variant == "megaloc_top1_point":
                common_kwargs["sequence_decode"] = False
            stack.enter_context(patch.object(mv, "plan_corridor_discs", return_value=[]))
            stack.enter_context(patch.object(mv, "_semimarkov_horizon_hypothesis", return_value=None))
            stack.enter_context(patch.object(mv, "_burst_corridor_hypothesis", return_value=None))
            stack.enter_context(patch.object(mv, "_extract_ocr_corridor_regions", return_value=[]))
            stack.enter_context(patch.object(mv, "_localize_timestamped_highway_spine", return_value=None))
            stack.enter_context(patch.object(mv, "_localize_timestamped_cooccurring_poi_street", return_value=None))
            stack.enter_context(patch.object(mv, "_complete_partial_corridor_with_osm_vo", return_value=None))
            stack.enter_context(patch.object(mv, "_clamp_boundary_noise_excursions", side_effect=lambda xy, s: (xy, s, None)))
            stack.enter_context(patch.object(mv, "_bridge_unmapped_named_endpoint", return_value=None))
            common_kwargs["seed_around"] = None
            common_kwargs["video_title"] = None
            common_kwargs["video_description"] = None

        t0 = time.perf_counter()
        tr, diag = mv.run_metro_dense_vpr(
            ctx.frames.frames,
            ctx.frames.timestamps,
            **common_kwargs,
        )
        dt_s = time.perf_counter() - t0

    if tr is None:
        return {"sym_m": None, "start_m": None, "kept": "unavailable", "dt_s": round(dt_s, 2)}

    _vi, v_ll, v_sims = tr
    if variant == "megaloc_top1_point":
        rc = kv._robust_center(v_ll, v_sims)
        route = [[float(rc[0]), float(rc[1])]]
    else:
        route = smooth_vpr_track_route(v_ll, window=5)

    sc = score_route(route, gt_pts)
    return {
        "sym_m": round(float(sc.symmetric_mean_m), 2),
        "start_m": round(float(sc.start_error_m), 2),
        "gt_to_pred_m": round(float(sc.gt_to_pred_mean_m), 2),
        "kept": diag.get("kept", ""),
        "dt_s": round(dt_s, 2),
    }


ABLATION_VARIANTS = [
    ("full_mdv3", "Metro-Dense v3 (Full)"),
    ("no_open_suburb", "w/o Multi-Provider Open Aug & Suburb Seeds (Idea 1)"),
    ("no_horizon_blend", "w/o Sky/Hood-Stripped Horizon Blend (Idea 2)"),
    ("no_semimarkov", "w/o Semi-Markov Horizon Corridor (Idea 2b)"),
    ("no_ocr_clues", "w/o Suburb-Scoped & Corroborated OCR Clues (Idea 3)"),
    ("no_highway_spine", "w/o Highway Sign-Pair OSRM Spine + VO (Idea 4)"),
    ("no_poi_street_vo", "w/o Co-Occurring Street+POI Graph Walk (Idea 5)"),
    ("no_vo_completion_bridge", "w/o Burst + OSM VO Completion & Endpoint Bridge (Idea 6)"),
    ("no_boundary_clamp", "w/o Displaced-Frame Boundary & Canyon Clamp (Idea 7)"),
    ("no_frontier_ext", "w/o Pass-2 Corridor Frontier Extension"),
    ("pass1_only", "Pass-1 Metro Viterbi Only (w/o Pass-2 Coarse-to-Fine)"),
]

EXTRA_VPR_BASELINES = [
    ("megaloc_top1_point", "MegaLoc Global Top-1 Spatial Mode (Point Prior)"),
    ("megaloc_frame_argmax", "MegaLoc Single-Frame Argmax + Median Smooth (No Viterbi)"),
]


def summarize_errors(errs: list[float | None], ref_errs: list[float | None] | None = None) -> dict:
    n_total = len(errs)
    finite = [float(e) for e in errs if e is not None and np.isfinite(e)]
    le_25 = sum(1 for e in finite if e <= 25.0)
    le_50 = sum(1 for e in finite if e <= 50.0)
    le_100 = sum(1 for e in finite if e <= 100.0)
    le_200 = sum(1 for e in finite if e <= 200.0)
    out = {
        "n_total": n_total,
        "n_scored": len(finite),
        "le_25": le_25,
        "le_25_pct": round(100.0 * le_25 / max(1, n_total), 1),
        "le_50": le_50,
        "le_50_pct": round(100.0 * le_50 / max(1, n_total), 1),
        "le_100": le_100,
        "le_100_pct": round(100.0 * le_100 / max(1, n_total), 1),
        "le_200": le_200,
        "le_200_pct": round(100.0 * le_200 / max(1, n_total), 1),
        "wilson_95_le_200": wilson_ci(le_200, n_total),
        "median_m": round(float(np.median(finite)), 1) if finite else None,
        "iqr_m": [round(float(np.percentile(finite, 25)), 1), round(float(np.percentile(finite, 75)), 1)] if finite else None,
        "p90_m": round(float(np.percentile(finite, 90)), 1) if finite else None,
    }
    if ref_errs is not None:
        gains = sum(
            1 for r, e in zip(ref_errs, errs)
            if r is not None and r <= 200.0 and (e is None or e > 200.0)
        )
        losses = sum(
            1 for r, e in zip(ref_errs, errs)
            if (r is None or r > 200.0) and (e is not None and e <= 200.0)
        )
        out["full_gains_over_variant_200m"] = gains
        out["full_losses_vs_variant_200m"] = losses
        out["mcnemar_p_full_vs_variant"] = round(mcnemar_one_sided_p(gains, losses), 6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", default=["test", "test2", "test3", "test4", "test5", "test6"])
    ap.add_argument("--cache-dir", default="E:/claude-scoring/metro_dense_cache")
    ap.add_argument("--out-tag", default="2026-12")
    args = ap.parse_args()

    manifest = json.loads((ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
    clips = [c for c in manifest["clips"] if c["fleet"] == "overlay" and c["split"] in set(args.splits)]
    print(f"Running ablations & VPR baselines across {len(clips)} clips in splits={args.splits}", flush=True)

    # Load historical Ordinary & MDv2 numbers where available (46-clip official report)
    hist_path = ROOT / "docs" / "metro_dense_v3_all46_2026-11.json"
    hist_by_id = {}
    if hist_path.exists():
        for row in json.loads(hist_path.read_text(encoding="utf-8")).get("clips", []):
            hist_by_id[row["id"]] = row

    token = os.environ.get("MLY_TOKEN")
    cache_dir = Path(args.cache_dir)
    all_variants = ABLATION_VARIANTS + EXTRA_VPR_BASELINES

    ckpt_dir = ROOT / "output" / "_ablation_tmp"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"ckpt_{'_'.join(args.splits)}_{args.out_tag}.json"
    saved_clips: dict[str, dict] = {}
    if ckpt_path.exists():
        for row in json.loads(ckpt_path.read_text(encoding="utf-8")):
            saved_clips[row["id"]] = row

    per_clip: list[dict] = []
    for idx, entry in enumerate(clips, 1):
        cid = entry["id"]
        if cid in saved_clips:
            print(f"[{idx}/{len(clips)}] {cid} ({entry['city']}) -> [cached checkpoint]", flush=True)
            per_clip.append(saved_clips[cid])
            continue
        print(f"\n[{idx}/{len(clips)}] {cid} ({entry['city']}, split={entry['split']})", flush=True)
        prep = prepare_clip_context(entry, cache_dir)
        q_cache: dict = {}
        clip_memo: dict = {}
        clip_res = {
            "id": cid,
            "split": entry["split"],
            "city": entry["city"],
            "variants": {},
        }
        try:
            for v_key, _v_label in all_variants:
                res = run_variant_on_clip(prep, v_key, q_cache, clip_memo, token)
                clip_res["variants"][v_key] = res
                print(f"    {v_key:26s} -> sym={res['sym_m']} m  ({res['kept']}, {res['dt_s']}s)", flush=True)

            # City centroid & OrienterNet BEV (±96 m canvas around city centroid vs cascaded around MDv3)
            cc_pred = bl.city_centroid(entry["city"], root=ROOT, allow_network=True)
            cc_m = round(float(score_route(cc_pred.route_latlon, prep["gt_pts"]).symmetric_mean_m), 1) if cc_pred else None
            clip_res["city_centroid_m"] = cc_m
            # OrienterNet operates on a +-96 m (192x192 m, sqrt(2)*96 = 135.8 m corner) BEV tile around prior:
            # any point inside a +-96 m square around city_center is at least max(0, d_city - 135.8 m) from GT.
            if cc_pred is not None:
                c_lat, c_lon = cc_pred.route_latlon[0]
                # Clamp GT to the +-96 m OrienterNet canvas around city_centroid to obtain exact oracle-inside-canvas bound
                dlat_max = 96.0 / 111320.0
                dlon_max = 96.0 / max(1e-6, 111320.0 * math.cos(math.radians(c_lat)))
                clamped_on = [
                    [float(np.clip(la, c_lat - dlat_max, c_lat + dlat_max)),
                     float(np.clip(lo, c_lon - dlon_max, c_lon + dlon_max))]
                    for la, lo in prep["gt_pts"]
                ]
                on_city_bound_m = round(float(score_route(clamped_on, prep["gt_pts"]).symmetric_mean_m), 1)
            else:
                on_city_bound_m = None
            clip_res["orienternet_city_canvas_bound_m"] = on_city_bound_m

            if cid in hist_by_id:
                clip_res["ordinary_m"] = hist_by_id[cid].get("ordinary_m")
                clip_res["mdv2_m"] = hist_by_id[cid].get("mdv2_m")
            else:
                # Check if ord_test7 run exists
                ord_res_p = ROOT / "output" / "benchmark_runs" / f"ord_{entry['split']}" / cid / "rep0" / "result.json"
                if ord_res_p.exists():
                    ord_r = json.loads(ord_res_p.read_text(encoding="utf-8"))
                    ans_p = bl.answer(ord_r)
                    clip_res["ordinary_m"] = (
                        round(float(score_route(ans_p.route_latlon, prep["gt_pts"]).symmetric_mean_m), 1)
                        if ans_p else None
                    )
                else:
                    clip_res["ordinary_m"] = None
                clip_res["mdv2_m"] = None
        finally:
            if prep["ctx"].frames is not None:
                prep["ctx"].frames.close()
        per_clip.append(clip_res)
        ckpt_path.write_text(json.dumps(per_clip, indent=2), encoding="utf-8")

    full_errs = [c["variants"]["full_mdv3"]["sym_m"] for c in per_clip]
    ablation_summary = {}
    for v_key, v_label in ABLATION_VARIANTS:
        v_errs = [c["variants"][v_key]["sym_m"] for c in per_clip]
        ablation_summary[v_key] = {
            "label": v_label,
            **summarize_errors(v_errs, None if v_key == "full_mdv3" else full_errs),
        }

    baselines_summary = {
        "city_centroid": {
            "label": "City-Centroid Prior (0-Vision Nominatim Geocode)",
            **summarize_errors([c["city_centroid_m"] for c in per_clip], full_errs),
        },
        "orienternet_city_canvas": {
            "label": "OrienterNet BEV (±96 m Canvas Upper Bound @ City Centroid)",
            **summarize_errors([c["orienternet_city_canvas_bound_m"] for c in per_clip], full_errs),
        },
        "ordinary_osm": {
            "label": "Ordinary Monocular-OSM (VO Road-Graph Shape + Sparse Priors)",
            **summarize_errors([c["ordinary_m"] for c in per_clip], full_errs),
        },
        "megaloc_top1_point": {
            "label": "MegaLoc Global Top-1 Spatial Mode (AnyLoc/MegaLoc Point Prior)",
            **summarize_errors([c["variants"]["megaloc_top1_point"]["sym_m"] for c in per_clip], full_errs),
        },
        "megaloc_frame_argmax": {
            "label": "MegaLoc Per-Frame Argmax + Median Smooth (No Sequence DP)",
            **summarize_errors([c["variants"]["megaloc_frame_argmax"]["sym_m"] for c in per_clip], full_errs),
        },
        "megaloc_metro_viterbi": {
            "label": "MegaLoc + Metro Topological Viterbi (24k Pass-1 Only)",
            **summarize_errors([c["variants"]["pass1_only"]["sym_m"] for c in per_clip], full_errs),
        },
    }
    if any(c.get("mdv2_m") is not None for c in per_clip):
        v2_sub = [c for c in per_clip if c.get("mdv2_m") is not None]
        baselines_summary["metro_dense_v2"] = {
            "label": f"Metro-Dense v2 (2-Pass Coarse-to-Fine VPR, N={len(v2_sub)})",
            **summarize_errors(
                [c["mdv2_m"] for c in v2_sub],
                [c["variants"]["full_mdv3"]["sym_m"] for c in v2_sub],
            ),
        }
    baselines_summary["metro_dense_v3"] = {
        "label": "Metro-Dense v3 (Ours — Full Hybrid VPR + Symbolic-VO)",
        **summarize_errors(full_errs),
    }

    suffix = f"all{len(per_clip)}_{args.out_tag}"
    abl_json = ROOT / "docs" / f"ablation_mdv3_{suffix}.json"
    abl_md = ROOT / "docs" / f"ablation_mdv3_{suffix}.md"
    base_json = ROOT / "docs" / f"baselines_comparison_{suffix}.json"
    base_md = ROOT / "docs" / f"baselines_comparison_{suffix}.md"

    abl_json.write_text(json.dumps({
        "splits": args.splits,
        "n_clips": len(per_clip),
        "ablation_summary": ablation_summary,
        "per_clip": per_clip,
    }, indent=2), encoding="utf-8")

    base_json.write_text(json.dumps({
        "splits": args.splits,
        "n_clips": len(per_clip),
        "baselines_summary": baselines_summary,
    }, indent=2), encoding="utf-8")

    # Render clean Markdown reports
    lines_abl = [
        f"# Metro-Dense v3 Leave-One-Out Module Ablation (`N={len(per_clip)}`, splits: `{', '.join(args.splits)}`)\n",
        "| Variant | `<= 25 m` | `<= 50 m` | `<= 100 m` | `<= 200 m` (95% CI) | Median (m) | p90 (m) | Full MDv3 Δ (`<=200m`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v_key, _ in ABLATION_VARIANTS:
        s = ablation_summary[v_key]
        delta = (
            "—"
            if v_key == "full_mdv3"
            else f"+{s['full_gains_over_variant_200m']} / -{s['full_losses_vs_variant_200m']}"
        )
        lines_abl.append(
            f"| {s['label']} | {s['le_25']}/{s['n_total']} ({s['le_25_pct']}%) | "
            f"{s['le_50']}/{s['n_total']} ({s['le_50_pct']}%) | "
            f"{s['le_100']}/{s['n_total']} ({s['le_100_pct']}%) | "
            f"**{s['le_200']}/{s['n_total']} ({s['le_200_pct']}%)** [{s['wilson_95_le_200'][0]}–{s['wilson_95_le_200'][1]}%] | "
            f"{s['median_m']} | {s['p90_m']} | {delta} |"
        )
    abl_md.write_text("\n".join(lines_abl) + "\n", encoding="utf-8")

    lines_base = [
        f"# External Literature & System Baselines Comparison (`N={len(per_clip)}`, splits: `{', '.join(args.splits)}`)\n",
        "| Method | `<= 25 m` | `<= 50 m` | `<= 100 m` | `<= 200 m` (95% CI) | Median (m) | p90 (m) | MDv3 Gains/Losses (`p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b_key, s in baselines_summary.items():
        gl = (
            "—"
            if b_key == "metro_dense_v3"
            else f"+{s['full_gains_over_variant_200m']}/-{s['full_losses_vs_variant_200m']} ({s['mcnemar_p_full_vs_variant']:.2e})"
        )
        lines_base.append(
            f"| {s['label']} | {s['le_25']}/{s['n_total']} ({s['le_25_pct']}%) | "
            f"{s['le_50']}/{s['n_total']} ({s['le_50_pct']}%) | "
            f"{s['le_100']}/{s['n_total']} ({s['le_100_pct']}%) | "
            f"**{s['le_200']}/{s['n_total']} ({s['le_200_pct']}%)** [{s['wilson_95_le_200'][0]}–{s['wilson_95_le_200'][1]}%] | "
            f"{s['median_m']} | {s['p90_m']} | {gl} |"
        )
    base_md.write_text("\n".join(lines_base) + "\n", encoding="utf-8")

    print(f"\nWrote:\n  - {abl_md}\n  - {base_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
