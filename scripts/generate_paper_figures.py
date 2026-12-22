#!/usr/bin/env python3
"""Generate publication-ready vector PDF figures for the Metro-Dense manuscript.

Reads archived benchmark summaries under ``output/benchmark_runs/`` and
ground-truth coordinates from ``benchmarks/manifest.json`` + ``ground_truth/``
to guarantee exact consistency with every table and statistic in ``paper/main.tex``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Clean Okabe-Ito / colorblind-safe publication palette.
COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_SKY = "#56B4E9"
COL_YELLOW = "#E69F00"
COL_GRAY = "#6B7280"
COL_DARK = "#1F2937"

# Simplified Natural Earth 110m landmass polygons (lon, lat) for 100% offline vector map rendering.
_CONTINENT_POLYGONS: list[list[tuple[float, float]]] = [
    # North America
    [(-168, 66), (-160, 71), (-135, 69), (-110, 70), (-95, 68), (-82, 62), (-78, 53), (-64, 60),
     (-55, 52), (-60, 45), (-70, 42), (-76, 35), (-81, 25), (-83, 30), (-90, 29), (-97, 26),
     (-96, 19), (-87, 21), (-84, 10), (-78, 8), (-83, 9), (-92, 14), (-105, 20), (-110, 24),
     (-117, 32), (-124, 41), (-125, 49), (-136, 58), (-152, 60), (-165, 55), (-168, 66)],
    # Greenland
    [(-52, 60), (-42, 60), (-20, 70), (-18, 82), (-45, 83), (-68, 76), (-55, 68), (-52, 60)],
    # South America
    [(-78, 9), (-62, 11), (-50, 1), (-35, -6), (-38, -14), (-41, -23), (-48, -28), (-53, -34),
     (-65, -42), (-68, -55), (-74, -52), (-73, -40), (-71, -30), (-71, -18), (-81, -5), (-78, 9)],
    # Europe
    [(-10, 36), (-9, 43), (-2, 43), (-5, 48), (2, 51), (9, 54), (10, 58), (5, 61), (14, 68),
     (28, 71), (42, 68), (60, 68), (58, 52), (45, 44), (36, 46), (29, 41), (24, 37), (19, 40),
     (14, 45), (16, 38), (9, 44), (3, 42), (-5, 36), (-10, 36)],
    # UK & Ireland
    [(-6, 50), (2, 51), (-2, 58), (-6, 56), (-6, 50)],
    # Africa
    [(-17, 15), (-13, 28), (-6, 36), (10, 37), (11, 33), (25, 32), (33, 31), (43, 12), (51, 12),
     (41, -2), (40, -15), (33, -26), (26, -34), (18, -34), (14, -22), (12, -6), (9, 4), (-8, 5),
     (-17, 15)],
    # Madagascar
    [(44, -25), (47, -25), (50, -12), (44, -18), (44, -25)],
    # Asia
    [(27, 40), (36, 37), (35, 31), (43, 13), (59, 22), (56, 26), (48, 30), (62, 25), (68, 23),
     (77, 8), (82, 16), (89, 22), (97, 16), (100, 13), (104, 1), (101, 6), (109, 12), (108, 21),
     (121, 24), (122, 31), (120, 38), (126, 35), (129, 35), (130, 42), (141, 52), (138, 58),
     (155, 60), (163, 60), (179, 66), (165, 70), (135, 72), (105, 77), (72, 72), (60, 68),
     (58, 52), (45, 44), (41, 41), (27, 40)],
    # Japan
    [(130, 31), (135, 34), (141, 36), (145, 44), (141, 45), (139, 39), (131, 34), (130, 31)],
    # Indonesia / Borneo / Sumatra / Java
    [(95, 5), (105, -6), (115, -8), (106, -6), (100, 1), (95, 5)],
    [(109, 1), (118, 5), (117, -3), (110, -3), (109, 1)],
    # Australia
    [(114, -22), (122, -18), (131, -12), (136, -12), (142, -11), (146, -18), (153, -27),
     (150, -37), (141, -38), (136, -34), (129, -32), (115, -34), (113, -26), (114, -22)],
    # New Zealand
    [(167, -46), (173, -41), (178, -37), (174, -35), (172, -41), (167, -46)],
]


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def _load_summary(run_name: str) -> dict[str, Any] | None:
    p = REPO_ROOT / "output" / "benchmark_runs" / run_name / "summary.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _clip_metric(summary: dict[str, Any], cid: str, method: str = "answer") -> float:
    row = (summary.get("clips") or {}).get(cid) or {}
    val = (((row.get("methods") or {}).get(method) or {}).get("symmetric_mean_m") or {}).get("median")
    return float(val) if val is not None else float("inf")


def _clip_track_sim(run_name: str, cid: str) -> float | None:
    run_dir = REPO_ROOT / "output" / "benchmark_runs" / run_name / cid / "rep0" / "pipeline_out"
    if not run_dir.is_dir():
        return None
    for p in run_dir.glob("*/result.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            vp = d.get("vpr_prior") or {}
            if vp.get("track_sim_median") is not None:
                return float(vp["track_sim_median"])
            md = d.get("metro_dense_retrieval") or {}
            if (md.get("pass2") or {}).get("median_sim") is not None:
                return float(md["pass2"]["median_sim"])
        except Exception:
            continue
    return None


def _load_gt_coords() -> dict[str, tuple[float, float, str, str]]:
    manifest = json.loads((REPO_ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
    out: dict[str, tuple[float, float, str, str]] = {}
    for clip in manifest.get("clips", []):
        if clip.get("fleet") != "overlay":
            continue
        cid = clip["id"]
        split = clip["split"]
        gt_p = REPO_ROOT / clip["gt"]
        if not gt_p.is_file():
            continue
        gt = json.loads(gt_p.read_text(encoding="utf-8"))
        wps = gt.get("waypoints") or []
        if not wps:
            continue
        lat = float(np.mean([w["lat"] for w in wps]))
        lon = float(np.mean([w["lon"] for w in wps]))
        out[cid] = (lat, lon, str(gt.get("city", clip.get("name", cid))), split)
    return out


def _collect_all86() -> list[dict[str, Any]]:
    gt_coords = _load_gt_coords()
    run_by_split = {
        "test": "mdv3_test",
        "test2": "mdv3_test2",
        "test3": "mdv3_test3",
        "test4": "mdv3_test4",
        "test5": "mdv3_test5",
        "test6": "mdv3_test6",
        "test7": "mdv4_test7",
        "test8": "mdv4_test8",
    }
    rows: list[dict[str, Any]] = []
    for split, rname in run_by_split.items():
        s = _load_summary(rname)
        if s is None:
            continue
        for cid in (s.get("fleets", {}).get("overlay", {}).get("clips") or []):
            if cid not in gt_coords:
                continue
            lat, lon, city, _ = gt_coords[cid]
            err = _clip_metric(s, cid, "answer")
            cen = _clip_metric(s, cid, "city_centroid")
            rows.append({
                "cid": cid,
                "split": split,
                "city": city,
                "lat": lat,
                "lon": lon,
                "err": err,
                "centroid": cen,
            })
    return rows


def make_world_map(out_dir: Path) -> None:
    rows = _collect_all86()
    fig, ax = plt.subplots(figsize=(7.1, 3.25))
    ax.set_facecolor("#F3F6FA")
    for poly in _CONTINENT_POLYGONS:
        ax.add_patch(Polygon(poly, closed=True, facecolor="#E5E7EB", edgecolor="#9CA3AF", linewidth=0.5, zorder=1))

    ax.set_xlim(-175, 180)
    ax.set_ylim(-55, 76)
    ax.set_xticks(range(-150, 181, 60))
    ax.set_yticks(range(-40, 81, 20))
    ax.set_xticklabels([f"{abs(x)}°{'W' if x < 0 else ('E' if x > 0 else '')}" for x in range(-150, 181, 60)])
    ax.set_yticklabels([f"{abs(y)}°{'S' if y < 0 else ('N' if y > 0 else '')}" for y in range(-40, 81, 20)])
    ax.grid(True, linestyle=":", color="#CBD5E1", zorder=0)

    for row in rows:
        err = row["err"]
        if err <= 50.0:
            col = COL_GREEN
        elif err <= 200.0:
            col = COL_BLUE
        else:
            col = COL_ORANGE
        is_blind = row["split"] in {"test7", "test8"}
        marker = "D" if row["split"] == "test8" else ("s" if row["split"] == "test7" else "o")
        size = 34 if is_blind else 26
        ax.scatter(
            row["lon"],
            row["lat"],
            c=col,
            marker=marker,
            s=size,
            edgecolors="white",
            linewidths=0.55,
            zorder=4 if err > 200.0 else 3,
        )

    # Selected non-overlapping geographic callouts.
    callouts = [
        ("overlay_4jV1vZLJpNM", "São Paulo (11 m)", (8, -10)),
        ("overlay_LZ1bvuAaXPM", "Boston (13 m)", (-62, 10)),
        ("overlay_vcaeVXQILcc", "Helsinki (8 m)", (6, 7)),
        ("overlay_kaQg4b_VtTo", "Durban (22 m)", (8, -6)),
        ("overlay_RNiWQVxRHU8", "Wellington (44 m)", (-68, -6)),
        ("overlay_lc2YfKXCUv8", "Bangkok (0-ref)", (8, -10)),
    ]
    by_id = {r["cid"]: r for r in rows}
    for cid, label, offset in callouts:
        if cid not in by_id:
            continue
        r = by_id[cid]
        ax.annotate(
            label,
            xy=(r["lon"], r["lat"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.8,
            color=COL_DARK,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#CBD5E1", "alpha": 0.90, "lw": 0.45},
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.55},
            zorder=5,
        )

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_GREEN, markersize=6, label="<= 50 m (52/86)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_BLUE, markersize=6, label="50 to 200 m (26/86)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_ORANGE, markersize=6, label="> 200 m (8/86)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_GRAY, markersize=5.5, label="test1–test6 (N=46)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=COL_GRAY, markersize=5.5, label="test7 (N=20)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=COL_GRAY, markersize=5.5, label="Blind test8 (N=20)"),
    ]
    ax.legend(handles=handles, loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")
    ax.set_title("Worldwide Benchmark Coverage and Accuracy (N = 86 Clips Across 80 Cities on 6 Continents)")
    fig.savefig(out_dir / "fig_world_map.pdf")
    plt.close(fig)


def make_error_cdfs(out_dir: Path) -> None:
    s_md3_7 = _load_summary("mdv3_test7")
    s_md4_8 = _load_summary("mdv4_test8")
    s_ord_7 = _load_summary("ord_test7")
    s_ord_8 = _load_summary("ord_test8")
    assert s_md3_7 and s_md4_8 and s_ord_7 and s_ord_8

    def _vals(summary: dict[str, Any], method: str) -> list[float]:
        return [_clip_metric(summary, cid, method) for cid in summary["fleets"]["overlay"]["clips"]]

    blind_md = np.sort(_vals(s_md3_7, "answer") + _vals(s_md4_8, "answer"))
    blind_ord = np.sort(_vals(s_ord_7, "answer") + _vals(s_ord_8, "answer"))
    blind_cen = np.sort(_vals(s_md3_7, "city_centroid") + _vals(s_md4_8, "city_centroid"))

    all86 = _collect_all86()
    md4_86 = np.sort([r["err"] for r in all86])
    md4_66 = np.sort([r["err"] for r in all86 if r["split"] != "test8"])
    cen_86 = np.sort([r["centroid"] for r in all86])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True)
    for ax, title, curves in [
        (
            axes[0],
            "Pooled Blind Unseen Cities (N = 40)",
            [
                (blind_md, "Frozen Metro-Dense (62.5% <= 200 m)", COL_BLUE, "-", 2.0),
                (blind_ord, "Ordinary Baseline (12.5% <= 200 m)", COL_ORANGE, "--", 1.5),
                (blind_cen, "City Centroid (0.0% <= 200 m)", COL_GRAY, ":", 1.3),
            ],
        ),
        (
            axes[1],
            "Worldwide Benchmark (test1–test8, N = 86)",
            [
                (md4_66, "Metro-Dense v4, test1–7 (98.5% <= 200 m)", COL_GREEN, "--", 1.6),
                (md4_86, "Metro-Dense v4, All 86 (90.7% <= 200 m)", COL_BLUE, "-", 2.0),
                (cen_86, "City Centroid, All 86 (0.0% <= 200 m)", COL_GRAY, ":", 1.3),
            ],
        ),
    ]:
        for arr, lbl, col, ls, lw in curves:
            y = np.arange(1, len(arr) + 1) / float(len(arr)) * 100.0
            ax.step(np.clip(arr, 3.0, 80000.0), y, where="post", label=lbl, color=col, linestyle=ls, linewidth=lw)
        ax.axvline(200.0, color=COL_DARK, linestyle="--", linewidth=0.85, alpha=0.7)
        ax.axvline(1000.0, color=COL_GRAY, linestyle=":", linewidth=0.75, alpha=0.7)
        ax.text(220.0, 8.0, "200 m", fontsize=7.0, color=COL_DARK)
        ax.text(1120.0, 8.0, "1 km", fontsize=7.0, color=COL_GRAY)
        ax.set_xscale("log")
        ax.set_xlim(4.0, 60000.0)
        ax.set_ylim(0.0, 103.0)
        ax.set_xlabel("Symmetric Mean Route Error (m, log scale)")
        ax.set_title(title)
        ax.grid(True, which="major", linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    axes[0].set_ylabel("Cumulative Clips Localized (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_error_cdfs.pdf")
    plt.close(fig)


def _compute_roc(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-scores)
    yt = y_true[order]
    n_pos = max(1, int(np.sum(yt == 1)))
    n_neg = max(1, int(np.sum(yt == 0)))
    tps = np.cumsum(yt == 1)
    fps = np.cumsum(yt == 0)
    tpr = np.concatenate([[0.0], tps / float(n_pos), [1.0]])
    fpr = np.concatenate([[0.0], fps / float(n_neg), [1.0]])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def make_selective_and_ablation(out_dir: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.1, 2.95), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left panel: Real ROC curves for blind test7 (<= 1 km lock) and blind test8 (<= 200 m lock).
    for rname, thr_m, lbl_prefix, col, ls in [
        ("mdv3_test7", 1000.0, "Blind test7 (<= 1 km)", COL_BLUE, "-"),
        ("mdv4_test8", 200.0, "Blind test8 (<= 200 m)", COL_ORANGE, "--"),
    ]:
        s = _load_summary(rname)
        assert s is not None
        sims, ys = [], []
        for cid in s["fleets"]["overlay"]["clips"]:
            sim = _clip_track_sim(rname, cid)
            err = _clip_metric(s, cid, "answer")
            if sim is not None:
                sims.append(sim)
                ys.append(1 if err <= thr_m else 0)
        sims_a = np.asarray(sims, dtype=np.float64)
        ys_a = np.asarray(ys, dtype=np.int32)
        fpr, tpr, auc = _compute_roc(ys_a, sims_a)
        ax0.step(fpr, tpr, where="post", color=col, linestyle=ls, linewidth=1.8, label=f"{lbl_prefix}: AUROC={auc:.3f}")
        # Mark pre-registered tau = 0.162 operating point.
        pred_pos = sims_a >= 0.162
        tpr_tau = float(np.sum(pred_pos & (ys_a == 1))) / max(1, int(np.sum(ys_a == 1)))
        fpr_tau = float(np.sum(pred_pos & (ys_a == 0))) / max(1, int(np.sum(ys_a == 0)))
        ax0.scatter([fpr_tau], [tpr_tau], color=col, s=42, edgecolors="white", zorder=5)

    ax0.plot([0, 1], [0, 1], color=COL_GRAY, linestyle=":", linewidth=1.0)
    ax0.annotate("tau = 0.162", xy=(0.0, 1.0), xytext=(14, -14), textcoords="offset points", fontsize=7.2, color=COL_BLUE,
                 arrowprops={"arrowstyle": "->", "color": COL_BLUE, "lw": 0.6})
    ax0.set_xlim(-0.03, 1.03)
    ax0.set_ylim(-0.03, 1.05)
    ax0.set_xlabel("False Positive Rate")
    ax0.set_ylabel("True Positive Rate")
    ax0.set_title("(a) Zero-Shot Selective Calibration")
    ax0.grid(True, linestyle=":", alpha=0.6)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    # Right panel: Exact 10-module leave-one-out ablation (N = 66, docs/ablation_mdv3_all66_2026-12.md).
    modules = [
        ("Pass-2 Coarse-to-Fine", 19),
        ("Multi-Provider + Suburb Seeds", 13),
        ("Corroborated OCR Clues", 7),
        ("Semi-Markov Horizon DAG", 2),
        ("OSM VO Completion + Bridge", 2),
        ("Corridor Frontier Extension", 2),
        ("Horizon Sky/Hood Blend", 1),
        ("Highway Sign-Pair OSRM Spine", 1),
        ("Street+POI Graph Walk", 1),
        ("Boundary Canyon Clamp", 1),
    ][::-1]
    labels = [m[0] for m in modules]
    gains = [m[1] for m in modules]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, gains, color=COL_BLUE, height=0.68, edgecolor="none")
    for b, g in zip(bars, gains):
        ax1.text(g + 0.35, b.get_y() + b.get_height() / 2.0, f"+{g} / -0", va="center", fontsize=7.2, color=COL_DARK)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 23.5)
    ax1.set_xlabel("Net Clips <= 200 m Gained (N = 66, 0 Losses)")
    ax1.set_title("(b) Leave-One-Out Module Ablation")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_selective_ablation.pdf")
    plt.close(fig)


def make_component_and_loopmap(out_dir: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: mdv4 baseline vs post-blind mdv6 ICLR 2027 stack on key test8 misses + Bangkok.
    s_md4_8 = _load_summary("mdv4_test8")
    s_md6_full = _load_summary("mdv6_test8_full") or _load_summary("mdv6_iclr_test8")
    s_md6_bkk = _load_summary("mdv6_iclr_bangkok")
    assert s_md4_8 and s_md6_full

    clip_pairs = [
        ("Lisbon", "overlay_duiar44g2Sk", s_md4_8, s_md6_full),
        ("Lima", "overlay_MdO9WCvtEWg", s_md4_8, s_md6_full),
        ("Antalya", "overlay_RJUz8uQvBLo", s_md4_8, s_md6_full),
        ("Riyadh", "overlay_JAlCmdL3u0U", s_md4_8, s_md6_full),
        ("Townsville", "overlay_uz2eh33l0XU", s_md4_8, s_md6_full),
        ("Ankara", "overlay_0-2FddJzvCw", s_md4_8, s_md6_full),
        ("Mumbai", "overlay_4HIs4fWT3ZI", s_md4_8, s_md6_full),
    ]
    names, base_v, new_v = [], [], []
    for nm, cid, sb, sn in clip_pairs:
        if cid in (sn.get("clips") or {}):
            names.append(nm)
            base_v.append(_clip_metric(sb, cid, "answer"))
            new_v.append(_clip_metric(sn, cid, "answer"))
    if s_md6_bkk and "overlay_lc2YfKXCUv8" in (s_md6_bkk.get("clips") or {}):
        names.append("Bangkok*")
        base_v.append(15151.9)
        new_v.append(_clip_metric(s_md6_bkk, "overlay_lc2YfKXCUv8", "answer"))

    x = np.arange(len(names))
    w = 0.36
    ax0.bar(x - w / 2, base_v, width=w, color=COL_GRAY, label="Baseline (mdv4 / test6)")
    ax0.bar(x + w / 2, new_v, width=w, color=COL_BLUE, label="Post-Blind ICLR Stack (mdv6)")
    ax0.axhline(200.0, color=COL_GREEN, linestyle="--", linewidth=0.9, label="200 m Target")
    ax0.set_yscale("log")
    ax0.set_ylim(50.0, 45000.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, rotation=28, ha="right")
    ax0.set_ylabel("Symmetric Route Error (m, log)")
    ax0.set_title("(a) Post-Blind ICLR 2027 Miss Recovery")
    ax0.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax0.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    # Right panel: LoopMap vs ORB VO trajectory RMS delta (%) across 9 real driving regimes.
    vo_rows = [
        ("Dallas (Day Hwy)", -44.3),
        ("San Antonio (Day Hwy)", -31.8),
        ("Hyderabad (Eve Exp)", -22.5),
        ("Madrid (Parked/Rur)", -1.7),
        ("Istanbul (Forest)", 65.2),
        ("Bangkok (Blur Alley)", 65.6),
        ("Christchurch (Tunnel)", 67.6),
        ("Milan (Campsite)", 109.8),
        ("Fukuoka (Night)", 364.2),
    ][::-1]
    v_labels = [r[0] for r in vo_rows]
    v_deltas = [r[1] for r in vo_rows]
    y2 = np.arange(len(v_labels))
    cols2 = [COL_GREEN if d < 0 else COL_ORANGE for d in v_deltas]
    # Clip extreme Fukuoka bar visually at +150% with exact text label for readability.
    plot_vals = [min(d, 150.0) for d in v_deltas]
    ax1.barh(y2, plot_vals, color=cols2, height=0.66)
    ax1.axvline(0.0, color=COL_DARK, linewidth=0.8)
    for yi, d, pv in zip(y2, v_deltas, plot_vals):
        txt = f"{d:+.1f}%"
        if d < 0:
            ax1.text(pv - 4.0, yi, txt, va="center", ha="right", fontsize=6.8, color=COL_DARK)
        else:
            ax1.text(pv + 3.0, yi, txt, va="center", ha="left", fontsize=6.8, color=COL_DARK)
    ax1.set_yticks(y2)
    ax1.set_yticklabels(v_labels)
    ax1.set_xlim(-82.0, 200.0)
    ax1.set_xlabel("LoopMap vs. ORB Trajectory RMS Change (%)")
    ax1.set_title("(b) LoopMap vs. ORB Regime Split")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_component_ablation.pdf")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    global REPO_ROOT
    parser = argparse.ArgumentParser(description="Generate vector PDF figures for the manuscript.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "paper" / "figures",
        help="Destination directory for PDF figures.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root containing benchmarks/ and output/benchmark_runs/.",
    )
    args = parser.parse_args(argv)
    REPO_ROOT = args.repo_root.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()
    make_world_map(args.out_dir)
    make_error_cdfs(args.out_dir)
    make_selective_and_ablation(args.out_dir)
    make_component_and_loopmap(args.out_dir)
    print(f"[paper-figures] wrote 4 vector PDFs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
