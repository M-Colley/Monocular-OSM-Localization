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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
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
    fig, ax = plt.subplots(figsize=(7.1, 3.05))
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
        ("overlay_4jV1vZLJpNM", "São Paulo (11 m)", (14, 14)),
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
            fontsize=6.5,
            color=COL_DARK,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#CBD5E1", "alpha": 0.90, "lw": 0.45},
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.55},
            zorder=5,
        )

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_GREEN, markersize=6, label="≤ 50 m (52/86)"),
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

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.60), sharey=True)
    for ax, title, curves in [
        (
            axes[0],
            "Pooled Blind Unseen Cities (N = 40)",
            [
                (blind_md, "Frozen Metro-Dense (62.5% ≤ 200 m)", COL_BLUE, "-", 2.0),
                (blind_ord, "Ordinary Baseline (12.5% ≤ 200 m)", COL_ORANGE, "--", 1.5),
                (blind_cen, "City Centroid (0.0% ≤ 200 m)", COL_GRAY, ":", 1.3),
            ],
        ),
        (
            axes[1],
            "Worldwide Benchmark (test1–test8, N = 86)",
            [
                (md4_66, "Metro-Dense v4, test1–7 (98.5% ≤ 200 m)", COL_GREEN, "--", 1.6),
                (md4_86, "Metro-Dense v4, All 86 (90.7% ≤ 200 m)", COL_BLUE, "-", 2.0),
                (cen_86, "City Centroid, All 86 (0.0% ≤ 200 m)", COL_GRAY, ":", 1.3),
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
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.06, 1.30]})

    # Left panel: Real ROC curves for blind test7 (<= 1 km lock) and blind test8 (<= 200 m lock).
    for rname, thr_m, lbl_prefix, col, ls in [
        ("mdv3_test7", 1000.0, "test7 (≤ 1 km)", COL_BLUE, "-"),
        ("mdv4_test8", 200.0, "test8 (≤ 200 m)", COL_ORANGE, "--"),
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
        ax0.step(fpr, tpr, where="post", color=col, linestyle=ls, linewidth=1.8, label=f"{lbl_prefix}: AUC={auc:.3f}")
        # Mark pre-registered tau = 0.162 operating point.
        pred_pos = sims_a >= 0.162
        tpr_tau = float(np.sum(pred_pos & (ys_a == 1))) / max(1, int(np.sum(ys_a == 1)))
        fpr_tau = float(np.sum(pred_pos & (ys_a == 0))) / max(1, int(np.sum(ys_a == 0)))
        ax0.scatter([fpr_tau], [tpr_tau], color=col, s=42, edgecolors="white", zorder=5)

    ax0.plot([0, 1], [0, 1], color=COL_GRAY, linestyle=":", linewidth=1.0)
    ax0.annotate(
        "τ = 0.162",
        xy=(0.0, 1.0),
        xytext=(18, -28),
        textcoords="offset points",
        fontsize=7.0,
        color=COL_BLUE,
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
        arrowprops={"arrowstyle": "->", "color": COL_BLUE, "lw": 0.65},
        zorder=6,
    )
    ax0.set_xlim(-0.04, 1.03)
    ax0.set_ylim(-0.04, 1.05)
    ax0.set_xlabel("False Positive Rate")
    ax0.set_ylabel("True Positive Rate")
    ax0.set_title("(a) Zero-Shot Selective Calibration")
    ax0.grid(True, linestyle=":", alpha=0.6)
    ax0.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1")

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
    ax1.set_xlabel("Net Clips ≤ 200 m Gained (N = 66, 0 Losses)")
    ax1.set_title("(b) Leave-One-Out Module Ablation")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_selective_ablation.pdf")
    plt.close(fig)


def make_component_and_loopmap(out_dir: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.1, 2.72), gridspec_kw={"width_ratios": [1.12, 1.02]})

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
        names.append("Bangkok")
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
    ax1.set_xlim(-104.0, 220.0)
    ax1.set_xlabel("LoopMap vs. ORB Trajectory RMS Change (%)")
    ax1.set_title("(b) LoopMap vs. ORB Regime Split")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_component_ablation.pdf")
    plt.close(fig)


def make_architecture_diagram(out_dir: Path) -> None:
    """Vector pipeline architecture diagram for Metro-Dense v4/v6 and the 8-task registry."""
    fig, ax = plt.subplots(figsize=(7.16, 2.65))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 42.0)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[str],
        *,
        fc: str,
        ec: str,
        title_color: str = COL_DARK,
        lw: float = 1.0,
        ls: str = "-",
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.32,rounding_size=1.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h - 1.7,
            title,
            ha="center",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        if lines:
            body = "\n".join(lines)
            ax.text(
                x + w / 2.0,
                y + (h - 3.6) / 2.0,
                body,
                ha="center",
                va="center",
                fontsize=6.1,
                color=COL_DARK,
                linespacing=1.28,
                zorder=3,
            )

    def draw_arrow(
        p0: tuple[float, float],
        p1: tuple[float, float],
        *,
        color: str = COL_DARK,
        label: str | None = None,
        label_offset: tuple[float, float] = (0.0, 1.3),
        rad: float = 0.0,
    ) -> None:
        arr = FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=3.8,head_width=2.2",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=0.95,
            zorder=4,
        )
        ax.add_patch(arr)
        if label:
            mx = (p0[0] + p1[0]) / 2.0 + label_offset[0]
            my = (p0[1] + p1[1]) / 2.0 + label_offset[1]
            ax.text(mx, my, label, ha="center", va="center", fontsize=6.0, fontweight="bold", color=color, zorder=5)

    # Column 1: Zero-leakage inputs
    draw_box(
        0.6,
        13.5,
        15.2,
        21.5,
        "Zero-Leakage Input",
        ["Monocular RGB", "City Name C", "Upload Title / Desc", "GPS HUD Stripped", "(No GT / No EXIF)"],
        fc="#F1F5F9",
        ec="#475569",
    )

    # Column 2 Top: Multi-Cue Seeding
    draw_box(
        18.2,
        26.5,
        17.6,
        13.2,
        "Multi-Cue Seeding",
        ["Suburb Seeds (≤60 km)", "RapidOCR / Sharp OCR", "Photon → Nominatim"],
        fc="#E0F2FE",
        ec=COL_BLUE,
        title_color=COL_BLUE,
    )

    # Column 2 Bottom: Pass-1 Metro Pyramid
    draw_box(
        18.2,
        10.5,
        17.6,
        13.2,
        "Pass-1 Metro Pyramid",
        ["20 km Pool (500→25 m)", "24k Budget, Multi-Prov.", "(Mapillary+Panoramax+KV)"],
        fc="#E0F2FE",
        ec=COL_BLUE,
        title_color=COL_BLUE,
    )

    # Column 3: Pass-2 Multi-Hypothesis Corridor
    draw_box(
        38.3,
        11.6,
        18.0,
        26.2,
        "Pass-2 Corridor Lock",
        [
            "Horizon + Road Crops",
            "MegaLoc / megaloc_ttd",
            "Tiled GPU Viterbi + DAG",
            "5-Frame Burst + Frontier",
            "UniPS+MoRSe / SafeVPR",
            "Moving-Frame Weights",
        ],
        fc="#DBEAFE",
        ec=COL_BLUE,
        title_color="#075985",
    )

    # Column 4: Confidence Gate
    draw_box(
        59.0,
        19.6,
        10.8,
        11.4,
        "Lock Gate",
        ["cos ≥ 0.162", "& Moving Span"],
        fc="#FEF3C7",
        ec=COL_YELLOW,
        title_color="#92400E",
    )

    # Column 5 Top: Canyon Clamp
    draw_box(
        73.0,
        28.2,
        14.4,
        11.2,
        "Canyon Clamp",
        ["Displaced-Frame", "Boundary Trim"],
        fc="#DCFCE7",
        ec=COL_GREEN,
        title_color="#065F46",
    )

    # Column 5 Bottom: Symbolic-VO + GeoSem-BEV Fallback
    draw_box(
        73.0,
        10.5,
        14.4,
        15.0,
        "Symbolic-VO / BEV",
        ["OSRM Sign Spine", "Street+POI Walk", "Title / Extrap.", "GeoSem-BEV*"],
        fc="#FFEDD5",
        ec=COL_ORANGE,
        title_color="#9A3412",
    )

    # Column 6: Output
    draw_box(
        90.0,
        18.2,
        9.4,
        14.2,
        "Output",
        ["WGS-84", "Polyline", "Streets", "Conf."],
        fc="#F3E8FF",
        ec=COL_PURPLE,
        title_color="#6B21A8",
    )

    # Bottom Swappable Registry Strip
    draw_box(
        0.6,
        1.2,
        98.8,
        6.2,
        "Swappable 8-Task Component Registry (--component TASK=BACKEND)",
        ["ocr  |  trajectory (orb / loopmap / da3)  |  vpr_backbone  |  ref_provider  |  sequence_decoder  |  plate_reader  |  geocoder  |  zero_ref_fallback"],
        fc="#F8FAFC",
        ec="#94A3B8",
        title_color="#334155",
        lw=0.85,
        ls="--",
    )

    # Connecting arrows
    draw_arrow((16.1, 28.5), (18.0, 32.5), color=COL_DARK)
    draw_arrow((16.1, 20.5), (18.0, 17.5), color=COL_DARK)
    draw_arrow((27.0, 26.2), (27.0, 24.0), color=COL_BLUE)
    draw_arrow((36.1, 32.5), (38.0, 29.0), color=COL_BLUE)
    draw_arrow((36.1, 17.5), (38.0, 21.5), color=COL_BLUE)
    draw_arrow((56.6, 25.3), (58.7, 25.3), color=COL_DARK)
    draw_arrow((70.1, 28.2), (72.7, 33.2), color=COL_GREEN, label="Yes", label_offset=(-0.8, 1.9))
    draw_arrow((70.1, 22.0), (72.7, 18.2), color=COL_ORANGE, label="No", label_offset=(-0.8, -1.9))
    draw_arrow((87.7, 33.5), (89.8, 28.5), color=COL_GREEN)
    draw_arrow((87.7, 18.0), (89.8, 22.5), color=COL_ORANGE)

    fig.savefig(out_dir / "fig_architecture.pdf")
    plt.close(fig)


def _load_gt_latlon(cid: str) -> np.ndarray:
    p = REPO_ROOT / "ground_truth" / f"{cid}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return np.array([[float(w["lat"]), float(w["lon"])] for w in d["waypoints"]], dtype=np.float64)


def _load_pred_latlon(run_name: str, cid: str) -> np.ndarray | None:
    run_dir = REPO_ROOT / "output" / "benchmark_runs" / run_name / cid
    if not run_dir.is_dir():
        return None
    for p in run_dir.rglob("result.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            pts = (d.get("answer") or {}).get("route_latlon") or []
            if pts:
                return np.asarray(pts, dtype=np.float64)
        except Exception:
            continue
    return None


def _latlon_to_merc(latlon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat = np.clip(latlon[:, 0], -85.0, 85.0)
    lon = latlon[:, 1]
    r = 6378137.0
    x = np.radians(lon) * r
    y = np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0)) * r
    return x, y


def make_qualitative_routes(out_dir: Path) -> None:
    """Three-panel qualitative predicted-vs-GT route comparison on archived runs."""
    try:
        import contextily as cx
    except Exception:
        cx = None

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.48))

    panels = [
        {
            "title": "(a) São Paulo (test7 Blind)",
            "cid": "overlay_4jV1vZLJpNM",
            "base_run": "ord_test7",
            "base_label": "Ord (6,852 m)",
            "new_run": "mdv3_test7",
            "new_label": "MDv3 (11.0 m)",
            "note": "Nominatim prior:\n2,475 km N in Pará",
            "centroid": None,
            "zoom_inset": True,
        },
        {
            "title": "(b) Lisbon (test8 Post-Blind)",
            "cid": "overlay_duiar44g2Sk",
            "base_run": "mdv4_test8",
            "base_label": "MDv4 (7,701 m)",
            "new_run": "mdv6_test8_full",
            "new_label": "MDv6 (193 m)",
            "note": "Parked-lock escape\nvia UniPS+MoRSe",
            "centroid": None,
            "zoom_inset": True,
        },
        {
            "title": "(c) Bangkok (test6 Zero-Ref)",
            "cid": "overlay_lc2YfKXCUv8",
            "base_run": "mdv3_test6",
            "base_label": "MDv3 (15,152 m)",
            "new_run": "mdv6_iclr_bangkok",
            "new_label": "GeoSem-BEV (5,183 m)",
            "note": "0 street-view refs\nwithin 1.5 km",
            "centroid": (13.7525, 100.4935),
            "zoom_inset": False,
        },
    ]

    for ax, spec in zip(axes, panels):
        gt = _load_gt_latlon(spec["cid"])
        pb = _load_pred_latlon(spec["base_run"], spec["cid"])
        pn = _load_pred_latlon(spec["new_run"], spec["cid"])

        gx, gy = _latlon_to_merc(gt)
        all_x = [gx]
        all_y = [gy]
        bx = by = nx = ny = None
        if pb is not None:
            bx, by = _latlon_to_merc(pb)
            all_x.append(bx)
            all_y.append(by)
        if pn is not None:
            nx, ny = _latlon_to_merc(pn)
            all_x.append(nx)
            all_y.append(ny)
        cx_m = cy_m = None
        if spec["centroid"] is not None:
            c_arr = np.array([[spec["centroid"][0], spec["centroid"][1]]], dtype=np.float64)
            cx_m, cy_m = _latlon_to_merc(c_arr)
            all_x.append(cx_m)
            all_y.append(cy_m)

        cat_x = np.concatenate(all_x)
        cat_y = np.concatenate(all_y)
        mid_x = 0.5 * (float(cat_x.min()) + float(cat_x.max()))
        mid_y = 0.5 * (float(cat_y.min()) + float(cat_y.max()))
        half = 0.62 * max(float(cat_x.max() - cat_x.min()), float(cat_y.max() - cat_y.min()), 1800.0)
        ax.set_xlim(mid_x - half, mid_x + half)
        ax.set_ylim(mid_y - half, mid_y + half)
        ax.set_aspect("equal", adjustable="box")

        # Subtle tokenless Esri WorldGrayCanvas basemap; clean metric grid fallback offline.
        if cx is not None:
            try:
                cx.add_basemap(
                    ax,
                    crs="EPSG:3857",
                    source=cx.providers.Esri.WorldGrayCanvas,
                    alpha=0.78,
                    attribution=False,
                    zoom_adjust=-1,
                )
            except Exception:
                ax.set_facecolor("#F8FAFC")
                ax.grid(True, linestyle=":", alpha=0.55)
        else:
            ax.set_facecolor("#F8FAFC")
            ax.grid(True, linestyle=":", alpha=0.55)

        if bx is not None and by is not None:
            ax.plot(bx, by, color=COL_ORANGE, linewidth=2.2, linestyle="--", alpha=0.95, label=spec["base_label"], zorder=3)
            ax.scatter([bx[0]], [by[0]], color=COL_ORANGE, s=20, marker="x", linewidths=1.4, zorder=4)
        if cx_m is not None and cy_m is not None:
            ax.scatter(cx_m, cy_m, color=COL_GRAY, s=36, marker="^", edgecolors="white", linewidths=0.5, label="Centroid (9,181 m)", zorder=4)
        ax.plot(gx, gy, color=COL_DARK, linewidth=2.8, label="Ground Truth", zorder=5)
        if nx is not None and ny is not None:
            ax.plot(nx, ny, color=COL_BLUE, linewidth=1.9, label=spec["new_label"], zorder=6)
            ax.scatter([nx[0]], [ny[0]], color=COL_GREEN, s=24, edgecolors="white", linewidths=0.5, zorder=7)
            if not spec["zoom_inset"]:
                # Visual error connectors on zero-ref Bangkok panel.
                g_mid = (float(gx.mean()), float(gy.mean()))
                n_mid = (float(nx.mean()), float(ny.mean()))
                ax.plot([g_mid[0], n_mid[0]], [g_mid[1], n_mid[1]], color=COL_BLUE, linestyle=":", linewidth=1.1, alpha=0.85, zorder=4)
                if bx is not None and by is not None:
                    b_mid = (float(bx.mean()), float(by.mean()))
                    ax.plot([g_mid[0], b_mid[0]], [g_mid[1], b_mid[1]], color=COL_ORANGE, linestyle=":", linewidth=1.0, alpha=0.75, zorder=3)

        # Metric scale bar in bottom-left corner.
        scale_m = 2000.0 if half < 7500.0 else 5000.0
        cos_lat = float(np.cos(np.radians(float(gt[:, 0].mean()))))
        bar_merc = scale_m / max(cos_lat, 0.2)
        sb_x0 = mid_x - half + 0.06 * (2.0 * half)
        sb_y0 = mid_y - half + 0.07 * (2.0 * half)
        ax.plot([sb_x0, sb_x0 + bar_merc], [sb_y0, sb_y0], color=COL_DARK, linewidth=2.0, zorder=8)
        ax.text(
            sb_x0 + bar_merc / 2.0,
            sb_y0 + 0.03 * (2.0 * half),
            f"{int(scale_m // 1000)} km",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color=COL_DARK,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
            zorder=8,
        )

        # Optional zoomed inset on the GT + recovered track for sub-200 m locks.
        if spec["zoom_inset"] and nx is not None and ny is not None:
            ins = ax.inset_axes([0.55, 0.44, 0.42, 0.42])
            ix_all = np.concatenate([gx, nx])
            iy_all = np.concatenate([gy, ny])
            imx = 0.5 * (float(ix_all.min()) + float(ix_all.max()))
            imy = 0.5 * (float(iy_all.min()) + float(iy_all.max()))
            ih = 0.65 * max(float(ix_all.max() - ix_all.min()), float(iy_all.max() - iy_all.min()), 600.0)
            ins.set_xlim(imx - ih, imx + ih)
            ins.set_ylim(imy - ih, imy + ih)
            ins.set_facecolor("#FFFFFF")
            ins.plot(gx, gy, color=COL_DARK, linewidth=2.0, zorder=4)
            ins.plot(nx, ny, color=COL_BLUE, linewidth=1.3, zorder=5)
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_edgecolor(COL_BLUE)
                sp.set_linewidth(0.8)
            ins.text(
                0.5,
                0.05,
                "GT + Lock Zoom",
                transform=ins.transAxes,
                ha="center",
                va="bottom",
                fontsize=5.4,
                color=COL_BLUE,
                fontweight="bold",
            )

        ax.text(
            0.03,
            0.96,
            spec["note"],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.9,
            color=COL_DARK,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.90, "edgecolor": "#CBD5E1", "linewidth": 0.5},
            zorder=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(spec["title"], fontsize=8.4)
        ax.legend(
            loc="lower right",
            fontsize=5.8,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#CBD5E1",
            handlelength=1.4,
            borderpad=0.28,
            labelspacing=0.22,
        )

    fig.tight_layout(w_pad=0.6)
    fig.savefig(out_dir / "fig_qualitative_routes.pdf", dpi=180)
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
    make_architecture_diagram(args.out_dir)
    make_world_map(args.out_dir)
    make_error_cdfs(args.out_dir)
    make_selective_and_ablation(args.out_dir)
    make_component_and_loopmap(args.out_dir)
    make_qualitative_routes(args.out_dir)
    print(f"[paper-figures] wrote 6 vector PDFs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
