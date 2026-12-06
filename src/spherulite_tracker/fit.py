"""`spherulite fit`: growth rates for every tracked crystal, sample comparison, summary table.

For each crystal the equivalent radius r(t) is cleaned (stray detections and single-frame
spikes removed), and G = dr/dt is the slope of a least-squares line over the linear growth
region: from `lo` x final radius until the radius first reaches `hi` x final radius, i.e.
before the spherulite impinges on its neighbours and stops growing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import hoffman
from .config import Experiment


# --------------------------------------------------------------------------- #
# Per-crystal analysis (pure functions, unit-tested)
# --------------------------------------------------------------------------- #
def clean_track(g):
    """Drop empty-mask frames and stray detections; keep the longest continuous run of
    detections; remove single-frame spikes (> 5 robust SD from a 7-frame running median)."""
    from scipy.ndimage import median_filter

    g = g[g.r_eq_um > 0].sort_values("frame")
    if len(g) < 5:
        return g
    breaks = np.where(np.diff(g.frame.values) > 3)[0] + 1
    runs = np.split(np.arange(len(g)), breaks)
    g = g.iloc[max(runs, key=len)].copy()
    r = g.r_eq_um.values
    if len(r) < 5:
        return g
    med = median_filter(r, size=7, mode="nearest")
    sigma = 1.4826 * np.median(np.abs(np.diff(r, 2))) / np.sqrt(6) + 1e-9   # noise from 2nd diffs
    return g[np.abs(r - med) < 5 * sigma]


def fit_window(g, lo: float = 0.10, hi: float = 0.80, manual: tuple[float, float] | None = None):
    """Rows used for the linear fit. manual = (t0, t1) in seconds overrides the automatic window."""
    from scipy.ndimage import median_filter

    if manual:
        t0, t1 = manual
        return g[(g.t_s >= t0) & (g.t_s <= t1)]
    rmax = np.percentile(g.r_eq_um, 98)
    sm = median_filter(g.r_eq_um.values, size=5, mode="nearest")
    reached = sm >= hi * rmax
    end = int(np.argmax(reached)) if reached.any() else len(g) - 1
    w = g.iloc[: end + 1]
    return w[w.r_eq_um >= lo * rmax]


def linfit(w) -> tuple[float, float, float]:
    """Slope in µm/min, intercept in µm (at t = 0 min), and R²."""
    G, R0 = np.polyfit(w.t_min, w.r_eq_um, 1)
    pred = G * w.t_min + R0
    ss = float(((w.r_eq_um - w.r_eq_um.mean()) ** 2).sum())
    r2 = 1 - float(((w.r_eq_um - pred) ** 2).sum()) / ss if ss > 0 else 0.0
    return float(G), float(R0), r2


def analyse_run(growth_csv: Path, lo=0.10, hi=0.80, min_r2=0.90, min_points=8, manual=None):
    """Fit every crystal in one growth.csv. Returns a list of dicts (one per crystal)."""
    import pandas as pd

    df = pd.read_csv(growth_csv)
    if "t_s" not in df:                         # very old CSVs had only t_min
        df["t_s"] = df.t_min * 60
    out = []
    for cid, raw in df.groupby("crystal"):
        raw = raw.sort_values("frame")
        g = clean_track(raw)
        rec = dict(crystal=int(cid), kept=False, reason="", raw=raw, g=g)
        if len(g) < min_points:
            rec["reason"] = "too few detections"
            out.append(rec); continue
        w = fit_window(g, lo, hi, manual)
        if len(w) < 3:
            rec["reason"] = "no linear growth window"
            out.append(rec); continue
        G, R0, r2 = linfit(w)
        kept = r2 >= min_r2 and len(w) >= min_points and G > 0
        before = raw[(raw.r_eq_um == 0) & (raw.frame < g.frame.min())].copy()
        rec.update(w=w, G=G, R0=R0, r2=r2, kept=kept, first_s=float(g.t_s.min()),
                   full=pd.concat([before, g]).sort_values("t_s"),
                   reason="" if kept else f"R² = {r2:.2f}, {len(w)} points")
        out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# Experiment-level summary and figures
# --------------------------------------------------------------------------- #
def _style(font: str | None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = {"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
          "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
          "legend.fontsize": 10, "savefig.dpi": 300, "savefig.bbox": "tight",
          "mathtext.fontset": "stix"}
    if font:
        rc["font.family"] = "serif"
        rc["font.serif"] = [font, "Times New Roman", "Liberation Serif", "Nimbus Roman",
                            "DejaVu Serif"]
    plt.rcParams.update(rc)
    return plt


def run(exp: Experiment, *, lo=0.10, hi=0.80, min_r2=0.90, min_points=8,
        windows: dict | None = None, out: Path | None = None) -> "object":
    import pandas as pd

    out = Path(out or exp.summary_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt = _style(exp.font)
    windows = windows or {}

    results, per_crystal = [], []
    for i, s in enumerate(exp.samples):
        f = s.run_dir / "growth.csv"
        if not f.exists():
            print(f"[skip] {s.name}: {f} not found (run `spherulite track` first)")
            continue
        recs = analyse_run(f, lo, hi, min_r2, min_points, windows.get(s.name))
        color = s.color or f"C{i % 10}"
        kept = [r for r in recs if r["kept"]]
        Gs = np.array([r["G"] for r in kept])
        count = {}
        if (s.run_dir / "crystal_count.json").exists():
            count = json.loads((s.run_dir / "crystal_count.json").read_text())
        results.append(dict(sample=s, color=color, recs=recs, kept=kept, Gs=Gs, count=count))
        for r in recs:
            per_crystal.append(dict(sample=s.name, crystal=r["crystal"], kept=r["kept"],
                                    G_um_per_min=r.get("G"), R2=r.get("r2"),
                                    fit_start_s=r["w"].t_s.min() if "w" in r else None,
                                    fit_end_s=r["w"].t_s.max() if "w" in r else None,
                                    first_detection_s=r.get("first_s"), note=r["reason"]))
        _sample_figure(plt, s, color, recs, out / f"{s.slug}_growth.png")
    if not results:
        raise SystemExit("No growth.csv found for any sample.")

    # ---- summary table ----
    rows = []
    for res in results:
        s, Gs = res["sample"], res["Gs"]
        first = min((r["first_s"] for r in res["kept"]), default=np.nan)
        rows.append({
            "sample": s.name,
            "nucleation_delay_s": s.nucleation_delay_s,
            "first_video_detection_s": first,
            "G_mean_um_per_min": Gs.mean() if len(Gs) else np.nan,
            "G_sd_um_per_min": Gs.std(ddof=1) if len(Gs) > 1 else np.nan,
            "n_crystals": len(Gs),
            "R2_mean": np.mean([r["r2"] for r in res["kept"]]) if res["kept"] else np.nan,
            "N_sites_per_mm2": res["count"].get("density_per_mm2", np.nan),
            "N_counted": res["count"].get("N", np.nan),
            "deltaT_K": (hoffman.undercooling(s.Tm_C, exp.T_C) if s.Tm_C is not None else np.nan),
        })
    table = pd.DataFrame(rows)

    can_hl = all(r["sample"].Tg_C is not None and len(r["Gs"]) for r in results)
    if can_hl and len(results) > 1:
        ref = exp.reference or results[0]["sample"].name
        rel = hoffman.relative_barriers(
            {r["sample"].name: r["Gs"].mean() for r in results},
            {r["sample"].name: r["sample"].Tg_C for r in results},
            reference=ref, T_K=exp.T_C + 273.15, U_star=exp.U_star)
        table["delta_Kg_over_TdT"] = table["sample"].map(rel)
        table["barrier_reference"] = ref
        lowest = min(rel, key=rel.get)
        print(f"[hoffman-lauritzen] lowest apparent growth barrier term: {lowest} "
              f"(relative to {ref}; common V0, T = {exp.T_C:g} °C, U* = {exp.U_star:g} J/mol)")

    table.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_crystal).to_csv(out / "growth_by_crystal.csv", index=False)
    (out / "summary.md").write_text(_markdown(table))
    print(table.round(3).to_string(index=False))

    _comparison_figure(plt, results, out / "radius_vs_time.png")
    _bar_figure(plt, results, out / "growth_rate_bar.png")
    print(f"[done] figures and tables in {out}/")
    return table


def _markdown(t) -> str:
    def fmt(v, nd):
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"

    has_hl = "delta_Kg_over_TdT" in t.columns
    head = ["Sample", "Nucleation delay (s)", "Ġ (µm/min)", "n", "N_sites (per mm²)", "ΔT (K)"]
    if has_hl:
        head.append(f"Δ(Kg/TΔT) vs {t['barrier_reference'].iloc[0]}")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        G = fmt(r["G_mean_um_per_min"], 0)
        if not np.isnan(r["G_sd_um_per_min"]):
            G += f" ± {r['G_sd_um_per_min']:.0f}"
        cells = [str(r["sample"]), fmt(r["nucleation_delay_s"], 0), G, str(r["n_crystals"]),
                 fmt(r["N_sites_per_mm2"], 2), fmt(r["deltaT_K"], 0)]
        if has_hl:
            cells.append(fmt(r["delta_Kg_over_TdT"], 2))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _sample_figure(plt, s, color, recs, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in recs:
        if "g" not in r or r["g"].empty:
            continue
        a = 1.0 if r["kept"] else 0.25
        axs[0].plot(r["g"].t_s, r["g"].r_eq_um, ".", ms=2.5, color=color, alpha=a)
        axs[1].plot(r["g"].t_s, r["g"].area_um2 / 1e3, ".", ms=2.5, color=color, alpha=a)
        if r["kept"]:
            tt = np.linspace(r["w"].t_s.min(), r["w"].t_s.max(), 20)
            axs[0].plot(tt, r["G"] * tt / 60 + r["R0"], "--", color="black", lw=1)
    kept = [r["G"] for r in recs if r["kept"]]
    if kept:
        txt = f"Ġ = {np.mean(kept):.0f}" + (f" ± {np.std(kept, ddof=1):.0f}" if len(kept) > 1 else "")
        axs[0].text(0.02, 0.97, f"{txt} µm/min (n = {len(kept)})", transform=axs[0].transAxes,
                    va="top")
    axs[0].set(xlabel="Time (s)", ylabel="Equivalent radius (µm)")
    axs[1].set(xlabel="Time (s)", ylabel="Area (×10³ µm²)")
    fig.suptitle(f"{s.name}: dashed = linear fits; faded = crystals left out of the mean")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _comparison_figure(plt, results, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for res in results:
        first = True
        G = res["Gs"].mean() if len(res["Gs"]) else np.nan
        for r in res["kept"]:
            lab = (f"{res['sample'].name}  (Ġ = {G:.0f} µm/min)" if first else None)
            ax.plot(r["full"].t_s, r["full"].r_eq_um, "-", color=res["color"], lw=1.5, label=lab)
            tt = np.linspace(r["w"].t_s.min(), r["w"].t_s.max(), 20)
            ax.plot(tt, r["G"] * tt / 60 + r["R0"], "--", color="black", lw=0.9, zorder=5)
            first = False
    ax.plot([], [], "--", color="black", lw=0.9, label="linear fit")
    ax.set(xlabel="Time from start of video (s)", ylabel="Equivalent radius (µm)")
    ax.legend(loc="upper left")
    ax.margins(x=0.02)
    fig.savefig(path)
    plt.close(fig)


def _bar_figure(plt, results, path):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    names = [r["sample"].name for r in results]
    means = [r["Gs"].mean() if len(r["Gs"]) else 0 for r in results]
    sds = [r["Gs"].std(ddof=1) if len(r["Gs"]) > 1 else 0 for r in results]
    ax.bar(names, means, yerr=sds if any(sds) else None, capsize=5,
           color=[r["color"] for r in results], edgecolor="black", linewidth=0.8, width=0.6)
    top = max(m + s for m, s in zip(means, sds)) if means else 1
    for x, m, s, r in zip(names, means, sds, results):
        n = len(r["Gs"])
        label = f"{m:.0f}" + (f"\n(n = {n})" if n > 1 else "")
        ax.text(x, m + s + 0.02 * top, label, ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Growth rate Ġ (µm/min)" + (", mean ± SD" if any(sds) else ""))
    ax.set_ylim(0, top * 1.18)
    fig.savefig(path)
    plt.close(fig)
