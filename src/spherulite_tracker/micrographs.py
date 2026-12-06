"""`spherulite micrographs`: initial melt, partial crystallization and final structure stills,
labeled with the sample, stage, time and a calibrated scale bar, plus a 3-panel figure."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import calibration, frames as fr

STAGES = ["Initial melt", "Partial crystallization", "Final structure"]


def nice_bar(width_um: float) -> float:
    """Largest round scale-bar length that is at most 20 % of the image width."""
    for v in (5000, 2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1):
        if v <= 0.2 * width_um:
            return v
    return 1


def auto_frames(growth_csv: Path, n_frames: int) -> tuple[int, int, int]:
    """melt = 10 frames before the first real detection, partial = median radius at 50 % of its
    final value, final = last frame."""
    import pandas as pd

    g = pd.read_csv(growth_csv)
    live = g[g.r_eq_um > 0]
    if live.empty:
        return 0, n_frames // 2, n_frames - 1
    firsts = []
    for _, f in live.groupby("crystal").frame:
        f = np.sort(f.values)
        gaps = np.diff(np.r_[f, 10**9]) <= 3          # first detection followed by a real track
        firsts.append(int(f[np.argmax(gaps)]))
    first = min(firsts)
    med = live.groupby("frame").r_eq_um.median()
    med = med[med.index >= first]
    target = 0.5 * med.iloc[-20:].median()
    partial = int(med.index[np.argmax(med.values >= target)])
    return max(first - 10, 0), partial, n_frames - 1


def _annotate(ax, img, um_per_px, label, stage, t_min):
    H, W = img.shape[:2]
    ax.imshow(img)
    ax.set_axis_off()
    bar_um = nice_bar(W * um_per_px)
    bar_px = bar_um / um_per_px
    x0, y0 = W * 0.95 - bar_px, H * 0.95
    ax.plot([x0, x0 + bar_px], [y0, y0], color="black", lw=6, solid_capstyle="butt", zorder=2)
    ax.plot([x0, x0 + bar_px], [y0, y0], color="white", lw=4, solid_capstyle="butt", zorder=3)
    ax.text(x0 + bar_px / 2, y0 - H * 0.02, f"{bar_um:g} µm", color="white", ha="center",
            va="bottom", fontsize=10, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=1.5))
    ax.text(W * 0.03, H * 0.04, f"{label}\n{stage}\nt = {t_min:.2f} min", color="white", va="top",
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=3))
    return bar_um


def run(run_dir: Path, label: str, *, frames: tuple[int, int, int] | None = None,
        um_per_px: float | None = None, out: Path | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    run_dir = Path(run_dir)
    files = fr.sorted_frames(fr.frames_dir(run_dir))
    if not files:
        raise SystemExit(f"No frames in {run_dir}. Run `spherulite track` first.")
    cal = calibration.load(run_dir, um_per_px)
    umpp, spf = cal["um_per_px"], cal.get("seconds_per_frame", 1.0)
    if frames is None:
        if not (run_dir / "growth.csv").exists():
            raise SystemExit("No growth.csv to pick frames from; pass --frames melt,partial,final.")
        frames = auto_frames(run_dir / "growth.csv", len(files))
    frames = tuple(min(max(int(f), 0), len(files) - 1) for f in frames)
    out = Path(out or run_dir / "micrographs")
    out.mkdir(parents=True, exist_ok=True)
    tag = "".join(c if c.isalnum() else "_" for c in label).strip("_")

    H, W = np.array(Image.open(files[0])).shape[:2]
    written = []
    fig_p, axs = plt.subplots(1, 3, figsize=(12 * W / max(W, H), 4 * H / max(W, H) + 0.3))
    for i, (fi, stage, ax) in enumerate(zip(frames, STAGES, axs), 1):
        img = np.array(Image.open(files[fi]))
        t = fi * spf / 60
        f1, a1 = plt.subplots(figsize=(W / 150, H / 150), dpi=150)
        bar = _annotate(a1, img, umpp, label, stage, t)
        f1.subplots_adjust(0, 0, 1, 1)
        p = out / f"{tag}_{i}_{stage.split()[0].lower()}.png"
        f1.savefig(p, dpi=300)
        plt.close(f1)
        written.append(p)
        _annotate(ax, img, umpp, label, stage, t)
    fig_p.tight_layout()
    panel = out / f"{tag}_panel.png"
    fig_p.savefig(panel, dpi=300)
    plt.close(fig_p)
    written.append(panel)
    print(f"{label}: frames {frames} -> t = {[round(f * spf / 60, 2) for f in frames]} min, "
          f"scale bar {bar:g} µm -> {out}/")
    return written
