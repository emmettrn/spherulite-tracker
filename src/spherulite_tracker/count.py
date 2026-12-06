"""`spherulite count`: click nucleation centers on one frame -> apparent nucleation site density."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import calibration, frames as fr


def counted(df, width: int, height: int, rule: str = "half") -> tuple[float, str]:
    """Number of spherulites to use for the density, given an edge rule.

    half  each crystal cut by the image edge counts 0.5
    tl    unbiased counting frame: an edge crystal counts 1 if its nearest edge is the top or
          left edge, 0 if it is the bottom or right edge
    """
    full = int((df.edge == 0).sum())
    edge = df[df.edge == 1]
    if rule == "half":
        return full + 0.5 * len(edge), "edge crystals counted as 0.5"
    if rule == "tl":
        if len(edge) == 0:
            return float(full), "edge crystals counted only on the top and left edges"
        d = np.c_[edge.x, edge.y, width - edge.x, height - edge.y]   # left, top, right, bottom
        keep = np.isin(d.argmin(1), [0, 1])
        return float(full + keep.sum()), "edge crystals counted only on the top and left edges"
    raise ValueError(f"unknown edge rule {rule!r}")


def run(run_dir: Path, *, frame: int = -1, um_per_px: float | None = None, edge_rule: str = "half",
        reuse: bool = False, to_prompts: bool = False, label: str | None = None) -> dict:
    import pandas as pd
    from PIL import Image

    run_dir = Path(run_dir)
    files = fr.sorted_frames(fr.frames_dir(run_dir))
    if not files:
        raise SystemExit(f"No frames in {run_dir}. Run `spherulite track` first.")
    csv, meta = run_dir / "crystal_count.csv", run_dir / "crystal_count_meta.json"

    if reuse and csv.exists():
        df = pd.read_csv(csv)
        fi = json.loads(meta.read_text())["frame"]
    else:
        from .clicking import click_centers

        fi = frame if frame >= 0 else len(files) - 1
        pts = click_centers(np.array(Image.open(files[fi])),
                            f"{label or run_dir.name}, frame {fi}: click every spherulite CENTER")
        if not pts:
            raise SystemExit("No points clicked.")
        df = pd.DataFrame(pts, columns=["x", "y", "edge", "uncertain"])
        df.insert(0, "id", range(1, len(df) + 1))
        df.to_csv(csv, index=False)
        meta.write_text(json.dumps({"frame": fi}))

    img = np.array(Image.open(files[fi]))
    H, W = img.shape[:2]
    umpp = calibration.load(run_dir, um_per_px)["um_per_px"]
    N, rule_txt = counted(df, W, H, edge_rule)
    area_mm2 = W * H * (umpp / 1000) ** 2
    result = dict(frame=int(fi), n_full=int((df.edge == 0).sum()), n_edge=int(df.edge.sum()),
                  n_uncertain=int(df.uncertain.sum()), edge_rule=edge_rule, N=float(N),
                  um_per_px=umpp, image_width_um=W * umpp, image_height_um=H * umpp,
                  area_mm2=area_mm2, density_per_mm2=N / area_mm2)
    (run_dir / "crystal_count.json").write_text(json.dumps(result, indent=2))

    print(f"{label or run_dir.name}: frame {fi}, {result['n_full']} full + {result['n_edge']} edge "
          f"({rule_txt}) -> N = {N:g}")
    print(f"  image {W*umpp:.0f} x {H*umpp:.0f} µm = {area_mm2:.3f} mm²  ->  "
          f"N_sites = {N/area_mm2:.2f} per mm²")
    _figure(img, df, run_dir / "crystal_count.png",
            f"{label or run_dir.name}: N = {N:g} ({result['n_full']} full, {result['n_edge']} edge), "
            f"{N/area_mm2:.2f} per mm²")

    if to_prompts:
        pj = run_dir / "prompts.json"
        if pj.exists():
            shutil.copy(pj, run_dir / "prompts_backup.json")
        objs = {int(r.id): {"points": [[float(r.x), float(r.y)]], "labels": [1]}
                for r in df.itertuples()}
        pj.write_text(json.dumps({"frame": int(fi), "objects": objs}, indent=2))
        print(f"[prompts] {len(objs)} crystals written to {pj} (previous file kept as "
              "prompts_backup.json). Track them all with `spherulite track ... --reuse-prompts`.")
    return result


def _figure(img, df, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    H, W = img.shape[:2]
    fig, ax = plt.subplots(figsize=(6, 6 * H / W + 0.4))
    ax.imshow(img)
    for r in df.itertuples():
        c = "orange" if r.edge else "lime"
        ax.scatter(r.x, r.y, s=40, c=c, edgecolors="black", linewidths=0.8,
                   marker="X" if r.uncertain else "o")
        ax.annotate(str(int(r.id)), (r.x, r.y), color=c, fontsize=7, fontweight="bold",
                    xytext=(4, -4), textcoords="offset points")
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
