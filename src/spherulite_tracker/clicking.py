"""Interactive click windows (matplotlib). Each needs a GUI backend (WSLg, X11, macOS, Windows).

Common controls
  left click   add a point          right click  negative point / edge crystal (where used)
  u            undo last point      enter or q   done
  Zoom with the magnifier tool, then click the magnifier again to turn it off:
  clicks are ignored while a toolbar tool is active.
"""
from __future__ import annotations

import sys

import numpy as np


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt

    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        raise SystemExit(
            "These steps open a click window, but matplotlib has no GUI backend here "
            f"(backend: {matplotlib.get_backend()}). On WSL use Windows 11 (WSLg) and "
            "`sudo apt install python3-tk`; on a server, run this step on your own computer, "
            "or reuse saved clicks with --reuse-prompts."
        )
    return plt


def _toolbar_busy(fig) -> bool:
    tb = getattr(fig.canvas.manager, "toolbar", None)
    return tb is not None and bool(str(getattr(tb, "mode", "")))


def click_points(img: np.ndarray, n: int, title: str) -> np.ndarray:
    """Collect exactly n left-click points; zoom is kept between clicks."""
    plt = _plt()
    pts: list[list[float]] = []
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.imshow(img)

    def draw():
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.imshow(img)
        if pts:
            p = np.array(pts)
            ax.plot(p[:, 0], p[:, 1], "r+", ms=18, mew=2)
            for i, (x, y) in enumerate(pts):
                ax.annotate(str(i + 1), (x, y), color="yellow", fontsize=11,
                            xytext=(6, 6), textcoords="offset points")
        ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_title(f"{title}   ({len(pts)}/{n})   u = undo, enter = done")
        fig.canvas.draw_idle()

    def on_click(ev):
        if _toolbar_busy(fig) or ev.inaxes != ax or ev.button != 1 or len(pts) >= n:
            return
        pts.append([float(ev.xdata), float(ev.ydata)])
        draw()

    def on_key(ev):
        if ev.key == "u" and pts:
            pts.pop(); draw()
        elif ev.key in ("enter", "q"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()
    if len(pts) != n:
        sys.exit(f"Needed {n} points, got {len(pts)}.")
    return np.array(pts, dtype=np.float32)


def collect_crystal_prompts(img: np.ndarray) -> dict[int, dict]:
    """SAM 2 prompts: per crystal, positive (left) and negative (right) points; n = next crystal."""
    plt = _plt()
    objs = {1: {"points": [], "labels": []}}
    state = {"cur": 1}
    colors = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(img)

    def redraw():
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.imshow(img)
        for oid, d in objs.items():
            c = colors[(oid - 1) % 10]
            for (x, y), lab in zip(d["points"], d["labels"]):
                ax.scatter(x, y, s=120, c=[c], marker="o" if lab else "x",
                           edgecolors="white", linewidths=1.5)
                if lab:
                    ax.annotate(str(oid), (x, y), color="white", fontsize=9,
                                xytext=(6, 6), textcoords="offset points")
        ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_title(f"Crystal #{state['cur']}  |  left = this crystal, right = not this, "
                     "n = next crystal, u = undo, enter = done")
        fig.canvas.draw_idle()

    def on_click(ev):
        if _toolbar_busy(fig) or ev.inaxes != ax or ev.button not in (1, 3):
            return
        d = objs[state["cur"]]
        d["points"].append([float(ev.xdata), float(ev.ydata)])
        d["labels"].append(1 if ev.button == 1 else 0)
        redraw()

    def on_key(ev):
        if ev.key == "n":
            state["cur"] += 1
            objs.setdefault(state["cur"], {"points": [], "labels": []})
            redraw()
        elif ev.key == "u":
            d = objs[state["cur"]]
            if d["points"]:
                d["points"].pop(); d["labels"].pop()
            redraw()
        elif ev.key in ("enter", "q"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()
    return {k: v for k, v in objs.items() if any(v["labels"])}


def click_centers(img: np.ndarray, title: str) -> list[list[float]]:
    """Nucleation centers: left = fully inside image, right = cut by edge, f = flag uncertain."""
    plt = _plt()
    pts: list[list[float]] = []  # x, y, edge(0/1), uncertain(0/1)
    fig, ax = plt.subplots(figsize=(10, 11))
    ax.imshow(img)

    def draw():
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.imshow(img)
        for i, (x, y, e, u) in enumerate(pts, 1):
            c = "orange" if e else "lime"
            ax.scatter(x, y, s=90, c=c, edgecolors="black", linewidths=1, marker="X" if u else "o")
            ax.annotate(str(i), (x, y), color=c, fontsize=10, fontweight="bold",
                        xytext=(6, -6), textcoords="offset points")
        ax.set_xlim(xl); ax.set_ylim(yl)
        nf = sum(1 for p in pts if not p[2])
        ax.set_title(f"{title}\nfull: {nf}   edge: {len(pts) - nf}   |  left = full, right = cut by "
                     "edge, f = flag uncertain, u = undo, enter = done")
        fig.canvas.draw_idle()

    def on_click(ev):
        if _toolbar_busy(fig) or ev.inaxes != ax or ev.button not in (1, 3):
            return
        pts.append([float(ev.xdata), float(ev.ydata), int(ev.button == 3), 0])
        draw()

    def on_key(ev):
        if ev.key == "u" and pts:
            pts.pop(); draw()
        elif ev.key == "f" and pts:
            pts[-1][3] = 1 - pts[-1][3]; draw()
        elif ev.key in ("enter", "q"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()
    return pts
