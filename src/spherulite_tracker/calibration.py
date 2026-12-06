"""Spatial and time calibration stored with each run (calibration.json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FILE = "calibration.json"


def save(run: Path, um_per_px: float, source: str, frame_size: tuple[int, int],
         fps: float, time_scale: float) -> None:
    data = dict(um_per_px=float(um_per_px), source=source, frame_size=list(map(int, frame_size)),
                fps=float(fps), time_scale=float(time_scale),
                seconds_per_frame=float(time_scale / fps))
    (Path(run) / FILE).write_text(json.dumps(data, indent=2))


def load(run: Path, override_um_per_px: float | None = None) -> dict:
    """Return the run's calibration.

    Order: explicit override > calibration.json > legacy rectify.json + corners.npy
    (runs made by the original single-file script).
    """
    run = Path(run)
    if (run / FILE).exists():
        cal = json.loads((run / FILE).read_text())
    elif (run / "rectify.json").exists() and (run / "corners.npy").exists():
        cal = _legacy(run)
    else:
        cal = {}
    if override_um_per_px:
        cal["um_per_px"] = float(override_um_per_px)
        cal["source"] = "command line"
    if "um_per_px" not in cal:
        raise SystemExit(
            f"No calibration found in {run}. Run `spherulite track` first, or pass --um-per-px."
        )
    cal.setdefault("seconds_per_frame", 1.0)
    return cal


def _legacy(run: Path) -> dict:
    import cv2
    from PIL import Image

    from .frames import frames_dir, sorted_frames

    r = json.loads((run / "rectify.json").read_text())
    frames = sorted_frames(frames_dir(run))
    W, H = Image.open(frames[0]).size
    corners = np.load(run / "corners.npy")[r["ref_frame"]].astype(np.float32)
    M = cv2.getPerspectiveTransform(
        corners, np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    b = cv2.perspectiveTransform(np.float32(r["bar"]).reshape(-1, 1, 2), M).reshape(2, 2)
    return dict(um_per_px=r["bar_um"] / float(np.linalg.norm(b[1] - b[0])),
                source="scale bar (legacy run)", frame_size=[W, H], seconds_per_frame=1.0)
