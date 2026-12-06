"""Mask cleanup and per-frame measurements."""
from __future__ import annotations

import numpy as np


def clean_mask(m: np.ndarray) -> np.ndarray:
    """Keep the largest connected component and fill holes."""
    from scipy import ndimage as ndi

    m = np.asarray(m, bool)
    if not m.any():
        return m
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (np.argmax(sizes) + 1)
    return ndi.binary_fill_holes(m)


def measure(m: np.ndarray, um_per_px: float) -> dict:
    """Area and equivalent radius r = sqrt(A / pi) of one mask."""
    area_px = int(m.sum())
    if area_px == 0:
        return dict(area_px=0, area_um2=0.0, r_eq_um=0.0, cx_px=np.nan, cy_px=np.nan)
    ys, xs = np.nonzero(m)
    area_um2 = area_px * um_per_px ** 2
    return dict(area_px=area_px, area_um2=area_um2, r_eq_um=float(np.sqrt(area_um2 / np.pi)),
                cx_px=float(xs.mean()), cy_px=float(ys.mean()))
