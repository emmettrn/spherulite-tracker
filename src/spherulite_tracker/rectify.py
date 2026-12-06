"""Rectify a hand-held video of a microscope monitor into a flat, stable, cropped image.

The microscope image on the monitor is a plane, so each frame is related to a reference
frame by a homography. SIFT features on the monitor plane (image, bezel and software UI)
are matched to the reference frame, the homography is fitted with RANSAC, the four
clicked corners are projected into every frame, smoothed over time to damp hand shake,
and each frame is warped to a straight-on rectangle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def order_corners(q) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left, whatever the click order."""
    q = np.asarray(q, dtype=np.float32)
    s, d = q.sum(1), np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]],
                    dtype=np.float32)


def rectified_size(quad: np.ndarray, out_long: int, aspect: float | None = None) -> tuple[int, int]:
    """Output (width, height) with the long side = out_long; aspect = width/height override."""
    tl, tr, br, bl = quad
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    if aspect:
        h = w / aspect
    s = out_long / max(w, h)
    return int(round(w * s)) // 2 * 2, int(round(h * s)) // 2 * 2


def track_corners(frames: list[Path], ref_idx: int, quad: np.ndarray,
                  mask_scale: float = 1.4, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Project the reference quad into every frame. Returns (corners[n,4,2], tracked_ok[n])."""
    import cv2

    ref = cv2.cvtColor(cv2.imread(str(frames[ref_idx])), cv2.COLOR_BGR2GRAY)
    c = quad.mean(0)
    mask = np.zeros(ref.shape, np.uint8)
    cv2.fillConvexPoly(mask, ((quad - c) * mask_scale + c).astype(np.int32), 255)

    sift = cv2.SIFT_create(nfeatures=5000)
    kr, dr = sift.detectAndCompute(ref, mask)
    if dr is None or len(kr) < 15:
        raise SystemExit("Too few features on the monitor in the reference frame; "
                         "pick a sharper --ref-frame.")
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))

    n = len(frames)
    corners = np.zeros((n, 4, 2), np.float32)
    ok = np.zeros(n, bool)
    H_prev = np.eye(3)
    for i, f in enumerate(frames):
        g = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)
        kf, df = sift.detectAndCompute(g, None)
        H = None
        if df is not None and len(kf) > 20:
            good = [p[0] for p in matcher.knnMatch(dr, df, k=2)
                    if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
            if len(good) >= 15:
                src = np.float32([kr[m.queryIdx].pt for m in good])
                dst = np.float32([kf[m.trainIdx].pt for m in good])
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if H is None or inl.sum() < 12:
                    H = None
        if H is None:
            H = H_prev          # keep the last good homography for this frame
        else:
            ok[i] = True
        H_prev = H
        corners[i] = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), H).reshape(4, 2)
        if verbose and i % 25 == 0:
            print(f"[rectify] tracked {i}/{n}")
    return corners, ok


def smooth_corners(corners: np.ndarray, window: int) -> np.ndarray:
    """Median then Gaussian filter along time to remove jitter and single bad frames."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    if window <= 1:
        return corners
    c = median_filter(corners, size=(window, 1, 1), mode="nearest")
    return gaussian_filter1d(c, sigma=window / 4, axis=0, mode="nearest")


def _target(size: tuple[int, int]) -> np.ndarray:
    W, H = size
    return np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])


def warp_frames(frames: list[Path], out_dir: Path, corners: np.ndarray, size: tuple[int, int],
                clahe: bool = False) -> None:
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
    for i, f in enumerate(frames):
        M = cv2.getPerspectiveTransform(corners[i].astype(np.float32), _target(size))
        img = cv2.warpPerspective(cv2.imread(str(f)), M, size, flags=cv2.INTER_CUBIC)
        if cl is not None:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[..., 0] = cl.apply(lab[..., 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        cv2.imwrite(str(out_dir / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def scale_from_bar(bar: np.ndarray, bar_um: float, corners_ref: np.ndarray,
                   size: tuple[int, int]) -> float:
    """µm per rectified pixel from the two scale-bar endpoints clicked on the raw reference frame."""
    import cv2

    M = cv2.getPerspectiveTransform(corners_ref.astype(np.float32), _target(size))
    b = cv2.perspectiveTransform(np.float32(bar).reshape(-1, 1, 2), M).reshape(2, 2)
    length_px = float(np.linalg.norm(b[1] - b[0]))
    if length_px <= 0:
        raise SystemExit("The two scale-bar points are identical; click both ends of the bar.")
    return bar_um / length_px
