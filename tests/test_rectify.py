"""Rectification on a synthetic hand-held video of a monitor (no GUI, no GPU)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from spherulite_tracker import rectify as rc  # noqa: E402


@pytest.fixture()
def shaky_video(tmp_path):
    rng = np.random.default_rng(0)
    W, H = 500, 280                                      # monitor in its own coordinates
    mon = np.full((H, W, 3), 60, np.uint8)
    mon[15:265, 15:415] = cv2.GaussianBlur(rng.integers(0, 255, (250, 400, 3), dtype=np.uint8), (0, 0), 2)
    cv2.rectangle(mon, (425, 20), (490, 260), (220, 220, 220), -1)      # software menu
    for y in range(40, 250, 25):
        cv2.putText(mon, "Btn", (432, y), 0, 0.5, (40, 40, 40), 1)
    cv2.line(mon, (350, 250), (400, 250), (255, 255, 255), 3)          # 50-px scale bar
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    image_q = np.float32([[15, 15], [415, 15], [415, 265], [15, 265]])  # microscope image area
    files, Ms = [], []
    for i in range(12):
        dst = np.float32([[150, 120], [760, 150], [750, 480], [160, 450]])
        dst += rng.normal(0, 5, (4, 2)).astype(np.float32) + np.float32([i, 0])
        M = cv2.getPerspectiveTransform(src, dst)
        bg = cv2.GaussianBlur(rng.integers(0, 255, (600, 960, 3), dtype=np.uint8), (0, 0), 6)
        frame = cv2.warpPerspective(mon, M, (960, 600), dst=bg, borderMode=cv2.BORDER_TRANSPARENT)
        p = tmp_path / f"{i:05d}.jpg"
        cv2.imwrite(str(p), frame)
        files.append(p); Ms.append(M)
    return files, Ms, image_q


def _project(M, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), M).reshape(-1, 2)


def test_order_corners_any_click_order():
    q = np.float32([[10, 0], [0, 0], [10, 5], [0, 5]])
    assert rc.order_corners(q).tolist() == [[0, 0], [10, 0], [10, 5], [0, 5]]


def test_tracking_and_scale(shaky_video, tmp_path):
    files, Ms, image_q = shaky_video
    ref = 6
    quad = rc.order_corners(_project(Ms[ref], image_q))
    corners, ok = rc.track_corners(files, ref, quad, verbose=False)
    assert ok.mean() > 0.9
    err = max(np.abs(corners[i] - _project(Ms[i], image_q)).max() for i in range(len(files)))
    assert err < 2.0                                     # pixels

    size = rc.rectified_size(quad, 400)
    bar = _project(Ms[ref], [[350, 250], [400, 250]])
    umpp = rc.scale_from_bar(bar, 100.0, corners[ref], size)   # bar = 100 µm = 50 monitor px
    # image area is 400 monitor px wide = 800 µm, rendered `size[0]` px wide
    assert umpp == pytest.approx(800 / size[0], rel=0.03)

    rc.warp_frames(files, tmp_path / "frames", rc.smooth_corners(corners, 5), size)
    assert len(list((tmp_path / "frames").glob("*.jpg"))) == len(files)
