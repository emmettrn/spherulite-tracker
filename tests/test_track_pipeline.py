"""End-to-end `track` pipeline with SAM 2 replaced by a fake that returns growing circles.

Covers ffmpeg extraction, calibration, saved prompts, mask cleanup, measurement, growth.csv and
the overlay video, then `fit`, `count --reuse` and `micrographs` on the result. Needs ffmpeg.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

from spherulite_tracker import count, fit, micrographs, track  # noqa: E402

N_FRAMES, W, H = 40, 320, 240
G_PX_PER_FRAME = 2.0      # radius growth in video pixels per frame
UM_PER_PX = 1.5


@pytest.fixture()
def video(tmp_path):
    p = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 1, (W, H))
    for i in range(N_FRAMES):
        img = np.full((H, W, 3), 200, np.uint8)
        r = max(0, int(G_PX_PER_FRAME * (i - 5)))
        if r:
            cv2.circle(img, (160, 120), min(r, 70), (60, 60, 60), -1)
        vw.write(img)
    vw.release()
    return p


def fake_sam2(frames_dir, prompts, prompt_frame, model, device, checkpoint, config):
    """Masks of one circle growing 2 px per frame from frame 5, stopping at 70 px."""
    yy, xx = np.mgrid[:H, :W]
    out = {}
    for fi in range(N_FRAMES):
        r = min(max(0.0, G_PX_PER_FRAME * (fi - 5)), 70)
        out[fi] = {1: (xx - 160) ** 2 + (yy - 120) ** 2 <= r * r}
    return out


def test_track_fit_count_micrographs(video, tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "prompts.json").write_text(json.dumps(
        {"frame": N_FRAMES - 1, "objects": {"1": {"points": [[160, 120]], "labels": [1]}}}))
    monkeypatch.setattr(track, "run_sam2", fake_sam2)

    track.run(video, run, um_per_px=UM_PER_PX, fps=1, time_scale=1, max_side=0,
              reuse_prompts=True)
    df = pd.read_csv(run / "growth.csv")
    assert len(df) == N_FRAMES
    assert (run / "overlay.mp4").stat().st_size > 0
    cal = json.loads((run / "calibration.json").read_text())
    assert cal["um_per_px"] == pytest.approx(UM_PER_PX)

    recs = fit.analyse_run(run / "growth.csv")
    G_expected = G_PX_PER_FRAME * UM_PER_PX * 60          # µm per minute at 1 frame/s
    assert recs[0]["G"] == pytest.approx(G_expected, rel=0.05)

    pd.DataFrame(dict(id=[1], x=[160.0], y=[120.0], edge=[0], uncertain=[0])).to_csv(
        run / "crystal_count.csv", index=False)
    (run / "crystal_count_meta.json").write_text(json.dumps({"frame": N_FRAMES - 1}))
    res = count.run(run, reuse=True)
    area_mm2 = W * H * (UM_PER_PX / 1000) ** 2
    assert res["density_per_mm2"] == pytest.approx(1 / area_mm2)

    files = micrographs.run(run, "Test sample")
    assert len(files) == 4 and all(f.exists() for f in files)
