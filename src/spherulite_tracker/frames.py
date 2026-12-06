"""Frame extraction with ffmpeg and small helpers for run folders."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise SystemExit(
            f"'{tool}' was not found on PATH. Install ffmpeg (it provides ffmpeg and ffprobe), "
            "e.g. `sudo apt install ffmpeg` on Ubuntu/WSL or `brew install ffmpeg` on macOS."
        )
    return path


def extract_frames(video: Path, out_dir: Path, fps: float, max_side: int = 0) -> int:
    """Write numbered JPEG frames (00000.jpg, 00001.jpg, ...) as SAM 2 expects.

    fps      frames per second of video to keep (0 = every frame)
    max_side downscale so the long side is at most this many pixels (0 = keep)
    Returns the number of frames in out_dir. Skips extraction if frames already exist.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.jpg"))
    if existing:
        print(f"[frames] {len(existing)} frames already in {out_dir}, skipping ffmpeg")
        return len(existing)
    if not Path(video).exists():
        raise SystemExit(f"Video not found: {video}")
    vf = [f"fps={fps}"] if fps else []
    if max_side:
        vf.append(
            f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
        )
    cmd = [_require("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", str(video)]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-q:v", "2", "-start_number", "0", str(out_dir / "%05d.jpg")]
    print("[frames] extracting with ffmpeg ...")
    subprocess.run(cmd, check=True)
    return len(list(out_dir.glob("*.jpg")))


def probe(video: Path, entries: str) -> str:
    out = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
         f"stream={entries}", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def native_fps(video: Path) -> float:
    num, den = probe(video, "r_frame_rate").split("/")
    return float(num) / float(den)


def long_side(video: Path) -> int:
    """Long side of the coded video in pixels (rotation-safe for phone videos)."""
    return max(int(v) for v in probe(video, "width,height").split(",")[:2])


def sorted_frames(d: Path) -> list[Path]:
    return sorted(Path(d).glob("*.jpg"), key=lambda p: int(p.stem))


def frames_dir(run: Path) -> Path:
    """Folder holding the frames SAM 2 saw. Older runs used 'rect' for rectified frames."""
    run = Path(run)
    if (run / "frames").exists() and any((run / "frames").glob("*.jpg")):
        return run / "frames"
    if (run / "rect").exists():
        return run / "rect"
    return run / "frames"
