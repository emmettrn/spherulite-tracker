"""`spherulite track`: video -> frames -> (rectify) -> SAM 2 masks -> growth.csv + overlay.mp4."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import calibration, frames as fr
from .measure import clean_mask, measure

HF_NAMES = {"tiny": "tiny", "small": "small", "base_plus": "base-plus", "large": "large"}
CFG_NAMES = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}


# --------------------------------------------------------------------------- #
# SAM 2
# --------------------------------------------------------------------------- #
def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    print("[sam2] no GPU found: running on CPU. This works but is slow "
          "(minutes per frame for the large model); try --model tiny.")
    return "cpu"


def load_predictor(model: str, device: str, checkpoint: str | None = None,
                   config: str | None = None):
    """Build a SAM 2.1 video predictor.

    With --sam2-checkpoint (or a checkpoint at ~/sam2/checkpoints) the local file is used;
    otherwise the weights are downloaded from Hugging Face (facebook/sam2.1-hiera-<model>).
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("PyTorch is not installed. See README > Install > GPU tracking.")
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError:
        raise SystemExit(
            "SAM 2 is not installed. Install it with\n"
            "  SAM2_BUILD_CUDA=0 pip install 'git+https://github.com/facebookresearch/sam2.git'\n"
            "(see README > Install).")

    if checkpoint is None:
        default = Path.home() / "sam2" / "checkpoints" / f"sam2.1_hiera_{model}.pt"
        if default.exists():
            checkpoint = str(default)
    if checkpoint:
        cfg = config or f"configs/sam2.1/sam2.1_hiera_{CFG_NAMES[model]}.yaml"
        print(f"[sam2] loading {checkpoint} on {device}")
        return build_sam2_video_predictor(cfg, checkpoint, device=device)

    from sam2.sam2_video_predictor import SAM2VideoPredictor

    hf_id = f"facebook/sam2.1-hiera-{HF_NAMES[model]}"
    print(f"[sam2] loading {hf_id} from Hugging Face on {device}")
    return SAM2VideoPredictor.from_pretrained(hf_id, device=device)


def run_sam2(frames_dir: Path, prompts: dict, prompt_frame: int, model: str, device: str,
             checkpoint: str | None, config: str | None) -> dict[int, dict[int, np.ndarray]]:
    """Propagate the clicked prompts backward then forward through all frames."""
    import contextlib

    import torch

    device = pick_device(device)
    predictor = load_predictor(model, device, checkpoint, config)
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
           else contextlib.nullcontext())
    masks: dict[int, dict[int, np.ndarray]] = {}
    with torch.inference_mode(), amp:
        state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
        for oid, d in prompts.items():
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=prompt_frame, obj_id=int(oid),
                points=np.array(d["points"], dtype=np.float32),
                labels=np.array(d["labels"], dtype=np.int32))
        for reverse in (True, False):
            for fi, oids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=prompt_frame, reverse=reverse):
                masks[fi] = {int(oid): (logits[i] > 0).squeeze().cpu().numpy()
                             for i, oid in enumerate(oids)}
    return masks


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def run(video: Path, run_dir: Path, *, um_per_px: float | None = None, fps: float = 1.0,
        time_scale: float = 1.0, max_side: int = 1024, rectify: bool = False,
        ref_frame: int = -1, aspect: float | None = None, smooth: int = 7, clahe: bool = False,
        prompt_frame: int = -1, reuse_prompts: bool = False, model: str = "large",
        device: str = "auto", checkpoint: str | None = None, config: str | None = None) -> Path:
    from PIL import Image

    from .clicking import click_points, collect_crystal_prompts

    video, run_dir = Path(video), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    eff_fps = fps if fps else fr.native_fps(video)

    # ---------------- frames + calibration ----------------
    if rectify:
        from . import rectify as rc

        raw_dir, frames_dir = run_dir / "raw", run_dir / "frames"
        fr.extract_frames(video, raw_dir, fps, 0)            # full resolution for warping
        raw = fr.sorted_frames(raw_dir)
        rj = run_dir / "rectify.json"
        if reuse_prompts and rj.exists():
            r = json.loads(rj.read_text())
            ref_idx, quad, bar, bar_um = (r["ref_frame"], np.float32(r["quad"]),
                                          np.float32(r["bar"]), r["bar_um"])
        else:
            ref_idx = ref_frame if ref_frame >= 0 else len(raw) // 2
            img = np.array(Image.open(raw[ref_idx]))
            print(f"[rectify] click the 4 corners of the microscope image (frame {ref_idx})")
            quad = rc.order_corners(click_points(
                img, 4, "Click the 4 corners of the MICROSCOPE IMAGE (leave out software menus)"))
            print("[rectify] click both ends of the scale bar")
            bar = click_points(img, 2, "Click BOTH ENDS of the scale bar")
            bar_um = float(input("Scale bar length in µm (number only): "))
            rj.write_text(json.dumps(dict(ref_frame=ref_idx, quad=quad.tolist(),
                                          bar=bar.tolist(), bar_um=bar_um), indent=2))
        size = rc.rectified_size(quad, max_side, aspect)
        if not any(frames_dir.glob("*.jpg")):
            corners, ok = rc.track_corners(raw, ref_idx, quad)
            print(f"[rectify] monitor tracked in {ok.mean():.0%} of frames")
            corners = rc.smooth_corners(corners, smooth)
            np.save(run_dir / "corners.npy", corners)
            rc.warp_frames(raw, frames_dir, corners, size, clahe)
        else:
            print(f"[rectify] using existing frames in {frames_dir} (delete it to redo)")
            corners = np.load(run_dir / "corners.npy")
        cal_umpp = um_per_px or rc.scale_from_bar(bar, bar_um, corners[ref_idx], size)
        source = "command line" if um_per_px else f"scale bar ({bar_um:g} µm)"
    else:
        if um_per_px is None:
            raise SystemExit("Give --um-per-px, or use --rectify to calibrate from the scale bar.")
        frames_dir = run_dir / "frames"
        fr.extract_frames(video, frames_dir, fps, max_side)
        frame_long = max(Image.open(fr.sorted_frames(frames_dir)[0]).size)
        cal_umpp = um_per_px * fr.long_side(video) / frame_long   # follow any downscaling
        source = "command line (scaled to extracted frames)"

    files = fr.sorted_frames(frames_dir)
    W, H = Image.open(files[0]).size
    calibration.save(run_dir, cal_umpp, source, (W, H), eff_fps, time_scale)
    dt = time_scale / eff_fps
    print(f"[info] {len(files)} frames, {dt:.3g} s per frame, {cal_umpp:.4f} µm/px ({source})")

    # ---------------- prompts ----------------
    pf = prompt_frame if prompt_frame >= 0 else len(files) - 1
    pj = run_dir / "prompts.json"
    if reuse_prompts and pj.exists():
        saved = json.loads(pj.read_text())
        pf, prompts = saved["frame"], {int(k): v for k, v in saved["objects"].items()}
    else:
        prompts = collect_crystal_prompts(np.array(Image.open(files[pf])))
        pj.write_text(json.dumps({"frame": pf, "objects": prompts}, indent=2))
    if not prompts:
        raise SystemExit("No crystals were clicked.")
    print(f"[info] tracking {len(prompts)} crystal(s) from frame {pf}")

    # ---------------- SAM 2 + measure ----------------
    masks = run_sam2(frames_dir, prompts, pf, model, device, checkpoint, config)
    import pandas as pd

    rows = []
    for fi in sorted(masks):
        for oid, m in masks[fi].items():
            m = clean_mask(m)
            masks[fi][oid] = m
            rows.append(dict(frame=fi, t_s=fi * dt, t_min=fi * dt / 60, crystal=oid,
                             **measure(m, cal_umpp)))
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "growth.csv", index=False)
    write_overlay(files, masks, run_dir / "overlay.mp4", dt)
    print(f"[done] {run_dir/'growth.csv'} and {run_dir/'overlay.mp4'} "
          "(watch the overlay: the outline should hug each crystal)")
    return run_dir / "growth.csv"


def write_overlay(files: list[Path], masks: dict, out: Path, dt: float, fps_out: int = 15) -> None:
    import cv2
    import matplotlib

    h, w = cv2.imread(str(files[0])).shape[:2]
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
    palette = (np.array(matplotlib.colormaps["tab10"].colors) * 255).astype(int)[:, ::-1]
    for fi, fp in enumerate(files):
        img = cv2.imread(str(fp))
        for oid, m in masks.get(fi, {}).items():
            c = tuple(int(v) for v in palette[(oid - 1) % 10])
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, c, 2)
        cv2.putText(img, f"t = {fi * dt / 60:.2f} min", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
