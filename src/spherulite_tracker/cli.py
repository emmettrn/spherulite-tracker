"""Command-line interface: `spherulite <command>`.

Every per-sample command can be driven either by a config file
    spherulite track --config samples.yaml --sample "PEG 4k" --rectify
or by explicit paths
    spherulite track video.mov --out results/peg-4k --um-per-px 0.65
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _sample_args(p: argparse.ArgumentParser, positional: str, help_: str) -> None:
    p.add_argument(positional, nargs="?", type=Path, help=help_)
    p.add_argument("-c", "--config", type=Path, help="experiment config (samples.yaml)")
    p.add_argument("-s", "--sample", help="sample name from the config")


def _resolve(args, positional: str):
    """Return (experiment or None, sample or None)."""
    from . import config

    if args.config:
        exp = config.load(args.config)
        if not args.sample:
            raise SystemExit("--config needs --sample NAME "
                             f"(one of: {', '.join(s.name for s in exp.samples)})")
        return exp, exp.sample(args.sample)
    if getattr(args, positional) is None:
        raise SystemExit(f"Give a {positional}, or --config and --sample.")
    return None, None


def _triple(s: str | None):
    if not s:
        return None
    parts = [int(v) for v in s.split(",")]
    if len(parts) != 3:
        raise SystemExit("--frames needs three frame numbers: melt,partial,final")
    return tuple(parts)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="spherulite",
        description="Measure spherulite growth and nucleation from microscope video with SAM 2.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="write an example samples.yaml")
    p.add_argument("path", nargs="?", type=Path, default=Path("samples.yaml"))

    p = sub.add_parser("track", help="video -> frames -> SAM 2 masks -> growth.csv")
    _sample_args(p, "video", "video file (.mov/.mp4/...)")
    p.add_argument("-o", "--out", type=Path, help="run folder (default: next to the video)")
    p.add_argument("--um-per-px", type=float, help="µm per pixel of the original video "
                   "(not needed with --rectify, which uses the scale bar)")
    p.add_argument("--fps", type=float, help="frames per second of video to extract (default 1; 0 = all)")
    p.add_argument("--time-scale", type=float, help="real seconds per video second (default 1)")
    p.add_argument("--max-side", type=int, default=1024, help="long side of frames SAM 2 sees")
    g = p.add_argument_group("phone video of a monitor")
    g.add_argument("--rectify", action="store_true",
                   help="track the monitor through hand shake and flatten each frame")
    g.add_argument("--ref-frame", type=int, default=-1, help="frame for the corner clicks (-1 = middle)")
    g.add_argument("--aspect", type=float, help="force width/height of the microscope image")
    g.add_argument("--smooth", type=int, default=7, help="frames of shake smoothing (odd)")
    g.add_argument("--clahe", action="store_true", help="local contrast boost for glare or dim video")
    g = p.add_argument_group("SAM 2")
    g.add_argument("--prompt-frame", type=int, default=-1, help="frame to click crystals on (-1 = last)")
    g.add_argument("--reuse-prompts", action="store_true", help="reuse saved clicks")
    g.add_argument("--model", default="large", choices=["tiny", "small", "base_plus", "large"])
    g.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    g.add_argument("--sam2-checkpoint", help="local .pt file (default: ~/sam2/checkpoints, else Hugging Face)")
    g.add_argument("--sam2-config", help="SAM 2 config name for a local checkpoint")

    p = sub.add_parser("count", help="click spherulite centers -> nucleation site density")
    _sample_args(p, "run", "run folder made by `spherulite track`")
    p.add_argument("--frame", type=int, default=-1, help="frame to count on (-1 = last)")
    p.add_argument("--um-per-px", type=float, help="override the run's calibration")
    p.add_argument("--edge-rule", choices=["half", "tl"], default="half",
                   help="half: edge crystals count 0.5; tl: count only those on the top/left edge")
    p.add_argument("--reuse", action="store_true", help="recompute from saved clicks")
    p.add_argument("--to-prompts", action="store_true",
                   help="also write every counted crystal as a SAM 2 prompt, to track them all")

    p = sub.add_parser("micrographs", help="labeled melt / partial / final stills")
    _sample_args(p, "run", "run folder made by `spherulite track`")
    p.add_argument("--label", help="text on the images (default: sample name or folder)")
    p.add_argument("--frames", help="melt,partial,final frame numbers (default: automatic)")
    p.add_argument("--um-per-px", type=float, help="override the run's calibration")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: <run>/micrographs)")

    p = sub.add_parser("fit", help="growth rates, comparison plots, summary table, H-L barriers")
    p.add_argument("-c", "--config", type=Path, required=True, help="experiment config (samples.yaml)")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: summary_dir in the config)")
    p.add_argument("--lo", type=float, default=0.10, help="fit starts at this fraction of the final radius")
    p.add_argument("--hi", type=float, default=0.80, help="fit ends when the radius first reaches this fraction")
    p.add_argument("--min-r2", type=float, default=0.90, help="leave out crystals whose fit R² is lower")
    p.add_argument("--min-points", type=int, default=8, help="leave out fits with fewer points")
    p.add_argument("--window", action="append", default=[], metavar="SAMPLE=T0,T1",
                   help="manual fit window in seconds for one sample, e.g. 'PEG 8k=93,117'")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "init":
        from .config import TEMPLATE

        if args.path.exists():
            raise SystemExit(f"{args.path} already exists; not overwriting.")
        args.path.write_text(TEMPLATE)
        print(f"wrote {args.path}: edit the sample names, videos and constants, then run "
              "`spherulite track --config samples.yaml --sample NAME --rectify`")
        return 0

    if args.cmd == "track":
        from . import track

        exp, s = _resolve(args, "video")
        video = s.video if s else args.video
        if video is None:
            raise SystemExit(f"Sample {s.name!r} has no video in the config.")
        out = args.out or (s.run_dir if s else video.with_name(video.stem + "_run"))
        fps = args.fps if args.fps is not None else (exp.fps if exp else 1.0)
        ts = args.time_scale if args.time_scale is not None else (exp.time_scale if exp else 1.0)
        umpp = args.um_per_px or (s.um_per_px if s else None)
        track.run(video, out, um_per_px=umpp, fps=fps, time_scale=ts, max_side=args.max_side,
                  rectify=args.rectify, ref_frame=args.ref_frame, aspect=args.aspect,
                  smooth=args.smooth, clahe=args.clahe, prompt_frame=args.prompt_frame,
                  reuse_prompts=args.reuse_prompts, model=args.model, device=args.device,
                  checkpoint=args.sam2_checkpoint, config=args.sam2_config)
        return 0

    if args.cmd == "count":
        from . import count

        _, s = _resolve(args, "run")
        count.run(s.run_dir if s else args.run, frame=args.frame, um_per_px=args.um_per_px,
                  edge_rule=args.edge_rule, reuse=args.reuse, to_prompts=args.to_prompts,
                  label=s.name if s else None)
        return 0

    if args.cmd == "micrographs":
        from . import micrographs

        _, s = _resolve(args, "run")
        run_dir = s.run_dir if s else args.run
        label = args.label or (s.name if s else run_dir.name)
        micrographs.run(run_dir, label, frames=_triple(args.frames), um_per_px=args.um_per_px,
                        out=args.out)
        return 0

    if args.cmd == "fit":
        from . import config, fit

        exp = config.load(args.config)
        windows = {}
        for w in args.window:
            name, _, span = w.rpartition("=")
            t0, t1 = (float(v) for v in span.split(","))
            windows[exp.sample(name).name] = (t0, t1)
        fit.run(exp, lo=args.lo, hi=args.hi, min_r2=args.min_r2, min_points=args.min_points,
                windows=windows, out=args.out)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
