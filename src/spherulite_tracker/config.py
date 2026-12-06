"""Experiment config (samples.yaml): which videos belong to which samples, and their constants."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TEMPLATE = """\
# spherulite-tracker experiment config. Paths are relative to this file.

title: PEG crystallization            # used in plot titles
results_dir: results                  # one folder per sample is created inside
summary_dir: summary                  # where `spherulite fit` writes plots and tables

fps: 1                                # frames extracted per second of video
time_scale: 1                         # real seconds per video second (1 = real-time video;
                                      # 30 = a time-lapse that captured 1 frame per 30 s and
                                      # plays at 1 fps)

# Hoffman-Lauritzen comparison (optional; needs Tm_C and Tg_C for every sample)
crystallization_temperature_C: 30     # nominal T used for the comparison
U_star_J_per_mol: 6000                # activation energy for segmental motion
reference_sample: PEG 4k              # barrier terms are reported relative to this sample

font: Times New Roman                 # falls back to a similar serif if not installed

samples:
  - name: PEG 4k
    video: videos/IMG_8588.MOV
    Tm_C: 61
    Tg_C: -41
    nucleation_delay_s: 70            # optional: hand-timed delay to the first visible nucleus
    color: "#1F77B4"
  - name: PEG 8k
    video: videos/IMG_8587.MOV
    Tm_C: 63
    Tg_C: -52
    nucleation_delay_s: 71
    color: "#D62728"
  - name: PEG 10k
    video: videos/IMG_8586.MOV
    Tm_C: 65
    Tg_C: -67
    nucleation_delay_s: 97
    color: "#E8B800"
"""


@dataclass
class Sample:
    name: str
    run_dir: Path
    video: Path | None = None
    Tm_C: float | None = None
    Tg_C: float | None = None
    nucleation_delay_s: float | None = None
    color: str | None = None
    um_per_px: float | None = None

    @property
    def slug(self) -> str:
        return "".join(c.lower() if c.isalnum() else "-" for c in self.name).strip("-")


@dataclass
class Experiment:
    path: Path
    samples: list[Sample]
    title: str = ""
    summary_dir: Path = Path("summary")
    fps: float = 1.0
    time_scale: float = 1.0
    T_C: float = 30.0
    U_star: float = 6000.0
    reference: str | None = None
    font: str | None = None
    extra: dict = field(default_factory=dict)

    def sample(self, name: str) -> Sample:
        for s in self.samples:
            if s.name.lower() == name.lower() or s.slug == name.lower():
                return s
        raise SystemExit(f"No sample named {name!r} in {self.path}. "
                         f"Known: {', '.join(s.name for s in self.samples)}")


def load(path: str | Path) -> Experiment:
    import yaml

    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Config not found: {path}. Create one with `spherulite init`.")
    raw = yaml.safe_load(path.read_text()) or {}
    base = path.parent
    results = base / raw.get("results_dir", "results")
    samples = []
    for s in raw.get("samples", []):
        if "name" not in s:
            raise SystemExit(f"Every sample in {path} needs a name.")
        smp = Sample(name=str(s["name"]), run_dir=Path(), video=None,
                     Tm_C=s.get("Tm_C"), Tg_C=s.get("Tg_C"),
                     nucleation_delay_s=s.get("nucleation_delay_s"), color=s.get("color"),
                     um_per_px=s.get("um_per_px"))
        smp.video = base / s["video"] if s.get("video") else None
        smp.run_dir = base / s["run_dir"] if s.get("run_dir") else results / smp.slug
        samples.append(smp)
    if not samples:
        raise SystemExit(f"{path} lists no samples.")
    return Experiment(path=path, samples=samples, title=raw.get("title", ""),
                      summary_dir=base / raw.get("summary_dir", "summary"),
                      fps=float(raw.get("fps", 1.0)), time_scale=float(raw.get("time_scale", 1.0)),
                      T_C=float(raw.get("crystallization_temperature_C", 30.0)),
                      U_star=float(raw.get("U_star_J_per_mol", 6000.0)),
                      reference=raw.get("reference_sample"), font=raw.get("font"), extra=raw)
