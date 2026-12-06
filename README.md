# spherulite-tracker

Measure polymer **spherulite growth rates** and **nucleation density** from microscope video,
using Meta's [Segment Anything Model 2](https://github.com/facebookresearch/sam2) (SAM 2.1) to
follow each crystal frame by frame.

It was built for an undergraduate polymer crystallization lab (PEG spherulites growing from the
melt) where the only record was a **phone video of the microscope's monitor**, so it can also
correct for hand shake and perspective and calibrate from the on-screen scale bar.

![Radius vs time and growth rate for three PEG grades](docs/radius_vs_time.png)

| | |
|---|---|
| ![Growth rate bar chart](docs/growth_rate_bar.png) | ![Melt, partial and final micrographs](docs/micrographs_peg4k.jpg) |

## What it does

| Command | Input | Output |
|---|---|---|
| `spherulite track` | a video | frames, calibration, SAM 2 masks for each crystal you click, `growth.csv` (area and equivalent radius per frame), `overlay.mp4` |
| `spherulite count` | a tracked run | apparent nucleation site density (spherulites per mm²) from clicked centers, annotated image |
| `spherulite micrographs` | a tracked run | initial melt / partial / final stills with sample label, time and scale bar |
| `spherulite fit` | all runs in a config | growth rate Ġ for every crystal, mean ± SD per sample, comparison plots, summary table, relative Hoffman–Lauritzen barrier terms |

Clicking (crystal prompts, corners, scale bar, nucleation centers) happens in a pop-up window,
and every click is saved, so any step can be re-run without clicking again.

## Hardware: where it runs

GitHub only stores the code: nothing here runs on github.com or GitHub Pages. You run it on
your own computer.

* **`track`** runs SAM 2. A CUDA GPU (e.g. an RTX 3090) is strongly recommended: the large model
  tracks a few hundred frames in minutes. Apple Silicon (`mps`) works. CPU works but is slow
  (use `--model tiny`).
* **`count`, `micrographs`, `fit`** need no GPU and run on any laptop.
* The **tests** run on GitHub Actions (CPU only), checking everything except SAM 2 itself.

## Install

Python 3.10 or newer, plus [ffmpeg](https://ffmpeg.org/) on your PATH.

### Analysis only (any computer)

```bash
git clone https://github.com/emmettrn/spherulite-tracker.git
cd spherulite-tracker
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
spherulite fit --config examples/peg-demo/samples.yaml   # try it on the bundled demo data
```

### GPU tracking (Linux or WSL2 with an NVIDIA GPU)

On Windows, use **WSL2 (Ubuntu)**: SAM 2's authors recommend it, WSL uses your normal Windows
NVIDIA driver (do not install a Linux driver inside WSL), and Windows 11 shows the click windows.

```bash
sudo apt update && sudo apt install -y ffmpeg git python3-venv python3-tk
nvidia-smi                                               # should list your GPU

git clone https://github.com/emmettrn/spherulite-tracker.git
cd spherulite-tracker
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision                            # CUDA build; see pytorch.org if not
SAM2_BUILD_CUDA=0 pip install "git+https://github.com/facebookresearch/sam2.git"
pip install -e ".[sam]"

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`SAM2_BUILD_CUDA=0` skips an optional CUDA extension that would otherwise need the CUDA compiler.
Model weights download from Hugging Face the first time you track. If you already have SAM 2
checkpoints in `~/sam2/checkpoints/`, those are used instead, or pass `--sam2-checkpoint`.

On Apple Silicon, install PyTorch normally and set `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Quick start

```bash
spherulite init                     # writes samples.yaml; edit names, videos, constants
```

```yaml
fps: 1                 # frames extracted per second of video
time_scale: 1          # real seconds per video second (see "Time" below)
crystallization_temperature_C: 30
U_star_J_per_mol: 6000
reference_sample: PEG 4k
samples:
  - name: PEG 4k
    video: videos/IMG_8588.MOV
    Tm_C: 61
    Tg_C: -41
    nucleation_delay_s: 70           # optional, hand-timed
    color: "#1F77B4"
  - name: PEG 8k
    ...
```

Then, for each sample:

```bash
# 1. track (add --rectify for a phone video of a monitor; --clahe helps with glare)
spherulite track -c samples.yaml -s "PEG 4k" --rectify --clahe

# 2. count nucleation sites on the last frame, and hand every counted crystal to SAM 2
spherulite count -c samples.yaml -s "PEG 4k" --to-prompts
spherulite track -c samples.yaml -s "PEG 4k" --rectify --clahe --reuse-prompts

# 3. labeled micrographs
spherulite micrographs -c samples.yaml -s "PEG 4k"
```

and once all samples are tracked:

```bash
spherulite fit -c samples.yaml      # writes summary/ with plots and tables
```

Runs made with the earlier single-file scripts (folders such as `IMG_8588_sam2/` with `rect/`,
`rectify.json` and `corners.npy`) still work: point a sample at one with `run_dir:` in the
config, and `count`, `micrographs` and `fit` read its calibration from the saved clicks.

Every command also works without a config, e.g.
`spherulite track video.mov --out results/run1 --um-per-px 0.65` and
`spherulite count results/run1`. Run `spherulite <command> --help` for all options.

## The click windows

| Window | Left click | Right click | Keys |
|---|---|---|---|
| Corners (`--rectify`) | the 4 corners of the microscope image, any order; leave out software menus | | `u` undo, `enter` done |
| Scale bar (`--rectify`) | both ends of the bar, then type its length in µm in the terminal | | `u`, `enter` |
| Crystals (`track`) | inside the crystal; 2–3 spread-out points | a neighbor or bare melt that is *not* this crystal | `n` next crystal, `u`, `enter` |
| Centers (`count`) | center of a spherulite fully inside the image | center of one cut by the image edge | `f` flag uncertain, `u`, `enter` |

To zoom, click the magnifier, drag a box, then **click the magnifier again** before placing
points: clicks are ignored while a toolbar tool is active.

Crystals are clicked on the **last** frame by default, where they are largest, and SAM 2
tracks them backward to nucleation and forward. Choose crystals whose growing edge is visible
and that are not cut off by the image edge. Always watch `overlay.mp4`: the outline should hug
the crystal in every frame.

## Outputs

Per run (`results/<sample>/`):

| File | Contents |
|---|---|
| `growth.csv` | `frame, t_s, t_min, crystal, area_px, area_um2, r_eq_um, cx_px, cy_px` |
| `calibration.json` | µm per pixel, its source, seconds per frame |
| `overlay.mp4` | mask outlines on every frame, for checking the tracking |
| `prompts.json`, `rectify.json` | your clicks (reused by `--reuse-prompts`) |
| `crystal_count.json/.csv/.png` | counts, image area, density, annotated centers |
| `micrographs/` | three labeled stills and a 3-panel figure |

From `fit` (`summary/`): `summary.csv` and `summary.md` (one row per sample), `growth_by_crystal.csv`,
`radius_vs_time.png`, `growth_rate_bar.png` and one `<sample>_growth.png` per sample.

## Method

* **Rectification.** The monitor is a plane, so each frame relates to a reference frame by a
  homography. SIFT features on the monitor (image, bezel and software menus) are matched to the
  reference frame with RANSAC. The four clicked corners are projected into every frame, smoothed
  over time (median, then Gaussian, `--smooth` frames) and warped to a straight-on rectangle.
  Shooting at an angle can stretch the aspect ratio slightly; pass `--aspect` if you know it.
* **Calibration.** The two scale-bar endpoints are mapped into rectified pixels; µm/px = bar
  length / pixel distance. Without `--rectify`, give `--um-per-px` for the original video; it is
  rescaled automatically if frames are downscaled.
* **Segmentation.** SAM 2.1 video predictor, prompted with your points on one frame and
  propagated backward then forward. Each mask is reduced to its largest connected component with
  holes filled.
* **Size.** Equivalent radius r = √(A/π) from the mask area A. This assumes roughly round
  crystals; once a spherulite impinges on its neighbors its area stops growing.
* **Growth rate.** Per crystal, isolated detections and single-frame spikes (more than 5 robust
  SD from a 7-frame running median) are removed. Ġ = dr/dt is the slope of a least-squares line
  from 10 % of the final radius until the radius first reaches 80 % of it (`--lo`, `--hi`), which
  excludes the plateau after impingement. Fits with R² < 0.90 are left out of the mean
  (`--min-r2`). Set a window by hand with `--window "PEG 8k=93,117"` (seconds).
* **Nucleation density.** N_sites = n / A for the counted spherulites n in the calibrated image
  area A. Edge crystals count ½ (`--edge-rule half`) or, with `tl`, only those on the top and
  left edges (an unbiased counting frame).
* **Hoffman–Lauritzen comparison.** With
  Ġ = V₀ exp[−U*/R(T − T_g + 50 K)] exp[−K_g/(TΔT)] and a V₀ common to all samples, taking logs
  and subtracting pairs cancels ln V₀:
  Δ(K_g/TΔT)ᵢⱼ = −[U*/R(T − T_g,i + 50) − U*/R(T − T_g,j + 50)] − ln(Ġᵢ/Ġⱼ).
  `fit` reports these relative terms against `reference_sample`, using the config's nominal T,
  U*, T_m and T_g. They describe the growth (secondary nucleation) barrier, not primary nucleation,
  and are only as good as the reference T_m and T_g values.

### Time

`t = frame × time_scale / fps`. For a real-time recording `time_scale` is 1. For a camera
time-lapse it is the real seconds per second of video (1 frame every 30 s played at 1 fps → 30).
Times are measured from the start of the video, not from when cooling began; hand-timed
nucleation delays can be recorded separately as `nucleation_delay_s`.

## Limitations

* One growth rate per crystal: track several crystals per sample (`count --to-prompts` makes this
  easy) and report the mean ± SD.
* SAM 2 detects a crystal only once it is a few tens of µm across, so first-detection times are an
  upper bound on nucleation, not a nucleation rate.
* Without a hot stage the crystallization temperature is not constant, and growth rate depends
  strongly on temperature.
* Filming a monitor limits resolution and adds glare; record directly from the microscope when
  you can.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests use synthetic data (a shaky "video" of a textured monitor, ramp-and-plateau growth tracks)
and the bundled demo, and need no GPU.

## Citation

If you use this in a report, cite SAM 2 and the experiment it was built for:

* N. Ravi et al., "SAM 2: Segment anything in images and videos," arXiv:2408.00714, 2024.
* K. L. Singfield, R. A. Chisholm, and T. L. King, "A physical chemistry experiment in polymer
  crystallization kinetics," *J. Chem. Educ.*, vol. 89, no. 1, pp. 159–162, 2012.

## License

MIT, see [LICENSE](LICENSE). SAM 2 is distributed by Meta under the Apache 2.0 license.
