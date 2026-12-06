"""Tests for the parts that need no GPU: fitting, counting, Hoffman-Lauritzen terms, config."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spherulite_tracker import config, count, fit, hoffman, micrographs
from spherulite_tracker.measure import clean_mask, measure

DEMO = Path(__file__).resolve().parents[1] / "examples" / "peg-demo"


def synthetic_track(G=200.0, t_on=60, plateau=300.0, n=240, noise=3.0, seed=0, crystal=1):
    """Radius 0 until t_on, then linear growth at G µm/min, then a plateau (impingement)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)                       # seconds, 1 frame per second
    r = np.where(t < t_on, 0.0, np.minimum((t - t_on) / 60 * G + 20, plateau))
    r = np.where(r > 0, r + rng.normal(0, noise, n), 0.0)
    return pd.DataFrame(dict(frame=np.arange(n), t_s=t, t_min=t / 60, crystal=crystal, r_eq_um=r,
                             area_um2=np.pi * r ** 2))


# ---------------------------------------------------------------- fitting
def test_fit_recovers_growth_rate():
    g = fit.clean_track(synthetic_track(G=200))
    w = fit.fit_window(g)
    G, R0, r2 = fit.linfit(w)
    assert G == pytest.approx(200, rel=0.03)
    assert r2 > 0.99
    assert w.r_eq_um.max() < 300                       # plateau excluded from the fit


def test_clean_removes_stray_detection_and_spike():
    df = synthetic_track()
    df.loc[0, "r_eq_um"] = 160.0                       # isolated detection long before growth
    df.loc[150, "r_eq_um"] += 80.0                     # single-frame spike
    g = fit.clean_track(df)
    assert 0 not in g.frame.values
    assert 150 not in g.frame.values
    assert g.frame.min() == 60


def test_manual_window_in_seconds():
    g = fit.clean_track(synthetic_track())
    w = fit.fit_window(g, manual=(70, 100))
    assert w.t_s.min() >= 70 and w.t_s.max() <= 100


def test_analyse_run_multi_crystal(tmp_path):
    df = pd.concat([synthetic_track(G=g, seed=i, crystal=i + 1) for i, g in enumerate([180, 200, 220])])
    df.to_csv(tmp_path / "growth.csv", index=False)
    recs = fit.analyse_run(tmp_path / "growth.csv")
    Gs = sorted(r["G"] for r in recs if r["kept"])
    assert len(Gs) == 3
    assert np.mean(Gs) == pytest.approx(200, rel=0.03)


# ---------------------------------------------------------------- Hoffman-Lauritzen
def test_relative_barriers_match_hand_calculation():
    # growth rates and handout constants used in the PEG lab report
    G = {"4k": 176.2, "8k": 406.4, "10k": 538.8}
    Tg = {"4k": -41, "8k": -52, "10k": -67}
    rel = hoffman.relative_barriers(G, Tg, reference="4k")
    assert rel["4k"] == 0
    assert round(rel["8k"], 2) == -0.34
    assert round(rel["10k"], 2) == -0.06
    # V0 cancels: scaling every G by the same factor changes nothing
    rel2 = hoffman.relative_barriers({k: 7 * v for k, v in G.items()}, Tg, reference="4k")
    assert rel2 == pytest.approx(rel)


def test_segmental_term_value():
    assert hoffman.segmental_term(-41) == pytest.approx(6000 / (8.314 * 121), rel=1e-9)
    with pytest.raises(ValueError):
        hoffman.segmental_term(400)


# ---------------------------------------------------------------- counting
def test_edge_rules():
    df = pd.DataFrame(dict(x=[100, 500, 5, 995, 500], y=[100, 300, 300, 300, 795],
                           edge=[0, 0, 1, 1, 1], uncertain=0))
    n_half, _ = count.counted(df, 1000, 800, "half")
    n_tl, _ = count.counted(df, 1000, 800, "tl")
    assert n_half == 2 + 1.5
    assert n_tl == 2 + 1                               # only the left-edge crystal is kept


# ---------------------------------------------------------------- masks
def test_clean_mask_and_measure():
    m = np.zeros((50, 50), bool)
    m[10:30, 10:30] = True
    m[15:20, 15:20] = False                            # hole
    m[40:42, 40:42] = True                             # speck
    c = clean_mask(m)
    assert c.sum() == 400
    out = measure(c, um_per_px=2.0)
    assert out["area_um2"] == 1600
    assert out["r_eq_um"] == pytest.approx(math.sqrt(1600 / math.pi))


def test_nice_bar():
    assert micrographs.nice_bar(2200) == 200
    assert micrographs.nice_bar(3000) == 500


# ---------------------------------------------------------------- config + demo
def test_demo_config_loads():
    exp = config.load(DEMO / "samples.yaml")
    assert [s.name for s in exp.samples] == ["PEG 4k", "PEG 8k", "PEG 10k"]
    assert exp.sample("peg-8k").Tg_C == -52
    assert exp.samples[0].run_dir == DEMO / "results" / "peg-4k"


def test_fit_on_demo(tmp_path):
    exp = config.load(DEMO / "samples.yaml")
    table = fit.run(exp, out=tmp_path)
    G = dict(zip(table["sample"], table["G_mean_um_per_min"]))
    assert G["PEG 4k"] == pytest.approx(176.2, abs=0.5)
    assert G["PEG 8k"] == pytest.approx(406.4, abs=0.5)
    assert G["PEG 10k"] == pytest.approx(538.8, abs=0.5)
    for name in ("summary.csv", "summary.md", "growth_by_crystal.csv", "radius_vs_time.png",
                 "growth_rate_bar.png", "peg-4k_growth.png"):
        assert (tmp_path / name).exists(), name
    dens = dict(zip(table["sample"], table["N_sites_per_mm2"]))
    assert dens["PEG 4k"] == pytest.approx(23 / 6.450)


def test_cli_init_and_fit(tmp_path, monkeypatch):
    from spherulite_tracker.cli import main

    assert main(["init", str(tmp_path / "samples.yaml")]) == 0
    assert "samples:" in (tmp_path / "samples.yaml").read_text()
    assert main(["fit", "--config", str(DEMO / "samples.yaml"), "--out", str(tmp_path / "s"),
                 "--window", "PEG 8k=93,117"]) == 0
    assert (tmp_path / "s" / "summary.csv").exists()
