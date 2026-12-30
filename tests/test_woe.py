import numpy as np, pandas as pd
from scorecard.woe import monotonic_bins, bin_table
from scorecard.metrics import ks, psi

def test_bins_are_monotonic_and_large_enough():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=20000))
    y = pd.Series((rng.random(20000) < 1 / (1 + np.exp(-(x * 1.2 - 1)))).astype(int))
    edges, t = monotonic_bins(x, y)
    d = np.diff(t["bad_rate"].values)
    assert (d > 0).all() or (d < 0).all()
    assert (t["n"] >= 0.05 * len(x)).all()
    assert t["iv"].sum() > 0.3          # a strong predictor shows a high information value

def test_noise_has_no_information():
    rng = np.random.default_rng(1)
    x, y = pd.Series(rng.normal(size=20000)), pd.Series(rng.integers(0, 2, 20000))
    _, t = monotonic_bins(x, y)
    assert t["iv"].sum() < 0.02

def test_ks_and_psi():
    y = np.array([1, 1, 0, 0]); assert ks(y, np.array([.9, .8, .2, .1])) == 1.0
    s = np.random.default_rng(2).normal(600, 50, 5000)
    assert psi(s, s, np.linspace(400, 800, 11)) < 1e-9
    assert psi(s, s + 30, np.linspace(400, 800, 11)) > 0.1
