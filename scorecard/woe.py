"""Weight-of-evidence binning and information value, the standard way to build a credit scorecard."""
import numpy as np
import pandas as pd

EPS = 0.5  # small-count adjustment so an empty bin can't give infinite WoE

def _edges(x: pd.Series, n: int):
    q = np.unique(np.nanquantile(x, np.linspace(0, 1, n + 1)))
    q[0], q[-1] = -np.inf, np.inf
    return q

def bin_table(x: pd.Series, y: pd.Series, edges) -> pd.DataFrame:
    b = pd.cut(x, edges, right=True, include_lowest=True)
    t = pd.DataFrame({"bin": b, "y": y}).groupby("bin", observed=False)["y"].agg(["count", "sum"])
    t.columns = ["n", "bad"]
    t["good"] = t["n"] - t["bad"]
    G, B = t["good"].sum(), t["bad"].sum()
    t["woe"] = np.log(((t["good"] + EPS) / G) / ((t["bad"] + EPS) / B))
    t["iv"] = ((t["good"] + EPS) / G - (t["bad"] + EPS) / B) * t["woe"]
    t["bad_rate"] = t["bad"] / t["n"]
    return t

def monotonic_bins(x: pd.Series, y: pd.Series, max_bins=6, min_share=0.05):
    """Start from quantiles, then merge neighbours until bad rate moves in one direction and every bin
    holds at least min_share of accounts. Monotonic bins keep the score explainable."""
    edges = list(_edges(x, max_bins * 2))
    while True:
        t = bin_table(x, y, edges)
        if len(t) <= 2:
            return edges, t
        small = t["n"] < min_share * len(x)
        br = t["bad_rate"].values
        d = np.sign(np.diff(br))
        trend = np.sign(np.sum(d)) or 1
        breaks = np.where(d != trend)[0]
        if not small.any() and len(breaks) == 0 and len(t) <= max_bins:
            return edges, t
        if small.any():
            i = int(np.argmax(small.values))
        elif len(breaks):
            i = int(breaks[0]) + 1
        else:  # too many bins: merge the closest pair of bad rates
            i = int(np.argmin(np.abs(np.diff(br)))) + 1
        i = max(1, min(i, len(edges) - 2))
        del edges[i]

def transform(x: pd.Series, edges, table) -> pd.Series:
    b = pd.cut(x, edges, right=True, include_lowest=True)
    return b.map(table["woe"]).astype(float)
