"""Train, validate and document the scorecard. Writes output/scorecard.json and output/validation.json."""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scorecard.features import build, FEATURES
from scorecard.woe import monotonic_bins, transform
from scorecard.metrics import ks, gini, psi

SEED, PDO, BASE, BASE_ODDS = 7, 20, 600, 50      # 600 points = 50:1 odds of paying; every 20 points doubles the odds
raw = pd.read_csv("data/credit_default.csv")
y = raw["default payment next month"].astype(int)
X = build(raw)
idx_tr, idx_te = train_test_split(raw.index, test_size=0.3, stratify=y, random_state=SEED)

# 1. bin every feature on the training set only, keep those with real information
bins, iv = {}, {}
for f in FEATURES:
    edges, t = monotonic_bins(X.loc[idx_tr, f], y[idx_tr])
    bins[f], iv[f] = (edges, t), float(t["iv"].sum())
keep = [f for f in FEATURES if iv[f] >= 0.02]
W = pd.DataFrame({f: transform(X[f], *bins[f]) for f in keep})

# 2. drop features that mostly repeat another (|corr| > 0.75 on WoE), keeping the higher-IV one
corr = W.loc[idx_tr].corr().abs()
for a in sorted(keep, key=lambda f: -iv[f]):
    for b in list(keep):
        if a != b and a in keep and b in keep and corr.loc[a, b] > 0.75 and iv[b] < iv[a]:
            keep.remove(b)
W = W[keep]

# 3. logistic regression on WoE (bad = 1)
#    A positive coefficient on WoE would mean "safer bin, higher risk": usually collinearity. Drop it and refit.
sign_dropped = []
while True:
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(W[keep].loc[idx_tr], y[idx_tr])
    coef = dict(zip(keep, lr.coef_[0])); b0 = float(lr.intercept_[0])
    bad = [f for f in keep if coef[f] >= 0]
    if not bad: break
    worst = max(bad, key=lambda f: coef[f]); keep.remove(worst); sign_dropped.append(worst)
W = W[keep]
assert all(c < 0 for c in coef.values()), f"unexpected coefficient sign: {coef}"   # higher WoE (safer) must lower PD

# 4. points: score = offset + factor * ln(odds of paying)
factor = PDO / np.log(2); offset = BASE - factor * np.log(BASE_ODDS); n = len(keep)
UNIT = {"late_now": "months late", "worst_late": "months late", "months_late": "months"}
def lab(iv_, f):
    l, r = iv_.left, iv_.right
    if f in UNIT:                       # whole numbers: bins (l, r] hold l+1 .. r
        a = 0 if np.isinf(l) else int(np.floor(l)) + 1
        if np.isinf(r): return f"{a} or more {UNIT[f]}"
        if a == 0 and int(np.floor(r)) == 1: return "On time or 1 month late" if f != "months_late" else "0 or 1 months"
        b = int(np.floor(r))
        return f"{a} {UNIT[f]}" if a == b else f"{a} to {b} {UNIT[f]}"
    k = lambda v: f"NT${v/1000:,.0f}k"
    if np.isinf(l): return f"{k(r)} or less"
    if np.isinf(r): return f"Over {k(l)}"
    return f"{k(l)} to {k(r)}"
card = []
for f in keep:
    edges, t = bins[f]
    rows = [{"bin": lab(iv_, f), "lo": None if np.isinf(iv_.left) else float(iv_.left), "hi": None if np.isinf(iv_.right) else float(iv_.right),
             "points": int(round(-(coef[f] * w + b0 / n) * factor + offset / n)), "bad_rate": float(br), "share": float(nn / t["n"].sum())}
            for iv_, w, br, nn in zip(t.index, t["woe"], t["bad_rate"], t["n"])]
    card.append({"feature": f, "label": FEATURES[f], "iv": iv[f], "coef": float(coef[f]), "bins": rows})

def score_of(Xdf):
    s = np.zeros(len(Xdf))
    for c in card:
        f = c["feature"]; edges = bins[f][0]
        k = np.clip(np.searchsorted(edges, Xdf[f].values, side="left") - 1, 0, len(c["bins"]) - 1)
        s += np.array([b["points"] for b in c["bins"]])[k]
    return s
score = pd.Series(score_of(X), index=X.index)
pd_of = lambda s: 1 / (1 + np.exp((s - offset) / factor))       # score back to probability of default
p_tr, p_te = pd_of(score[idx_tr]), pd_of(score[idx_te])

# 5. validation
yt, ytr = y[idx_te].values, y[idx_tr].values
gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=300, learning_rate=0.05).fit(X.loc[idx_tr], ytr)
p_gb = gb.predict_proba(X.loc[idx_te])[:, 1]
edges = np.linspace(score.min() - 1, score.max() + 1, 11)
dec = pd.qcut(score[idx_te], 10, duplicates="drop")
cal = pd.DataFrame({"d": dec, "p": p_te, "y": yt}).groupby("d", observed=True).agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
cal_rows = [{"band": f"{int(i.left)+1}-{int(i.right)}", "pred": float(r.pred), "actual": float(r.actual), "n": int(r.n)} for i, r in cal.iterrows()]

# approval at each cutoff, and the fairness check at the cutoff that approves ~80%
cuts = []
st = score[idx_te].values
for c in np.arange(int(st.min()) // 5 * 5, int(st.max()) + 5, 5):
    a = st >= c
    if a.sum() == 0: break
    cuts.append({"cut": int(c), "approve": float(a.mean()), "bad_approved": float(yt[a].mean()), "bad_declined": float(yt[~a].mean()) if (~a).any() else None,
                 "bads_caught": float((~a & (yt == 1)).sum() / (yt == 1).sum())})
ref = min(cuts, key=lambda c: abs(c["approve"] - 0.8))["cut"]
te = raw.loc[idx_te].assign(score=st, approved=st >= ref, bad=yt)
te["age_band"] = pd.cut(te["AGE"], [0, 29, 44, 200], labels=["Under 30", "30 to 44", "45 and over"])
te["sex"] = te["SEX"].map({1: "Male", 2: "Female"})
fair = {}
for g in ["sex", "age_band"]:
    t = te.groupby(g, observed=True).agg(n=("bad", "size"), approve=("approved", "mean"), bad_rate=("bad", "mean"))
    fair[g] = [{"group": str(k), "n": int(r.n), "approve": float(r.approve), "bad_rate": float(r.bad_rate)} for k, r in t.iterrows()]
    fair[g + "_air"] = float(t["approve"].min() / t["approve"].max())   # adverse impact ratio; under 0.80 is a red flag

val = {"n_train": len(idx_tr), "n_test": len(idx_te), "bad_rate": float(y.mean()),
       "auc_train": float(roc_auc_score(ytr, p_tr)), "auc_test": float(roc_auc_score(yt, p_te)),
       "gini_test": float(gini(yt, p_te)), "ks_test": ks(yt, p_te), "auc_gbm": float(roc_auc_score(yt, p_gb)), "ks_gbm": ks(yt, p_gb),
       "psi_train_test": psi(score[idx_tr], score[idx_te], edges), "calibration": cal_rows, "cutoffs": cuts, "ref_cut": ref, "fairness": fair,
       "iv": {f: iv[f] for f in FEATURES}, "dropped": [f for f in FEATURES if f not in keep], "sign_dropped": sign_dropped}
sc = {"pdo": PDO, "base": BASE, "base_odds": BASE_ODDS, "offset": offset, "factor": factor, "card": card,
      "score_min": int(sum(min(b["points"] for b in c["bins"]) for c in card)), "score_max": int(sum(max(b["points"] for b in c["bins"]) for c in card)),
      "hist": np.histogram(st, bins=30)[0].tolist(), "hist_edges": np.histogram(st, bins=30)[1].round(1).tolist(),
      "hist_bad": np.histogram(st[yt == 1], bins=np.histogram(st, bins=30)[1])[0].tolist()}
json.dump(sc, open("output/scorecard.json", "w"), indent=1); json.dump(val, open("output/validation.json", "w"), indent=1)
print("IV:", {f: round(v, 3) for f, v in iv.items()}); print("kept:", keep)
print({k: round(v, 3) for k, v in val.items() if isinstance(v, float)})
print("ref cut", ref, "fairness", json.dumps(fair, indent=0)[:600])
for c in card: print(c["feature"], [(b["bin"], b["points"]) for b in c["bins"]])
