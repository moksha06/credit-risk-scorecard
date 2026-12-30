import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def ks(y, p):
    """Max gap between the cumulative share of bads and goods as you move down the scores."""
    o = np.argsort(-p); y = np.asarray(y)[o]
    cb, cg = np.cumsum(y) / y.sum(), np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cb - cg)))

def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1

def psi(expected, actual, edges):
    """Population stability index between two score distributions. Under 0.10 is stable."""
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
