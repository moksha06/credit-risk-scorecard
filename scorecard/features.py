"""Model features. Sex, age, marital status and education are deliberately NOT used:
age, sex and marital status are protected under fair-lending law (ECOA), and education can act as a proxy.
They are kept only for the fairness check afterward."""
import numpy as np
import pandas as pd

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]          # months past due, latest first (-2/-1/0 = paid on time)
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]

FEATURES = {
    "limit": "Credit limit",
    "late_now": "Months late, latest statement",
    "worst_late": "Worst lateness, last 6 months",
    "months_late": "Months with a late payment, of 6",
    "util_now": "Balance as share of limit, latest",
    "util_avg": "Average balance as share of limit",
    "pay_ratio": "Last payment as share of bill",
    "pay_trend": "Payments trend (last 3 vs prior 3)",
}

def build(df: pd.DataFrame) -> pd.DataFrame:
    late = df[PAY].clip(lower=0)
    lim = df["LIMIT_BAL"].replace(0, np.nan)
    out = pd.DataFrame(index=df.index)
    out["limit"] = df["LIMIT_BAL"]
    out["late_now"] = late["PAY_0"]
    out["worst_late"] = late.max(axis=1)
    out["months_late"] = (late > 0).sum(axis=1)
    out["util_now"] = (df["BILL_AMT1"] / lim).clip(-0.5, 2)
    out["util_avg"] = (df[BILL].mean(axis=1) / lim).clip(-0.5, 2)
    bill = df["BILL_AMT2"].where(df["BILL_AMT2"] > 0)                      # payment in month t settles bill of t-1
    out["pay_ratio"] = (df["PAY_AMT1"] / bill).clip(0, 1.5).fillna(1.5)    # no bill due = treated as fully paid
    out["pay_trend"] = np.log1p(df[PAID[:3]].sum(axis=1)) - np.log1p(df[PAID[3:]].sum(axis=1))
    return out
