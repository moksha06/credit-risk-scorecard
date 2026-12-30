# Credit scorecard 🎯

**A probability-of-default scorecard built and validated the way a bank would**, on 30,000 real credit card accounts (UCI). It covers weight-of-evidence binning, a logistic regression turned into points, validation (AUC, KS, calibration, stability), a gradient-boosting challenger, a fair-lending outcome test, and a full [model risk write-up](docs/model_risk.md).

![Credit scorecard](output/scorecard_preview.png)

> **Why I built this.** At work I see how much evidence a bank needs before it can trust an automated decision. I wanted to build a credit model end to end and document it the way model risk management would expect: not just "it scores well", but why each feature is there, where it fails, and who it might treat unfairly.

## Results (test set: 9,000 accounts the model never saw)

| | Scorecard | Gradient boosting (challenger) |
|---|---|---|
| AUC | **0.742** (train 0.741) | 0.786 |
| KS | 0.408 | 0.435 |
| Stability, train vs test (PSI) | 0.002 | |

- **At an 80% approval rate, approved accounts default 13.5% of the time,** against 22.1% overall. Declined accounts default 57%.
- **The challenger is more accurate, and I still chose the scorecard.** The gap is modest (+0.044 AUC), and the scorecard gives exact reasons for every decline, which US lenders must give.
- **Fair lending passes, with the right caveats.** Sex, age, marital status and education never enter the model. Approval rates by sex and age band stay within the 0.80 adverse-impact threshold (0.95 and 0.93).

## Decisions a validator would ask about

1. **Two features were dropped because their effect flipped.** Utilization and payment-vs-bill both predict default on their own. But once lateness is in the model, their coefficients turn the wrong way, which is a collinearity symptom. Keeping them would mean "pays more of the bill → fewer points". The training script refuses to fit a model with an illogical sign.
2. **The bins are forced to be monotonic,** so a better value can never cost points.
3. **The write-up lists its own limits.** There's no out-of-time test (one 2005 cross-section), the score is coarse (about 40% of accounts share one narrow band), and lateness dominates the model. See [the write-up](docs/model_risk.md) for the monitoring plan.

## How it works

```
scorecard/features.py  8 candidate behavioural features; protected attributes excluded
scorecard/woe.py       monotonic binning, weight of evidence, information value
scorecard/metrics.py   KS, Gini, PSI
scripts/train.py       select features, fit, check signs, scale to points, validate, fairness test
scripts/build_page.py  -> output/scorecard.html (score an applicant, move the cutoff)
tests/                 binning is monotonic; noise has no information; KS and PSI behave
```

Points are scaled so 600 = 50:1 odds of paying, and every 20 points doubles the odds.

## Run it

```bash
pip install pandas scikit-learn xlrd
# download https://archive.ics.uci.edu/dataset/350 and save the sheet as data/credit_default.csv
python3 scripts/train.py && python3 scripts/build_page.py
python3 -m pytest -q tests
```

## Next

- Out-of-time validation on a dataset with dates (Freddie Mac's single-family loan data, for example)
- Explain the challenger with SHAP, then compare its reasons with the scorecard's
- Add a less-discriminatory-alternative search to the fairness test

Data: Yeh, I. C. & Lien, C. H. (2009), UCI Machine Learning Repository. Learning project, not a lending model.
