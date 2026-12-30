# Model risk write-up: credit card probability-of-default scorecard

*Structured the way a bank's model documentation is, loosely following the US supervisory guidance on model risk (SR 11-7): purpose, data, design, performance, limitations, and ongoing monitoring. This is a learning project on public data. It is not a model in production use.*

## 1. Purpose and intended use

**What it does:** estimates the probability that a credit card account defaults on next month's payment, and converts that probability into a points-based score that an underwriter or customer can understand.

**Intended use:** account management decisions such as line increases and early-collections triage, at a cutoff the business chooses.

**Not intended for:** new-applicant underwriting. The features need six months of account history.

**Why a scorecard and not a black box:** each point can be traced to one feature and one bin. That makes three things straightforward: adverse action notices (US lenders must tell declined applicants the main reasons), challenge by validators, and monitoring bin by bin.

## 2. Data

| Item | Detail |
|---|---|
| Source | "Default of Credit Card Clients", UCI Machine Learning Repository (Yeh & Lien, 2009) |
| Population | 30,000 credit card accounts at a Taiwanese bank, April to September 2005 |
| Target | default on the next month's payment; 22.1% of accounts defaulted |
| Split | 21,000 training / 9,000 test, stratified on the target, fixed seed |

**Data quality notes**
- The repayment status codes (-2, -1, 0) all mean "no delinquency" and aren't documented consistently. They are treated as 0 months late.
- Some bill amounts are negative (credit balances), so utilization is clipped to between -50% and 200%.
- Limits are in New Taiwan dollars, from 2005. This population is not representative of any current portfolio.

## 3. Design

**Excluded on purpose.** Sex, age and marital status are protected characteristics under US fair-lending law (ECOA / Regulation B). Education is excluded as a likely proxy. All four are kept only to test outcomes afterward (section 5).

**Candidate features and information value (IV, training set)**

| Feature | IV | Outcome |
|---|---|---|
| worst_late | 0.702 | in model |
| late_now | 0.696 | in model |
| months_late | 0.649 | in model |
| limit | 0.172 | in model |
| util_avg | 0.092 | dropped: coefficient sign flipped |
| pay_ratio | 0.069 | dropped: coefficient sign flipped |
| util_now | 0.053 | dropped |
| pay_trend | 0.001 | dropped: IV under 0.02 |

**Steps**
1. **Binning.** Bins start from quantiles, then neighbours are merged until (a) the default rate moves in one direction across bins and (b) every bin holds at least 5% of accounts. Monotonic bins mean a better value can never cost points.
2. **Weight of evidence (WoE).** Each bin is replaced by ln(share of goods / share of bads). Features with IV under 0.02 are dropped.
3. **Redundancy.** Of any two features whose WoE values correlate above 0.75, the one with lower IV is dropped.
4. **Logistic regression on WoE.** Every coefficient must be negative (a safer bin lowers PD). If one isn't, the most positive is dropped and the model refit. This removed **pay_ratio and util_avg**: once lateness is in the model, their effect reverses, a classic collinearity symptom, and keeping them would give illogical points.
5. **Scaling.** Points = offset + factor × ln(odds of paying), with 600 points at 50:1 odds and 20 points to double the odds (factor 28.85, offset 487.12).

**Final scorecard**

| Feature | Bin | Points | Default rate in bin | Share of accounts |
|---|---|---|---|---|
| Credit limit | NT$20k or less | 121 | 36.5% | 8% |
| Credit limit | NT$20k to NT$50k | 126 | 29.1% | 17% |
| Credit limit | NT$50k to NT$100k | 128 | 26.2% | 16% |
| Credit limit | NT$100k to NT$140k | 130 | 23.0% | 9% |
| Credit limit | NT$140k to NT$360k | 136 | 16.5% | 41% |
| Credit limit | Over NT$360k | 141 | 11.5% | 8% |
| Months late, latest statement | On time or 1 month late | 137 | 16.6% | 90% |
| Months late, latest statement | 2 or more months late | 96 | 69.6% | 10% |
| Worst lateness, last 6 months | On time or 1 month late | 139 | 12.7% | 72% |
| Worst lateness, last 6 months | 2 or more months late | 117 | 46.5% | 28% |
| Months with a late payment, of 6 | 0 or 1 months | 135 | 15.2% | 81% |
| Months with a late payment, of 6 | 2 months | 123 | 39.0% | 6% |
| Months with a late payment, of 6 | 3 to 4 months | 118 | 53.4% | 7% |
| Months with a late payment, of 6 | 5 or more months | 113 | 66.9% | 5% |

Scores run from 447 to 552.

## 4. Performance (test set)

| Metric | Value | Reading |
|---|---|---|
| AUC | 0.742 (train 0.741) | good separation; train and test match, so no overfitting |
| Gini | 0.485 | |
| KS | 0.408 | typical of a behavioural card score |
| PSI, train vs test | 0.002 | stable (under 0.10) |
| Benchmark: gradient boosting, same allowed features | AUC 0.786, KS 0.435 | the challenger is 0.044 AUC better |

**Calibration by score group.** Ties in the integer scores leave 7 groups instead of 10.

| Score | Accounts | Predicted default | Actual default |
|---|---|---|---|
| 447-484 | 951 | 69.9% | 69.2% |
| 485-510 | 875 | 38.8% | 42.4% |
| 511-532 | 1,090 | 22.6% | 18.8% |
| 533-537 | 854 | 15.1% | 17.8% |
| 538-539 | 956 | 14.2% | 12.7% |
| 540-547 | 3,593 | 11.5% | 11.6% |
| 548-552 | 681 | 9.5% | 9.8% |

Predictions track actuals within about 4 points in every group.

**Champion vs challenger.** The gradient-boosting challenger is more accurate. The scorecard is still preferred as champion, because the gap is modest and the scorecard gives exact adverse action reasons, simple monitoring, and points a business user can challenge. The challenger should be kept as a benchmark, to see whether the gap grows.

## 5. Fair lending outcome test

Scored at the cutoff that approves about 80% of accounts (score 510):

| Group | Accounts | Default rate | Approved |
|---|---|---|---|
| Female | 5,484 | 20.4% | 81.9% |
| Male | 3,516 | 24.7% | 77.8% |
| Under 30 | 2,917 | 22.9% | 77.2% |
| 30 to 44 | 4,497 | 20.4% | 83.0% |
| 45 and over | 1,586 | 25.5% | 78.2% |

**Adverse impact ratio** (lowest approval rate ÷ highest): sex **0.95**, age **0.93**. Both are above the 0.80 threshold commonly used as a red flag, and the approval gaps follow the gaps in actual default rates. A real review would go further, with marginal-effect tests and a search for less discriminatory alternatives, and would apply the US definition of "age" (the 62+ group).

## 6. Limitations

1. **No out-of-time validation.** The data is one six-month cross-section from 2005. The test set comes from the same period, so the result shows the model generalizes across accounts, not across time or economic cycles.
2. **Coarse score.** With 4 features and 2–6 bins each, about 40% of test accounts land in one narrow score band (540–547). The model separates risky from safe well, but separates poorly within the safe majority.
3. **Lateness dominates.** Three of the four features describe delinquency and are related to each other. The score is mostly "has this person been late?". That's effective, but if delinquency reporting changes, the whole score shifts.
4. **Population drift.** A 2005 Taiwanese portfolio isn't a 2026 US one. Recalibrating the points (keeping the bins) would be the minimum before any other use.
5. **Reject inference** isn't relevant here (these are existing accounts), but it would be for an application score.

## 7. Ongoing monitoring (what I'd set up)

| Check | Frequency | Trigger |
|---|---|---|
| PSI on the total score and on each feature | monthly | over 0.10 investigate, over 0.25 escalate |
| Actual vs predicted default by score group | monthly, once outcomes mature | any group off by over 5 points for 2 months |
| KS / AUC on matured accounts | quarterly | KS down over 0.05 from development |
| Adverse impact ratio by protected group | quarterly | under 0.80 |
| Champion vs challenger AUC gap | semi-annually | gap over 0.06 means review the champion choice |
| Overrides (manual approvals or declines against the score) | monthly | override rate over 5% |

## 8. Reproduce

```bash
python3 scripts/train.py && python3 scripts/build_page.py && python3 -m pytest -q tests
```
