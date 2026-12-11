# IV-X: A Pseudo-Instrumental-Variable-based Model for Time Series Forecasting with Exogenous Variables

Official implementation of **IV-X**, the model described in the accompanying
submission to *Knowledge-Based Systems*.

IV-X targets forecasting with exogenous variables (TSF-X), where the observed
future exogenous window is available at prediction time. Instead of tokenizing
the future exogenous values directly, it constructs **pseudo instrumental
variables** from the exogenous window and regresses an exogenous representation
whose sensitivity to error-correlated variation is reduced. The two pathways
are combined by a per-horizon gate.

---

## 1. Requirement

Python 3.10 with PyTorch 2.7.1. The exact versions used for the reported
results are pinned in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 
pip install -r requirements.txt
```

`requirements.txt` additionally lists, commented out, the optional packages
needed only by TFB's extra (non-forecasting) baselines and leaderboard tooling.

---

## 2. Data

**The datasets are the same as those used by DAG.** Specifically:

* the 5 EPF datasets are based on the open-access benchmark summarized in
  Lago et al.; their future exogenous covariates are the released load and
  generation forecasts;
* the future weather covariates of the Sdwpf datasets are taken from the ERA5
  reanalysis;
* the remaining datasets are the public benchmarks used by TimeXer and DAG.

Statistics of all 20 datasets (number of exogenous variables, sampling
frequency, length and train/validation/test split) are given in Table 1 of the
paper. As in DAG and TimeXer, the **last dimension** of each multivariate
sequence is treated as the endogenous (target) series and the remaining
$N-1$ dimensions as exogenous variables.

Place the data as CSV files under `dataset/forecasting/<name>.csv`: the first
column is the timestamp, the last column is the target, and every column in
between is an exogenous variable.

---
