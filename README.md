# Quantum Finance Predictor

**Question:** Can a quantum classifier beat a classical model at predicting next-day stock movement, when both get the same FinBERT sentiment + technical features?

**Answer to find this weekend:** Probably not on accuracy alone — and that's the interesting result. The point is to show *where* quantum helps, where it doesn't, and how to run it honestly on a simulator.

Built as an upgrade to the classic Trading on Trends project: FinBERT sentiment + OHLCV technicals, now with a quantum model in the comparison.

## What you build

- Daily dataset for a single ticker (default: `AAPL`, 2023-01-01 to 2025-12-31)
- 4 features only — so it fits on 4 qubits and trains fast on a simulator:
  1. `sentiment` — FinBERT daily mean score (positive − negative), from headlines
  2. `rsi_norm` — RSI(14), scaled to 0–1
  3. `macd_norm` — MACD histogram, z-scored
  4. `ret_1d` — previous-day return, clipped
- Target: `1` if next-day close > today close, else `0`
- Models, all on the same train/test split (time-based, no shuffling):
  - Logistic Regression (classical baseline)
  - Random Forest (classical baseline)
  - SVM RBF (classical baseline)
  - **QSVC** — Quantum Support Vector Classifier with a `ZZFeatureMap` quantum kernel
  - **VQC** — Variational Quantum Classifier (stretch goal, slower)
- Output: `results/metrics.json`, `results/comparison.png`, and a Streamlit demo

## Quick start (Colab — recommended, ~15 min)

Open `notebooks/Quantum_Finance_Predictor_Colab.ipynb` in Colab, Run All.
It installs everything, downloads AAPL + FinBERT, trains all models, and prints the comparison table.

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full pipeline: data -> features -> classical + quantum -> results/
python run.py --ticker AAPL --start 2023-01-01 --end 2025-12-31 --quantum qsvc

# Classical only (fast, no Qiskit needed for this mode)
python run.py --ticker AAPL --quantum none

# Streamlit demo
streamlit run app.py
```

> Qiskit runs on the Aer simulator here — no quantum hardware, no IBM account needed. Keep the training set small (default: max 300 train rows for quantum, sampled from the time split) or QSVC will be slow. That's intentional, and it's in the README results section.

## Files

```
run.py                    # CLI entry point
app.py                    # Streamlit demo
requirements.txt
src/
  data.py                 # yfinance download, with synthetic fallback if offline
  indicators.py           # RSI, MACD, Bollinger %B — no extra deps
  sentiment.py            # FinBERT, with finance-lexicon fallback
  features.py             # merge price + sentiment, build 4 features + target
  classical.py            # LogReg / RF / SVM baselines
  quantum_model.py        # QSVC + VQC (Qiskit Machine Learning)
  evaluate.py             # accuracy, F1, confusion matrix, plotting
data/
  sample_headlines.csv    # sample AAPL headlines to try FinBERT without scraping
notebooks/
  Quantum_Finance_Predictor_Colab.ipynb
results/
  metrics.json            # written by run.py
  comparison.png          # written by run.py
```

## How to read the results

Don't just report accuracy. Report all of these:

| Model | Accuracy | F1 | Train time | Notes |
|---|---|---|---|---|
| Logistic Regression |  |  |  |  |
| Random Forest |  |  |  |  |
| SVM RBF |  |  |  |  |
| QSVC (quantum) |  |  |  | 4 qubits, ZZFeatureMap |
| VQC (quantum, optional) |  |  |  |  |

Expect ~50–55% accuracy for *all* of them on next-day direction. That's normal — markets are noisy. A good write-up says: "Quantum matched classical on a 4-feature problem, but took Xx longer on a simulator, so the win would have to come from richer feature maps / more qubits, not from this setup." That's a credible, hireable conclusion. Claiming 80%+ would be a red flag (likely leakage).

## Weekend plan

**Saturday AM:** `run.py --quantum none` — get data, FinBERT, features, and classical baselines working.
**Saturday PM:** Add QSVC, run on 200–300 rows, compare.
**Sunday AM:** Streamlit demo + `results/comparison.png`.
**Sunday PM:** Push to GitHub, write the README results table, post on LinkedIn with the honest takeaway.

## Honest limitations (put these in your README / post)

- Simulator only, 4 qubits, small sample — not a claim about quantum advantage.
- Single ticker, single time period — results won't generalize without more tickers / walk-forward validation.
- Headlines in `data/sample_headlines.csv` are samples for demo purposes; for a real run, replace with dated headlines for your ticker and re-run FinBERT.
- This is not investment advice. It's a direction-prediction experiment.

## Stack

Python 3.10+, Qiskit + Qiskit Machine Learning + Qiskit Aer, transformers (FinBERT: `ProsusAI/finbert`), torch, yfinance, pandas, numpy, scikit-learn, Streamlit, matplotlib.
