# Quantum Finance Predictor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RahulReddyKota/quantum-finance-predictor/blob/main/notebooks/Quantum_Finance_Predictor_Colab.ipynb)

> Can a quantum classifier beat normal ML at predicting where a stock goes next? I built this to find out, using FinBERT sentiment + RSI/MACD for AAPL, with QSVC and VQC on Qiskit Aer vs Logistic Regression, Random Forest and SVM.

**Topics:** `quantum-computing, qiskit, quantum-machine-learning, finbert, stock-prediction, machine-learning, python, streamlit, finance`

## Why I built this

I've done the classical version of this before — my Trading on Trends project, where FinBERT sentiment + technicals tried to predict next-day movement. It worked okay, like most finance models do. Okay, not magic.

This weekend I wanted to try the same idea, but with a quantum model in the mix. Not because I thought quantum would suddenly win, but because I was curious: if you give both sides the exact same features and the exact same split, what actually happens?

So that's what this is. A small, honest experiment. No real quantum hardware, just the Aer simulator. No big claims.

## What it does

It predicts one simple thing for AAPL: will tomorrow's close be up or down?

I kept it to 4 features on purpose, so it fits on 4 qubits and doesn't take forever on a simulator:

1. **Sentiment** — FinBERT score for that day's headlines (positive minus negative)
2. **RSI** — RSI(14), scaled to 0–1
3. **MACD** — MACD histogram, z-scored
4. **Yesterday's return** — clipped, so one wild day doesn't break everything

Target is 1 if tomorrow closes higher, 0 if it doesn't. The split is time-based, no shuffling — I didn't want any leakage sneaking in.

Then I run everyone on the same data:

- Logistic Regression, Random Forest, SVM — the classical side
- **QSVC** — quantum kernel with a ZZFeatureMap, this is the main quantum model
- **VQC** — variational quantum classifier, slower, more of a stretch goal

The dataset is real AAPL prices from 2023 to 2025 — 751 trading days in `data/dataset.csv`. The headlines in `data/sample_headlines.csv` are samples to get you started; for a proper run, swap in dated headlines for your ticker and re-run FinBERT.

## How to run it

**Easiest way — Colab, about 15 minutes:**

Open `notebooks/Quantum_Finance_Predictor_Colab.ipynb` and hit Run All. It installs everything, downloads the data and FinBERT, and prints the comparison.

Or if you just want to paste one file, use `quantum_finance_predictor_colab.py` — paste the whole thing into one Colab cell and run it.

**Locally:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full run: classical + quantum
python run.py --ticker AAPL --start 2023-01-01 --end 2025-12-31 --quantum qsvc

# Just classical, if you want a quick check first
python run.py --ticker AAPL --quantum none

# Demo
streamlit run app.py
```

One thing to know: QSVC gets slow fast on a simulator because the kernel is O(n²). That's why the default caps quantum training at 300 rows. It's not a bug, it's just how it is on a simulator.

## Results

This is from a real run on `data/dataset.csv` — 751 rows, train 601 / test 150, time-based split. Test base rate was 0.553 up days, so 0.50 is basically a coin flip here.

| Model | Accuracy | F1 | Train time |
|---|---|---|---|
| Logistic Regression | 0.533 | 0.696 | 0.01s |
| Random Forest | 0.513 | 0.622 | 0.58s |
| SVM RBF | 0.500 | 0.664 | 0.01s |
| QSVC (quantum) | *running* | *running* | *running* |
| VQC (quantum) | *to run* | *to run* | *to run* |

Honestly? That's about what I expected — around 50–55% for all of them. That's normal for next-day direction. Markets are noisy, and sentiment helps a little, it doesn't solve it.

One note: the sentiment in this run was lexicon-based, not FinBERT yet, because I ran it locally without the transformer model. Run it in Colab and FinBERT will score the headlines properly — the numbers will shift a bit, but I wouldn't expect them to jump.

If you get 80%+, something's probably leaking. Check your split first.

The interesting result here isn't a big accuracy number. It's whether quantum can even match classical on a tiny 4-feature problem, and how much longer it takes to do it. If it matches, the next question is what happens with richer feature maps and more qubits — not with this setup.

Results go to `results/metrics.json` and `results/comparison.png`.

## What's in here

```
run.py                    # run the whole thing
app.py                    # Streamlit demo
requirements.txt
quantum_finance_predictor_colab.py   # copy-paste version for Colab
src/
  data.py                 # downloads prices with yfinance, synthetic fallback if offline
  indicators.py           # RSI, MACD, Bollinger %B
  sentiment.py            # FinBERT, with a simple lexicon fallback
  features.py             # merges price + sentiment, builds the 4 features
  classical.py            # LogReg / Random Forest / SVM
  quantum_model.py        # QSVC + VQC
  evaluate.py             # accuracy, F1, confusion matrix, chart
data/
  aapl_prices.csv         # real AAPL prices, 2023–2025
  dataset.csv             # ready-to-use dataset, 751 rows
  sample_headlines.csv    # sample headlines for FinBERT
notebooks/
  Quantum_Finance_Predictor_Colab.ipynb
```

## What I'd do next

- Try more tickers, not just AAPL
- Walk-forward validation instead of one split
- Try a different feature map, and see if it changes anything
- Get real dated headlines for the full period, instead of samples

## A quick note

This is a learning project, not investment advice. It's about comparing models fairly, not about picking stocks.

Built with Python, Qiskit, Qiskit Machine Learning + Aer, FinBERT (`ProsusAI/finbert`), yfinance, scikit-learn, and Streamlit.





Python 3.10+, Qiskit + Qiskit Machine Learning + Qiskit Aer, transformers (FinBERT: `ProsusAI/finbert`), torch, yfinance, pandas, numpy, scikit-learn, Streamlit, matplotlib.
