#!/usr/bin/env python3
"""Full pipeline: data -> FinBERT -> features -> classical + quantum -> results/

Usage:
  python run.py --ticker AAPL --start 2023-01-01 --end 2025-12-31 --quantum qsvc
  python run.py --ticker AAPL --quantum none        # classical only, fast
  python run.py --ticker AAPL --quantum vqc --max-quantum-train 150
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.classical import train_classical
from src.data import download_prices
from src.evaluate import save_results, score_model
from src.features import FEATURES, build_dataset, time_split
from src.sentiment import daily_sentiment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--headlines", default="data/sample_headlines.csv")
    p.add_argument("--quantum", choices=["none", "qsvc", "vqc", "both"], default="qsvc")
    p.add_argument("--max-quantum-train", type=int, default=300,
                   help="Cap quantum train rows — QSVC kernel is O(n^2) on a simulator.")
    p.add_argument("--test-size", type=float, default=0.2)
    args = p.parse_args()

    print(f"[1/5] Downloading {args.ticker} prices {args.start} to {args.end} …")
    prices = download_prices(args.ticker, args.start, args.end)
    print(f"      {len(prices)} trading days")

    print(f"[2/5] Scoring headlines from {args.headlines} …")
    headlines = pd.read_csv(args.headlines)
    headlines["Date"] = pd.to_datetime(headlines["Date"]).dt.date
    daily = daily_sentiment(headlines)
    print(f"      {len(daily)} days with sentiment, source: "
          f"{'finbert' if 'finbert' in str(headlines.columns) else 'see sentiment.py'}")

    print("[3/5] Building 4 features + target …")
    df = build_dataset(prices, daily)
    train, test = time_split(df, test_size=args.test_size)
    print(f"      train={len(train)} test={len(test)}  "
          f"base rate (up days in test)={test['target'].mean():.3f}")

    # Scale on train only. macd_norm is z-scored here; other features are
    # already 0-1 / clipped, but StandardScaler keeps quantum + SVM happy.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURES].values)
    X_test = scaler.transform(test[FEATURES].values)
    X_train = np.clip(X_train, -3, 3)
    X_test = np.clip(X_test, -3, 3)
    y_train, y_test = train["target"].values, test["target"].values

    results = []
    print("[4/5] Classical baselines …")
    for name, (model, t) in train_classical(X_train, y_train).items():
        r = score_model(name, model, X_test, y_test, t)
        results.append(r)
        print(f"      {name}: acc={r['accuracy']:.3f} f1={r['f1']:.3f} ({t:.1f}s)")

    if args.quantum in ("qsvc", "both"):
        from src.quantum_model import train_qsvc

        n = min(args.max_quantum_train, len(X_train))
        # Take the *most recent* n train rows, to stay time-ordered
        print(f"[5/5] QSVC (quantum kernel) on {n} train rows …")
        model, t = train_qsvc(X_train[-n:], y_train[-n:])
        r = score_model("QSVC (quantum)", model, X_test, y_test, t)
        results.append(r)
        print(f"      QSVC (quantum): acc={r['accuracy']:.3f} f1={r['f1']:.3f} ({t:.1f}s)")

    if args.quantum in ("vqc", "both"):
        from src.quantum_model import train_vqc

        n = min(150, len(X_train))
        print(f"[5/5] VQC on {n} train rows (slow — stretch goal) …")
        model, t = train_vqc(X_train[-n:], y_train[-n:])
        r = score_model("VQC (quantum)", model, X_test, y_test, t)
        results.append(r)
        print(f"      VQC (quantum): acc={r['accuracy']:.3f} f1={r['f1']:.3f} ({t:.1f}s)")

    save_results(results)
    print("\nSaved results/metrics.json and results/comparison.png")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
