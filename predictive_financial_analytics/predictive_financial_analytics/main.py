"""Predictive Financial Analytics: forecast the next day's stock closing price.

Usage:
    python main.py                      # uses the bundled sample data
    python main.py --file my_data.csv   # CSV with Date and Close columns
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).parent
FEATURES = ["return_1", "return_2", "return_5", "ma_ratio_5", "ma_ratio_20",
            "volatility_10", "rsi_14"]


def load_data(path):
    """Read the CSV, check its columns, and sort by date."""
    df = pd.read_csv(path)
    missing = {"Date", "Close"} - set(df.columns)
    if missing:
        raise SystemExit(f"Missing column(s) in {path}: {', '.join(sorted(missing))}")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    if len(df) < 100:
        raise SystemExit("Need at least 100 rows of data.")
    return df


def add_features(df):
    """Build indicators that use only information available up to each day."""
    df = df.copy()
    close = df["Close"]
    for n in (1, 2, 5):
        df[f"return_{n}"] = close.pct_change(n)
    for n in (5, 20):
        df[f"ma_ratio_{n}"] = close / close.rolling(n).mean() - 1
    df["volatility_10"] = df["return_1"].rolling(10).std()

    change = close.diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = -change.clip(upper=0).rolling(14).mean()
    df["rsi_14"] = 100 * gain / (gain + loss)

    df["target"] = close.shift(-1) / close - 1  # next day's return
    return df


def evaluate(actual, predicted, previous):
    """Error measures on price, plus how often the direction was right."""
    moved_up = actual > previous
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Direction %": np.mean((predicted > previous) == moved_up) * 100,
    }


def main():
    parser = argparse.ArgumentParser(description="Predictive Financial Analytics")
    parser.add_argument("--file", default=BASE_DIR / "data" / "sample_stock.csv")
    args = parser.parse_args()

    data = add_features(load_data(args.file))
    usable = data.dropna(subset=FEATURES + ["target"])

    # Time-ordered split: train on the past, test on the most recent 20%.
    split = int(len(usable) * 0.8)
    train, test = usable.iloc[:split], usable.iloc[split:]

    previous = test["Close"].to_numpy()
    actual = previous * (1 + test["target"].to_numpy())

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=10, random_state=42),
    }

    # Baseline: tomorrow's price equals today's price.
    baseline = evaluate(actual, previous, previous)
    baseline["Direction %"] = np.nan  # it never predicts a direction
    results = {"Baseline (no change)": baseline}

    predictions = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train["target"])
        predictions[name] = previous * (1 + model.predict(test[FEATURES]))
        results[name] = evaluate(actual, predictions[name], previous)

    table = pd.DataFrame(results).T
    print("\nModel performance on unseen data")
    print(table.round(3).to_string(na_rep="-"))

    # Forecast the day after the last row, using all labelled data.
    latest = data.iloc[[-1]]
    last_close = latest["Close"].iloc[0]
    print(f"\nLast date: {latest['Date'].iloc[0].date()}  Close: {last_close:.2f}")
    print("Forecast for the next trading day:")
    for name, model in models.items():
        model.fit(usable[FEATURES], usable["target"])
        change = model.predict(latest[FEATURES])[0]
        print(f"  {name:18s} {last_close * (1 + change):.2f} ({change:+.2%})")

    out = BASE_DIR / "output"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "metrics.csv")

    # Each prediction is for the trading day after its feature row.
    target_dates = data["Date"].shift(-1).loc[test.index]
    plt.figure(figsize=(12, 6))
    plt.plot(target_dates, actual, label="Actual", color="black")
    for name, values in predictions.items():
        plt.plot(target_dates, values, label=name, alpha=0.7)
    plt.title("Actual vs Predicted Closing Price (test period)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "prediction_chart.png", dpi=150)
    print(f"\nChart and metrics saved in: {out}")


if __name__ == "__main__":
    main()
