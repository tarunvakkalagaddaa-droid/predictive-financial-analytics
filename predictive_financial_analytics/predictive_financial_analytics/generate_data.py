"""Create a synthetic (made-up) stock price file for testing the project."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.bdate_range("2021-01-01", periods=1000)
close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(dates))))
volume = rng.integers(100_000, 1_000_000, len(dates))

path = Path(__file__).parent / "data" / "sample_stock.csv"
path.parent.mkdir(exist_ok=True)
pd.DataFrame({"Date": dates, "Close": close.round(2), "Volume": volume}).to_csv(path, index=False)
print(f"Saved {path}")
