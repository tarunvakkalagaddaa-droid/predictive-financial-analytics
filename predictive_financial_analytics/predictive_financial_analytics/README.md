# Predictive Financial Analytics

Forecasts the next trading day's closing price of a stock using machine learning.

## How to run
Requires Python 3.9 or newer.

    pip install -r requirements.txt
    python main.py

To use your own data (at least 100 rows, with `Date` and `Close` columns):

    python main.py --file path/to/your_data.csv

## Files
| File | Purpose |
|---|---|
| main.py | Loads data, builds features, trains, evaluates, forecasts, plots |
| generate_data.py | Recreates the sample data |
| data/sample_stock.csv | **Synthetic** sample data, not a real stock |
| output/ | Created on each run: metrics.csv and prediction_chart.png |

## How it works
1. **Features:** recent returns, moving-average ratios, volatility, RSI.
2. **Target:** next day's return, converted back to a price.
3. **Models:** Linear Regression and Random Forest, compared with a
   "no change" baseline.
4. **Testing:** trained on the first 80% of the timeline, tested on the last 20%.

## Reading the results
- MAE / RMSE: average price error (lower is better).
- R2: looks high for price series even with little real skill, so compare
  MAE and RMSE with the baseline.
- Direction %: how often up/down was predicted correctly (50% is a coin toss).

The sample data is random, so no model can be expected to beat the baseline on it.
This project is for learning only and is not investment advice.

## Possible improvements
Real market data, more indicators, walk-forward validation, LSTM models, a web dashboard.
