import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# ---------------------
# Load files
# ---------------------

baseline_df = pd.read_csv("../data/baselines.csv")
croston_df = pd.read_csv("../data/croston_predictions.csv")
xgb_df = pd.read_csv("../data/xgb_predictions.csv")

# ---------------------
# RMSE helper
# ---------------------

def rmse(y_true, y_pred):

    n = min(len(y_true), len(y_pred))

    y_true = y_true.tail(n).reset_index(drop=True)
    y_pred = y_pred.tail(n).reset_index(drop=True)

    return np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

# ---------------------
# Actual values
# ---------------------

y_true = xgb_df["observed_sales"]

# ---------------------
# Results
# ---------------------

results = {

    "Last Value":
        rmse(
            y_true,
            baseline_df["last_value_forecast"].dropna()
        ),

    "Moving Average":
        rmse(
            y_true,
            baseline_df["moving_avg_forecast"].dropna()
        ),

    "Seasonal Naive":
        rmse(
            y_true,
            baseline_df["seasonal_naive_forecast"].dropna()
        ),

    "Croston":
        rmse(
            y_true,
            croston_df["croston_forecast"]
        ),

    "XGBoost":
        rmse(
            y_true,
            xgb_df["xgb_prediction"]
        )
}

# ---------------------
# Print results
# ---------------------

print("\n===== MODEL COMPARISON =====\n")

for model, score in results.items():

    print(f"{model:<20} RMSE = {score:.3f}")

print()

best_model = min(
    results,
    key=results.get
)

print("Best model:", best_model)