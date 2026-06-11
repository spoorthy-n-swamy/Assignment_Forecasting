import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt

# Load prediction file
df = pd.read_csv("../data/xgb_predictions.csv")

# -----------------------
# Prediction vs Actual
# -----------------------

plt.figure(figsize=(10,5))

plt.plot(
    df["observed_sales"][:200],
    label="Actual"
)

plt.plot(
    df["xgb_prediction"][:200],
    label="Prediction"
)

plt.xlabel("Samples")
plt.ylabel("Demand")
plt.title("Prediction vs Actual")

plt.legend()

plt.savefig(
    "../report_prediction_vs_actual.png"
)

plt.close()

# -----------------------
# Error Distribution
# -----------------------

error = (
    df["observed_sales"]
    - df["xgb_prediction"]
)

plt.figure(figsize=(8,5))

plt.hist(
    error,
    bins=30
)

plt.title(
    "Prediction Error Distribution"
)

plt.savefig(
    "../report_error_distribution.png"
)

plt.close()

print("Plots generated successfully!")