import pandas as pd
import numpy as np

# -----------------------
# Load data
# -----------------------

df = pd.read_csv("../data/observed_sales.csv")

df = df.sort_values(
    ["store_id", "article_id", "week"]
)

# -----------------------
# Croston function
# -----------------------

def croston(series, alpha=0.1):

    demand = np.array(series)

    n = len(demand)

    forecast = np.zeros(n)

    q = 0
    a = 0
    p = 1

    first = np.argmax(demand > 0)

    if demand[first] == 0:
        return forecast

    q = demand[first]
    a = 1

    forecast[:first+1] = q / a

    interval = 1

    for t in range(first + 1, n):

        if demand[t] > 0:

            q = alpha * demand[t] + (1 - alpha) * q

            a = alpha * interval + (1 - alpha) * a

            interval = 1

        else:

            interval += 1

        forecast[t] = q / a

    return forecast

# -----------------------
# Apply per product-store
# -----------------------

df["croston_forecast"] = (
    df.groupby(
        ["store_id", "article_id"]
    )["observed_sales"]
    .transform(croston)
)

# Save

df.to_csv(
    "../data/croston_predictions.csv",
    index=False
)

print(
    df[
        [
            "observed_sales",
            "croston_forecast"
        ]
    ].head()
)

print()
print("Croston baseline created successfully!")