import pandas as pd

# Load observed sales
df = pd.read_csv("../data/observed_sales.csv")

# Sort
df = df.sort_values(
    ["store_id", "article_id", "week"]
)

# -----------------------
# Last Value Baseline
# -----------------------

df["last_value_forecast"] = (
    df.groupby(
        ["store_id", "article_id"]
    )["observed_sales"]
    .shift(1)
)

# -----------------------
# 8-week Moving Average
# -----------------------

df["moving_avg_forecast"] = (
    df.groupby(
        ["store_id", "article_id"]
    )["observed_sales"]
    .transform(
        lambda x:
        x.shift(1)
         .rolling(8)
         .mean()
    )
)

# -----------------------
# Seasonal Naive
# -----------------------

df["seasonal_naive_forecast"] = (
    df.groupby(
        ["store_id", "article_id"]
    )["observed_sales"]
    .shift(52)
)

# Save

df.to_csv(
    "../data/baselines.csv",
    index=False
)

print(df.head())

print()
print("Baselines created successfully!")