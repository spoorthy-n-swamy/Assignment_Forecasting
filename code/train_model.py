import pandas as pd
from xgboost import XGBRegressor

# --------------------
# Load data
# --------------------

df = pd.read_csv("../data/observed_sales.csv")

# Sort
df = df.sort_values(
    ["store_id", "article_id", "week"]
)

# --------------------
# Lag features
# --------------------

for lag in [1,2,4,8]:

    df[f"lag_{lag}"] = (
        df.groupby(
            ["store_id","article_id"]
        )["observed_sales"]
        .shift(lag)
    )

# --------------------
# Rolling mean
# --------------------

df["rolling_mean_8"] = (
    df.groupby(
        ["store_id","article_id"]
    )["observed_sales"]
    .transform(
        lambda x:
        x.shift(1)
         .rolling(8)
         .mean()
    )
)

# Drop NaNs
df = df.dropna()

# --------------------
# Features
# --------------------

features = [
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "rolling_mean_8",
    "promo_flag",
    "discount_pct",
    "current_price",
    "in_stock_flag"
]

X = df[features]

y = df["observed_sales"]

# --------------------
# Train model
# --------------------

model = XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

model.fit(X,y)

# --------------------
# Predictions
# --------------------

df["xgb_prediction"] = model.predict(X)

# Save

df.to_csv(
    "../data/xgb_predictions.csv",
    index=False
)

print(df[
    [
        "observed_sales",
        "xgb_prediction"
    ]
].head())

print()
print("XGBoost model trained successfully!")