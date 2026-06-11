import numpy as np
import pandas as pd

# -------------------
# CONFIG
# -------------------
SEED = 42
np.random.seed(SEED)

NUM_STORES = 40
NUM_ARTICLES = 150
NUM_WEEKS = 130

# -------------------
# IDs
# -------------------
stores = [f"Store_{i}" for i in range(1, NUM_STORES + 1)]
articles = [f"Article_{i}" for i in range(1, NUM_ARTICLES + 1)]
weeks = np.arange(1, NUM_WEEKS + 1)

# -------------------
# Store factors
# -------------------
store_factors = {store: np.random.uniform(0.8, 1.5) for store in stores}

# -------------------
# Article properties
# -------------------
article_base_rate = {article: np.random.uniform(2, 15) for article in articles}
elasticity = {article: np.random.uniform(-2.5, -0.5) for article in articles}
base_price = {article: np.random.uniform(500, 5000) for article in articles}

# -------------------
# Demand regimes
# -------------------
article_regime = {}
for i, article in enumerate(articles):
    if i < 37:
        article_regime[article] = "smooth"
    elif i < 74:
        article_regime[article] = "erratic"
    elif i < 112:
        article_regime[article] = "intermittent"
    else:
        article_regime[article] = "lumpy"

# -------------------
# Lifecycle (cold start / discontinued)
# -------------------
cold_start_articles = set(
    np.random.choice(articles, size=int(0.15 * NUM_ARTICLES), replace=False)
)
remaining_articles = list(set(articles) - cold_start_articles)

discontinued_articles = set(
    np.random.choice(remaining_articles, size=int(0.10 * NUM_ARTICLES), replace=False)
)

launch_week = {article: np.random.randint(20, 80) for article in cold_start_articles}
end_week = {article: np.random.randint(80, 120) for article in discontinued_articles}

rows = []

# -------------------
# Generate data
# -------------------
for store in stores:
    for article in articles:
        trend = np.random.uniform(-0.002, 0.002)

        for week in weeks:
            # Cold start: skip weeks before item is launched
            if article in cold_start_articles and week < launch_week[article]:
                continue

            # Discontinued: skip weeks after item is discontinued
            if article in discontinued_articles and week > end_week[article]:
                continue

            # Seasonality
            seasonality = 1.3 if 48 <= (week % 52) <= 52 else 1.0

            # Promotion
            promo_flag = np.random.rand() < 0.08
            if promo_flag:
                discount_pct = np.random.uniform(0.1, 0.4)
            else:
                discount_pct = 0.0

            # Current price
            current_price = base_price[article] * (1 - discount_pct)

            # Price ratio
            price_ratio = current_price / base_price[article]

            # Promotion effect (elasticity is negative)
            promo_multiplier = price_ratio ** elasticity[article]

            # Trend factor
            trend_factor = 1 + trend * week

            # Mean demand
            demand_mean = (
                article_base_rate[article]
                * store_factors[store]
                * seasonality
                * trend_factor
                * promo_multiplier
            )
            demand_mean = max(demand_mean, 0.1)

            regime = article_regime[article]

            # -------------------
            # Demand generation (negative binomial)
            # -------------------
            # Using a fixed dispersion mapping per regime for simplicity.
            if regime == "smooth":
                dispersion = 5
            elif regime == "erratic":
                dispersion = 5
                # extra noise in mean
                demand_mean = demand_mean * np.random.uniform(0.5, 2.0)
                demand_mean = max(demand_mean, 0.1)
            elif regime == "intermittent":
                dispersion = 5
                if np.random.rand() < 0.7:
                    true_demand = 0
                    rows.append(
                        [
                            store,
                            article,
                            regime,
                            week,
                            true_demand,
                            0,
                            promo_flag,
                            discount_pct,
                            current_price,
                            0,
                        ]
                    )
                    continue
            else:  # lumpy
                dispersion = 5
                if np.random.rand() < 0.7:
                    true_demand = 0
                    rows.append(
                        [
                            store,
                            article,
                            regime,
                            week,
                            true_demand,
                            0,
                            promo_flag,
                            discount_pct,
                            current_price,
                            0,
                        ]
                    )
                    continue
                # extra noise in mean
                demand_mean = demand_mean * np.random.uniform(0.3, 3.0)
                demand_mean = max(demand_mean, 0.1)

            # Convert mean + dispersion to NB parameters
            p = dispersion / (dispersion + demand_mean)
            true_demand = np.random.negative_binomial(dispersion, p)

            # -------------------
            # Stockout simulation
            # -------------------
            stockout = np.random.rand() < 0.08
            if stockout:
                stock = max(0, int(true_demand * np.random.uniform(0.3, 0.8)))
            else:
                stock = true_demand + np.random.randint(0, 10)

            observed_sales = min(true_demand, stock)
            in_stock_flag = 1 if stock >= true_demand else 0

            rows.append(
                [
                    store,
                    article,
                    regime,
                    week,
                    true_demand,
                    observed_sales,
                    promo_flag,
                    discount_pct,
                    current_price,
                    in_stock_flag,
                ]
            )

# -------------------
# Create dataframe
# -------------------
columns = [
    "store_id",
    "article_id",
    "regime",
    "week",
    "true_demand",
    "observed_sales",
    "promo_flag",
    "discount_pct",
    "current_price",
    "in_stock_flag",
]

df = pd.DataFrame(rows, columns=columns)

print(df.head())
print()
print("Rows generated =", len(df))

# -------------------------
# Save observed sales
# -------------------------
observed_df = df.drop(columns=["true_demand"])
observed_df.to_csv("../data/observed_sales.csv", index=False)

# -------------------------
# Save hidden truth
# -------------------------
truth_df = df[["store_id", "article_id", "week", "true_demand"]]
truth_df.to_csv("../ground_truth/true_demand.csv", index=False)

print()
print("CSV files saved successfully!")
print("Cold start articles =", len(cold_start_articles))
print("Discontinued articles =", len(discontinued_articles))

