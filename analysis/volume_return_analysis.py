import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(
    "data/processed/historical_market.csv",
    parse_dates=["Date"]
)

# taking the absolute value of daily returns
# because we are interested in the magnitude of
# price movements regardless of their direction
data["absolute_return"] = abs(data["gme_return"])

# removing observations with missing values
subset = data.dropna(
    subset=["relative_volume", "absolute_return"]
)

# calculating the correlation between relative
# trading volume and the magnitude of daily returns
pearson_corr = subset["relative_volume"].corr(
    subset["absolute_return"]
)

# also calculating spearman correlation since
# our dataset contains extreme observations
spearman_corr = subset["relative_volume"].corr(
    subset["absolute_return"],
    method="spearman"
)

print("Pearson correlation:", pearson_corr)
print("Spearman correlation:", spearman_corr)

# separating january observations from
# the rest of our historical dataset
event = subset[
    (subset["Date"] >= "2021-01-01") &
    (subset["Date"] < "2021-02-01")
]

other = subset[
    (subset["Date"] < "2021-01-01") |
    (subset["Date"] >= "2021-02-01")
]

plt.figure(figsize=(10, 6))

plt.scatter(
    other["relative_volume"],
    other["absolute_return"] * 100,
    alpha=0.6,
    label="Outside January 2021"
)

plt.scatter(
    event["relative_volume"],
    event["absolute_return"] * 100,
    alpha=0.8,
    label="January 2021"
)

plt.xlabel("Relative Trading Volume")
plt.ylabel("Absolute Daily Return (%)")

plt.title(
    "Relationship Between Trading Volume and Price Movements"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/figures/volume_return_relationship.png",
    dpi=200
)

plt.show()