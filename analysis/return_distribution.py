import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv(
    "data/processed/historical_market.csv",
    parse_dates=["Date"]
)

# dividing the dataset into our three analysis periods
pre_event = data[
    data["Date"] < "2021-01-01"
]

event = data[
    (data["Date"] >= "2021-01-01") &
    (data["Date"] < "2021-02-01")
]

post_event = data[
    data["Date"] >= "2021-02-01"
]

# using the same bins across all three periods
# so that the distributions are comparable
bins = np.linspace(
    data["gme_return"].min() * 100,
    data["gme_return"].max() * 100,
    25
)

plt.figure(figsize=(10, 6))

for period, label in [

    (pre_event, "Pre-event"),
    (event, "Event"),
    (post_event, "Post-event")

]:

    returns = period["gme_return"].dropna() * 100

    # using density instead of frequency because
    # each period has a different number of observations
    plt.hist(
        returns,
        bins=bins,
        density=True,
        alpha=0.4,
        label=label
    )

plt.axvline(
    0,
    linestyle="--",
    label="Zero Return"
)

plt.xlabel("Daily Return (%)")
plt.ylabel("Probability Density")

plt.title(
    "Distribution of GameStop Daily Returns"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/figures/return_distribution.png",
    dpi=200
)

plt.show()