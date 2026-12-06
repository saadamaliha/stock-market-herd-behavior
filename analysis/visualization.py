import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

FIGURE_DIR = Path("results/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def mark_event_period():
    """
    Highlights January 2021 in our historical graphs.
    """

    plt.axvspan(
        pd.Timestamp("2021-01-01"),
        pd.Timestamp("2021-02-01"),
        alpha=0.15,
        label="January 2021"
    )


def plot_normalized_prices(data):
    """
    Compares GME's price performance with the S&P 500
    using a common starting value of 100.
    """

    plt.figure(figsize=(11, 6))

    plt.plot(
        data["Date"],
        data["gme_index"],
        label="GameStop"
    )

    plt.plot(
        data["Date"],
        data["market_index"],
        label="S&P 500"
    )

    mark_event_period()

    plt.title("GameStop vs. S&P 500")
    plt.xlabel("Date")
    plt.ylabel("Normalized Price (Dec 1 = 100)")

    # using a log scale because GME's price movements
    # may be substantially larger than the market's
    plt.yscale("log")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "normalized_prices.png",
        dpi=200
    )

    plt.close()


def plot_volatility(data):
    """
    Compares the rolling realized volatility of GME
    with the volatility of the broader market.
    """

    plt.figure(figsize=(11, 6))

    plt.plot(
        data["Date"],
        data["gme_volatility"] * 100,
        label="GameStop"
    )

    plt.plot(
        data["Date"],
        data["market_volatility"] * 100,
        label="S&P 500"
    )

    mark_event_period()

    plt.title("20-Day Rolling Realized Volatility")
    plt.xlabel("Date")
    plt.ylabel("Annualized Volatility (%)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "historical_volatility.png",
        dpi=200
    )

    plt.close()


def plot_relative_volume(data):
    """
    Identifies periods of unusually high trading
    activity relative to the previous 20 days.
    """

    plt.figure(figsize=(11, 6))

    plt.bar(
        data["Date"],
        data["relative_volume"],
        label="Relative trading volume"
    )

    # a value of 1 indicates normal trading activity
    # relative to our historical volume benchmark
    plt.axhline(
        1,
        linestyle="--",
        label="Historical average"
    )

    mark_event_period()

    plt.title("GameStop Relative Trading Volume")
    plt.xlabel("Date")
    plt.ylabel("Multiple of Prior 20-Day Average")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "relative_volume.png",
        dpi=200
    )

    plt.close()


def plot_drawdown(data):
    """
    Shows the percentage decline from GME's
    previous highest price.
    """

    plt.figure(figsize=(11, 6))

    plt.plot(
        data["Date"],
        data["drawdown"] * 100
    )

    mark_event_period()

    plt.title("GameStop Drawdown")
    plt.xlabel("Date")
    plt.ylabel("Drawdown (%)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "historical_drawdown.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    data = pd.read_csv(
        "data/processed/historical_market.csv",
        parse_dates=["Date"]
    )

    plot_normalized_prices(data)
    plot_volatility(data)
    plot_relative_volume(data)
    plot_drawdown(data)

    print("Finished generating historical figures.")