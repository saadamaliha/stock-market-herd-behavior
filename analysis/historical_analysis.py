import pandas as pd
import numpy as np
from pathlib import Path


def prepare_data():
    """
    Cleans and merges GME, S&P 500, and VIX data
    based on their trading dates.
    """

    gme = pd.read_csv("data/raw/gme.csv")
    sp500 = pd.read_csv("data/raw/sp500.csv")
    vix = pd.read_csv("data/raw/vixcls.csv")

    # converting the date columns into the same format
    for df in [gme, sp500, vix]:

        df["Date"] = pd.to_datetime(df["Date"])

        # removing any duplicate dates
        df.drop_duplicates(
            subset="Date",
            inplace=True
        )

    # renaming the columns that we need for our analysis
    gme = gme.rename(columns={
        "Adj Close": "gme_price",
        "Volume": "gme_volume"
    })

    sp500 = sp500.rename(columns={
        "SP500": "market_price"
    })

    vix = vix.rename(columns={
        "VIXCLS": "vix"
    })

    # only keeping the columns needed for the analysis
    gme = gme[["Date", "gme_price", "gme_volume"]]

    # merging datasets using trading dates
    # using an inner join because we want observations
    # for which all three datasets have available data
    data = gme.merge(sp500, on="Date", how="inner")
    data = data.merge(vix, on="Date", how="inner")

    # converting financial variables to numeric values
    numeric_cols = [
        "gme_price",
        "gme_volume",
        "market_price",
        "vix"
    ]

    for col in numeric_cols:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(subset=numeric_cols)

    # removing invalid price and volume observations
    data = data[
        (data["gme_price"] > 0) &
        (data["market_price"] > 0) &
        (data["gme_volume"] >= 0)
    ]

    # sorting by date before calculating returns
    data = data.sort_values("Date")
    data = data.reset_index(drop=True)

    return data

def calculate_metrics(data):
    """
    Calculates daily returns, volatility, cumulative
    returns, relative volume, and drawdown.
    """

    data = data.copy()

    # calculating daily percentage returns
    data["gme_return"] = data["gme_price"].pct_change()

    data["market_return"] = (
        data["market_price"].pct_change()
    )

    # calculating log returns for volatility analysis
    data["gme_log_return"] = np.log(
        data["gme_price"] /
        data["gme_price"].shift(1)
    )

    data["market_log_return"] = np.log(
        data["market_price"] /
        data["market_price"].shift(1)
    )

    # calculating how much GME outperformed or
    # underperformed the broader market each day
    data["market_adjusted_return"] = (
        data["gme_return"] - data["market_return"]
    )

    # calculating 20-day rolling annualized volatility
    # multiplying by sqrt(252) because there are
    # approximately 252 trading days in a year
    data["gme_volatility"] = (
        data["gme_log_return"]
        .rolling(20)
        .std()
        * np.sqrt(252)
    )

    data["market_volatility"] = (
        data["market_log_return"]
        .rolling(20)
        .std()
        * np.sqrt(252)
    )

    # comparing today's volume to the average volume
    # over the previous 20 trading days
    # using shift(1) so today's volume is not included
    # in its own historical benchmark
    data["average_volume"] = (
        data["gme_volume"]
        .shift(1)
        .rolling(20)
        .mean()
    )

    data["relative_volume"] = (
        data["gme_volume"] /
        data["average_volume"]
    )

    # selecting the actual period of interest
    # after calculating rolling statistics
    data = data[
        data["Date"] >= "2020-12-01"
    ].copy()

    # normalizing both GME and the S&P 500 to 100
    # so that we can compare their price performance
    data["gme_index"] = (
        data["gme_price"] /
        data["gme_price"].iloc[0]
    ) * 100

    data["market_index"] = (
        data["market_price"] /
        data["market_price"].iloc[0]
    ) * 100

    # cumulative returns relative to december 1
    data["gme_cumulative_return"] = (
        data["gme_index"] / 100 - 1
    )

    data["market_cumulative_return"] = (
        data["market_index"] / 100 - 1
    )

    # calculating the highest price reached up to
    # each point in time
    data["running_peak"] = (
        data["gme_price"].cummax()
    )

    # calculating the decline from the previous peak
    data["drawdown"] = (
        data["gme_price"] /
        data["running_peak"] - 1
    )

    return data

def summarize_periods(data):
    """
    Compares financial market conditions before,
    during, and after the January 2021 event.
    """

    data = data.copy()

    # dividing our observations into three periods
    conditions = [
        data["Date"] < "2021-01-01",
        data["Date"] < "2021-02-01"
    ]

    periods = [
        "Pre-event",
        "Event"
    ]

    data["period"] = np.select(
        conditions,
        periods,
        default="Post-event"
    )

    # calculating the running peak separately for each
    # period instead of using the entire dataset
    data["period_peak"] = (
        data.groupby("period")["gme_price"].cummax()
    )

    # calculating drawdown relative to the highest
    # price reached within that specific period
    data["period_drawdown"] = (
        data["gme_price"] / data["period_peak"] - 1
    )

    # taking the absolute value of daily returns
    # because we want to measure the magnitude of price
    # movements regardless of their direction
    data["absolute_return"] = abs(data["gme_return"])

    summary = data.groupby(
        "period",
        sort=False
    ).agg(

        trading_days=("Date", "count"),

        # return metrics
        mean_daily_return=("gme_return", "mean"),

        median_daily_return=("gme_return", "median"),

        daily_return_std=("gme_return", "std"),

        highest_daily_return=("gme_return", "max"),

        lowest_daily_return=("gme_return", "min"),

        # calculating compounded returns for each period
        # instead of simply adding daily returns
        cumulative_return=(
            "gme_return",
            lambda x: (1 + x.dropna()).prod() - 1
        ),

        # calculating the cumulative return of the
        # broader market over the same period
        market_cumulative_return=(
            "market_return",
            lambda x: (1 + x.dropna()).prod() - 1
        ),

        # calculating how much GME outperformed or
        # underperformed the market on an average day
        mean_market_adjusted_return=(
            "market_adjusted_return", "mean"
        ),

        # trading volume metrics
        mean_volume=("gme_volume", "mean"),

        mean_relative_volume=("relative_volume", "mean"),

        max_relative_volume=("relative_volume", "max"),

        # volatility metrics
        mean_vix=("vix", "mean"),

        mean_rolling_volatility=("gme_volatility", "mean"),

        # calculating annualized volatility using only
        # returns from the respective period
        period_annualized_volatility=(
            "gme_log_return",
            lambda x: x.std() * np.sqrt(252)
        ),

        # calculating annualized market volatility
        # to compare GME's risk against market risk
        market_annualized_volatility=(
            "market_log_return",
            lambda x: x.std() * np.sqrt(252)
        ),

        # measuring drawdown relative to the running
        # peak across the entire analysis period
        maximum_drawdown=("drawdown", "min"),

        # measuring drawdown relative to the highest
        # price reached within each individual period
        within_period_max_drawdown=(
            "period_drawdown", "min"
        )

    )

    # calculating the difference between GME's
    # cumulative return and the market's cumulative return
    summary["cumulative_return_difference"] = (
        summary["cumulative_return"] -
        summary["market_cumulative_return"]
    )

    # calculating how many times more volatile
    # GME was compared to the broader market
    summary["volatility_ratio"] = (
        summary["period_annualized_volatility"] /
        summary["market_annualized_volatility"]
    )

    # calculating the correlation between relative
    # trading volume and the magnitude of daily returns
    # separately for each period
    summary["volume_return_correlation"] = (
        data.groupby("period", sort=False)[
            ["relative_volume", "absolute_return"]
        ]
        .corr()
        .xs("relative_volume", level=1)["absolute_return"]
    )
    # calculating spearman correlation to check whether
    # our findings are sensitive to extreme observations
    # unlike pearson correlation, spearman uses the
    # ranks of the observations instead of their values

    summary["spearman_volume_return_correlation"] = (
        data.groupby("period", sort=False)[
            ["relative_volume", "absolute_return"]
        ]
        .corr(method="spearman")
        .xs("relative_volume", level=1)["absolute_return"]
    )

    # checking whether the decrease in correlation
    # is affected by our rolling volume benchmark

    summary["raw_volume_return_correlation"] = (
        data.groupby("period", sort=False)[
            ["gme_volume", "absolute_return"]
        ]
        .corr()
        .xs("gme_volume", level=1)["absolute_return"]
    )
    return summary


if __name__ == "__main__":

    data = prepare_data()
    data = calculate_metrics(data)

    summary = summarize_periods(data)

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("results").mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        "data/processed/historical_market.csv",
        index=False
    )

    summary.to_csv(
        "results/historical_summary.csv"
    )

    print("\nHistorical market summary:")
    print(summary.round(4).to_string())