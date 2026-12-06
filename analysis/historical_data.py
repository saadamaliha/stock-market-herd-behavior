import pandas as pd
import yfinance as yf
from pathlib import Path

# setting the dates for our analysis
# starting from november so that we have enough
# observations for calculating rolling statistics
START_DATE = "2020-11-01"
END_DATE = "2021-04-01"

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_gme():
    """
    Downloads historical stock price and volume data
    for GameStop from Yahoo Finance.
    """

    gme = yf.download(
        "GME",
        start=START_DATE,
        end=END_DATE,
        auto_adjust=False,
        multi_level_index=False,
        progress=False
    )

    # checking whether we actually received any data
    if gme.empty:
        raise ValueError("No GME data was downloaded.")

    # converting the date index into a separate column
    gme = gme.reset_index()

    # saving the original dataset before making any changes
    gme.to_csv(RAW_DIR / "gme.csv", index=False)

    return gme


def download_fred(series_id):
    """
    Downloads daily observations for a given FRED series.
    """

    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}"
        f"&cosd={START_DATE}"
        "&coed=2021-03-31"
    )

    data = pd.read_csv(url)

    # renaming columns so that all datasets
    # have a consistent date column
    data.columns = ["Date", series_id]

    # converting dates to datetime format
    data["Date"] = pd.to_datetime(data["Date"])

    # FRED may contain missing values for days
    # when the market was closed
    data[series_id] = pd.to_numeric(
        data[series_id],
        errors="coerce"
    )

    data.to_csv(
        RAW_DIR / f"{series_id.lower()}.csv",
        index=False
    )

    return data


if __name__ == "__main__":

    gme = download_gme()
    sp500 = download_fred("SP500")
    vix = download_fred("VIXCLS")

    print("GME observations:", len(gme))
    print("S&P 500 observations:", len(sp500))
    print("VIX observations:", len(vix))

    print("\nFirst five GME observations:")
    print(gme.head())

    print("\nFinished downloading historical data.")