import yfinance as yf
import pandas as pd
from pathlib import Path

TICKERS = ["NVDA", "JPM", "JNJ", "SPY"]
START_DATE = "2010-01-01"
END_DATE = "2025-12-31"

OUTPUT_DIR = Path(__file__).parent / "raw"


def download_ticker(ticker: str):
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    return df.dropna()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for ticker in TICKERS:
        print(f"Downloading {ticker}")
        df = download_ticker(ticker)
        out_path = OUTPUT_DIR / f"{ticker}.csv"
        df.to_csv(out_path)
        print(f"Saved {ticker} to {out_path}")


if __name__ == "__main__":
    main()
