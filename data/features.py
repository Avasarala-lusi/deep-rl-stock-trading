import numpy as np
import pandas as pd
from pathlib import Path


def compute_features(df):
    result = df.copy()

    close = df["Close"]
    volume = df["Volume"]

    # Simple Moving Average (SMA) Ratio
    sma20 = close.rolling(20).mean()
    result["price_sma_ratio"] = close / sma20 - 1

    # Bollinger Bands Position
    std20 = close.rolling(20).std()
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    result["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower)

    # MACD Ratio
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    result["macd"] = (ema12 - ema26) / close

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    result["rsi"] = 1 - 1 / (1 + rs)

    # Volatility (20-day rolling std of log returns)
    log_return = np.log(close / close.shift(1))
    result["volatility"] = log_return.rolling(20).std() * np.sqrt(252)

    # 20-day Volume moving average ratio
    vol_sma20 = volume.rolling(20).mean()
    result["volume_ratio"] = volume / vol_sma20 - 1

    return result


def process_ticker(ticker: str):
    base = Path(__file__).parent
    input_path = base / "raw" / f"{ticker}.csv"
    output_path = base / "processed" / f"{ticker}.csv"

    df = pd.read_csv(input_path, parse_dates=["Date"], index_col="Date")
    processed = compute_features(df).dropna()

    (base / "processed").mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path)


def main():
    for ticker in ["NVDA", "JPM", "JNJ", "SPY"]:
        process_ticker(ticker)
        print(f"Processed {ticker}")


if __name__ == "__main__":
    main()
