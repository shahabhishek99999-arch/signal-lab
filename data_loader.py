from typing import Tuple
import pandas as pd
import yfinance as yf

def download_ohlcv(ticker: str = "SPY", start: str = "2010-01-01", end: str = None, interval: str = "1d") -> pd.DataFrame:
    data = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=False)
    if data.empty:
        raise ValueError(f"No data returned for ticker {ticker}.")
    data = data.sort_index()
    return data


def get_adj_close_and_returns(ticker: str = "SPY", start: str = "2010-01-01", end: str = None, interval: str = "1d") -> Tuple[pd.Series, pd.Series]:
    df = download_ohlcv(ticker=ticker, start=start, end=end, interval=interval)
    if "Adj Close" in df.columns:
        adj_close = df["Adj Close"].copy()
    else:
        adj_close = df["Close"].copy()
    adj_close.name = ticker
    log_returns = (adj_close / adj_close.shift(1)).apply(lambda x: 0.0 if pd.isna(x) else pd.np.log(x))
    log_returns.name = f"{ticker}_log_ret"
    return adj_close, log_returns
