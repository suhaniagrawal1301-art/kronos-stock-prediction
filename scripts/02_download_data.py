import json
from pathlib import Path
import pandas as pd
import yfinance as yf


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def download_stock_data(ticker: str = "AAPL", start: str = "2010-01-01", end: str = "2026-12-06", interval: str = "1d"):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {ticker} ({interval}) from {start} to {end} via yfinance...")

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise RuntimeError(f"No data returned from yfinance for {ticker}")

    # Handle MultiIndex columns returned by recent yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    date_col = "Datetime" if "Datetime" in df.columns else "Date"

    out = pd.DataFrame({
        "timestamps": pd.to_datetime(df[date_col]).dt.tz_localize(None),
        "open": df["Open"].astype(float),
        "high": df["High"].astype(float),
        "low": df["Low"].astype(float),
        "close": df["Close"].astype(float),
        "volume": df["Volume"].astype(float),
    })
    # Kronos expects 'amount' (dollar volume proxy: typical price * volume)
    typical_price = (out["high"] + out["low"] + out["close"]) / 3.0
    out["amount"] = typical_price * out["volume"]

    out = out.dropna().sort_values("timestamps").drop_duplicates(subset=["timestamps"]).reset_index(drop=True)

    csv_path = DATA_DIR / f"{ticker}_{interval}.csv"
    out.to_csv(csv_path, index=False)

    n = len(out)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    meta = {
        "ticker": ticker,
        "interval": interval,
        "auto_adjust": True,
        "total_rows": n,
        "start_date": str(out["timestamps"].iloc[0]),
        "end_date": str(out["timestamps"].iloc[-1]),
        "splits": {
            "train": {
                "rows": train_end,
                "start": str(out["timestamps"].iloc[0]),
                "end": str(out["timestamps"].iloc[train_end - 1]),
            },
            "val": {
                "rows": val_end - train_end,
                "start": str(out["timestamps"].iloc[train_end]),
                "end": str(out["timestamps"].iloc[val_end - 1]),
            },
            "test": {
                "rows": n - val_end,
                "start": str(out["timestamps"].iloc[val_end]),
                "end": str(out["timestamps"].iloc[-1]),
            },
        },
        "csv_path": str(csv_path),
    }

    meta_path = DATA_DIR / f"{ticker}_{interval}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved {n} rows to {csv_path}")
    print(json.dumps(meta, indent=2))
    return csv_path, meta_path


if __name__ == "__main__":
    download_stock_data(ticker="AAPL", start="2010-01-01", end="2026-12-06", interval="1d")
