import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yfinance as yf

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRONOS_DIR = PROJECT_DIR / "Kronos"
sys.path.insert(0, str(KRONOS_DIR))

from model import Kronos, KronosTokenizer, KronosPredictor


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_finetuned_predictor(device: str) -> KronosPredictor:
    tok_path = PROJECT_DIR / "checkpoints" / "AAPL_1d_kronos_small" / "tokenizer" / "best_model"
    mdl_path = PROJECT_DIR / "checkpoints" / "AAPL_1d_kronos_small" / "basemodel" / "best_model"
    if not tok_path.exists() or not mdl_path.exists():
        raise FileNotFoundError(
            "Fine-tuned checkpoints not found. Run `python scripts/01_download_model.py` and `python scripts/03_finetune.py` first."
        )
    tok = KronosTokenizer.from_pretrained(str(tok_path)).eval()
    mdl = Kronos.from_pretrained(str(mdl_path)).eval()
    return KronosPredictor(mdl, tok, device=device, max_context=512, clip=5.0)


def fetch_stock_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned from yfinance for ticker '{ticker}'.")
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
    out["amount"] = ((out["high"] + out["low"] + out["close"]) / 3.0) * out["volume"]
    out = out.dropna().sort_values("timestamps").drop_duplicates(subset=["timestamps"]).reset_index(drop=True)
    return out


def run_past_date_check(predictor: KronosPredictor, ticker: str, cutoff_date: str, days: int, lookback: int = 90):
    df = fetch_stock_history(ticker, period="3y")
    cutoff_ts = pd.to_datetime(cutoff_date)

    hist_all = df[df["timestamps"] <= cutoff_ts]
    fut_all = df[df["timestamps"] > cutoff_ts]

    if len(hist_all) < lookback:
        raise ValueError(f"Need at least {lookback} trading days on or before {cutoff_date}, got {len(hist_all)}.")
    if len(fut_all) < days:
        raise ValueError(f"Only {len(fut_all)} trading days exist after {cutoff_date}; choose an earlier date or fewer days.")

    x_window = hist_all.tail(lookback).reset_index(drop=True)
    y_actual = fut_all.head(days).reset_index(drop=True)

    feature_cols = ["open", "high", "low", "close", "volume", "amount"]
    torch.manual_seed(42)
    np.random.seed(42)

    pred_df = predictor.predict(
        df=x_window[feature_cols],
        x_timestamp=pd.Series(x_window["timestamps"].values),
        y_timestamp=pd.Series(y_actual["timestamps"].values),
        pred_len=days,
        T=0.6,
        top_p=0.9,
        sample_count=5,
        verbose=False,
    )

    last_known_close = float(x_window["close"].iloc[-1])
    last_known_date = x_window["timestamps"].iloc[-1].strftime("%Y-%m-%d")

    print("\n" + "=" * 78)
    print(f"ACCURACY CHECK | Ticker: {ticker} | Input ended: {last_known_date} (Close: ${last_known_close:.2f})")
    print("=" * 78)
    print(f"{'Target Date':<12} {'Actual Close':>13} {'Pred Close':>12} {'Error ($)':>11} {'Error (%)':>10} {'Dir Match':>11}")
    print("-" * 78)

    abs_errors = []
    pct_errors = []
    dir_matches = []
    for i in range(days):
        dt_str = y_actual["timestamps"].iloc[i].strftime("%Y-%m-%d")
        act = float(y_actual["close"].iloc[i])
        prd = float(pred_df["close"].iloc[i])
        err = prd - act
        err_pct = (err / act) * 100.0
        act_dir = act > last_known_close
        prd_dir = prd > last_known_close
        match = "YES" if act_dir == prd_dir else "NO"
        abs_errors.append(abs(err))
        pct_errors.append(abs(err_pct))
        dir_matches.append(act_dir == prd_dir)
        print(f"{dt_str:<12} {act:>13.2f} {prd:>12.2f} {err:>+11.2f} {err_pct:>+9.2f}% {match:>11}")

    print("-" * 78)
    print(f"MAE: ${np.mean(abs_errors):.2f} | MAPE: {np.mean(pct_errors):.2f}% | Direction Accuracy (vs {last_known_date}): {np.mean(dir_matches)*100:.1f}%")

    # Save comparison plot
    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / f"custom_check_{ticker}_{last_known_date}.png"

    recent = x_window.tail(30)
    plt.figure(figsize=(10, 4.8), dpi=150)
    plt.plot(recent["timestamps"], recent["close"], color="#222222", linewidth=2, label="Historical Input Close")
    plt.plot(y_actual["timestamps"], y_actual["close"], color="#2ca02c", marker="o", linewidth=2, label="Actual Future Close")
    plt.plot(y_actual["timestamps"], pred_df["close"], color="#1f77b4", marker="s", linestyle="--", linewidth=2, label="Kronos Predicted Close")
    plt.axvline(x_window["timestamps"].iloc[-1], color="#888888", linestyle=":", label=f"Cutoff ({last_known_date})")
    plt.title(f"{ticker}: Kronos Fine-Tuned Forecast vs Actual ({days}-Day Check)")
    plt.ylabel("Price ($)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison chart -> {plot_path}")


def run_future_forecast(predictor: KronosPredictor, ticker: str, days: int, lookback: int = 90):
    df = fetch_stock_history(ticker, period="2y")
    if len(df) < lookback:
        raise ValueError(f"Need at least {lookback} trading days, got {len(df)}.")

    x_window = df.tail(lookback).reset_index(drop=True)
    last_dt = x_window["timestamps"].iloc[-1]
    last_close = float(x_window["close"].iloc[-1])

    future_dates = pd.bdate_range(start=last_dt + pd.Timedelta(days=1), periods=days)
    feature_cols = ["open", "high", "low", "close", "volume", "amount"]

    torch.manual_seed(42)
    np.random.seed(42)

    pred_df = predictor.predict(
        df=x_window[feature_cols],
        x_timestamp=pd.Series(x_window["timestamps"].values),
        y_timestamp=pd.Series(future_dates.values),
        pred_len=days,
        T=0.6,
        top_p=0.9,
        sample_count=5,
        verbose=False,
    )

    print("\n" + "=" * 74)
    print(f"FUTURE FORECAST | Ticker: {ticker} | Latest Close ({last_dt.strftime('%Y-%m-%d')}): ${last_close:.2f}")
    print("=" * 74)
    print(f"{'Date':<12} {'Pred Open':>11} {'Pred High':>11} {'Pred Low':>11} {'Pred Close':>11} {'vs Latest':>11}")
    print("-" * 74)
    for i in range(days):
        dt_str = future_dates[i].strftime("%Y-%m-%d")
        po = float(pred_df["open"].iloc[i])
        ph = float(pred_df["high"].iloc[i])
        pl = float(pred_df["low"].iloc[i])
        pc = float(pred_df["close"].iloc[i])
        chg = ((pc / last_close) - 1.0) * 100.0
        print(f"{dt_str:<12} {po:>11.2f} {ph:>11.2f} {pl:>11.2f} {pc:>11.2f} {chg:>+10.2f}%")

    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / f"live_forecast_{ticker}.png"

    recent = x_window.tail(30)
    plt.figure(figsize=(10, 4.8), dpi=150)
    plt.plot(recent["timestamps"], recent["close"], color="#222222", linewidth=2, label="Recent Historical Close")
    plt.plot(future_dates, pred_df["close"], color="#1f77b4", marker="o", linestyle="--", linewidth=2, label=f"Kronos {days}-Day Forecast")
    plt.fill_between(future_dates, pred_df["low"], pred_df["high"], color="#1f77b4", alpha=0.15, label="Predicted High–Low Range")
    plt.title(f"{ticker}: Kronos Fine-Tuned {days}-Day Forward Forecast")
    plt.ylabel("Price ($)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()
    print(f"Saved forecast chart -> {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Interactive Kronos Stock Prediction & Accuracy Checker")
    parser.add_argument("--ticker", type=str, default=None, help="Stock ticker symbol (e.g., AAPL, NVDA, MSFT)")
    parser.add_argument("--mode", type=str, choices=["check", "future"], default=None, help="'check' past date vs actuals, or 'future' forecast")
    parser.add_argument("--date", type=str, default=None, help="Cutoff date YYYY-MM-DD for --mode check")
    parser.add_argument("--days", type=int, default=None, help="Number of trading days to predict (default: 5)")
    args = parser.parse_args()

    print("=== Kronos Interactive Stock Predictor ===")
    ticker = (args.ticker or input("Enter stock ticker [default: AAPL]: ").strip() or "AAPL").upper()

    if args.mode is None:
        print("\nChoose mode:")
        print("  1) Check accuracy on a past date (compare Predicted vs Actual prices)")
        print("  2) Predict future trading days from latest market data")
        choice = input("Enter 1 or 2 [default: 1]: ").strip() or "1"
        mode = "check" if choice == "1" else "future"
    else:
        mode = args.mode

    if args.days is None:
        days_in = input("How many trading days to predict? [default: 5]: ").strip()
        days = int(days_in) if days_in else 5
    else:
        days = args.days

    device = select_device()
    print(f"\nLoading fine-tuned Kronos model on {device}...")
    predictor = load_finetuned_predictor(device)

    if mode == "check":
        cutoff_date = args.date or (input("Enter cutoff date YYYY-MM-DD [default: 2026-10-01]: ").strip() or "2026-10-01")
        run_past_date_check(predictor, ticker, cutoff_date, days)
    else:
        run_future_forecast(predictor, ticker, days)


if __name__ == "__main__":
    main()
