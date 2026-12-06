import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.framealpha": 0.9,
    })


def plot_training_curves(history_path: Path):
    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    tok_df = pd.DataFrame(hist["tokenizer"]["history"])
    pred_df = pd.DataFrame(hist["predictor"]["history"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)

    # Tokenizer Val MSE
    ax = axes[0]
    ax.plot(tok_df["epoch"], tok_df["val_recon_mse"], marker="o", linewidth=2, color="#1f77b4", label="Val Recon MSE (Full Codebook)")
    ax.plot(tok_df["epoch"], tok_df["val_recon_mse_pre"], marker="s", linewidth=1.6, linestyle="--", color="#ff7f0e", label="Val Recon MSE (Coarse s1)")
    best_ep = hist["tokenizer"]["best_epoch"]
    best_val = hist["tokenizer"]["best_val_mse"]
    ax.scatter([best_ep], [best_val], color="#d62728", s=90, zorder=5, label=f"Best Epoch {best_ep} ({best_val:.5f})")
    ax.set_title("Phase 1: Kronos-Tokenizer-base Fine-Tuning")
    ax.set_xlabel("Epoch (0 = Pretrained Baseline)")
    ax.set_ylabel("Validation Reconstruction MSE")
    ax.legend()

    # Predictor Train & Val Loss
    ax = axes[1]
    pred_train = pred_df.dropna(subset=["train_loss"])
    ax.plot(pred_train["epoch"], pred_train["train_loss"], marker="^", linewidth=1.8, color="#2ca02c", label="Train Cross-Entropy Loss")
    ax.plot(pred_df["epoch"], pred_df["val_loss"], marker="o", linewidth=2, color="#9467bd", label="Val Cross-Entropy Loss")
    best_ep_p = hist["predictor"]["best_epoch"]
    best_val_p = hist["predictor"]["best_val_loss"]
    ax.scatter([best_ep_p], [best_val_p], color="#d62728", s=90, zorder=5, label=f"Best Epoch {best_ep_p} ({best_val_p:.4f})")
    ax.set_title("Phase 2: Kronos-small Predictor Fine-Tuning")
    ax.set_xlabel("Epoch (0 = Pretrained Baseline)")
    ax.set_ylabel("Cross-Entropy Loss (s1 + s2)")
    ax.legend()

    plt.tight_layout()
    out = FIG_DIR / "training_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_equity_and_drawdown(zs_curves: pd.DataFrame, ft_curves: pd.DataFrame):
    dates = pd.to_datetime(ft_curves["date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), dpi=160, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.plot(dates, ft_curves["buy_and_hold_equity"], color="#333333", linewidth=2.0, linestyle="--", label="AAPL Buy & Hold (+88.4%, Sharpe 1.04)")
    ax1.plot(dates, ft_curves["long_cash_h5_signal_equity"], color="#1f77b4", linewidth=2.2, label="Fine-Tuned Kronos h=5 Long/Cash (+30.9%, Sharpe 0.61)")
    ax1.plot(dates, zs_curves["long_cash_h5_signal_equity"], color="#2ca02c", linewidth=1.8, alpha=0.85, label="Zero-Shot Kronos h=5 Long/Cash (+27.9%, Sharpe 0.57)")
    ax1.plot(dates, ft_curves["long_cash_h1_equity"], color="#ff7f0e", linewidth=1.4, alpha=0.8, label="Fine-Tuned Kronos h=1 Long/Cash (-10.8%)")
    ax1.axhline(1.0, color="#999999", linewidth=0.8, linestyle=":")
    ax1.set_title("Out-of-Sample Strategy Backtest on Unseen AAPL Data (2024-05 to 2026-11, 10bps tx cost)")
    ax1.set_ylabel("Cumulative Equity ($1 Initial)")
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.fill_between(dates, ft_curves["buy_and_hold_dd"] * 100, 0, color="#333333", alpha=0.15, label="Buy & Hold DD (-33.4% max)")
    ax2.plot(dates, ft_curves["long_cash_h5_signal_dd"] * 100, color="#1f77b4", linewidth=1.7, label="Fine-Tuned h=5 Long/Cash DD (-26.3% max)")
    ax2.plot(dates, zs_curves["long_cash_h5_signal_dd"] * 100, color="#2ca02c", linewidth=1.4, alpha=0.85, label="Zero-Shot h=5 Long/Cash DD (-24.3% max)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    out = FIG_DIR / "backtest_equity_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_price_predictions(ft_roll: pd.DataFrame, zs_roll: pd.DataFrame, ft_traj: pd.DataFrame):
    dates = pd.to_datetime(ft_roll["target_date_h1"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)

    # Panel A: Full Test Period 1-Day Ahead Close Forecast
    ax = axes[0, 0]
    ax.plot(dates, ft_roll["actual_close_h1"], color="#222222", linewidth=1.8, label="Actual Close")
    ax.plot(dates, ft_roll["pred_close_h1"], color="#1f77b4", linewidth=1.3, alpha=0.85, label="Fine-Tuned Kronos (1d)")
    ax.plot(dates, zs_roll["pred_close_h1"], color="#ff7f0e", linewidth=1.1, alpha=0.65, label="Zero-Shot Kronos (1d)")
    ax.set_title("1-Day-Ahead Rolling Close Price Forecast (Unseen Test Split)")
    ax.set_ylabel("Price ($)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)
    ax.legend()

    # Panel B: Zoomed Last 90 Trading Days
    ax = axes[0, 1]
    tail_ft = ft_roll.tail(90)
    tail_zs = zs_roll.tail(90)
    tdates = pd.to_datetime(tail_ft["target_date_h1"])
    ax.plot(tdates, tail_ft["actual_close_h1"], color="#222222", linewidth=2.0, label="Actual Close")
    ax.plot(tdates, tail_ft["pred_close_h1"], color="#1f77b4", linewidth=1.6, marker=".", markersize=4, label="Fine-Tuned Kronos")
    ax.plot(tdates, tail_zs["pred_close_h1"], color="#ff7f0e", linewidth=1.3, linestyle="--", label="Zero-Shot Kronos")
    ax.set_title("Zoom: Last 90 Unseen Trading Days")
    ax.set_ylabel("Price ($)")
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", rotation=25)
    ax.legend()

    # Panel C: 1-Day Forecast Error Distribution
    ax = axes[1, 0]
    ft_err = ft_roll["pred_close_h1"] - ft_roll["actual_close_h1"]
    zs_err = zs_roll["pred_close_h1"] - zs_roll["actual_close_h1"]
    ax.hist(zs_err, bins=40, alpha=0.45, color="#ff7f0e", label=f"Zero-Shot (MAE=${np.mean(np.abs(zs_err)):.2f})")
    ax.hist(ft_err, bins=40, alpha=0.60, color="#1f77b4", label=f"Fine-Tuned (MAE=${np.mean(np.abs(ft_err)):.2f})")
    ax.axvline(0, color="#222222", linestyle="--", linewidth=1)
    ax.set_title("1-Day-Ahead Close Prediction Error Distribution")
    ax.set_xlabel("Predicted - Actual ($)")
    ax.set_ylabel("Frequency")
    ax.legend()

    # Panel D: Sample Non-Overlapping 10-Day Forecast Trajectories
    ax = axes[1, 1]
    unique_wins = sorted(ft_traj["window_id"].unique())
    selected_wins = [unique_wins[len(unique_wins)//4], unique_wins[len(unique_wins)//2], unique_wins[-1]]
    ax.plot(pd.to_datetime(ft_traj["date"]), ft_traj["actual_close"], color="#222222", linewidth=1.5, label="Actual Close")
    for idx_w, wid in enumerate(selected_wins):
        sub = ft_traj[ft_traj["window_id"] == wid]
        lbl = "Fine-Tuned 10d Trajectory" if idx_w == 0 else None
        ax.plot(pd.to_datetime(sub["date"]), sub["pred_close"], color="#d62728", linewidth=2.2, marker="o", markersize=3, label=lbl)
    ax.set_title("Selected Non-Overlapping 10-Day Forecast Trajectories")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price ($)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)
    ax.legend()

    plt.tight_layout()
    out = FIG_DIR / "price_predictions_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_return_diagnostics(ft_roll: pd.DataFrame, zs_roll: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), dpi=160)

    # Scatter of predicted vs actual 5-day returns (where IC is positive and significant)
    ax = axes[0]
    x = ft_roll["pred_ret_h5"].values * 100
    y = ft_roll["actual_ret_h5"].values * 100
    ax.scatter(x, y, alpha=0.45, s=22, color="#1f77b4", edgecolors="none")
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    r_val = np.corrcoef(x, y)[0, 1]
    ax.plot(xs, m * xs + b, color="#d62728", linewidth=2, label=f"OLS Fit (slope={m:.3f}, IC={r_val:.3f})")
    ax.axhline(0, color="#888888", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_title("Fine-Tuned Kronos: Predicted vs Actual 5-Day Return")
    ax.set_xlabel("Predicted 5-Day Return (%)")
    ax.set_ylabel("Actual 5-Day Return (%)")
    ax.legend()

    # Rolling 60-day directional accuracy (h=1)
    ax = axes[1]
    dates = pd.to_datetime(ft_roll["target_date_h1"])
    ft_hit = ((ft_roll["pred_ret_h1"] > 0) == (ft_roll["actual_ret_h1"] > 0)).astype(float) * 100.0
    zs_hit = ((zs_roll["pred_ret_h1"] > 0) == (zs_roll["actual_ret_h1"] > 0)).astype(float) * 100.0
    ax.plot(dates, ft_hit.rolling(60).mean(), color="#1f77b4", linewidth=2, label="Fine-Tuned (60d Rolling)")
    ax.plot(dates, zs_hit.rolling(60).mean(), color="#ff7f0e", linewidth=1.6, alpha=0.85, label="Zero-Shot (60d Rolling)")
    ax.axhline(50.0, color="#333333", linestyle="--", linewidth=1, label="50% Coin Flip")
    ax.set_title("Rolling 60-Day Directional Hit Rate (h=1, Unseen Test Set)")
    ax.set_ylabel("Directional Accuracy (%)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)
    ax.legend()

    plt.tight_layout()
    out = FIG_DIR / "directional_and_ic_analysis.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def main():
    set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plot_training_curves(RESULTS_DIR / "training_history.json")
    zs_curves = pd.read_csv(RESULTS_DIR / "zeroshot_equity_curves.csv")
    ft_curves = pd.read_csv(RESULTS_DIR / "finetuned_equity_curves.csv")
    zs_roll = pd.read_csv(RESULTS_DIR / "zeroshot_rolling_predictions.csv")
    ft_roll = pd.read_csv(RESULTS_DIR / "finetuned_rolling_predictions.csv")
    ft_traj = pd.read_csv(RESULTS_DIR / "finetuned_10d_trajectories.csv")

    plot_equity_and_drawdown(zs_curves, ft_curves)
    plot_price_predictions(ft_roll, zs_roll, ft_traj)
    plot_return_diagnostics(ft_roll, zs_roll)


if __name__ == "__main__":
    main()
