import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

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


def run_rolling_forecast(
    predictor: KronosPredictor,
    df: pd.DataFrame,
    test_start_idx: int,
    lookback: int = 90,
    pred_len: int = 5,
    batch_size: int = 64,
    T: float = 0.6,
    top_p: float = 0.9,
    sample_count: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Strictly causal walk-forward rolling forecast on the unseen test split.
    For each target start index t in [test_start_idx, len(df) - pred_len],
    inputs are strictly df[t - lookback : t] (all timestamps < test date t).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    df_list = []
    x_ts_list = []
    y_ts_list = []
    meta_rows = []

    feature_cols = ["open", "high", "low", "close", "volume", "amount"]
    max_t = len(df) - pred_len

    for t in range(test_start_idx, max_t + 1):
        hist = df.iloc[t - lookback : t]
        fut = df.iloc[t : t + pred_len]

        df_list.append(hist[feature_cols].reset_index(drop=True))
        x_ts_list.append(pd.Series(hist["timestamps"].values))
        y_ts_list.append(pd.Series(fut["timestamps"].values))

        meta_rows.append({
            "origin_idx": t - 1,
            "origin_date": df["timestamps"].iloc[t - 1],
            "origin_close": float(df["close"].iloc[t - 1]),
            "target_date_h1": df["timestamps"].iloc[t],
            "actual_open_h1": float(df["open"].iloc[t]),
            "actual_high_h1": float(df["high"].iloc[t]),
            "actual_low_h1": float(df["low"].iloc[t]),
            "actual_close_h1": float(df["close"].iloc[t]),
            "target_date_h5": df["timestamps"].iloc[t + pred_len - 1],
            "actual_close_h5": float(df["close"].iloc[t + pred_len - 1]),
        })

    pred_dfs = []
    for start in range(0, len(df_list), batch_size):
        end = min(start + batch_size, len(df_list))
        batch_preds = predictor.predict_batch(
            df_list=df_list[start:end],
            x_timestamp_list=x_ts_list[start:end],
            y_timestamp_list=y_ts_list[start:end],
            pred_len=pred_len,
            T=T,
            top_k=0,
            top_p=top_p,
            sample_count=sample_count,
            verbose=False,
        )
        pred_dfs.extend(batch_preds)

    records = []
    for meta, pred_df in zip(meta_rows, pred_dfs):
        rec = dict(meta)
        rec["pred_open_h1"] = float(pred_df["open"].iloc[0])
        rec["pred_high_h1"] = float(pred_df["high"].iloc[0])
        rec["pred_low_h1"] = float(pred_df["low"].iloc[0])
        rec["pred_close_h1"] = float(pred_df["close"].iloc[0])
        rec["pred_close_h5"] = float(pred_df["close"].iloc[pred_len - 1])

        rec["actual_ret_h1"] = (rec["actual_close_h1"] / rec["origin_close"]) - 1.0
        rec["pred_ret_h1"] = (rec["pred_close_h1"] / rec["origin_close"]) - 1.0
        rec["actual_ret_h5"] = (rec["actual_close_h5"] / rec["origin_close"]) - 1.0
        rec["pred_ret_h5"] = (rec["pred_close_h5"] / rec["origin_close"]) - 1.0
        records.append(rec)

    return pd.DataFrame(records)


def run_non_overlapping_trajectories(
    predictor: KronosPredictor,
    df: pd.DataFrame,
    test_start_idx: int,
    lookback: int = 90,
    pred_len: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate non-overlapping 10-day forecast trajectories across the unseen test set."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    feature_cols = ["open", "high", "low", "close", "volume", "amount"]
    df_list, x_ts_list, y_ts_list, horizons = [], [], [], []

    for idx_window, t in enumerate(range(test_start_idx, len(df) - pred_len + 1, pred_len)):
        hist = df.iloc[t - lookback : t]
        fut = df.iloc[t : t + pred_len]
        df_list.append(hist[feature_cols].reset_index(drop=True))
        x_ts_list.append(pd.Series(hist["timestamps"].values))
        y_ts_list.append(pd.Series(fut["timestamps"].values))
        horizons.append((idx_window, fut.reset_index(drop=True)))

    pred_dfs = predictor.predict_batch(
        df_list=df_list,
        x_timestamp_list=x_ts_list,
        y_timestamp_list=y_ts_list,
        pred_len=pred_len,
        T=0.6,
        top_k=0,
        top_p=0.9,
        sample_count=5,
        verbose=False,
    )

    rows = []
    for (win_id, fut_df), pred_df in zip(horizons, pred_dfs):
        for step in range(pred_len):
            rows.append({
                "window_id": win_id,
                "step": step + 1,
                "date": fut_df["timestamps"].iloc[step],
                "actual_open": float(fut_df["open"].iloc[step]),
                "actual_high": float(fut_df["high"].iloc[step]),
                "actual_low": float(fut_df["low"].iloc[step]),
                "actual_close": float(fut_df["close"].iloc[step]),
                "pred_open": float(pred_df["open"].iloc[step]),
                "pred_high": float(pred_df["high"].iloc[step]),
                "pred_low": float(pred_df["low"].iloc[step]),
                "pred_close": float(pred_df["close"].iloc[step]),
            })
    return pd.DataFrame(rows)


def compute_forecast_metrics(res: pd.DataFrame, horizon_tag: str = "h1") -> dict:
    actual = res[f"actual_close_{horizon_tag}"].values
    pred = res[f"pred_close_{horizon_tag}"].values
    actual_ret = res[f"actual_ret_{horizon_tag}"].values
    pred_ret = res[f"pred_ret_{horizon_tag}"].values

    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(actual), 1e-8)) * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    dir_acc = float(np.mean((pred_ret > 0) == (actual_ret > 0)) * 100.0)
    up_mask = actual_ret > 0
    down_mask = actual_ret <= 0
    up_acc = float(np.mean((pred_ret[up_mask] > 0)) * 100.0) if up_mask.any() else 0.0
    down_acc = float(np.mean((pred_ret[down_mask] <= 0)) * 100.0) if down_mask.any() else 0.0

    ic, ic_p = pearsonr(pred_ret, actual_ret)
    rank_ic, rank_ic_p = spearmanr(pred_ret, actual_ret)

    # Naive persistence baseline (predict next close == today's close)
    origin_close = res["origin_close"].values
    naive_err = origin_close - actual
    naive_mae = float(np.mean(np.abs(naive_err)))
    naive_rmse = float(np.sqrt(np.mean(naive_err ** 2)))

    return {
        "n_forecasts": int(len(res)),
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "r2": float(r2),
        "naive_mae": naive_mae,
        "naive_rmse": naive_rmse,
        "directional_accuracy_pct": dir_acc,
        "up_day_accuracy_pct": up_acc,
        "down_day_accuracy_pct": down_acc,
        "pearson_ic": float(ic),
        "pearson_ic_pval": float(ic_p),
        "spearman_rank_ic": float(rank_ic),
        "spearman_rank_ic_pval": float(rank_ic_p),
    }


def compute_trading_metrics(daily_returns: np.ndarray, positions: np.ndarray, tx_cost_bps: float = 10.0) -> tuple:
    """
    Simulate daily strategy PnL with realistic transaction costs.
    positions[t] is decided at close t-1 and earns daily_returns[t].
    """
    pos_prev = np.concatenate([[0.0], positions[:-1]])
    turnover = np.abs(positions - pos_prev)
    cost = turnover * (tx_cost_bps / 10000.0)
    net_ret = positions * daily_returns - cost

    equity = np.cumprod(1.0 + net_ret)
    n_days = len(net_ret)
    total_return = float(equity[-1] - 1.0)
    cagr = float((equity[-1] ** (252.0 / n_days)) - 1.0) if n_days > 0 else 0.0
    ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = float((np.mean(net_ret) / np.std(net_ret, ddof=1)) * np.sqrt(252.0)) if np.std(net_ret, ddof=1) > 0 else 0.0

    downside = net_ret[net_ret < 0]
    downside_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = float((np.mean(net_ret) / downside_std) * np.sqrt(252.0)) if downside_std > 0 else 0.0

    running_max = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    drawdown = equity / running_max - 1.0
    max_dd = float(np.min(drawdown))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0

    active = positions != 0
    win_rate = float(np.mean(net_ret[active] > 0) * 100.0) if active.any() else 0.0
    exposure_pct = float(np.mean(np.abs(positions) > 0) * 100.0)
    n_trades = int(np.sum(turnover > 0))

    gains = np.sum(net_ret[net_ret > 0])
    losses = abs(np.sum(net_ret[net_ret < 0]))
    profit_factor = float(gains / losses) if losses > 1e-8 else float("inf")

    metrics = {
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "ann_volatility_pct": ann_vol * 100.0,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd * 100.0,
        "calmar_ratio": calmar,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "market_exposure_pct": exposure_pct,
        "num_position_changes": n_trades,
        "tx_cost_bps": tx_cost_bps,
    }
    return metrics, equity, drawdown, net_ret


def backtest_strategies(res: pd.DataFrame, tx_cost_bps: float = 10.0) -> dict:
    daily_ret = res["actual_ret_h1"].values
    pred_ret_h1 = res["pred_ret_h1"].values
    pred_ret_h5 = res["pred_ret_h5"].values

    strategies = {
        "buy_and_hold": np.ones(len(res)),
        "long_cash_h1": (pred_ret_h1 > 0.0).astype(float),
        "long_cash_h1_thresh_10bps": (pred_ret_h1 > 0.001).astype(float),
        "long_short_h1": np.where(pred_ret_h1 > 0.0, 1.0, -1.0),
        "long_cash_h5_signal": (pred_ret_h5 > 0.0).astype(float),
    }

    summary = {}
    curves = pd.DataFrame({"date": res["target_date_h1"]})
    for name, pos in strategies.items():
        cost = 0.0 if name == "buy_and_hold" else tx_cost_bps
        m, eq, dd, nret = compute_trading_metrics(daily_ret, pos, tx_cost_bps=cost)
        summary[name] = m
        curves[f"{name}_equity"] = eq
        curves[f"{name}_dd"] = dd
    return summary, curves


def main():
    device = select_device()
    print(f"Backtest inference device: {device}")

    data_path = PROJECT_DIR / "data" / "AAPL_1d.csv"
    df = pd.read_csv(data_path)
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df = df.sort_values("timestamps").reset_index(drop=True)

    # Exact same split boundaries as CustomKlineDataset (0.70 / 0.15 / 0.15)
    n = len(df)
    val_end = int(n * 0.85)  # 3618 -> 2024-05-20
    print(f"Total rows: {n} | Unseen Test Split starts at idx {val_end} ({df['timestamps'].iloc[val_end].date()} to {df['timestamps'].iloc[-1].date()}, {n - val_end} rows)")

    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-shot pretrained Kronos-small
    print("\nLoading Zero-Shot Pretrained Kronos-small...")
    zs_tok = KronosTokenizer.from_pretrained(str(PROJECT_DIR / "pretrained" / "Kronos-Tokenizer-base")).eval()
    zs_mdl = Kronos.from_pretrained(str(PROJECT_DIR / "pretrained" / "Kronos-small")).eval()
    zs_predictor = KronosPredictor(zs_mdl, zs_tok, device=device, max_context=512, clip=5.0)

    t0 = time.time()
    zs_rolling = run_rolling_forecast(zs_predictor, df, val_end, lookback=90, pred_len=5, batch_size=64, seed=42)
    zs_traj = run_non_overlapping_trajectories(zs_predictor, df, val_end, lookback=90, pred_len=10, seed=42)
    print(f"Zero-shot rolling inference finished in {time.time() - t0:.1f}s ({len(zs_rolling)} windows)")

    # 2. Fine-tuned Kronos-small
    print("\nLoading Fine-Tuned Kronos-small...")
    ft_tok_path = PROJECT_DIR / "checkpoints" / "AAPL_1d_kronos_small" / "tokenizer" / "best_model"
    ft_mdl_path = PROJECT_DIR / "checkpoints" / "AAPL_1d_kronos_small" / "basemodel" / "best_model"
    ft_tok = KronosTokenizer.from_pretrained(str(ft_tok_path)).eval()
    ft_mdl = Kronos.from_pretrained(str(ft_mdl_path)).eval()
    ft_predictor = KronosPredictor(ft_mdl, ft_tok, device=device, max_context=512, clip=5.0)

    t0 = time.time()
    ft_rolling = run_rolling_forecast(ft_predictor, df, val_end, lookback=90, pred_len=5, batch_size=64, seed=42)
    ft_traj = run_non_overlapping_trajectories(ft_predictor, df, val_end, lookback=90, pred_len=10, seed=42)
    print(f"Fine-tuned rolling inference finished in {time.time() - t0:.1f}s ({len(ft_rolling)} windows)")

    # Save raw predictions
    zs_rolling.to_csv(results_dir / "zeroshot_rolling_predictions.csv", index=False)
    ft_rolling.to_csv(results_dir / "finetuned_rolling_predictions.csv", index=False)
    zs_traj.to_csv(results_dir / "zeroshot_10d_trajectories.csv", index=False)
    ft_traj.to_csv(results_dir / "finetuned_10d_trajectories.csv", index=False)

    # Compute forecast metrics
    metrics = {
        "test_period": {
            "start_date": str(zs_rolling["target_date_h1"].iloc[0].date()),
            "end_date": str(zs_rolling["target_date_h1"].iloc[-1].date()),
            "num_windows": int(len(zs_rolling)),
        },
        "forecast_metrics": {
            "zeroshot_h1": compute_forecast_metrics(zs_rolling, "h1"),
            "finetuned_h1": compute_forecast_metrics(ft_rolling, "h1"),
            "zeroshot_h5": compute_forecast_metrics(zs_rolling, "h5"),
            "finetuned_h5": compute_forecast_metrics(ft_rolling, "h5"),
        },
    }

    # Compute multi-step 10-day trajectory metrics
    for tag, tdf in [("zeroshot_10d", zs_traj), ("finetuned_10d", ft_traj)]:
        err = tdf["pred_close"].values - tdf["actual_close"].values
        metrics["forecast_metrics"][tag] = {
            "n_points": int(len(tdf)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape_pct": float(np.mean(np.abs(err) / tdf["actual_close"].values) * 100.0),
        }

    # Strategy backtest (10 bps transaction cost)
    zs_strat, zs_curves = backtest_strategies(zs_rolling, tx_cost_bps=10.0)
    ft_strat, ft_curves = backtest_strategies(ft_rolling, tx_cost_bps=10.0)

    metrics["trading_backtest_10bps"] = {
        "zeroshot": zs_strat,
        "finetuned": ft_strat,
    }

    zs_curves.to_csv(results_dir / "zeroshot_equity_curves.csv", index=False)
    ft_curves.to_csv(results_dir / "finetuned_equity_curves.csv", index=False)

    with open(results_dir / "backtest_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print("BACKTEST SUMMARY (Unseen Out-of-Sample Test Set)")
    print("=" * 60)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
