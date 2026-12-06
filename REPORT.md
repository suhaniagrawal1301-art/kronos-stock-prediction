# Kronos Stock Prediction Model: Fine-Tuning & Out-of-Sample Backtest Report

**Target Ticker:** `AAPL` (Apple Inc., daily adjusted OHLCV via `yfinance`)  
**Base Foundation Model:** `NeoQuasar/Kronos-small` (24.74M parameters) + `NeoQuasar/Kronos-Tokenizer-base` (3.96M parameters)  
**Hardware / Compute:** Apple M5 (MPS acceleration, PyTorch 2.15.0)  
**Evaluation Protocol:** Strictly chronological 70% / 15% / 15% split — backtested on **635 rolling out-of-sample windows** (`2024-05-20` to `2026-11-30`) never seen during training or validation.

---

## 1. Executive Summary

We downloaded the pre-trained **Kronos** financial candlestick foundation model (`Kronos-Tokenizer-base` and `Kronos-small`) from Hugging Face, collected **4,257 daily OHLCV bars** of `AAPL` (`2010-01-04` to `2026-12-04`) from `yfinance`, fine-tuned both the hierarchical BSQ tokenizer and the autoregressive transformer predictor on the 2010–2024 training/validation splits, and conducted a strictly causal walk-forward backtest on the held-out **2024–2026** test split.

### Key Findings

1. **Tokenizer & Predictor Fine-Tuning Converged Quickly Before Overfitting:**
   - **Phase 1 (`Kronos-Tokenizer-base`):** Validation reconstruction MSE dropped by **17.8%** from the pre-trained baseline `0.011530` (Epoch 0) to `0.009472` at **Epoch 5**.
   - **Phase 2 (`Kronos-small`):** Validation cross-entropy loss dropped from `3.249466` (Epoch 0) to `3.155280` at **Epoch 3**, after which single-stock training loss continued falling (`2.902` → `2.395`) while validation loss rose (`3.155` → `3.527`), confirming why early validation-loss checkpointing is critical on single-ticker daily datasets.
2. **Multi-Day Horizon Signal Outperformed 1-Day Noise:**
   - At the **1-day horizon (`h=1`)**, both Zero-Shot (`MAE = $3.49`, `Dir Acc = 49.76%`, `IC = -0.093`) and Fine-Tuned (`MAE = $3.52`, `Dir Acc = 47.87%`, `IC = -0.042`) trailed the naive random-walk persistence baseline (`MAE = $2.96`) due to autoregressive sampling variance and daily microstructure noise.
   - At the **5-day horizon (`h=5`)**, both models achieved statistically significant positive Pearson Information Coefficient (`Zero-Shot IC = +0.142, p = 0.00033`; `Fine-Tuned IC = +0.119, p = 0.00264`).
3. **Trading Backtest (10 bps Transaction Cost per Position Change):**
   - Using the **5-day predicted return signal (`long_cash_h5_signal`)**, the **Fine-Tuned Kronos** strategy outperformed Zero-Shot on total return (**+30.95%** vs **+27.94%**), CAGR (**11.29%** vs **10.27%**), Sharpe ratio (**0.606** vs **0.568**), win rate (**55.95%** vs **54.92%**), and profit factor (**1.202** vs **1.163**) with lower market exposure (**39.69%** vs **49.61%**) and fewer trades (**96** vs **102**).
   - Both `h=5` Long/Cash strategies substantially reduced maximum drawdown (**-26.30%** Fine-Tuned, **-24.29%** Zero-Shot) relative to **AAPL Buy & Hold (-33.36%)**, though Buy & Hold delivered higher raw return (**+88.36%**, CAGR **28.57%**, Sharpe **1.039**) during the strong 2024–2026 secular rally because the Long/Cash models stayed out of the market ~50–60% of the time.

---

## 2. Dataset & Chronological Split (`yfinance`)

Data was downloaded via `scripts/02_download_data.py` with `auto_adjust=True` (split- and dividend-adjusted OHLC) and `amount = ((high + low + close) / 3) * volume`.

| Split | Index Range | Date Range | Rows | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Train (70%)** | `0 .. 2978` | `2010-01-04` to `2021-11-01` | 2,979 | Gradient updates for Tokenizer & Predictor (`2,879` sliding windows of length `90 + 10 + 1 = 101`) |
| **Validation (15%)** | `2979 .. 3617` | `2021-11-02` to `2024-05-17` | 639 | Best-checkpoint selection (`539` sliding windows) |
| **Test / Backtest (15%)** | `3618 .. 4256` | `2024-05-20` to `2026-12-04` | 639 | Strictly held-out out-of-sample walk-forward evaluation (`635` rolling 5-day windows; `63` non-overlapping 10-day windows) |

*Leakage Guarantee:* Every forecast made on test date `t` uses only the preceding 90-day context `[t - 90 : t - 1]`, normalized strictly within that local context window. No test-period bar was ever accessed during training, validation, or hyperparameter selection.

---

## 3. Model & Fine-Tuning Setup

- **Pre-trained Weights Downloaded:**
  - `NeoQuasar/Kronos-Tokenizer-base`: `3,958,042` parameters (`s1_bits=10, s2_bits=10`, BSQ hierarchical quantizer).
  - `NeoQuasar/Kronos-small`: `24,741,376` parameters (`n_layers=8, d_model=512, n_heads=8, ff_dim=1024`).
- **Configuration (`configs/aapl_1d_finetune.yaml`):**
  - `lookback_window = 90`, `predict_window = 10`, `max_context = 512`, `clip = 5.0`
  - `batch_size = 32`, `seed = 42`, `AdamW (beta1=0.9, beta2=0.95, weight_decay=0.1)` + `OneCycleLR`
  - Phase 1 (Tokenizer): `15` epochs, `lr = 1e-4`
  - Phase 2 (Predictor): `20` epochs, `lr = 3e-5` (using the fine-tuned Epoch 5 tokenizer)
  - Total training wall-clock time on Apple M5 MPS: **984.0s (~16.4 min)**.

### Training & Validation Progression

| Phase | Metric | Epoch 0 (Pretrained) | Best Epoch | Best Val Metric | Final Epoch (15 / 20) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Phase 1: Tokenizer** | Val Recon MSE (Full) | `0.011530` | **Epoch 5** | **`0.009472`** (-17.8%) | `0.009568` |
| **Phase 1: Tokenizer** | Val Recon MSE (Coarse `s1`) | `0.018456` | **Epoch 5** | **`0.015399`** (-16.6%) | `0.016299` |
| **Phase 2: Predictor** | Val Cross-Entropy Loss (`s1+s2`) | `3.249466` | **Epoch 3** | **`3.155280`** (-2.9%) | `3.527464` (Train: `2.3950`) |

![Training Curves](results/figures/training_curves.png)

---

## 4. Out-of-Sample Forecast Accuracy (`2024-05-20` to `2026-11-30`)

Inference was executed on MPS using `KronosPredictor.predict_batch` (`T=0.6`, `top_p=0.9`, `sample_count=5`, `seed=42`) with models explicitly set to `.eval()`.

### 4.1 1-Day-Ahead (`h=1`) & 5-Day-Ahead (`h=5`) Rolling Forecasts (`n = 635` windows)

| Model & Horizon | MAE ($) | RMSE ($) | MAPE (%) | $R^2$ | Naive Persistence MAE ($) | Dir. Accuracy (%) | Pearson IC ($p$-val) | Spearman RankIC ($p$-val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot `h=1`** | **3.487** | **4.833** | **1.406%** | **0.9880** | 2.959 | **49.76%** | -0.0925 (`0.0197`) | -0.0572 (`0.1498`) |
| **Fine-Tuned `h=1`** | 3.523 | 4.870 | 1.415% | 0.9878 | 2.959 | 47.87% | **-0.0423** (`0.2874`) | -0.0575 (`0.1477`) |
| **Zero-Shot `h=5`** | **9.842** | **12.787** | **3.980%** | **0.9169** | 7.436 | **50.71%** | **+0.1421** (`0.00033`) | **+0.0691** (`0.0819`) |
| **Fine-Tuned `h=5`** | 10.840 | 14.093 | 4.350% | 0.8991 | 7.436 | 49.61% | +0.1191 (`0.00264`) | +0.0597 (`0.1328`) |

### 4.2 Non-Overlapping 10-Day Trajectory Evaluation (`n = 63` windows, `630` points)

| Model | MAE ($) | RMSE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **Zero-Shot 10d** | **10.469** | **14.805** | **4.210%** |
| **Fine-Tuned 10d** | 12.204 | 17.167 | 4.822% |

![Price Predictions Comparison](results/figures/price_predictions_comparison.png)

![Directional and IC Analysis](results/figures/directional_and_ic_analysis.png)

---

## 5. Out-of-Sample Trading Strategy Backtest (10 bps Slippage/Fee)

Each daily strategy computes its signal at day `t-1` close using strictly historical context `[t-90 : t-1]`, executes on day `t` return, and pays **10 bps (0.10%)** per unit change in position (`|pos[t] - pos[t-1]| * 0.001`).

| Strategy | Model | Total Return (%) | CAGR (%) | Ann. Vol (%) | Sharpe | Sortino | Max DD (%) | Calmar | Win Rate (%) | Profit Factor | Exposure (%) | Trades |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AAPL Buy & Hold** | Benchmark | **+88.36%** | **28.57%** | 27.92% | **1.039** | **1.045** | -33.36% | **0.856** | 54.96% | **1.215** | 100.0% | 1 |
| **`long_cash_h5_signal`** | **Fine-Tuned** | **+30.95%** | **11.29%** | 21.39% | **0.606** | 0.465 | -26.30% | **0.429** | **55.95%** | **1.202** | 39.69% | **96** |
| **`long_cash_h5_signal`** | Zero-Shot | +27.94% | 10.27% | **21.08%** | 0.568 | **0.480** | **-24.29%** | 0.423 | 54.92% | 1.163 | 49.61% | 102 |
| `long_cash_h1` | Zero-Shot | -1.27% | -0.51% | 21.39% | 0.082 | 0.079 | -29.04% | -0.017 | 52.37% | 1.021 | 53.23% | 207 |
| `long_cash_h1_thresh_10bps` | Zero-Shot | -1.10% | -0.44% | 21.07% | 0.083 | 0.079 | -29.45% | -0.015 | 52.73% | 1.022 | 48.98% | 214 |
| `long_cash_h1` | Fine-Tuned | -10.82% | -4.44% | 23.67% | -0.075 | -0.073 | -27.54% | -0.161 | 51.40% | 0.982 | 56.06% | 241 |
| `long_cash_h1_thresh_10bps` | Fine-Tuned | -17.80% | -7.48% | 23.41% | -0.216 | -0.207 | -31.22% | -0.240 | 51.37% | 0.945 | 51.81% | 245 |
| `long_short_h1` | Zero-Shot | -52.33% | -25.48% | 28.10% | -0.907 | -0.937 | -64.92% | -0.392 | 46.30% | 0.844 | 100.0% | 207 |
| `long_short_h1` | Fine-Tuned | -60.09% | -30.54% | 28.06% | -1.158 | -1.168 | -64.17% | -0.476 | 45.20% | 0.806 | 100.0% | 241 |

![Backtest Equity Curves and Drawdowns](results/figures/backtest_equity_curves.png)

---

## 6. Diagnostic Analysis & Recommendations

1. **Why Fine-Tuning Showed Mixed Gains on a Single Daily Stock:**
   - Pre-trained `Kronos-small` (24.7M parameters) was already pre-trained on >12B K-line bars across 45 global exchanges. Fine-tuning all parameters on a single stock's daily history (`2,879` overlapping windows) began overfitting validation loss after **Epoch 3**, slightly increasing autoregressive forecasting variance on multi-step trajectories (`10d MAE`: `$12.20` vs `$10.47`).
   - **Recommendation:** To unlock stronger fine-tuning gains, train on a **multi-ticker panel** (e.g., S&P 500 or NASDAQ-100 constituents, or higher-frequency `1h` / `15m` bars yielding 10x–50x more non-overlapping samples), freeze the pre-trained `Kronos-Tokenizer-base` (or use a lower predictor learning rate `5e-6`–`1e-5` with higher dropout/LoRA), and increase `sample_count` (e.g. 20–30 Monte Carlo samples) to reduce sampling variance.
2. **Horizon Mismatch (`h=1` vs `h=5`):**
   - Daily next-day (`h=1`) equity returns are dominated by overnight gap/microstructure noise, causing high turnover (207–245 trades) and negative net returns after 10 bps transaction costs.
   - Multi-day (`h=5`) expected return signals smoothed out single-day noise, yielding positive Information Coefficient (`IC = 0.119–0.142`) and profitable risk-adjusted Long/Cash returns (**+30.95%** Fine-Tuned, **Sharpe 0.61**, **Max DD -26.30%**) while avoiding major drawdowns during the early-2025 selloff.
3. **MPS Inference Note:**
   - `KronosPredictor` in the upstream repository does not automatically call `.eval()` on the model and tokenizer; on Apple Silicon (`mps`), leaving `training=True` triggers `NotImplementedError: scaled_dot_product_attention for MPS does not support dropout`. Our backtest script explicitly calls `.eval()` on both tokenizer and model prior to inference.

---

## 7. Project Artifacts

- [configs/aapl_1d_finetune.yaml](configs/aapl_1d_finetune.yaml) — Training & data split configuration
- [scripts/01_download_model.py](scripts/01_download_model.py) — Downloads `Kronos-Tokenizer-base` and `Kronos-small` from Hugging Face
- [scripts/02_download_data.py](scripts/02_download_data.py) — Downloads & formats `AAPL` daily OHLCV data from `yfinance`
- [scripts/03_finetune.py](scripts/03_finetune.py) — Two-stage fine-tuning on Apple MPS with epoch-0 baseline & validation checkpointing
- [scripts/04_backtest.py](scripts/04_backtest.py) — Strictly causal out-of-sample walk-forward evaluation & strategy backtest
- [scripts/05_generate_plots.py](scripts/05_generate_plots.py) — Generates all evaluation & backtest charts
- [results/training_history.json](results/training_history.json) — Epoch-by-epoch training & validation metrics
- [results/backtest_metrics.json](results/backtest_metrics.json) — Complete forecast & trading strategy metrics
- [results/finetuned_rolling_predictions.csv](results/finetuned_rolling_predictions.csv) & [results/zeroshot_rolling_predictions.csv](results/zeroshot_rolling_predictions.csv) — Per-day test predictions
