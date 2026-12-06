# Kronos Stock Price Prediction (Fine-Tuning & Out-of-Sample Backtest)

End-to-end pipeline for fine-tuning the **Kronos** financial candlestick foundation model (`NeoQuasar/Kronos-small` + `NeoQuasar/Kronos-Tokenizer-base`) on historical `AAPL` stock data from `yfinance`, followed by a strictly out-of-sample walk-forward backtest (`2024-05` to `2026-11`).

See **[REPORT.md](REPORT.md)** for full methodology, diagnostic analysis, and complete benchmark tables.

---

## Highlights (Out-of-Sample Test Split: `2024-05-20` to `2026-11-30`)

- **Tokenizer Fine-Tuning:** Reduced validation reconstruction MSE by **17.8%** (`0.01153 → 0.00947` at Epoch 5).
- **Predictor Fine-Tuning:** Improved validation cross-entropy loss from `3.2495 → 3.1553` at Epoch 3 (early validation checkpointing prevented single-ticker overfitting).
- **5-Day Signal (`long_cash_h5_signal`, 10 bps transaction cost):**
  - **Fine-Tuned Kronos:** **+30.95% return**, **11.29% CAGR**, **0.606 Sharpe**, **55.95% win rate**, **-26.30% max drawdown** (39.7% exposure).
  - **Zero-Shot Kronos:** **+27.94% return**, **10.27% CAGR**, **0.568 Sharpe**, **54.92% win rate**, **-24.29% max drawdown** (49.6% exposure).
  - **AAPL Buy & Hold:** **+88.36% return**, **28.57% CAGR**, **1.039 Sharpe**, **-33.36% max drawdown** (100% exposure).

![Out-of-Sample Equity Curves](results/figures/backtest_equity_curves.png)

---

## Repository Structure

```text
├── configs/
│   └── aapl_1d_finetune.yaml   # Portable training & split config (70/15/15)
├── data/
│   ├── AAPL_1d.csv             # Adjusted daily OHLCV+amount (2010–2026, yfinance)
│   └── AAPL_1d_meta.json       # Chronological train/val/test split metadata
├── scripts/
│   ├── 01_download_model.py    # Download Kronos-Tokenizer-base & Kronos-small
│   ├── 02_download_data.py     # Download & preprocess yfinance OHLCV data
│   ├── 03_finetune.py          # Two-stage fine-tuning (CUDA / Apple MPS / CPU)
│   ├── 04_backtest.py          # Strictly causal walk-forward backtest & metrics
│   ├── 05_generate_plots.py    # Generate training & backtest evaluation plots
│   └── predict.py              # Interactive ticker/date accuracy check & forecast
├── results/
│   ├── figures/                # PNG plots for training, forecasts, and backtest
│   ├── training_history.json   # Epoch-by-epoch train/val loss history
│   ├── backtest_metrics.json   # Forecast & trading strategy metrics
│   └── *.csv                   # Rolling & 10-day trajectory predictions
├── requirements.txt
├── README.md
└── REPORT.md
```

*(Note: `Kronos/`, `pretrained/`, and `checkpoints/` are excluded via `.gitignore` and generated locally during setup.)*

---

## Setup & Reproduction

1. **Create a Python 3.11 environment and install dependencies:**
   ```bash
   conda create -n kronos python=3.11 -y
   conda activate kronos
   pip install -r requirements.txt
   ```

2. **Clone the official Kronos model repository into the project root:**
   ```bash
   git clone https://github.com/shiyu-coder/Kronos.git
   ```

3. **Run the full pipeline:**
   ```bash
   python scripts/01_download_model.py
   python scripts/02_download_data.py
   python scripts/03_finetune.py
   python scripts/04_backtest.py
   python scripts/05_generate_plots.py
   ```

4. **Interactive Prediction & Custom Date Checker:**
   ```bash
   python scripts/predict.py
   ```
   Or via CLI flags (test a past unseen date against actual prices, or forecast future trading days):
   ```bash
   python scripts/predict.py --ticker AAPL --mode check --date 2026-10-01 --days 5
   python scripts/predict.py --ticker AAPL --mode future --days 5
   ```

---

## Running the Web Dashboard (Optional)

The cloned `Kronos/webui` directory includes an interactive Flask + Plotly dashboard for exploring candlestick forecasts in your browser (`http://localhost:7070`):

1. **Install the Web UI dependencies:**
   ```bash
   pip install -r Kronos/webui/requirements.txt
   ```

2. **Copy your downloaded stock data into `Kronos/data/` so it appears in the dashboard dropdown:**
   ```bash
   mkdir -p Kronos/data
   cp data/AAPL_1d.csv Kronos/data/
   ```

3. **Start the Web UI server:**
   ```bash
   cd Kronos/webui
   python run.py
   ```

4. **Open [http://localhost:7070](http://localhost:7070)** in your browser.
   - Select `AAPL_1d.csv` as the data file, choose a Kronos model (`kronos-small` / `kronos-mini` / `kronos-base`), and click **Load Model** → **Predict**.
   - *Note for Apple Silicon Mac users:* Select **`cpu`** as the device in the Web UI (upstream `Kronos/webui/app.py` runs pre-trained Hugging Face weights without `.eval()`, so `mps` may trigger an attention dropout error). Use `scripts/predict.py` or `scripts/04_backtest.py` for MPS-accelerated inference with your **fine-tuned** checkpoint.
