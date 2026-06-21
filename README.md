# Stock Price Regime Detector

This project detects market regimes from OHLCV data using a Hidden Markov Model (HMM). It pulls price data with `yfinance`, engineers regime-sensitive features with `pandas`, classifies hidden market states with `hmmlearn`, validates the model with walk-forward testing, and visualizes the results with `matplotlib`.

## What This Project Does

- Downloads OHLCV data from Yahoo Finance
- Engineers features such as rolling volatility, autocorrelation, momentum, and log returns
- Fits a Gaussian HMM to identify latent market states
- Maps hidden states to interpretable labels like `bull`, `bear`, and `choppy`
- Evaluates the regime detector with walk-forward validation
- Simulates a live strategy switch driven by the latest inferred regime
- Saves plots and validation outputs for inspection

## Project Structure

```text
regime_detector/
  __init__.py
  config.py
  data.py
  features.py
  hmm_model.py
  backtest.py
  plotting.py
  pipeline.py
scripts/
  run_regime_detector.py
requirements.txt
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

Run the full pipeline on SPY:

```bash
python scripts/run_regime_detector.py --ticker SPY
```

Run on another asset with a longer history:

```bash
python scripts/run_regime_detector.py --ticker QQQ --start 2010-01-01 --train-window 504 --test-window 63
```

Outputs are written to `outputs/<ticker>/`.

## How It Works

### 1. Data

We fetch OHLCV bars from Yahoo Finance through `yfinance`. The default interval is daily and the default start date is `2015-01-01`.

### 2. Feature Engineering

The model uses features designed to capture regime structure:

- `log_return`: daily log return
- `rolling_volatility`: rolling standard deviation of returns
- `autocorrelation_1`: rolling lag-1 autocorrelation of returns
- `momentum`: rolling price momentum
- `volume_change`: log change in volume
- `intraday_range`: normalized daily high-low range

These are standardized before fitting the HMM.

### 3. Hidden Markov Model

We fit a 3-state Gaussian HMM. The raw hidden states are then ranked by average forward returns and volatility to assign interpretable regime names:

- `bull`: strongest returns with manageable volatility
- `bear`: weakest returns
- `choppy`: middling returns and/or elevated volatility

### 4. Walk-Forward Validation

Instead of fitting once on the full dataset, we repeatedly:

1. train on a rolling window
2. infer regimes on the next out-of-sample block
3. evaluate regime behavior and a simple strategy switch

This gives a more realistic picture of live performance.

### 5. Live Strategy Switch

The demo strategy switch is intentionally simple:

- `bull`: full long exposure
- `choppy`: reduced exposure
- `bear`: defensive or flat

This is a framework, not investment advice. The point is to make regime predictions operational.

## Example Learning Extensions

If you want to maximize both project value and your learning, these are the best next upgrades:

- Compare daily and weekly regimes
- Add macro features like rates, VIX, or credit spreads
- Test more states, such as 2, 3, 4, or 5
- Swap the Gaussian HMM for GMM-HMM or Markov-switching models
- Add transaction costs and turnover analysis
- Run the same pipeline across ETFs, sectors, crypto, and international indexes
- Deploy the latest-regime signal as a scheduled script or dashboard

## Important Caveats

- HMM states are unstable if features are noisy or sample windows are too short
- Yahoo Finance data can include gaps or revisions
- Regime labels are inferred after the fact and should be treated as approximations
- Walk-forward validation is better than in-sample fitting, but still not a guarantee of future edge

## Suggested Use Cases

- SPY or QQQ regime overlay
- BTC-USD bull/bear/chop detection
- Sector rotation filter
- Trend-following strategy on/off switch
- Risk reduction layer for discretionary trading

## Next Milestones

- Add tests for feature engineering and state labeling
- Add a notebook for exploration
- Add model selection across state counts
- Add scheduled execution for live updates
- Add dashboard or API serving layer

