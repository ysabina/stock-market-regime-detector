"""Pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from regime_detector.backtest import summarize_performance, walk_forward_validate
from regime_detector.config import RegimeConfig
from regime_detector.data import download_ohlcv
from regime_detector.features import engineer_features
from regime_detector.hmm_model import fit_hmm, latest_regime_signal
from regime_detector.live import build_live_signal
from regime_detector.plotting import plot_regimes


def run_pipeline(config: RegimeConfig, output_dir: str = "outputs") -> dict[str, object]:
    raw = download_ohlcv(
        ticker=config.ticker,
        start=config.start,
        end=config.end,
        interval=config.interval,
    )
    features = engineer_features(
        raw,
        volatility_window=config.volatility_window,
        autocorr_window=config.autocorr_window,
        momentum_window=config.momentum_window,
    )

    walk_forward = walk_forward_validate(features, config)
    summary = summarize_performance(walk_forward)

    fitted_full = fit_hmm(
        features,
        feature_columns=config.feature_columns,
        n_states=config.n_states,
        covariance_type=config.covariance_type,
        n_iter=config.n_iter,
        random_state=config.random_state,
    )
    signal_timestamp, latest_regime = latest_regime_signal(fitted_full, features)

    ticker_output_dir = Path(output_dir) / config.ticker.upper()
    ticker_output_dir.mkdir(parents=True, exist_ok=True)

    walk_forward.to_csv(ticker_output_dir / "walk_forward_results.csv")
    features.to_csv(ticker_output_dir / "features.csv")
    plot_regimes(walk_forward, config.ticker.upper(), ticker_output_dir / "regimes.png")
    regime_distribution = walk_forward["regime"].value_counts(normalize=True).sort_index().to_dict()

    summary_payload = {
        "ticker": config.ticker.upper(),
        "latest_signal_timestamp": str(signal_timestamp),
        "latest_regime": latest_regime,
        "live_signal": build_live_signal(latest_regime, config),
        "state_to_regime": {str(int(state)): regime for state, regime in fitted_full.state_to_regime.items()},
        "walk_forward_regime_distribution": regime_distribution,
        "performance": summary,
    }
    with (ticker_output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    return summary_payload
