"""Walk-forward validation and strategy simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime_detector.config import RegimeConfig
from regime_detector.hmm_model import fit_hmm, predict_states


def regime_to_exposure(regime: str, config: RegimeConfig) -> float:
    if regime == "bull":
        return config.bull_exposure
    if regime == "bear":
        return config.bear_exposure
    return config.choppy_exposure


def walk_forward_validate(features: pd.DataFrame, config: RegimeConfig) -> pd.DataFrame:
    if len(features) < config.train_window + config.test_window:
        raise ValueError("Not enough rows for walk-forward validation. Increase history or reduce window sizes.")

    windows: list[pd.DataFrame] = []
    start = 0

    while start + config.train_window + config.test_window <= len(features):
        train_slice = features.iloc[start : start + config.train_window]
        test_slice = features.iloc[start + config.train_window : start + config.train_window + config.test_window]

        fitted = fit_hmm(
            train_slice,
            feature_columns=config.feature_columns,
            n_states=config.n_states,
            covariance_type=config.covariance_type,
            n_iter=config.n_iter,
            random_state=config.random_state,
        )
        predicted = predict_states(fitted, test_slice)
        predicted["exposure"] = predicted["regime"].apply(lambda regime: regime_to_exposure(regime, config))
        predicted["asset_return"] = predicted["adj close"].pct_change().fillna(0.0)
        predicted["strategy_return"] = predicted["asset_return"] * predicted["exposure"].shift(1).fillna(config.choppy_exposure)
        predicted["window_start"] = train_slice.index[0]
        predicted["window_end"] = train_slice.index[-1]
        windows.append(predicted)

        start += config.test_window

    combined = pd.concat(windows).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")].copy()
    combined["asset_equity"] = (1.0 + combined["asset_return"]).cumprod()
    combined["strategy_equity"] = (1.0 + combined["strategy_return"]).cumprod()
    return combined


def summarize_performance(results: pd.DataFrame) -> dict[str, float]:
    strategy_returns = results["strategy_return"].fillna(0.0)
    asset_returns = results["asset_return"].fillna(0.0)
    trading_days = max(len(results), 1)

    strategy_total_return = float(results["strategy_equity"].iloc[-1] - 1.0)
    asset_total_return = float(results["asset_equity"].iloc[-1] - 1.0)
    strategy_vol = float(strategy_returns.std(ddof=0) * np.sqrt(252))
    asset_vol = float(asset_returns.std(ddof=0) * np.sqrt(252))
    strategy_sharpe = float((strategy_returns.mean() / strategy_returns.std(ddof=0)) * np.sqrt(252)) if strategy_returns.std(ddof=0) > 0 else 0.0
    asset_sharpe = float((asset_returns.mean() / asset_returns.std(ddof=0)) * np.sqrt(252)) if asset_returns.std(ddof=0) > 0 else 0.0

    return {
        "rows": float(trading_days),
        "strategy_total_return": strategy_total_return,
        "asset_total_return": asset_total_return,
        "strategy_annualized_volatility": strategy_vol,
        "asset_annualized_volatility": asset_vol,
        "strategy_sharpe": strategy_sharpe,
        "asset_sharpe": asset_sharpe,
    }

