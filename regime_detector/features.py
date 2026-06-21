"""Feature engineering for regime detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_autocorrelation(series: pd.Series, window: int, lag: int = 1) -> pd.Series:
    return series.rolling(window).apply(lambda values: pd.Series(values).autocorr(lag=lag), raw=False)


def engineer_features(
    data: pd.DataFrame,
    volatility_window: int,
    autocorr_window: int,
    momentum_window: int,
) -> pd.DataFrame:
    features = data.copy()
    features["log_return"] = np.log(features["adj close"]).diff()
    features["rolling_volatility"] = features["log_return"].rolling(volatility_window).std()
    features["autocorrelation_1"] = _rolling_autocorrelation(features["log_return"], autocorr_window, lag=1)
    features["momentum"] = features["adj close"].pct_change(momentum_window)
    features["volume_change"] = np.log1p(features["volume"]).diff()
    features["intraday_range"] = (features["high"] - features["low"]) / features["close"].replace(0, np.nan)
    features["forward_return_1"] = features["adj close"].pct_change().shift(-1)
    features = features.replace([np.inf, -np.inf], np.nan).dropna()
    return features

