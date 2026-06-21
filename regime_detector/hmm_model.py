"""HMM training and interpretation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler


@dataclass
class FittedRegimeModel:
    model: GaussianHMM
    scaler: StandardScaler
    feature_columns: list[str]
    state_to_regime: dict[int, str]


def fit_hmm(features: pd.DataFrame, feature_columns: list[str], n_states: int, covariance_type: str, n_iter: int, random_state: int) -> FittedRegimeModel:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[feature_columns])

    model = GaussianHMM(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
    )
    model.fit(x_train)

    hidden_states = model.predict(x_train)
    interpreted = features.copy()
    interpreted["state"] = hidden_states
    state_to_regime = map_states_to_regimes(interpreted)

    return FittedRegimeModel(
        model=model,
        scaler=scaler,
        feature_columns=feature_columns,
        state_to_regime=state_to_regime,
    )


def predict_states(fitted: FittedRegimeModel, features: pd.DataFrame) -> pd.DataFrame:
    transformed = fitted.scaler.transform(features[fitted.feature_columns])
    states = fitted.model.predict(transformed)

    result = features.copy()
    result["state"] = states
    result["regime"] = result["state"].map(fitted.state_to_regime)
    return result


def map_states_to_regimes(data_with_states: pd.DataFrame) -> dict[int, str]:
    """Assign interpretable labels from state behavior."""
    state_metrics = (
        data_with_states.groupby("state")
        .agg(
            avg_forward_return=("forward_return_1", "mean"),
            avg_log_return=("log_return", "mean"),
            avg_volatility=("rolling_volatility", "mean"),
        )
        .sort_index()
    )

    states = list(state_metrics.index)
    bull_state = state_metrics["avg_forward_return"].idxmax()
    bear_state = state_metrics["avg_forward_return"].idxmin()
    remaining = [state for state in states if state not in {bull_state, bear_state}]

    mapping: dict[int, str] = {}
    mapping[bull_state] = "bull"
    mapping[bear_state] = "bear"

    for state in remaining:
        mapping[state] = "choppy"

    return mapping


def latest_regime_signal(fitted: FittedRegimeModel, features: pd.DataFrame) -> tuple[pd.Timestamp, str]:
    predicted = predict_states(fitted, features)
    latest_index = predicted.index[-1]
    latest_regime = str(predicted.iloc[-1]["regime"])
    return latest_index, latest_regime

