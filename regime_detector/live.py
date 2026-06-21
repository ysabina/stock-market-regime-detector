"""Helpers for turning regimes into live strategy actions."""

from __future__ import annotations

from regime_detector.backtest import regime_to_exposure
from regime_detector.config import RegimeConfig


def build_live_signal(regime: str, config: RegimeConfig) -> dict[str, object]:
    exposure = regime_to_exposure(regime, config)
    if regime == "bull":
        action = "risk_on"
    elif regime == "bear":
        action = "risk_off"
    else:
        action = "reduce_risk"

    return {
        "regime": regime,
        "target_exposure": exposure,
        "action": action,
    }
