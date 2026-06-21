"""Project configuration."""

from dataclasses import dataclass, field


@dataclass
class RegimeConfig:
    ticker: str = "SPY"
    start: str = "2015-01-01"
    end: str | None = None
    interval: str = "1d"
    volatility_window: int = 20
    autocorr_window: int = 20
    momentum_window: int = 10
    train_window: int = 504
    test_window: int = 63
    n_states: int = 3
    covariance_type: str = "full"
    n_iter: int = 300
    random_state: int = 42
    feature_columns: list[str] = field(
        default_factory=lambda: [
            "log_return",
            "rolling_volatility",
            "autocorrelation_1",
            "momentum",
            "volume_change",
            "intraday_range",
        ]
    )
    bull_exposure: float = 1.0
    choppy_exposure: float = 0.35
    bear_exposure: float = 0.0

