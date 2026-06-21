"""Visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REGIME_COLORS = {
    "bull": "#2ecc71",
    "bear": "#e74c3c",
    "choppy": "#3498db",
}


def plot_regimes(results: pd.DataFrame, ticker: str, output_path: Path) -> None:
    fig, (ax_price, ax_equity) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    ax_price.plot(results.index, results["adj close"], color="black", linewidth=1.3, label=f"{ticker} Adj Close")
    for regime, color in REGIME_COLORS.items():
        subset = results[results["regime"] == regime]
        ax_price.scatter(subset.index, subset["adj close"], s=16, color=color, label=regime, alpha=0.7)
    ax_price.set_title(f"{ticker} Price With Inferred Regimes")
    ax_price.set_ylabel("Price")
    ax_price.legend(loc="upper left")

    ax_equity.plot(results.index, results["asset_equity"], label="Buy and Hold", linewidth=1.4, color="#7f8c8d")
    ax_equity.plot(results.index, results["strategy_equity"], label="Strategy Switch", linewidth=1.8, color="#8e44ad")
    ax_equity.set_title("Walk-Forward Equity Curves")
    ax_equity.set_ylabel("Equity")
    ax_equity.legend(loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

