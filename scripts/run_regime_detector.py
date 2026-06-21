"""CLI entrypoint for the regime detector project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regime_detector.config import RegimeConfig
from regime_detector.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the stock price regime detector pipeline.")
    parser.add_argument("--ticker", default="SPY", help="Ticker symbol to download from Yahoo Finance.")
    parser.add_argument("--start", default="2015-01-01", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", default=None, help="Optional end date in YYYY-MM-DD format.")
    parser.add_argument("--interval", default="1d", help="Yahoo Finance interval, e.g. 1d or 1wk.")
    parser.add_argument("--train-window", type=int, default=504, help="Walk-forward training window size.")
    parser.add_argument("--test-window", type=int, default=63, help="Walk-forward test window size.")
    parser.add_argument("--vol-window", type=int, default=20, help="Rolling volatility window.")
    parser.add_argument("--autocorr-window", type=int, default=20, help="Rolling autocorrelation window.")
    parser.add_argument("--momentum-window", type=int, default=10, help="Rolling momentum window.")
    parser.add_argument("--n-states", type=int, default=3, help="Number of HMM states.")
    parser.add_argument("--n-iter", type=int, default=300, help="HMM training iterations.")
    parser.add_argument("--output-dir", default="outputs", help="Where artifacts should be written.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RegimeConfig(
        ticker=args.ticker.upper(),
        start=args.start,
        end=args.end,
        interval=args.interval,
        volatility_window=args.vol_window,
        autocorr_window=args.autocorr_window,
        momentum_window=args.momentum_window,
        train_window=args.train_window,
        test_window=args.test_window,
        n_states=args.n_states,
        n_iter=args.n_iter,
    )
    results = run_pipeline(config=config, output_dir=args.output_dir)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
