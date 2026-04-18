"""Price momentum signal."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from v2.data.client import FDClient
from v2.models import SignalResult
from v2.signals.base import BaseSignal


class MomentumSignal(BaseSignal):
    """12-1 month price momentum with RSI and volume trend components.

    Score = 0.6 * (12-1M momentum) + 0.3 * RSI-derived signal + 0.1 * volume trend
    All components clamped to [-1, +1].
    """

    @property
    def name(self) -> str:
        return "momentum"

    def compute(
        self,
        ticker: str,
        end_date: str,
        *,
        api_key: str | None = None,
    ) -> SignalResult:
        end = date.fromisoformat(end_date)
        start_long = (end - timedelta(days=390)).isoformat()

        with FDClient(api_key=api_key) as fd:
            prices = fd.get_prices(ticker, start_long, end_date)

        if len(prices) < 30:
            return SignalResult(
                signal_name=self.name,
                value=0.0,
                metadata={"reason": "insufficient_data", "bars": len(prices)},
            )

        closes = pd.Series(
            {p.time[:10]: p.close for p in prices}
        ).sort_index()

        # 12-1 month momentum: return from ~252 trading days ago to ~21 days ago
        # skips the most recent month to avoid short-term reversal contamination
        if len(closes) >= 252:
            momentum_raw = (closes.iloc[-21] / closes.iloc[-252]) - 1.0
        elif len(closes) >= 63:
            momentum_raw = (closes.iloc[-1] / closes.iloc[0]) - 1.0
        else:
            momentum_raw = 0.0

        # RSI component: normalise RSI(14) from [0,100] to [-1,+1]
        rsi = self._compute_rsi(closes)
        rsi_signal = (rsi - 50.0) / 50.0

        # Volume trend: 20-day avg vs 60-day avg volume
        if len(prices) >= 60:
            vols = pd.Series([p.volume for p in prices[-60:]])
            vol_20 = vols.iloc[-20:].mean()
            vol_60 = vols.mean()
            vol_trend = self._normalize_to_signal((vol_20 / vol_60 - 1.0) * 2.0)
        else:
            vol_trend = 0.0

        momentum_clamped = self._sigmoid(momentum_raw, scale=3.0)
        value = 0.6 * momentum_clamped + 0.3 * rsi_signal + 0.1 * vol_trend

        return SignalResult(
            signal_name=self.name,
            value=self._normalize_to_signal(value),
            components={
                "momentum_12_1": momentum_clamped,
                "rsi_signal": rsi_signal,
                "vol_trend": vol_trend,
            },
            metadata={"rsi": rsi, "raw_momentum_12_1": momentum_raw},
        )
