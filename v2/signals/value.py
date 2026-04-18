"""Fundamental value signal."""

from __future__ import annotations

from v2.data.client import FDClient
from v2.models import SignalResult
from v2.signals.base import BaseSignal

# Rough sector median P/E ratios; used to contextualise the P/E score
_SECTOR_PE_MEDIANS: dict[str, float] = {
    "Technology": 28.0,
    "Healthcare": 22.0,
    "Financial Services": 14.0,
    "Consumer Cyclical": 18.0,
    "Industrials": 18.0,
    "Energy": 12.0,
    "Utilities": 16.0,
    "Communication Services": 20.0,
    "Consumer Defensive": 20.0,
    "Materials": 15.0,
}
_DEFAULT_PE = 18.0


class ValueSignal(BaseSignal):
    """Composite fundamental value signal.

    Scores P/E, P/B, EV/EBITDA, and FCF yield relative to reasonable norms,
    then aggregates to a [-1, +1] signal.
    Positive = cheap, negative = expensive.
    """

    @property
    def name(self) -> str:
        return "value"

    def compute(
        self,
        ticker: str,
        end_date: str,
        *,
        api_key: str | None = None,
    ) -> SignalResult:
        with FDClient(api_key=api_key) as fd:
            metrics_list = fd.get_financial_metrics(ticker, end_date, period="ttm", limit=1)
            facts = fd.get_company_facts(ticker)

        if not metrics_list:
            return SignalResult(
                signal_name=self.name, value=0.0, metadata={"reason": "no_metrics"}
            )

        m = metrics_list[0]
        sector = facts.sector if facts else None
        pe_target = _SECTOR_PE_MEDIANS.get(sector or "", _DEFAULT_PE)

        components: dict[str, float] = {}
        scores: list[float] = []

        # P/E: score positively when P/E is below sector median
        if m.price_to_earnings_ratio is not None and m.price_to_earnings_ratio > 0:
            pe_score = self._sigmoid((pe_target / m.price_to_earnings_ratio) - 1.0, scale=2.0)
            components["pe_score"] = pe_score
            scores.append(pe_score)

        # P/B: < 1.5 is cheap, > 5 is expensive
        if m.price_to_book_ratio is not None and m.price_to_book_ratio > 0:
            pb_score = self._sigmoid((1.5 / m.price_to_book_ratio) - 1.0, scale=2.0)
            components["pb_score"] = pb_score
            scores.append(pb_score)

        # FCF yield: > 5 % is attractive (value = fcf_yield * 20 - 1 maps 5 % → 0)
        if m.free_cash_flow_yield is not None:
            fcf_score = self._sigmoid(m.free_cash_flow_yield * 20.0 - 1.0, scale=1.0)
            components["fcf_score"] = fcf_score
            scores.append(fcf_score)

        # EV/EBITDA: < 10 cheap, > 20 expensive (12 → neutral)
        if (
            m.enterprise_value_to_ebitda_ratio is not None
            and m.enterprise_value_to_ebitda_ratio > 0
        ):
            ev_score = self._sigmoid(
                (12.0 / m.enterprise_value_to_ebitda_ratio) - 1.0, scale=2.0
            )
            components["ev_ebitda_score"] = ev_score
            scores.append(ev_score)

        if not scores:
            return SignalResult(
                signal_name=self.name,
                value=0.0,
                components=components,
                metadata={"reason": "no_valid_metrics"},
            )

        value = sum(scores) / len(scores)
        return SignalResult(
            signal_name=self.name,
            value=self._normalize_to_signal(value),
            components=components,
            metadata={"sector": sector, "pe_target": pe_target},
        )
