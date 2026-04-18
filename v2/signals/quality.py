"""Quality / profitability signal."""

from __future__ import annotations

from v2.data.client import FDClient
from v2.models import SignalResult
from v2.signals.base import BaseSignal


class QualitySignal(BaseSignal):
    """Composite quality signal based on profitability and financial strength.

    High-quality companies earn strong returns on capital, carry manageable
    debt, and generate wide margins.  Signal is positive for quality, negative
    for financially weak companies.
    """

    @property
    def name(self) -> str:
        return "quality"

    def compute(
        self,
        ticker: str,
        end_date: str,
        *,
        api_key: str | None = None,
    ) -> SignalResult:
        with FDClient(api_key=api_key) as fd:
            metrics_list = fd.get_financial_metrics(ticker, end_date, period="ttm", limit=1)

        if not metrics_list:
            return SignalResult(
                signal_name=self.name, value=0.0, metadata={"reason": "no_metrics"}
            )

        m = metrics_list[0]
        components: dict[str, float] = {}
        scores: list[float] = []

        # ROE: > 20 % excellent, < 5 % poor
        if m.return_on_equity is not None:
            roe_score = self._sigmoid(m.return_on_equity * 5.0 - 1.0, scale=1.5)
            components["roe_score"] = roe_score
            scores.append(roe_score)

        # ROIC: > 15 % is excellent capital allocation
        if m.return_on_invested_capital is not None:
            roic_score = self._sigmoid(m.return_on_invested_capital * 6.0 - 1.0, scale=1.5)
            components["roic_score"] = roic_score
            scores.append(roic_score)

        # Gross margin: > 40 % = high-quality, < 20 % = commodity business
        if m.gross_margin is not None:
            gm_score = self._sigmoid(m.gross_margin * 2.5 - 1.0, scale=1.5)
            components["gross_margin_score"] = gm_score
            scores.append(gm_score)

        # Debt-to-equity: lower is better; D/E of 1.0 maps to ~0
        if m.debt_to_equity is not None:
            de_score = self._sigmoid(-m.debt_to_equity * 0.5 + 0.5, scale=2.0)
            components["debt_equity_score"] = de_score
            scores.append(de_score)

        # Interest coverage: > 5× safe; < 2× stressed
        if m.interest_coverage is not None:
            ic_score = self._sigmoid(m.interest_coverage / 5.0 - 1.0, scale=1.0)
            components["interest_coverage_score"] = ic_score
            scores.append(ic_score)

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
        )
