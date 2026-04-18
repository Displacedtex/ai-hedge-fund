"""v2 quantitative signals API routes."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.backend.database.connection import get_db
from app.backend.services.api_key_service import ApiKeyService
from v2.models import QuantSignals, SignalResult
from v2.signals import SIGNAL_REGISTRY

router = APIRouter(prefix="/v2")

_executor = ThreadPoolExecutor(max_workers=4)

# Instantiate one of each registered signal (signals are stateless)
_SIGNALS = {name: cls() for name, cls in SIGNAL_REGISTRY.items()}


class SignalsRequest(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=20, description="List of ticker symbols")
    end_date: str = Field(description="ISO date, e.g. '2024-12-31'")
    signals: list[str] = Field(
        default=["momentum", "value", "quality"],
        description="Signal names to compute",
    )
    api_key: str | None = Field(default=None, description="Financial Datasets API key (optional override)")


class SignalsResponse(BaseModel):
    results: dict[str, QuantSignals]


@router.post(
    "/signals",
    response_model=SignalsResponse,
    summary="Compute quantitative signals",
    description=(
        "Run one or more v2 quantitative signals (momentum, value, quality) "
        "for a list of tickers as-of *end_date*. Each signal returns a score "
        "in [-1, +1] and a composite score is averaged across all requested signals."
    ),
)
async def compute_signals(
    req: SignalsRequest,
    db: Session = Depends(get_db),
) -> SignalsResponse:
    unknown = set(req.signals) - set(_SIGNALS.keys())
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown signals: {sorted(unknown)}. Available: {sorted(_SIGNALS.keys())}",
        )

    # Resolve API key: request body → DB → environment
    api_key = req.api_key
    if not api_key:
        api_key_service = ApiKeyService(db)
        keys = api_key_service.get_api_keys_dict()
        api_key = keys.get("FINANCIAL_DATASETS_API_KEY") or os.environ.get("FINANCIAL_DATASETS_API_KEY")

    loop = asyncio.get_event_loop()

    async def _compute_ticker(ticker: str) -> QuantSignals:
        signal_results: dict[str, SignalResult] = {}
        for sig_name in req.signals:
            signal = _SIGNALS[sig_name]
            try:
                result = await loop.run_in_executor(
                    _executor,
                    lambda s=signal, t=ticker: s.compute(t, req.end_date, api_key=api_key),
                )
                signal_results[sig_name] = result
            except Exception as exc:  # noqa: BLE001
                signal_results[sig_name] = SignalResult(
                    signal_name=sig_name,
                    value=0.0,
                    metadata={"error": str(exc)},
                )

        scores = [r.value for r in signal_results.values()]
        composite = sum(scores) / len(scores) if scores else None

        return QuantSignals(
            ticker=ticker,
            date=req.end_date,
            signals=signal_results,
            composite_score=composite,
        )

    tasks = [_compute_ticker(t) for t in req.tickers]
    results_list = await asyncio.gather(*tasks)

    return SignalsResponse(results={qs.ticker: qs for qs in results_list})


@router.get(
    "/signals/available",
    summary="List available signal names",
)
async def available_signals() -> dict[str, list[str]]:
    """Return the names of all registered v2 signals."""
    return {"signals": list(_SIGNALS.keys())}
