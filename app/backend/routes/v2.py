"""v2 quantitative signals API routes."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.backend.database.connection import get_db
from app.backend.services.api_key_service import ApiKeyService
from v2.models import QuantSignals, SignalResult
from v2.signals import SIGNAL_REGISTRY

router = APIRouter(prefix="/v2")

_executor = ThreadPoolExecutor(max_workers=4)
_SIGNALS = {name: cls() for name, cls in SIGNAL_REGISTRY.items()}

# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------
# Set V2_API_KEY in your environment to require callers to pass
# `X-API-Key: <key>` on every v2 request.  When the env var is unset the
# server runs in open/local mode with no auth required.

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _require_auth(x_api_key: str | None = Depends(_api_key_header)) -> None:
    expected = os.environ.get("V2_API_KEY")
    if not expected:
        return  # open mode — no key configured
    if x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _resolve_fd_key(override: str | None, db: Session) -> str | None:
    """Return the Financial Datasets API key from override → DB → env."""
    if override:
        return override
    keys = ApiKeyService(db).get_api_keys_dict()
    return keys.get("FINANCIAL_DATASETS_API_KEY") or os.environ.get("FINANCIAL_DATASETS_API_KEY")


async def _run_signals(
    tickers: list[str],
    end_date: str,
    signal_names: list[str],
    fd_api_key: str | None,
) -> dict[str, QuantSignals]:
    unknown = set(signal_names) - set(_SIGNALS.keys())
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown signals: {sorted(unknown)}. Available: {sorted(_SIGNALS.keys())}",
        )

    loop = asyncio.get_event_loop()

    async def _compute_ticker(ticker: str) -> QuantSignals:
        results: dict[str, SignalResult] = {}
        for sig_name in signal_names:
            signal = _SIGNALS[sig_name]
            try:
                result = await loop.run_in_executor(
                    _executor,
                    lambda s=signal, t=ticker: s.compute(t, end_date, api_key=fd_api_key),
                )
                results[sig_name] = result
            except Exception as exc:  # noqa: BLE001
                results[sig_name] = SignalResult(
                    signal_name=sig_name, value=0.0, metadata={"error": str(exc)}
                )
        scores = [r.value for r in results.values()]
        return QuantSignals(
            ticker=ticker,
            date=end_date,
            signals=results,
            composite_score=sum(scores) / len(scores) if scores else None,
        )

    items = await asyncio.gather(*[_compute_ticker(t) for t in tickers])
    return {qs.ticker: qs for qs in items}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class SignalsRequest(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=20)
    end_date: str = Field(description="ISO date — e.g. '2024-12-31'")
    signals: list[str] = Field(default=["momentum", "value", "quality"])
    fd_api_key: str | None = Field(default=None, description="Financial Datasets key override")


class SignalsResponse(BaseModel):
    results: dict[str, QuantSignals]


# ---------------------------------------------------------------------------
# POST /v2/signals  — full JSON body, suitable for code / scripts
# ---------------------------------------------------------------------------

@router.post(
    "/signals",
    response_model=SignalsResponse,
    summary="Compute quantitative signals (POST)",
    dependencies=[Depends(_require_auth)],
)
async def compute_signals_post(
    req: SignalsRequest,
    db: Session = Depends(get_db),
) -> SignalsResponse:
    """Run momentum / value / quality signals for a list of tickers."""
    fd_key = _resolve_fd_key(req.fd_api_key, db)
    return SignalsResponse(
        results=await _run_signals(req.tickers, req.end_date, req.signals, fd_key)
    )


# ---------------------------------------------------------------------------
# GET /v2/signals  — query-string params, suitable for spreadsheets / no-code
# ---------------------------------------------------------------------------

@router.get(
    "/signals",
    response_model=SignalsResponse,
    summary="Compute quantitative signals (GET)",
    description=(
        "Spreadsheet-friendly variant.  Pass tickers as a comma-separated "
        "string: `?tickers=AAPL,MSFT&end_date=2024-12-31`\n\n"
        "**Google Sheets**: `=IMPORTDATA(\"http://host/v2/signals?tickers=AAPL&end_date=2024-12-31\")`\n\n"
        "**Excel Power Query**: *Data → From Web* → paste the URL."
    ),
    dependencies=[Depends(_require_auth)],
)
async def compute_signals_get(
    tickers: str = Query(..., description="Comma-separated ticker symbols, e.g. AAPL,MSFT"),
    end_date: str = Query(..., description="ISO date, e.g. 2024-12-31"),
    signals: str = Query(default="momentum,value,quality", description="Comma-separated signal names"),
    db: Session = Depends(get_db),
) -> SignalsResponse:
    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if not ticker_list or len(ticker_list) > 20:
        raise HTTPException(status_code=422, detail="Provide 1–20 comma-separated tickers")
    signal_list = [s.strip() for s in signals.split(",") if s.strip()]
    fd_key = _resolve_fd_key(None, db)
    return SignalsResponse(
        results=await _run_signals(ticker_list, end_date, signal_list, fd_key)
    )


# ---------------------------------------------------------------------------
# GET /v2/signals/available
# ---------------------------------------------------------------------------

@router.get("/signals/available", summary="List available signal names")
async def available_signals() -> dict[str, list[str]]:
    return {"signals": list(_SIGNALS.keys())}
