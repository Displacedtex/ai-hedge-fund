"""Quantitative signal registry.

Concrete signals register here as they are implemented.
See v2/signals/base.py for the BaseSignal ABC.
"""

from __future__ import annotations

from v2.signals.base import BaseSignal
from v2.signals.momentum import MomentumSignal
from v2.signals.quality import QualitySignal
from v2.signals.value import ValueSignal

SIGNAL_REGISTRY: dict[str, type[BaseSignal]] = {
    "momentum": MomentumSignal,
    "value": ValueSignal,
    "quality": QualitySignal,
}
