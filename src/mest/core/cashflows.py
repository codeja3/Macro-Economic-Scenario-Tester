"""Structured multi-stream cash-flow events for MEST decumulation modeling.

Supports recurring income streams (Social Security, pensions, annuities),
recurring expenses (mortgages, healthcare), and one-time lump sums
(`start_month == end_month`) in either COLA-adjusted real dollars or fixed
nominal dollars.
"""

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

CashFlowKind = Literal["income", "expense"]


@dataclass(frozen=True)
class CashFlowEvent:
    """Immutable cash-flow stream or one-time lump-sum event."""

    name: str
    kind: CashFlowKind
    monthly_amount: float
    start_month: int
    end_month: int
    inflation_adjusted: bool = True

    def __post_init__(self) -> None:
        """Validates event invariants immediately on construction."""
        if not self.name or not self.name.strip():
            raise ValueError("CashFlowEvent 'name' must be a non-empty string.")
        if self.kind not in ("income", "expense"):
            raise ValueError(f"CashFlowEvent 'kind' must be 'income' or 'expense', got {self.kind!r}.")
        if not math.isfinite(self.monthly_amount) or self.monthly_amount <= 0.0:
            raise ValueError("CashFlowEvent 'monthly_amount' must be finite and > 0.")
        if self.start_month < 1:
            raise ValueError("CashFlowEvent 'start_month' must be >= 1.")
        if self.end_month < self.start_month:
            raise ValueError("CashFlowEvent 'end_month' must be >= start_month.")


def build_cashflow_vectors(
    events: tuple[CashFlowEvent, ...], duration_months: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compiles structured cash-flow events into monthly net withdrawal vectors.

    Expenses add to net portfolio withdrawal (`+amount`); incomes reduce net
    portfolio withdrawal (`-amount`). Events extending past `duration_months`
    are cleanly clipped to the horizon.

    Args:
        events: Tuple of validated CashFlowEvent entries.
        duration_months: Simulation horizon in months.

    Returns:
        Tuple `(real_net, nominal_net)` of shape `(duration_months,)`:
        - `real_net[t - 1]`: net real-dollar withdrawal delta at month `t`.
        - `nominal_net[t - 1]`: net fixed nominal-dollar withdrawal delta at month `t`
          (to be deflated by cumulative path inflation `(1 + pi_1)...(1 + pi_t)`).
    """
    real_net = np.zeros(duration_months, dtype=np.float64)
    nominal_net = np.zeros(duration_months, dtype=np.float64)

    for ev in events:
        if ev.start_month > duration_months:
            continue
        start_idx = ev.start_month - 1
        end_idx = min(ev.end_month, duration_months)
        signed_amount = ev.monthly_amount if ev.kind == "expense" else -ev.monthly_amount
        if ev.inflation_adjusted:
            real_net[start_idx:end_idx] += signed_amount
        else:
            nominal_net[start_idx:end_idx] += signed_amount

    return real_net, nominal_net


def cashflow_to_dict(event: CashFlowEvent) -> dict[str, Any]:
    """Serializes a CashFlowEvent into a JSON-safe dictionary."""
    return {
        "name": event.name,
        "kind": event.kind,
        "monthly_amount": float(event.monthly_amount),
        "start_month": int(event.start_month),
        "end_month": int(event.end_month),
        "inflation_adjusted": bool(event.inflation_adjusted),
    }


def cashflow_from_dict(data: dict[str, Any]) -> CashFlowEvent:
    """Deserializes and validates a CashFlowEvent from a raw dictionary."""
    raw_kind = str(data.get("kind", ""))
    if raw_kind not in ("income", "expense"):
        raise ValueError(f"Invalid cash-flow kind: {raw_kind!r}")
    kind: CashFlowKind = "income" if raw_kind == "income" else "expense"
    return CashFlowEvent(
        name=str(data.get("name", "")).strip(),
        kind=kind,
        monthly_amount=float(data["monthly_amount"]),
        start_month=int(data["start_month"]),
        end_month=int(data["end_month"]),
        inflation_adjusted=bool(data.get("inflation_adjusted", True)),
    )
