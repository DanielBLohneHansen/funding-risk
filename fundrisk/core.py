"""Shared by both cases: discounting, IRR and how far assets can fall before equity is gone."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


def discount_factors(rates) -> np.ndarray:
    """Compounded factors from a path of annual forward rates."""
    return 1 / np.cumprod(1 + np.asarray(rates, dtype=float))


def present_value(cash_flows, rates) -> float:
    return float(np.dot(cash_flows, discount_factors(rates)))


def irr(outlay: float, cash_flows) -> float:
    """Annual IRR. Returns -100% if nothing comes back."""
    cf = np.asarray(cash_flows, dtype=float)
    if cf.sum() <= 0:
        return -1.0
    t = np.arange(1, len(cf) + 1)
    return brentq(lambda r: np.sum(cf / (1 + r) ** t) - outlay, -0.99, 10)


@dataclass(frozen=True)
class FundedPosition:
    """Assets exposed to a mark-down, and the equity that absorbs it."""
    exposed_assets: float
    equity: float

    def equity_left(self, asset_fall):
        """Share of the initial equity left after a fractional fall in asset value."""
        return 1 - np.asarray(asset_fall) * self.exposed_assets / self.equity

    @property
    def fall_that_uses_equity(self) -> float:
        return self.equity / self.exposed_assets
