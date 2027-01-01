"""Equity cash flows after the seller's financing, and the collateral trigger."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core import irr, present_value
from .inputs import Deal, Market


def levered_cash_flows(assets: pd.DataFrame, deal: Deal, market: Market,
                       sweep_recoveries: bool = False) -> pd.DataFrame:
    """Split asset cash flows between the lender and the equity.

    Default: debt is repaid in proportion to defaulted face, with the rest due in the
    last year. sweep_recoveries sends all recoveries to the lender first.
    """
    balance, rows = deal.debt, []
    last = assets.index[-1]
    for libor, (year, a) in zip(market.libor, assets.iterrows()):
        interest = balance * (libor + deal.debt_spread)
        if year == last:
            repaid = balance
        elif sweep_recoveries:
            repaid = min(a["recovery"], balance)
        else:
            repaid = deal.debt * a["defaulted"] / 100
        balance -= repaid
        rows.append((interest, repaid, balance, a["total"] - interest - repaid))
    return pd.DataFrame(rows, index=assets.index,
                        columns=["debt_interest", "debt_repaid", "debt_balance", "equity"])


def levered_cost_of_equity(deal: Deal, market: Market) -> np.ndarray:
    """CAPM with the asset beta relevered at purchase, assuming a zero debt beta."""
    beta = market.beta * deal.price / deal.equity
    return market.forward + beta * market.market_premium


def equity_summary(assets: pd.DataFrame, deal: Deal, market: Market) -> dict:
    eq = levered_cash_flows(assets, deal, market)["equity"]
    return {
        "unlevered_irr": irr(deal.price, assets["total"]),
        "levered_irr": irr(deal.equity, eq),
        "levered_irr_sweep": irr(
            deal.equity, levered_cash_flows(assets, deal, market, True)["equity"]),
        "multiple": eq.sum() / deal.equity,
        "equity_npv": present_value(eq, levered_cost_of_equity(deal, market)) - deal.equity,
    }


@dataclass(frozen=True)
class MarginCall:
    price: float
    call_trigger_ltv: float     # cash needed to return to the loan-to-value at the trigger
    call_advance_rate: float    # cash needed to restore the original advance rate
    irr_trigger_ltv: float      # equity IRR if that call is met and the loans are held
    irr_advance_rate: float
    irr_if_sold: float          # equity IRR if the book is sold at the mark instead


def margin_call(price: float, assets: pd.DataFrame, deal: Deal, market: Market) -> MarginCall:
    """Mark the performing loans at `price` at the end of year one."""
    lev = levered_cash_flows(assets, deal, market)
    debt = lev["debt_balance"].iloc[0]
    mark = price * assets["performing"].iloc[0] / 100
    base = lev["equity"].to_numpy()

    def call_to(ltv):
        return max(debt - ltv * mark, 0.0) if price < deal.trigger_price else 0.0

    def held_irr(call):
        # A paydown removes the same share of all later debt service.
        service = (lev["debt_interest"] + lev["debt_repaid"]).to_numpy()
        eq = base.copy()
        eq[0] -= call
        eq[1:] += service[1:] * call / debt
        return irr(deal.equity, eq)

    a = call_to(deal.debt / deal.trigger_price)
    b = call_to(deal.advance_rate)
    # Non-recourse: the equity cannot lose more than it has put in.
    exit_cash = base[0] + mark - debt
    sold = max(exit_cash / deal.equity - 1, -1.0)
    return MarginCall(price, a, b, held_irr(a), held_irr(b), sold)
