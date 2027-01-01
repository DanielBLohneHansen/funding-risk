"""Simulate the loan's market price each year, and the collateral calls it causes.

Defaults and recoveries come from the same draws as simulation.py. The price of the
loans still performing moves with a market spread. That spread rises in the same
paths where defaults are high, so calls arrive when losses do.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .inputs import Deal, Market
from .simulation import Scenario, draw_paths


@dataclass(frozen=True)
class SpreadModel:
    """Assumptions. The case gives no price history to estimate them from."""
    volatility: float = 0.50        # yearly, of the log spread
    reversion: float = 0.30         # share of the gap to the start closed each year
    default_link: float = 0.50      # correlation with the common default factor


def loan_price(spread, year: int, deal: Deal, market: Market):
    """Price per 100 of performing face after `year` years, from promised payments."""
    spread = np.asarray(spread, dtype=float)
    price = np.full(spread.shape, 100.0)
    for libor in reversed(market.libor[year:]):
        price = (price + 100 * (libor + deal.asset_spread)) / (1 + libor + spread)
    return price


def starting_spread(deal: Deal, market: Market) -> float:
    return brentq(lambda s: float(loan_price(s, 0, deal, market)) - deal.price, 0, 0.5)


def simulate_calls(portfolio: pd.DataFrame, deal: Deal, market: Market, reserve: float,
                   restore_advance_rate: bool, scenario: Scenario = Scenario("Central case"),
                   spreads: SpreadModel = SpreadModel(), paths: int = 100_000,
                   seed: int = 7) -> pd.DataFrame:
    """One row per path. All amounts are per 100 of original face.

    The lender tests the price at each year-end. If debt over market value is above
    the level at the trigger price, the buyer repays debt from the reserve. If the
    reserve is too small, the loans are sold at the market price and the deal ends.
    """
    draws = draw_paths(portfolio, scenario, market, paths, seed=seed)
    w = portfolio["weight"].to_numpy()
    years = len(market.libor)
    noise = np.random.default_rng(seed + 1).standard_normal((paths, years))
    link = spreads.default_link
    moves = np.sqrt(1 - link ** 2) * noise - link * draws.common

    trigger_ltv = deal.debt / deal.trigger_price
    target_ltv = deal.advance_rate if restore_advance_rate else trigger_ltv
    log_gap = np.zeros(paths)           # log of spread over its starting level
    start = starting_spread(deal, market)
    debt, left = np.full(paths, deal.debt), np.full(paths, reserve)
    received, paid_in = np.zeros(paths), np.zeros(paths)
    open_, called, sold = (np.full(paths, v) for v in (True, False, False))
    first_price = None
    performing = np.ones(paths)

    for t, libor in enumerate(market.libor):
        alive, defaults = draws.alive[t], draws.defaults[t]
        before, performing = performing, draws.alive[t + 1] @ w
        cash = 100 * ((alive @ w) * (libor + deal.asset_spread) + (defaults * draws.recovery) @ w)
        repaid = debt * np.divide(before - performing, before,
                                  out=np.zeros(paths), where=before > 0)
        flow = cash - debt * (libor + deal.debt_spread) - repaid
        debt = debt - repaid

        if t == years - 1:
            # Non-recourse: a shortfall in the final year stays with the lender.
            received += np.where(open_, np.maximum(flow + 100 * performing - debt, 0), 0)
            break

        received += np.where(open_, np.maximum(flow, 0), 0)
        paid_in += np.where(open_, np.maximum(-flow, 0), 0)
        log_gap = (1 - spreads.reversion) * log_gap + spreads.volatility * moves[:, t]
        price = loan_price(start * np.exp(log_gap), t + 1, deal, market)
        first_price = price if first_price is None else first_price
        value = price * performing

        call = np.where(open_ & (debt > trigger_ltv * value + 1e-9), debt - target_ltv * value, 0)
        called |= call > 0
        fails = call > left
        received += np.where(fails, np.maximum(value - debt, 0), 0)
        sold |= fails
        open_ &= ~fails
        pay = np.where(fails, 0, call)
        left, paid_in, debt = left - pay, paid_in + pay, debt - pay

    return pd.DataFrame({
        "called": called, "sold": sold, "paid_in": paid_in,
        "profit": received - paid_in - deal.equity, "price_year_1": first_price,
    })


def summarise_calls(result: pd.DataFrame, deal: Deal) -> dict:
    """Profit is undiscounted and a share of the equity paid at the start."""
    profit = result["profit"] / deal.equity
    worst = profit.nsmallest(max(len(profit) // 20, 1))
    return {"p_call": result["called"].mean(), "p_forced_sale": result["sold"].mean(),
            "p_loss": (profit < 0).mean(), "mean_profit": profit.mean(),
            "worst_5pct": worst.mean()}
