"""Reprice SVB's bonds in full instead of using a fixed duration.

Most of the held-to-maturity book was agency mortgage bonds. When rates rise,
homeowners stop refinancing, the bonds pay back later and their duration grows.
One mortgage pool stands in for that part. Its refinancing speed is set so that its
duration matches the 4.1 years SVB reported at year-end 2021. The rest of the book,
and the available-for-sale book, are priced as ordinary bonds.

Nothing from 2022 goes into the calibration except the rate move being tested.
"""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.optimize import brentq

from .data import Bank


@dataclass(frozen=True)
class Pool:
    """A fixed-rate mortgage pool. Every value here is an assumption, not SVB data."""
    coupon: float = 0.020           # paid to the bondholder
    fee: float = 0.006              # servicing and guarantee, paid by the borrower
    months: int = 300               # between 15-year and 30-year loans
    base_speed: float = 0.06        # yearly prepayment with no reason to refinance
    mortgage_spread: float = 0.018  # new mortgage rate over the 5-year yield
    steepness: float = 150.0        # how sharply refinancing reacts to rates


def prepayment_speed(pool: Pool, refi_speed: float, yield_5y: float) -> float:
    """Yearly prepayment rate: a base level plus an S-curve in the refinancing gain."""
    gain = pool.coupon + pool.fee - (yield_5y + pool.mortgage_spread)
    return pool.base_speed + refi_speed / (1 + np.exp(-pool.steepness * gain))


def pool_cash_flows(pool: Pool, speed: float) -> np.ndarray:
    """Monthly payments to the bondholder per 1 of balance."""
    rate = (pool.coupon + pool.fee) / 12
    monthly_prepay = 1 - (1 - min(speed, 0.99)) ** (1 / 12)
    left = np.arange(pool.months, 0, -1)
    scheduled = rate / ((1 + rate) ** left - 1)     # share of the balance due each month
    paid = scheduled + (1 - scheduled) * monthly_prepay
    balance = np.concatenate([[1.0], np.cumprod(1 - paid)[:-1]])
    return balance * (pool.coupon / 12 + paid)


def pool_price(pool: Pool, refi_speed: float, yield_5y: float, spread: float) -> float:
    cf = pool_cash_flows(pool, prepayment_speed(pool, refi_speed, yield_5y))
    return float(cf @ (1 + (yield_5y + spread) / 12) ** -np.arange(1, pool.months + 1))


def pool_duration(pool: Pool, refi_speed: float, yield_5y: float, spread: float,
                  bump: float = 0.0025) -> float:
    """Effective duration: prepayments react to the rate change."""
    up = pool_price(pool, refi_speed, yield_5y + bump, spread)
    down = pool_price(pool, refi_speed, yield_5y - bump, spread)
    return (down - up) / (2 * bump * pool_price(pool, refi_speed, yield_5y, spread))


def calibrate(pool: Pool, yield_5y: float, price: float, duration: float) -> tuple[float, float]:
    """Refinancing speed and yield spread that match the reported duration and price."""
    def spread_for(refi):
        return brentq(lambda s: pool_price(pool, refi, yield_5y, s) - price, -0.05, 0.10)

    refi = brentq(lambda x: pool_duration(pool, x, yield_5y, spread_for(x)) - duration, 0, 0.9)
    return refi, spread_for(refi)


def bullet_after_shock(duration: float, yield_: float, shock: float) -> tuple[float, float]:
    """Loss per 1 and new duration for a par bond with the given starting duration."""
    def price(y, years):
        df = (1 + y / 2) ** (-2 * years)
        return yield_ / y * (1 - df) + df

    years = brentq(lambda t: (1 - (1 + yield_ / 2) ** (-2 * t)) / yield_ - duration, 0.1, 60)
    y = yield_ + shock
    new = price(y, years)
    return 1 - new, (price(y - 1e-4, years) - price(y + 1e-4, years)) / 2e-4 / new


@dataclass(frozen=True)
class Repricing:
    loss: float             # USD bn, both books
    htm_duration: float     # after the shock


def reprice(bank: Bank, yield_5y: float, shock: float, pool: Pool = Pool()) -> Repricing:
    """Loss after a rate shock. Assumes both parts of the HTM book start at the same
    price and duration, because SVB reported only the total."""
    start_price = bank.htm_fair / bank.htm_cost
    refi, spread = calibrate(pool, yield_5y, start_price, bank.htm_duration)
    pool_loss = 1 - pool_price(pool, refi, yield_5y + shock, spread) / start_price
    pool_dur = pool_duration(pool, refi, yield_5y + shock, spread)
    bond_loss, bond_dur = bullet_after_shock(bank.htm_duration, yield_5y, shock)
    afs_loss, _ = bullet_after_shock(bank.afs_duration, yield_5y, shock)

    m = bank.htm_mortgage_share
    pool_value, bond_value = m * (1 - pool_loss), (1 - m) * (1 - bond_loss)
    return Repricing(
        bank.htm_fair * (m * pool_loss + (1 - m) * bond_loss) + bank.afs_fair * afs_loss,
        (pool_value * pool_dur + bond_value * bond_dur) / (pool_value + bond_value))


def loss_range(bank: Bank, yield_5y: float, shock: float) -> tuple[float, float]:
    """Lowest and highest loss over plausible loan terms and base prepayment speeds."""
    losses = [reprice(bank, yield_5y, shock, replace(Pool(), months=m, base_speed=s)).loss
              for m, s in product((180, 240, 300, 360), (0.04, 0.06, 0.08, 0.10))]
    return min(losses), max(losses)
