"""Backtest of the 2022 loss, and what the swaps covered."""

from .data import bank, load
from .mortgages import loss_range, reprice
from .rates import (
    dv01,
    implied_swap_duration,
    modified_duration,
    rate_loss,
    swap_notional_for_limit,
)


def backtest() -> dict[str, float]:
    """Predicted 2022 securities loss against the reported one, in USD billions."""
    raw = load()
    start, end = bank(2021), bank(2022)
    rise_5y = raw["yields"]["2022"]["5"] - raw["yields"]["2021"]["5"]

    def unrealised(b) -> float:
        return b.afs_cost + b.htm_cost - b.securities_fair

    return {
        "Fed funds +425 bp, fixed duration":
            rate_loss(start.securities_fair, start.duration, raw["fed_funds_rise_2022"]),
        "5-year yield +273 bp, fixed duration":
            rate_loss(start.securities_fair, start.duration, rise_5y),
        "5-year yield +273 bp, full repricing":
            reprice(start, raw["yields"]["2021"]["5"], rise_5y).loss,
        "Reported change": unrealised(end) - unrealised(start),
    }


def backtest_range() -> tuple[float, float]:
    """Full-repricing loss across plausible mortgage assumptions."""
    y = load()["yields"]
    return loss_range(bank(2021), y["2021"]["5"], y["2022"]["5"] - y["2021"]["5"])


def hedge() -> dict[str, float]:
    raw = load()
    b, swaps = bank(2021), raw["swaps_2021"]
    y5 = raw["yields"]["2021"]["5"]
    swap_duration = implied_swap_duration(
        b.afs_fair, b.afs_duration, swaps["afs_duration_after_swaps"], swaps["notional"]
    )
    swap_dv01 = dv01(swaps["notional"], swap_duration)
    book_dv01 = dv01(b.securities_fair, b.duration)
    return {
        "swap_duration": swap_duration,
        "swap_dv01": swap_dv01,
        "book_dv01": book_dv01,
        "share_hedged": swap_dv01 / book_dv01,
        "needed_notional": swap_notional_for_limit(
            b.securities_fair, b.duration, 0.02, 0.15 * b.equity, modified_duration(y5, y5, 5)
        ),
    }
