"""Bond maths, rate shocks and swap hedges.

Money is in USD billions and rate changes are decimals (0.01 = 100 bp).
"""


def bond_price(coupon: float, yield_: float, years: float, freq: int = 2) -> float:
    """Price per 1 of face value."""
    n = round(years * freq)
    y = 1 + yield_ / freq
    return sum(coupon / freq / y**k for k in range(1, n + 1)) + 1 / y**n


def modified_duration(coupon: float, yield_: float, years: float, freq: int = 2) -> float:
    n = round(years * freq)
    y = 1 + yield_ / freq
    weighted = sum(k / freq * coupon / freq / y**k for k in range(1, n + 1)) + years / y**n
    return weighted / bond_price(coupon, yield_, years, freq) / y


def rate_loss(value: float, duration: float, shock: float) -> float:
    """Loss in market value when yields rise by `shock`.

    Duration is held fixed. mortgages.py lets it change with the rate.
    """
    return value * duration * shock


def dv01(value: float, duration: float) -> float:
    """Loss for a 1 bp rise, in USD millions."""
    return value * duration * 0.0001 * 1000


def implied_swap_duration(
    afs_value: float, before: float, after: float, notional: float
) -> float:
    """Swap duration implied by the AFS duration reported before and after swaps."""
    return (before - after) * afs_value / notional


def swap_notional_for_limit(
    value: float, duration: float, shock: float, max_loss: float, swap_duration: float
) -> float:
    """Pay-fixed swap notional that keeps the loss at `shock` within `max_loss`."""
    excess = max(0.0, rate_loss(value, duration, shock) - max_loss)
    return excess / (swap_duration * shock)


def breakeven_shock(value: float, duration: float, equity: float) -> float:
    """Rate rise at which the securities loss equals equity."""
    return equity / (value * duration)
