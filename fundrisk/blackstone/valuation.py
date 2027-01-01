"""Unlevered cash flows, present value, IRR and the two views of default risk."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..core import present_value
from .inputs import Deal, Market


def historical_survival(market: Market, multiple: float = 1.0) -> np.ndarray:
    """Share of face still performing at each year-end, with default rates scaled."""
    return 1 - np.minimum(np.array(market.cum_default_b) * multiple, 1.0)


def annual_default_probability(portfolio: pd.DataFrame, market: Market,
                               spread_multiple: float = 1.0) -> np.ndarray:
    """Risk-neutral one-year default probability: spread / loss on the reference note.

    The CDS references senior unsecured notes, so their recovery is used here even
    when the claim in the portfolio is a first-lien loan.
    """
    spread = portfolio["cds_bp"].to_numpy() / 1e4 * spread_multiple
    return np.minimum(spread / (1 - market.recovery_unsecured), 1.0)


def issuer_survival(annual_pd, years: int = 5) -> np.ndarray:
    """Issuer x year survival with a constant annual default probability."""
    return (1 - np.asarray(annual_pd))[:, None] ** np.arange(1, years + 1)


def cash_flows(survival, recovery, deal: Deal, market: Market,
               coupon_before_default: bool, weights=None) -> pd.DataFrame:
    """Expected annual cash flows per 100 of face.

    survival can be one path (years,) or issuer x year. coupon_before_default decides
    whether a loan that defaults during the year still pays that year's interest.
    Performing principal is repaid at par in the final year.
    """
    end = np.atleast_2d(survival)
    w = np.ones(1) if weights is None else np.asarray(weights)
    rec = np.broadcast_to(np.asarray(recovery, dtype=float), w.shape)
    start = np.hstack([np.ones((len(end), 1)), end[:, :-1]])
    defaulted = start - end
    paying = start if coupon_before_default else end

    out = pd.DataFrame({
        "performing": 100 * w @ end,
        "defaulted": 100 * w @ defaulted,
        "interest": 100 * (w @ paying) * (market.forward + deal.asset_spread),
        "recovery": 100 * (w * rec) @ defaulted,
        "principal": 0.0,
    }, index=pd.RangeIndex(1, end.shape[1] + 1, name="year"))
    out.loc[out.index[-1], "principal"] = out["performing"].iloc[-1]
    out["total"] = out["interest"] + out["recovery"] + out["principal"]
    return out


def matched_hedge_cost(portfolio: pd.DataFrame, annual_pd) -> float:
    """Annual premium, as a share of face, to insure each claim at its own recovery."""
    return float(np.sum(portfolio["weight"] * annual_pd * (1 - portfolio["recovery"])))


def fixed_hedge_value(premium: float, deal: Deal, market: Market) -> float:
    """Value if every credit loss is insured and defaulted claims are replaced.

    The cash flow is then LIBOR + spread - premium on full face, discounted at LIBOR.
    """
    cf = 100 * (market.forward + deal.asset_spread - premium)
    cf[-1] += 100
    return present_value(cf, market.forward)


def break_even_premium(deal: Deal, market: Market) -> float:
    return brentq(lambda p: fixed_hedge_value(p, deal, market) - deal.price, 0, 0.5)


def reconciliation(portfolio: pd.DataFrame, blended: float, deal: Deal,
                   market: Market) -> pd.Series:
    """Walk from the historical value to the hedged value, one assumption at a time."""
    hist = historical_survival(market)
    pd_cds = annual_default_probability(portfolio, market)
    cds = issuer_survival(pd_cds)
    risky = market.forward + market.risk_adjustment
    w, rec = portfolio["weight"], portfolio["recovery"]

    def value(rates, *args, **kw):
        return present_value(cash_flows(*args, deal, market, **kw)["total"], rates)

    return pd.Series({
        "Historical defaults": value(risky, hist, blended, coupon_before_default=False),
        "Coupon paid before default": value(risky, hist, blended, coupon_before_default=True),
        "CDS-implied defaults": value(risky, cds, rec, coupon_before_default=True, weights=w),
        "Discount at LIBOR only": value(market.forward, cds, rec,
                                        coupon_before_default=True, weights=w),
        "Fixed matched hedge": fixed_hedge_value(matched_hedge_cost(portfolio, pd_cds),
                                                 deal, market),
    })
