"""Monte Carlo of issuer defaults with a one-factor Gaussian or Student t copula."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from .inputs import Deal, Market
from .valuation import annual_default_probability, issuer_survival


@dataclass(frozen=True)
class Scenario:
    name: str
    correlation: float = 0.25
    recovery_shift: float = 0.0
    spread_multiple: float = 1.0
    tail_dof: float | None = None   # None is Gaussian; low values make joint defaults likelier


SCENARIOS = (
    Scenario("Independent defaults", correlation=0.0),
    Scenario("Central case"),
    Scenario("Higher correlation", correlation=0.5),
    Scenario("Recovery -10 pp", recovery_shift=-0.10),
    Scenario("Joint stress", recovery_shift=-0.10, spread_multiple=1.25),
    Scenario("Heavy tails (t, 4 dof)", tail_dof=4),
)


def irr_paths(outlay: float, cf: np.ndarray, iterations: int = 60) -> np.ndarray:
    """Bisection for paths x years. Paths that return nothing get -100%."""
    lo, hi = np.full(len(cf), -0.9999), np.full(len(cf), 3.0)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        value = np.zeros(len(cf))
        for year in range(cf.shape[1] - 1, -1, -1):
            value = (value + cf[:, year]) / (1 + mid)
        too_low = value > outlay
        lo, hi = np.where(too_low, mid, lo), np.where(too_low, hi, mid)
    return np.where(cf.sum(axis=1) <= 0, -1.0, (lo + hi) / 2)


@dataclass(frozen=True)
class Draws:
    common: np.ndarray          # paths x 1, low values are bad times
    alive: list                 # one paths x issuers mask per year-end, starting at purchase
    defaults: list              # one mask per year
    recovery: np.ndarray        # paths x issuers


def draw_paths(portfolio: pd.DataFrame, scenario: Scenario, market: Market, paths: int,
               recovery_sd: float = 0.08, seed: int = 7) -> Draws:
    rng = np.random.default_rng(seed)
    years = len(market.libor)

    # An issuer defaults in the first year its score crosses the cumulative threshold.
    annual_pd = annual_default_probability(portfolio, market, scenario.spread_multiple)
    cumulative = 1 - issuer_survival(annual_pd, years)
    common = rng.standard_normal((paths, 1))
    own = rng.standard_normal((paths, len(portfolio)))
    # One recovery shock per path moves all issuers together.
    shock = rng.normal(0, recovery_sd, (paths, 1))
    score = np.sqrt(scenario.correlation) * common + np.sqrt(1 - scenario.correlation) * own
    if scenario.tail_dof is None:
        thresholds = norm.ppf(cumulative)
    else:
        # Dividing every issuer by the same draw creates paths where all scores are extreme.
        dof = scenario.tail_dof
        score /= np.sqrt(rng.chisquare(dof, (paths, 1)) / dof)
        thresholds = student_t.ppf(cumulative, dof)

    alive = [np.ones_like(score, dtype=bool)]
    alive += [score > thresholds[:, t] for t in range(years)]
    return Draws(common, alive, [a & ~b for a, b in zip(alive, alive[1:])],
                 np.clip(portfolio["recovery"].to_numpy() + scenario.recovery_shift + shock, 0, 1))


def simulate(portfolio: pd.DataFrame, scenario: Scenario, deal: Deal, market: Market,
             paths: int = 100_000, recovery_sd: float = 0.08, seed: int = 7) -> pd.DataFrame:
    """Unlevered and levered IRR per path, if the buyer can always hold to year five.

    collateral.py adds the collateral calls.
    """
    draws = draw_paths(portfolio, scenario, market, paths, recovery_sd, seed)
    years = len(market.libor)
    w = portfolio["weight"].to_numpy()
    assets, equity = np.zeros((paths, years)), np.zeros((paths, years))
    debt = np.full(paths, deal.debt)
    for t in range(years):
        alive, survives, defaults = draws.alive[t], draws.alive[t + 1], draws.defaults[t]
        libor = market.libor[t]
        assets[:, t] = 100 * ((alive @ w) * (libor + deal.asset_spread)
                              + (defaults * draws.recovery) @ w)
        interest = debt * (libor + deal.debt_spread)
        if t == years - 1:
            assets[:, t] += 100 * (survives @ w)
            repaid = debt
        else:
            repaid = deal.debt * (defaults @ w)
        # Non-recourse: a shortfall in the final year stays with the lender.
        equity[:, t] = assets[:, t] - interest - repaid
        debt = debt - repaid
    equity[:, -1] = np.maximum(equity[:, -1], 0)

    return pd.DataFrame({"unlevered": irr_paths(deal.price, assets),
                         "levered": irr_paths(deal.equity, equity)})


def summarise(paths: pd.DataFrame) -> dict:
    u, l = paths["unlevered"], paths["levered"]
    return {
        "loss_unlevered": (u < 0).mean(), "p5_unlevered": u.quantile(0.05),
        "median_unlevered": u.median(),
        "loss_levered": (l < 0).mean(), "median_levered": l.median(),
    }
