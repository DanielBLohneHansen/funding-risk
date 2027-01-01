from dataclasses import replace

import numpy as np
import pytest

from fundrisk.blackstone.collateral import (SpreadModel, loan_price, simulate_calls,
                                            starting_spread)
from fundrisk.blackstone.inputs import Deal, Market, blended_recovery, load_portfolio
from fundrisk.blackstone.leverage import equity_summary, levered_cash_flows, margin_call
from fundrisk.blackstone.simulation import Scenario, draw_paths, irr_paths, simulate
from fundrisk.blackstone.valuation import (annual_default_probability, break_even_premium,
                                           cash_flows, fixed_hedge_value,
                                           historical_survival, issuer_survival)
from fundrisk.core import irr, present_value

deal, market = Deal(), Market()
recovery = blended_recovery(deal, market)


@pytest.fixture(scope="module")
def book():
    return load_portfolio()


@pytest.fixture(scope="module")
def hist():
    return cash_flows(historical_survival(market), recovery, deal, market, False)


def test_first_year_by_hand(hist):
    # 94.09 x 6.96% interest plus 5.91 x 69.35% recovery
    assert recovery == pytest.approx(0.6935)
    assert hist["total"].loc[1] == pytest.approx(94.09 * 0.0696 + 5.91 * 0.6935)


def test_historical_value_and_irr(hist):
    value = present_value(hist["total"], market.forward + market.risk_adjustment)
    assert value == pytest.approx(96.99, abs=0.01)
    assert irr(deal.price, hist["total"]) == pytest.approx(0.1009, abs=1e-4)


def test_libor_floater_without_defaults_is_worth_par():
    cf = cash_flows(np.ones(5), recovery, Deal(asset_spread=0.0), market, True)["total"]
    assert present_value(cf, market.forward) == pytest.approx(100)


def test_full_recovery_makes_default_timing_irrelevant_for_principal(book):
    survival = issuer_survival(annual_default_probability(book, market))
    cf = cash_flows(survival, 1.0, deal, market, True, book["weight"])
    assert (cf["recovery"] + cf["principal"]).sum() == pytest.approx(100)


def test_default_probability_uses_the_reference_note(book):
    pd1 = annual_default_probability(book, market)
    assert pd1[0] == pytest.approx(0.10 / 0.551)


def test_unquoted_issuers_get_the_weighted_average(book):
    q = book[book["quoted"]]
    expected = (q["cds_bp"] * q["face"]).sum() / q["face"].sum()
    assert book.loc[~book["quoted"], "cds_bp"].to_numpy() == pytest.approx(expected)


def test_break_even_premium_returns_the_price():
    assert fixed_hedge_value(break_even_premium(deal, market), deal, market) == \
        pytest.approx(deal.price)


@pytest.mark.parametrize("sweep", [False, True])
def test_debt_is_repaid_in_full_and_cash_is_conserved(hist, sweep):
    lev = levered_cash_flows(hist, deal, market, sweep)
    assert lev["debt_repaid"].sum() == pytest.approx(deal.debt)
    assert lev["debt_balance"].iloc[-1] == pytest.approx(0)
    paid = lev["debt_interest"] + lev["debt_repaid"] + lev["equity"]
    assert paid.to_numpy() == pytest.approx(hist["total"].to_numpy())


def test_collateral_call(hist):
    assert margin_call(66.4, hist, deal, market).call_advance_rate == 0
    c = margin_call(60.0, hist, deal, market)
    # Debt 62.25 x 0.9409, loans marked at 60 x 0.9409
    assert c.call_advance_rate == pytest.approx(0.9409 * (62.25 - 0.75 * 60))
    assert c.call_trigger_ltv == pytest.approx(0.9409 * (62.25 - 62.25 / 66.4 * 60))
    assert c.irr_if_sold < 0 < c.irr_advance_rate < c.irr_trigger_ltv


def test_vectorised_irr_matches_scalar(hist):
    cf = hist["total"].to_numpy()
    assert irr_paths(deal.price, cf[None, :])[0] == pytest.approx(irr(deal.price, cf))
    assert irr_paths(deal.price, np.zeros((1, 5)))[0] == -1


def test_simulated_mean_matches_expected_cash_flows(book):
    """Correlation moves the spread of outcomes, not the average multiple."""
    survival = issuer_survival(annual_default_probability(book, market))
    expected = cash_flows(survival, book["recovery"], deal, market, True, book["weight"])
    base = equity_summary(expected, deal, market)["unlevered_irr"]
    calm = simulate(book, Scenario("a", 0.0), deal, market, 20_000, recovery_sd=0.0)
    wild = simulate(book, Scenario("b", 0.5), deal, market, 20_000, recovery_sd=0.0)
    assert calm["unlevered"].mean() == pytest.approx(base, abs=0.005)
    assert wild["unlevered"].std() > 1.3 * calm["unlevered"].std()
    assert (wild["levered"] < 0).mean() > (wild["unlevered"] < 0).mean()


def test_heavy_tails_keep_each_issuers_default_rate(book):
    def defaulted(scenario):
        return 1 - draw_paths(book, scenario, market, 50_000).alive[-1].mean(axis=0)
    gaussian, heavy = defaulted(Scenario("g")), defaulted(Scenario("t", tail_dof=4))
    assert heavy == pytest.approx(gaussian, abs=0.012)


def test_loan_price_at_purchase_and_at_coupon_spread():
    assert loan_price(starting_spread(deal, market), 0, deal, market) == pytest.approx(83)
    for year in range(5):
        assert loan_price(deal.asset_spread, year, deal, market) == pytest.approx(100)


def test_without_calls_profit_matches_the_plain_simulation(book):
    calm = SpreadModel(volatility=0.0)
    a = simulate_calls(book, replace(deal, trigger_price=1.0), market, 0.0, False,
                       spreads=calm, paths=20_000)
    b = simulate(book, Scenario("Central case"), deal, market, 20_000)
    assert not a["called"].any()
    assert (a["profit"] < 0).mean() == pytest.approx((b["levered"] < 0).mean(), abs=0.003)


def test_larger_reserve_means_fewer_forced_sales(book):
    sold = [simulate_calls(book, deal, market, r, True, paths=20_000)["sold"].mean()
            for r in (0, 8, 16, 1000)]
    assert sold == sorted(sold, reverse=True) and sold[-1] == 0
