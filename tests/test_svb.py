import pytest

from fundrisk.core import FundedPosition
from fundrisk.svb.analysis import backtest, backtest_range, hedge
from fundrisk.svb.data import bank
from fundrisk.svb.franchise import economic_equity, franchise_value, value_per_deposit
from fundrisk.svb.mortgages import (Pool, bullet_after_shock, calibrate, pool_cash_flows,
                                    pool_duration, pool_price, reprice)
from fundrisk.svb.rates import (
    bond_price,
    breakeven_shock,
    modified_duration,
    rate_loss,
    swap_notional_for_limit,
)
from fundrisk.svb.run import (CRITICAL_EQUITY_RATIO, deposit_run, run_trigger,
                                shock_bank, zone)


def test_par_bond_prices_at_one():
    assert bond_price(0.03, 0.03, 10) == pytest.approx(1)


def test_duration_matches_numerical_derivative():
    h = 1e-6
    slope = (bond_price(0.02, 0.03 + h, 7) - bond_price(0.02, 0.03 - h, 7)) / (2 * h)
    assert modified_duration(0.02, 0.03, 7) == pytest.approx(-slope / bond_price(0.02, 0.03, 7), rel=1e-6)


def test_breakeven_shock_loses_exactly_equity():
    shock = breakeven_shock(100, 4, 10)
    assert rate_loss(100, 4, shock) == pytest.approx(10)


def test_swap_notional_brings_loss_down_to_limit():
    notional = swap_notional_for_limit(100, 4, 0.02, 3, 5)
    assert rate_loss(100, 4, 0.02) - rate_loss(notional, 5, 0.02) == pytest.approx(3)
    assert swap_notional_for_limit(100, 4, 0.02, 50, 5) == 0


def test_weighted_duration_agrees_with_svb_reported_total():
    assert round(bank(2021).duration, 1) == 4.0


@pytest.mark.parametrize("share", [0, 0.05, 0.2, 0.5, 1])
def test_run_sources_add_up(share):
    r = deposit_run(bank(2022), share)
    assert r.cash_used + r.afs_sold + r.htm_sold + r.shortfall == pytest.approx(r.withdrawn)


def test_htm_loss_appears_only_after_the_trigger():
    b = bank(2022)
    t = run_trigger(b)
    assert deposit_run(b, t - 0.001).equity == b.equity
    assert deposit_run(b, t + 0.001).equity == pytest.approx(b.equity - b.hidden_htm_loss)


def test_borrowing_delays_the_trigger():
    assert run_trigger(bank(2022), 20) > run_trigger(bank(2022))


def test_zones():
    b = bank(2021)
    assert [zone(shock_bank(b, s)) for s in (0, 0.0425, 0.20)] == ["safe", "fragile", "insolvent"]


def test_positive_but_thin_equity_is_not_safe():
    b = bank(2022)
    assert b.equity > b.hidden_htm_loss
    assert b.marked_equity_ratio < CRITICAL_EQUITY_RATIO
    assert zone(b) == "fragile"


def test_shared_core_gives_the_same_break_even():
    b = bank(2021)
    fall = FundedPosition(b.securities_fair, b.equity).fall_that_uses_equity
    assert breakeven_shock(b.securities_fair, b.duration, b.equity) * b.duration == \
        pytest.approx(fall)


def test_headline_results():
    results = backtest()
    assert results["Reported change"] == pytest.approx(16.568, abs=0.001)
    low, high = backtest_range()
    assert low < results["Reported change"] < high
    assert hedge()["share_hedged"] < 0.10


def test_pool_returns_all_principal():
    cf = pool_cash_flows(Pool(coupon=0.0), 0.10)
    assert cf.sum() == pytest.approx(1)


def test_pool_yielding_its_coupon_is_worth_par():
    assert pool_price(Pool(), 0.3, 0.02, 0.0) == pytest.approx(1)


def test_calibration_hits_reported_duration_and_price():
    refi, spread = calibrate(Pool(), 0.0126, 0.99, 4.1)
    assert pool_duration(Pool(), refi, 0.0126, spread) == pytest.approx(4.1)
    assert pool_price(Pool(), refi, 0.0126, spread) == pytest.approx(0.99)


def test_mortgages_extend_and_bullets_do_not():
    b = bank(2021)
    assert reprice(b, 0.0126, 0.0273).htm_duration > b.htm_duration
    loss, duration = bullet_after_shock(4.0, 0.0126, 0.0273)
    assert loss < 4.0 * 0.0273 and duration < 4.0


def test_small_shock_agrees_with_duration():
    b = bank(2021)
    expected = rate_loss(b.securities_fair, b.duration, 0.0001)
    assert reprice(b, 0.0126, 0.0001).loss == pytest.approx(expected, rel=0.01)


def test_deposit_value_rises_with_rates_and_leaves_with_depositors():
    low, high = (value_per_deposit(r, 0.37, 0.00954, 0.10) for r in (0.01, 0.04))
    assert low < 0 < high
    b = bank(2022)
    lost = economic_equity(b, 2022, 0) - economic_equity(b, 2022, 1)
    assert lost == pytest.approx(franchise_value(b, 2022)["uninsured"])
