"""Interactive version. Run with: streamlit run app.py"""

from dataclasses import replace

import streamlit as st

from fundrisk.blackstone.collateral import simulate_calls, summarise_calls
from fundrisk.blackstone.inputs import Deal, Market, blended_recovery, load_portfolio
from fundrisk.blackstone.leverage import equity_summary, margin_call
from fundrisk.blackstone.valuation import cash_flows, historical_survival
from fundrisk.core import present_value
from fundrisk.score import Score, load_stress, score_blackstone, score_svb
from fundrisk.svb.data import bank
from fundrisk.svb.franchise import economic_equity
from fundrisk.svb.run import deposit_run, run_trigger, shock_bank, zone


def show_score(score: Score, stress: str) -> None:
    st.metric("Funding score", f"{score.total:.0f} of 100",
              help="The share of a stress the position can take. The lower of two parts counts.")
    st.caption(f"Equity {score.solvency:.0f}, cash {score.liquidity:.0f}. Stress: {stress}.")


@st.cache_data
def call_risk(price: float, reserve: float) -> dict:
    """Uses the CDS-implied default rates, not the sliders for defaults and recovery."""
    deal = replace(Deal(), price=price, trigger_price=0.8 * price)
    return summarise_calls(simulate_calls(load_portfolio(), deal, Market(),
                                          reserve * 1e5 / deal.face_musd, True, paths=20_000), deal)


def blackstone() -> None:
    price = st.slider("Purchase price per 100 of face", 70, 100, 83)
    multiple = st.slider("Default rate, multiple of the B-rated average", 0.5, 3.0, 1.0, 0.1)
    shift = st.slider("Change in recovery rate (percentage points)", -30, 10, 0, 5)
    mark = st.slider("Market price after one year", 40, 80, 60)
    reserve = st.slider("Cash kept in reserve (USD bn)", 0.0, 2.0, 1.0, 0.25)

    market = Market()
    # The call trigger stays 20% below the price, as in the original terms.
    deal = replace(Deal(), price=float(price), trigger_price=0.8 * price)
    assets = cash_flows(historical_survival(market, multiple),
                        blended_recovery(deal, market) + shift / 100, deal, market,
                        coupon_before_default=False)
    returns = equity_summary(assets, deal, market)
    value = present_value(assets["total"], market.forward + market.risk_adjustment)
    call = margin_call(mark, assets, deal, market)

    a, b, c = st.columns(3)
    a.metric("Value per 100", f"{value:.1f}", f"{value - price:+.1f} against price")
    b.metric("IRR without debt", f"{returns['unlevered_irr']:.1%}")
    c.metric("IRR on equity", f"{returns['levered_irr']:.1%}")
    if mark >= deal.trigger_price:
        st.success(f"No collateral call: the mark is at or above {deal.trigger_price:.1f}.")
    else:
        scale = deal.face_musd / 100
        st.warning(f"Collateral call of USD {call.call_trigger_ltv * scale:,.0f}m to return to "
                   f"the trigger, or {call.call_advance_rate * scale:,.0f}m to restore the "
                   f"75% advance rate. IRR if the buyer must sell instead: "
                   f"{call.irr_if_sold:.0%}.")

    risk = call_risk(float(price), reserve)
    st.write(f"In 20,000 simulated paths with CDS-implied defaults, a collateral call comes in "
             f"{risk['p_call']:.0%}, and the reserve is too small in {risk['p_forced_sale']:.1%}.")
    stress = load_stress()["blackstone"]["loan_price"]
    show_score(score_blackstone(deal, market, stress, reserve),
               f"loans fall to {stress:.0f}, call restores the 75% advance rate")


def svb() -> None:
    year = st.radio("Balance sheet, year-end", [2021, 2022], horizontal=True)
    shock_bp = st.slider("Further rate rise (bp)", 0, 400, 0, 25)
    run_pct = st.slider("Uninsured deposits that leave (%)", 0, 100, 25)
    borrowing = st.slider("Emergency borrowing (USD bn)", 0, 100, 0, 5)

    shocked = shock_bank(bank(year), shock_bp / 10_000)
    result = deposit_run(shocked, run_pct / 100, borrowing)

    a, b, c = st.columns(3)
    a.metric("Equity after the run", f"{result.equity:.1f}bn")
    b.metric("Loss not in reported equity", f"{shocked.hidden_htm_loss:.1f}bn")
    c.metric("Run that forces HTM sales", f"{run_trigger(shocked, borrowing):.0%}")
    st.info({
        "safe": "Safe: equity stays above 2% of assets with every bond at market value.",
        "fragile": "Fragile: solvent on the books, but a large enough run exposes the loss.",
        "insolvent": "Insolvent: equity is gone without any run.",
    }[zone(shocked)])
    st.write(f"Counting the value of the deposits that stay, equity at year-end {year} was "
             f"{economic_equity(bank(year), year, run_pct / 100):.1f}bn with this run, before "
             "any further rate rise.")
    stress = load_stress()["svb"]
    show_score(score_svb(shocked, **stress),
               f"rates up another {stress['rate_rise'] * 1e4:.0f} bp, "
               f"{stress['uninsured_outflow']:.0%} of uninsured deposits leave")
    st.table({
        "Paid from": ["Cash and borrowing", "AFS bonds", "HTM bonds", "Not covered"],
        "USD bn": [f"{x:.1f}" for x in (result.cash_used, result.afs_sold,
                                        result.htm_sold, result.shortfall)],
    })


st.title("Funding risk in two cases")
left, right = st.tabs(["Blackstone, 2008", "Silicon Valley Bank"])
with left:
    blackstone()
with right:
    svb()
