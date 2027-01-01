"""Blackstone case: python run_blackstone.py [--portfolio FILE] [--paths N]"""

import argparse
from pathlib import Path

import pandas as pd

from fundrisk import charts
from fundrisk.blackstone.collateral import simulate_calls, summarise_calls
from fundrisk.blackstone.inputs import (DEFAULT_PORTFOLIO, Deal, Market, blended_recovery,
                                        load_portfolio)
from fundrisk.blackstone.leverage import equity_summary, margin_call
from fundrisk.blackstone.simulation import SCENARIOS, simulate, summarise
from fundrisk.blackstone.valuation import (annual_default_probability, break_even_premium,
                                           cash_flows, historical_survival, issuer_survival,
                                           matched_hedge_cost, reconciliation)

CHARTS = Path(__file__).parent / "charts"


def table(title: str, df: pd.DataFrame, fmt: str) -> None:
    print(f"\n{title}\n{df.map(lambda v: format(v, fmt)).to_string()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_PORTFOLIO)
    parser.add_argument("--paths", type=int, default=100_000)
    args = parser.parse_args()
    if not 1_000 <= args.paths <= 1_000_000:
        parser.error("--paths must be between 1,000 and 1,000,000")

    deal, market = Deal(), Market()
    try:
        book = load_portfolio(args.portfolio)
    except ValueError as error:
        parser.error(str(error))
    recovery = blended_recovery(deal, market)

    bridge = reconciliation(book, recovery, deal, market)
    table("Value per 100 of face, one assumption changed at a time",
          bridge.to_frame("value"), ".2f")
    premium = matched_hedge_cost(book, annual_default_probability(book, market))
    print(f"\nMatched hedge costs {premium * 1e4:.0f} bp a year; "
          f"break-even at {deal.price:.0f} is {break_even_premium(deal, market) * 1e4:.0f} bp")

    hist = cash_flows(historical_survival(market), recovery, deal, market,
                      coupon_before_default=False)

    def cds_case(spread_multiple=1.0, recovery_shift=0.0):
        survival = issuer_survival(annual_default_probability(book, market, spread_multiple))
        return cash_flows(survival, book["recovery"] + recovery_shift, deal, market,
                          coupon_before_default=True, weights=book["weight"])

    cases = {"Historical": hist, "CDS-implied": cds_case(), "Joint stress": cds_case(1.25, -0.10)}
    table("Returns before and after leverage",
          pd.DataFrame({k: equity_summary(v, deal, market) for k, v in cases.items()}), ".3f")

    calls = pd.DataFrame([vars(margin_call(p, hist, deal, market))
                          for p in (66.4, 60.0, 50.0)]).set_index("price")
    table("Collateral call at the end of year one, per 100 of face", calls, ".3f")

    paths = {s.name: simulate(book, s, deal, market, args.paths) for s in SCENARIOS}
    table("Simulated IRR", pd.DataFrame({k: summarise(v) for k, v in paths.items()}).T, ".3f")

    reserves = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)       # USD bn
    with_calls = {
        name: pd.DataFrame({
            r: summarise_calls(simulate_calls(book, deal, market, r * 1e5 / deal.face_musd,
                                              restore, paths=args.paths), deal)
            for r in reserves}).T.rename_axis("reserve")
        for name, restore in (("Return to trigger LTV", False),
                              ("Restore 75% advance rate", True))}
    for name, df in with_calls.items():
        table(f"Simulation with collateral calls. Contract: {name.lower()}", df, ".3f")

    CHARTS.mkdir(exist_ok=True)
    charts.value_bridge(bridge, deal, CHARTS / "blackstone_value.png")
    charts.irr_distribution(paths["Central case"], CHARTS / "blackstone_irr.png")
    charts.reserve(with_calls, CHARTS / "blackstone_reserve.png")
    charts.collateral_calls(hist, deal, market, CHARTS / "blackstone_collateral_calls.png")


if __name__ == "__main__":
    main()
