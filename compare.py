"""Put the two cases side by side: python compare.py"""

from pathlib import Path

from fundrisk import charts
from fundrisk.blackstone.inputs import Deal, Market
from fundrisk.core import FundedPosition
from fundrisk.score import load_stress, score_blackstone, score_svb
from fundrisk.svb.analysis import backtest
from fundrisk.svb.data import bank

CHARTS = Path(__file__).parent / "charts"


def main() -> None:
    deal, svb_bank = Deal(), bank(2021)
    blackstone = FundedPosition(deal.price, deal.equity)
    svb = FundedPosition(svb_bank.securities_fair, svb_bank.equity)
    trigger = 1 - deal.trigger_price / deal.price
    svb_loss = backtest()["Reported change"] / svb_bank.securities_fair

    print(f"Blackstone: equity gone after a {blackstone.fall_that_uses_equity:.1%} fall. "
          f"Lender can call at -{trigger:.1%}, with {blackstone.equity_left(trigger):.0%} left")
    print(f"SVB: equity gone after a {svb.fall_that_uses_equity:.1%} fall in securities. "
          f"The loss reported for 2022 was {svb_loss:.1%}, leaving {svb.equity_left(svb_loss):.0%}")

    stress = load_stress()
    scores = {"Blackstone": score_blackstone(deal, Market(), **stress["blackstone"]),
              "SVB, year-end 2021": score_svb(bank(2021), **stress["svb"]),
              "SVB, year-end 2022": score_svb(bank(2022), **stress["svb"])}
    print("\nFunding score, 0 to 100")
    for name, s in scores.items():
        print(f"  {name:<20} {s.total:3.0f}   (equity {s.solvency:.0f}, cash {s.liquidity:.0f})")

    CHARTS.mkdir(exist_ok=True)
    charts.cushions(blackstone, svb, trigger, svb_loss, CHARTS / "comparison.png")


if __name__ == "__main__":
    main()
