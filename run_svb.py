"""SVB case: python run_svb.py"""

from pathlib import Path

from fundrisk import charts
from fundrisk.svb.analysis import backtest, backtest_range, hedge
from fundrisk.svb.data import bank
from fundrisk.svb.franchise import economic_equity, franchise_value
from fundrisk.svb.rates import breakeven_shock, rate_loss
from fundrisk.svb.run import deposit_run, run_trigger, shock_bank, zone

CHARTS = Path(__file__).parent / "charts"


def main() -> None:
    b21, b22, h = bank(2021), bank(2022), hedge()

    print("RATE RISK, year-end 2021")
    print(f"  Securities at fair value   ${b21.securities_fair:.1f}bn, duration {b21.duration:.2f} years")
    print(f"  Loss for +100 bp           ${rate_loss(b21.securities_fair, b21.duration, 0.01):.1f}bn")
    print(f"  Rise that equals equity    {breakeven_shock(b21.securities_fair, b21.duration, b21.equity) * 1e4:.0f} bp")

    print("\nHEDGE, year-end 2021")
    print(f"  Implied swap duration      {h['swap_duration']:.1f} years")
    print(f"  Swap DV01 / book DV01      ${h['swap_dv01']:.1f}m / ${h['book_dv01']:.1f}m = {h['share_hedged']:.0%}")
    print(f"  5y swaps for a 15% limit   ${h['needed_notional']:.0f}bn at +200 bp (SVB had $10.7bn)")

    print("\nBACKTEST, 2022 loss on securities")
    for name, value in backtest().items():
        print(f"  {name:<38} ${value:.1f}bn")

    low, high = backtest_range()
    print(f"  Full repricing ranges from ${low:.1f}bn to ${high:.1f}bn across mortgage assumptions")

    print("\nDEPOSIT VALUE")
    for year, b in ((2021, b21), (2022, b22)):
        value = franchise_value(b, year)
        print(f"  {year}: uninsured deposits worth ${value['uninsured']:.1f}bn to the bank, insured "
              f"${value['insured']:.1f}bn. Equity ${economic_equity(b, year, 0):.1f}bn if all stay, "
              f"${economic_equity(b, year, 1):.1f}bn if all uninsured leave")

    print("\nRUN RISK")
    cases = {"2021": b21, "2021, +200 bp": shock_bank(b21, 0.02), "2022": b22}
    for name, b in cases.items():
        print(
            f"  {name:<14} {zone(b):<10} HTM sales start when {run_trigger(b):.0%} of uninsured deposits "
            f"(${run_trigger(b) * b.uninsured:.1f}bn) leave; equity then ${b.equity - b.hidden_htm_loss:.1f}bn"
        )
    print(f"  Equity ratio with every bond at market: {b21.marked_equity_ratio:.1%} in 2021, "
          f"{b22.marked_equity_ratio:.1%} in 2022")
    r = deposit_run(b22, 0.30)
    print(f"  30% run in 2022: ${r.withdrawn:.1f}bn out, ${r.htm_sold:.1f}bn HTM sold, equity ${b22.equity:.1f}bn -> ${r.equity:.1f}bn")

    CHARTS.mkdir(exist_ok=True)
    charts.svb_backtest(CHARTS / "svb_backtest.png")
    charts.svb_deposit_value(CHARTS / "svb_deposit_value.png")
    charts.svb_run(CHARTS / "svb_run.png")


if __name__ == "__main__":
    main()
