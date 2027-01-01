"""Static charts for the README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .blackstone.leverage import margin_call
from .svb.analysis import backtest, backtest_range
from .svb.data import bank, load
from .svb.franchise import economic_equity
from .svb.run import deposit_run, run_trigger

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlepad": 14,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def value_bridge(bridge, deal, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(bridge))[::-1]
    ax.hlines(y, deal.price, bridge, color=BLUE, lw=2)
    ax.plot(bridge, y, "o", color=BLUE, ms=9)
    ax.axvline(deal.price, color=INK, lw=1)
    ax.text(deal.price + 0.2, len(bridge) - 0.5, f"Price {deal.price:.0f}")
    for yi, v in zip(y, bridge):
        ax.text(v + 0.35, yi, f"{v:.1f}", va="center")
    ax.set_yticks(y, bridge.index, color=INK)
    ax.set_xlim(82, 102)
    ax.set_ylim(-0.6, len(bridge) - 0.3)
    ax.set_xlabel("Value per 100 of face. Each row changes one assumption from the row above.")
    ax.set_title("Every reading of default risk values the loans above the price")
    _save(fig, path)


def irr_distribution(paths, path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, sharey=True)
    bins = np.arange(-0.40, 0.42, 0.02)
    for ax, col, color, name in zip(axes, ("unlevered", "levered"), (BLUE, ORANGE),
                                    ("Loans, no debt", "Equity, 75% financed")):
        x = np.clip(paths[col], bins[0], bins[-1] - 1e-9)
        ax.hist(x, bins, weights=np.full(len(x), 100 / len(x)), color=color,
                edgecolor="white", linewidth=1.2)
        ax.axvline(0, color=INK, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylabel("% of paths")
        ax.text(0.01, 0.92, f"{name}\nLoss in {np.mean(paths[col] < 0):.1%} of paths, "
                f"median IRR {np.median(paths[col]):.1%}", transform=ax.transAxes, va="top")
    axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[1].set_xlabel("Five-year IRR, central case. Returns below -40% are in the first bar.")
    axes[0].set_title("Leverage doubles the median return and triples the chance of a loss")
    _save(fig, path)


def collateral_calls(assets, deal, market, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    marks = np.linspace(45, 75, 601)
    calls = [margin_call(p, assets, deal, market) for p in marks]
    scale = deal.face_musd / 100 / 1000
    for field, color, name in (("call_advance_rate", ORANGE, "Restore 75% advance rate"),
                               ("call_trigger_ltv", BLUE, "Return to trigger LTV")):
        y = np.array([getattr(c, field) for c in calls]) * scale
        ax.plot(marks, y, color=color, lw=2)
        ax.text(marks[0] + 1.6, np.interp(marks[0] + 1.6, marks, y) + 0.06, name)
    ax.axvline(deal.trigger_price, color=INK, lw=1)
    ax.text(deal.trigger_price + 0.4, 1.5, f"Trigger {deal.trigger_price}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(0, 1.85)
    ax.set_xlim(45, 75)
    ax.set_xlabel("Market price of performing loans at the end of year one, per 100")
    ax.set_ylabel("Cash call, USD bn")
    ax.set_title("The size of a collateral call depends on a term the buyer must negotiate")
    _save(fig, path)


def svb_backtest(path):
    results, (low, high) = backtest(), backtest_range()
    names, values = list(results), list(results.values())
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(names, values, height=0.5, color=[AXIS, AXIS, BLUE, INK])
    ax.plot([low, high], [2.36, 2.36], color=INK, lw=1.5)
    ax.text(high + 0.3, 2.36, "range", va="center", color=MUTED)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center")
    ax.set_xlim(0, max(max(values), high) * 1.12)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Loss on SVB's securities in 2022, USD bn. The first three bars are modelled.")
    ax.set_title("Repricing the mortgages gets closer to the reported loss")
    _save(fig, path)


def svb_deposit_value(path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.array([0, 1])
    for year, color in ((2021, AXIS), (2022, BLUE)):
        b = bank(year)
        y = np.array([economic_equity(b, year, share) for share in x])
        ax.plot(100 * x, y, color=color, lw=2)
        ax.text(56, np.interp(0.56, x, y) + 0.7, f"Year-end {year}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.set_xlabel("Uninsured deposits that leave, %")
    ax.set_ylabel("USD bn")
    ax.set_title("By 2022, most of SVB's equity depended on depositors staying")
    _save(fig, path)


def reserve(results, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, df), color, place in zip(results.items(), (BLUE, ORANGE), ((0.3, 5.2), (0.53, 8.3))):
        ax.plot(df.index, 100 * df["p_forced_sale"], "o-", color=color, lw=2, ms=6)
        ax.text(*place, name)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(0, None)
    ax.set_xlabel("Cash kept in reserve for collateral calls, USD bn")
    ax.set_ylabel("Chance of a forced sale, %")
    ax.set_title("A reserve of about USD 1bn removes most of the forced-sale risk")
    _save(fig, path)


def svb_run(path):
    outflow = load()["run_2023"]["outflow_9_march"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for year, color in ((2021, AXIS), (2022, BLUE)):
        b = bank(year)
        trigger = run_trigger(b) * b.uninsured
        after = deposit_run(b, 1.0).equity
        ax.plot([0, trigger, trigger, 80], [b.equity, b.equity, after, after], color=color, lw=2)
        ax.text(79, after + 0.4, f"Year-end {year}", ha="right")
    ax.axvline(outflow, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(outflow + 1.5, 8, "9 March 2023:\nover 40bn left in a day", va="center")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 18.5)
    ax.set_xlabel("Deposits withdrawn, USD bn")
    ax.set_ylabel("Equity, USD bn")
    ax.set_title("Once cash and AFS bonds ran out, equity was almost gone")
    _save(fig, path)


def cushions(blackstone, svb, trigger, svb_loss, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.linspace(0, 0.28, 2)
    for pos, color in ((blackstone, ORANGE), (svb, BLUE)):
        ax.plot(100 * x, 100 * pos.equity_left(x), color=color, lw=2)
    ax.axhline(0, color=INK, lw=1)
    for pos, color, fall in ((blackstone, ORANGE, trigger), (svb, BLUE, svb_loss)):
        ax.plot(100 * fall, 100 * pos.equity_left(fall), "o", color=color, ms=9)
    ax.text(100 * trigger + 0.4, 100 * blackstone.equity_left(trigger) + 5,
            "Lender can call\nfor collateral")
    ax.text(100 * svb_loss - 0.6, 100 * svb.equity_left(svb_loss) - 22,
            "Loss reported\nfor 2022", ha="right")
    ax.text(5.2, 83, "Blackstone")
    ax.text(4.2, 56, "SVB", ha="right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(0, 28)
    ax.set_ylim(-60, 105)
    ax.set_xlabel("Fall in value of the loans (Blackstone) or securities (SVB), %")
    ax.set_ylabel("Initial equity left, %")
    ax.set_title("SVB had half of Blackstone's cushion, and 2022 used it up")
    _save(fig, path)
