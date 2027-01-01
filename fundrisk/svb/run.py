"""How a bank pays a deposit run, and when paying it wipes out equity.

The bank uses cash first, then sells AFS bonds, then HTM bonds. AFS losses are
already in reported equity. HTM losses are not, until the first HTM sale: that
"taints" the book and the whole HTM loss is recognised at once.
"""

from dataclasses import dataclass, replace

from .data import Bank
from .rates import rate_loss


@dataclass(frozen=True)
class RunResult:
    withdrawn: float
    cash_used: float
    afs_sold: float
    htm_sold: float
    shortfall: float
    equity: float


def shock_bank(bank: Bank, shock: float) -> Bank:
    """Revalue the securities after a parallel rate rise. AFS losses hit equity."""
    afs_loss = min(bank.afs_fair, rate_loss(bank.afs_fair, bank.afs_duration, shock))
    htm_loss = min(bank.htm_fair, rate_loss(bank.htm_fair, bank.htm_duration, shock))
    return replace(
        bank,
        afs_fair=bank.afs_fair - afs_loss,
        htm_fair=bank.htm_fair - htm_loss,
        total_assets=bank.total_assets - afs_loss,
        equity=bank.equity - afs_loss,
    )


def deposit_run(bank: Bank, run_share: float, borrowing: float = 0.0) -> RunResult:
    """Pay out `run_share` of uninsured deposits.

    `borrowing` is emergency funding (FHLB, Fed discount window) used with cash.
    """
    withdrawn = run_share * bank.uninsured
    cash_used = min(withdrawn, bank.cash + borrowing)
    afs_sold = min(withdrawn - cash_used, bank.afs_fair)
    htm_sold = min(withdrawn - cash_used - afs_sold, bank.htm_fair)
    shortfall = withdrawn - cash_used - afs_sold - htm_sold
    equity = bank.equity - (bank.hidden_htm_loss if htm_sold > 0 else 0.0)
    return RunResult(withdrawn, cash_used, afs_sold, htm_sold, shortfall, equity)


def run_trigger(bank: Bank, borrowing: float = 0.0) -> float:
    """Share of uninsured deposits that can leave before HTM bonds must be sold."""
    return min(1.0, (bank.cash + borrowing + bank.afs_fair) / bank.uninsured)


# US banks with tangible equity of 2% of total assets or less count as critically
# undercapitalized (12 CFR 324.403). Used here as a yardstick, not a regulatory test.
CRITICAL_EQUITY_RATIO = 0.02


def zone(bank: Bank) -> str:
    """Classify the bank in the spirit of Diamond and Dybvig (1983).

    safe:      equity stays above the critical ratio with every bond at market value
    fragile:   reported equity is positive, but marking every bond takes it below
    insolvent: equity is gone without any run
    """
    if bank.equity <= 0:
        return "insolvent"
    return "safe" if bank.marked_equity_ratio > CRITICAL_EQUITY_RATIO else "fragile"
