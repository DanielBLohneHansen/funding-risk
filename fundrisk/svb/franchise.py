"""What cheap deposits are worth, and how much of that value a run destroys.

Follows Drechsler, Savov, Schnabl and Wang, "Banking on Uninsured Deposits". A bank
that pays depositors only a share (beta) of the market rate earns the difference,
less the cost of serving them. That income is an asset which grows when rates rise,
so it offsets bond losses. It disappears when the depositor leaves.
"""

from .data import Bank, load


def value_per_deposit(rate: float, beta: float, cost: float, decay: float) -> float:
    return ((1 - beta) * rate - cost) / (rate + decay)


def franchise_value(bank: Bank, year: int) -> dict[str, float]:
    """USD bn, with the 10-year yield as the discount rate. Betas are industry averages."""
    raw = load()
    terms, rate = raw["deposit_franchise"], raw["yields"][str(year)]["10"]
    amounts = {"insured": bank.deposits - bank.uninsured, "uninsured": bank.uninsured}
    return {k: amount * value_per_deposit(rate, decay=terms["decay"], **terms[str(year)][k])
            for k, amount in amounts.items()}


def economic_equity(bank: Bank, year: int, uninsured_leaving: float) -> float:
    """Equity with every bond at market value, plus the deposits that stay."""
    value = franchise_value(bank, year)
    return (bank.equity - bank.hidden_htm_loss + value["insured"]
            + (1 - uninsured_leaving) * value["uninsured"])
