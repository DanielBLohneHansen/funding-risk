"""One funding score per case: how much of a stress the position can take.

Two questions are asked. Does equity cover the loss? Does cash cover what funders ask
for? Each answer is capped at 100. The total is the lower of the two, because being
strong on one does not help if the other fails. Stress levels are in data/stress.json.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from .blackstone.inputs import Deal, Market, blended_recovery
from .blackstone.leverage import margin_call
from .blackstone.valuation import cash_flows, historical_survival
from .svb.data import Bank
from .svb.run import run_trigger, shock_bank

STRESS_FILE = Path(__file__).resolve().parents[1] / "data" / "stress.json"


@dataclass(frozen=True)
class Score:
    solvency: float
    liquidity: float

    @property
    def total(self) -> float:
        return min(self.solvency, self.liquidity)


def load_stress() -> dict:
    return json.loads(STRESS_FILE.read_text(encoding="utf-8"))


def coverage(have: float, need: float) -> float:
    """Resources over need, from 0 to 100."""
    return 100.0 if need <= 0 else 100 * min(max(have / need, 0), 1)


def score_blackstone(deal: Deal, market: Market, loan_price: float,
                     reserve_usd_bn: float) -> Score:
    assets = cash_flows(historical_survival(market), blended_recovery(deal, market),
                        deal, market, coupon_before_default=False)
    call = margin_call(loan_price, assets, deal, market).call_advance_rate
    return Score(coverage(deal.equity, deal.price - loan_price),
                 coverage(reserve_usd_bn, call * deal.face_musd / 100 / 1000))


def score_svb(bank: Bank, rate_rise: float, uninsured_outflow: float) -> Score:
    """Losses already hidden in the HTM book count as part of the loss."""
    shocked = shock_bank(bank, rate_rise)
    loss = bank.equity - (shocked.equity - shocked.hidden_htm_loss)
    return Score(coverage(bank.equity, loss),
                 coverage(run_trigger(shocked), uninsured_outflow))
