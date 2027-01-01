"""Load the sourced inputs in data/svb.json."""

import json
from dataclasses import dataclass
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "svb.json"


@dataclass(frozen=True)
class Bank:
    """Year-end balance sheet items, in USD billions."""

    cash: float
    afs_cost: float
    afs_fair: float
    afs_duration: float
    htm_cost: float
    htm_fair: float
    htm_duration: float
    total_assets: float
    deposits: float
    equity: float
    uninsured_share: float
    htm_mortgage_share: float

    @property
    def securities_fair(self) -> float:
        return self.afs_fair + self.htm_fair

    @property
    def duration(self) -> float:
        """Market-value-weighted duration of the securities book."""
        weighted = self.afs_fair * self.afs_duration + self.htm_fair * self.htm_duration
        return weighted / self.securities_fair

    @property
    def uninsured(self) -> float:
        return self.deposits * self.uninsured_share

    @property
    def hidden_htm_loss(self) -> float:
        """HTM loss that is disclosed in a note but not deducted from equity."""
        return self.htm_cost - self.htm_fair

    @property
    def marked_equity_ratio(self) -> float:
        """Equity over total assets with the HTM book also at market value."""
        return ((self.equity - self.hidden_htm_loss)
                / (self.total_assets - self.hidden_htm_loss))


def load() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def bank(year: int) -> Bank:
    return Bank(**load()["snapshots"][str(year)])
