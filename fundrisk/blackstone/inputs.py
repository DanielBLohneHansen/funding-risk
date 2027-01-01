"""Deal terms, market inputs and the issuer table. All amounts are per 100 of face value."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PORTFOLIO = (Path(__file__).parents[2] / "data"
                     / "blackstone_illustrative_portfolio.csv")


@dataclass(frozen=True)
class Deal:
    price: float = 83.0
    advance_rate: float = 0.75          # share of the price lent by the seller
    asset_spread: float = 0.0309        # portfolio coupon over LIBOR
    debt_spread: float = 0.0100         # financing cost over LIBOR
    trigger_price: float = 66.4         # collateral call below this mark
    face_musd: float = 6110.0
    secured_share: float = 0.75

    @property
    def debt(self) -> float:
        return self.price * self.advance_rate

    @property
    def equity(self) -> float:
        return self.price - self.debt


@dataclass(frozen=True)
class Market:
    # Forward LIBOR, years 1-5, as of March 2008
    libor: tuple = (0.0387, 0.0461, 0.0487, 0.0499, 0.0513)
    # S&P cumulative default rates for B-rated issuers, 1981-2005
    cum_default_b: tuple = (0.0591, 0.1360, 0.2055, 0.2623, 0.3048)
    # Average recoveries, 1982-2004
    recovery_loan: float = 0.775
    recovery_unsecured: float = 0.449
    beta: float = 0.2
    market_premium: float = 0.06

    @property
    def forward(self) -> np.ndarray:
        return np.array(self.libor)

    @property
    def risk_adjustment(self) -> float:
        return self.beta * self.market_premium


def blended_recovery(deal: Deal, market: Market) -> float:
    return (deal.secured_share * market.recovery_loan
            + (1 - deal.secured_share) * market.recovery_unsecured)


MAX_FILE_BYTES = 1_000_000
MAX_ISSUERS = 1_000
# Lowest and highest value accepted in each column
LIMITS = {"face": (0, 1e12), "cds_bp": (0, 1e5), "recovery": (0, 1)}


def load_portfolio(path=DEFAULT_PORTFOLIO) -> pd.DataFrame:
    """Read issuer, face, cds_bp and recovery from a local CSV file.

    Issuers without a CDS quote get the face-weighted average of the quoted ones.
    Raises ValueError with a plain message if the file cannot be used.
    """
    path = Path(path)       # a local file only: pandas would also fetch a URL
    if not path.is_file():
        raise ValueError(f"portfolio file not found: {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("portfolio file is larger than 1 MB")
    try:
        # No decompression, so a small file cannot unpack into a huge one
        df = pd.read_csv(path, compression=None, index_col=False,
                         nrows=MAX_ISSUERS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError("portfolio file is not a readable CSV") from error

    missing = {"issuer", *LIMITS} - set(df.columns)
    if missing:
        raise ValueError(f"portfolio file lacks columns: {sorted(missing)}")
    if not 1 <= len(df) <= MAX_ISSUERS:
        raise ValueError(f"portfolio needs 1 to {MAX_ISSUERS} issuers")
    df = df[["issuer", *LIMITS]].copy()
    for column, (low, high) in LIMITS.items():
        given = df[column].notna()
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
        bad = given & ~df[column].between(low, high)
        if column != "cds_bp":
            bad |= ~given
        if column == "face":
            bad |= df[column] == 0
        if bad.any():
            # Row numbers only, so text from the file is never echoed back
            rows = ", ".join(str(i + 2) for i in df.index[bad][:5])
            raise ValueError(f"invalid {column} on line {rows}")

    df["weight"] = df["face"] / df["face"].sum()
    df["quoted"] = df["cds_bp"].notna()
    if not df["quoted"].any():
        raise ValueError("at least one issuer needs a CDS quote")
    quoted = df[df["quoted"]]
    df["cds_bp"] = df["cds_bp"].fillna(np.average(quoted["cds_bp"], weights=quoted["face"]))
    return df
