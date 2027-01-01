import pytest

from fundrisk.blackstone.inputs import Deal, Market
from fundrisk.score import coverage, load_stress, score_blackstone, score_svb
from fundrisk.svb.data import bank


def test_coverage_is_bounded():
    assert [coverage(5, 10), coverage(20, 10), coverage(-1, 10), coverage(0, 0)] == [50, 100, 0, 100]


def test_total_is_the_weakest_part():
    # Equity 20.75 against a fall of 23, and no cash at all
    s = score_blackstone(Deal(), Market(), 60.0, 0.0)
    assert s.solvency == pytest.approx(100 * 20.75 / 23)
    assert s.total == s.liquidity == 0


def test_svb_weakened_during_2022():
    stress = load_stress()["svb"]
    assert score_svb(bank(2022), **stress).total < score_svb(bank(2021), **stress).total
