from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from fund_picker import CandidateResult, final_score, is_active_equity, scoring_weights  # noqa: E402
from metrics import FundMetrics  # noqa: E402


def make_metrics(*, annualized: float = 0.04, drawdown: float = -0.02) -> FundMetrics:
    return FundMetrics(
        as_of="2026-12-07",
        history_years=6.0,
        window_start="2023-12-08",
        window_years=3.0,
        annualized_return=annualized,
        return_1y=0.04,
        return_3y=0.12,
        return_5y=0.22,
        volatility=0.02,
        max_drawdown=drawdown,
        current_drawdown=0.0,
        sharpe=1.2,
        sortino=1.5,
        calmar=1.0,
        positive_month_ratio=0.7,
        worst_month=-0.01,
        observations=750,
    )


def make_bond(code: str, stress_drawdown: float) -> CandidateResult:
    return CandidateResult(
        code=code,
        name=f"测试债基{code}",
        fund_type="债券型",
        bucket="bond",
        purchase_status="开放申购",
        redemption_status="开放赎回",
        displayed_fee=0.08,
        preliminary_score=50.0,
        metrics=make_metrics(),
        ongoing_fee=0.5,
        bond_stats={
            "worst_3m": -0.01,
            "worst_6m": -0.015,
            "stress": {"max_drawdown": stress_drawdown, "return": stress_drawdown / 2},
        },
    )


class ScoringWeightTest(unittest.TestCase):
    def test_risk_weight_sets_sum_to_one(self) -> None:
        for risk in ("low", "medium", "high"):
            self.assertAlmostEqual(sum(scoring_weights(risk).values()), 1.0)

    def test_bond_pool_weights_sum_to_one(self) -> None:
        self.assertAlmostEqual(sum(scoring_weights("medium", bond_pool=True).values()), 1.0)

    def test_bond_pool_penalises_stress_drawdown(self) -> None:
        calm = make_bond("000001", -0.005)
        stressed = make_bond("000002", -0.06)
        final_score(
            [calm, stressed],
            "medium",
            evaluation_years=3,
            size_flag_yi=2.0,
        )
        self.assertGreater(calm.final_score, stressed.final_score)

    def test_mixed_pool_ignores_bond_only_factor(self) -> None:
        calm = make_bond("000001", -0.005)
        stressed = make_bond("000002", -0.06)
        active = CandidateResult(
            code="000003",
            name="测试主动基金",
            fund_type="混合型",
            bucket="active",
            purchase_status="开放申购",
            redemption_status="开放赎回",
            displayed_fee=0.15,
            preliminary_score=50.0,
            metrics=make_metrics(),
            ongoing_fee=0.5,
        )
        final_score(
            [calm, stressed, active],
            "medium",
            evaluation_years=3,
            size_flag_yi=2.0,
        )
        self.assertAlmostEqual(calm.final_score, stressed.final_score)


class ActiveFundTest(unittest.TestCase):
    def test_actively_managed_qdii_is_enriched(self) -> None:
        fund = SimpleNamespace(
            bucket="qdii",
            name="易方达优质精选混合(QDII)A",
            fund_type="QDII-混合偏股",
        )
        self.assertTrue(is_active_equity(fund))

    def test_index_qdii_is_not_treated_as_active(self) -> None:
        fund = SimpleNamespace(
            bucket="qdii",
            name="华夏恒生ETF联接(QDII)A",
            fund_type="QDII-指数",
        )
        self.assertFalse(is_active_equity(fund))


if __name__ == "__main__":
    unittest.main()
