from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import portfolio  # noqa: E402
from analytics import HoldingLot  # noqa: E402


class TargetTextTest(unittest.TestCase):
    def test_chinese_aliases_map_to_internal_buckets(self) -> None:
        self.assertEqual(
            portfolio.normalize_target_text("债券=30,宽基=40,主动=30"),
            "bond=30,core-index=40,active=30",
        )

    def test_invalid_token_raises(self) -> None:
        with self.assertRaises(ValueError):
            portfolio.normalize_target_text("债券30")


class CollectFundsTest(unittest.TestCase):
    def test_bond_fund_skips_stock_holdings(self) -> None:
        nav = pd.DataFrame(
            {
                "date": pd.bdate_range("2023-01-02", periods=300),
                "nav": [1.0 + index * 0.0001 for index in range(300)],
            }
        )
        info = {
            "基金简称": "测试纯债",
            "投资类型": "债券型",
            "管理费": "0.30%",
            "托管费": "0.10%",
        }
        allocation = {"stock": 0.0, "bond": 110.0, "cash": 1.0, "other": 0.0, "total": 111.0}
        with (
            mock.patch.object(portfolio, "load_basic_info", return_value=info),
            mock.patch.object(portfolio, "load_adjusted_nav", return_value=(nav, "adjusted")),
            mock.patch.object(portfolio, "load_asset_allocation", return_value=allocation),
            mock.patch.object(portfolio, "load_bond_holdings", return_value=None),
            mock.patch.object(portfolio, "load_stock_holdings") as stock_loader,
        ):
            collected = portfolio.collect_funds(
                [HoldingLot(code="000001", amount=1000.0)],
                {"000001": 1.0},
                ttl_hours=0.0,
            )
        stock_loader.assert_not_called()
        self.assertEqual(collected["funds"][0]["bucket"], "bond")
        self.assertAlmostEqual(collected["funds"][0]["ongoing_fee"], 0.4)

    def test_basic_info_failure_is_recorded(self) -> None:
        nav = pd.DataFrame(
            {
                "date": pd.bdate_range("2023-01-02", periods=300),
                "nav": [1.0 + index * 0.0001 for index in range(300)],
            }
        )
        with (
            mock.patch.object(portfolio, "load_basic_info", return_value={}),
            mock.patch.object(portfolio, "load_adjusted_nav", return_value=(nav, "adjusted")),
            mock.patch.object(portfolio, "load_asset_allocation", return_value=None),
            mock.patch.object(portfolio, "load_bond_holdings", return_value=None),
            mock.patch.object(portfolio, "load_stock_holdings", return_value=[]),
        ):
            collected = portfolio.collect_funds(
                [HoldingLot(code="000001", amount=1000.0)],
                {"000001": 1.0},
                ttl_hours=0.0,
            )
        self.assertIn("基础信息获取失败", collected["funds"][0]["notes"][0])
        self.assertEqual(collected["funds"][0]["name"], "未知基金")


class RiskTextTest(unittest.TestCase):
    def test_target_gap_uses_human_label(self) -> None:
        funds = [
            {
                "code": "000001",
                "name": "测试债基",
                "weight": 0.2,
                "allocation": {"bond": 110.0},
            }
        ]
        targets = [
            {"bucket": "bond", "label": "债券", "current": 0.2, "target": 0.3, "gap": -0.1}
        ]
        risks = portfolio.build_risks(
            funds,
            {"stock": 0.0, "coverage": 1.0},
            [],
            [],
            targets,
            "2026-12-07",
        )
        self.assertTrue(any("债券 当前 20%" in risk for risk in risks))


class RenderReviewTest(unittest.TestCase):
    @staticmethod
    def build_payload(funds: list[dict] | None = None) -> dict:
        return {
            "generated_at": "2026-12-08T10:00:00+08:00",
            "data_as_of": "",
            "requested_years": 3,
            "total_amount": 1000.0,
            "funds": funds or [],
            "allocation": {"stock": 0.0, "bond": 0.0, "cash": 0.0, "other": 0.0, "coverage": 0.0},
            "stock_exposure": {"top": [], "coverage": 0.0},
            "overlap": [],
            "portfolio_metrics": {
                "window_start": "2023-12-08",
                "as_of": "2026-12-07",
                "window_years": 3.0,
                "annualized_return": float("nan"),
                "max_drawdown": float("nan"),
                "volatility": float("nan"),
                "sharpe": float("nan"),
                "positive_month_ratio": float("nan"),
                "worst_month": float("nan"),
            },
            "portfolio_coverage": 0.0,
            "fees": {"weighted_ongoing_fee": None, "known_weight": 0.0, "redemption": {}},
            "targets": [],
            "risks": [],
            "errors": [],
            "disclaimer": "测试免责声明",
        }

    @staticmethod
    def build_fund(name: str, code: str, other: float) -> dict:
        return {
            "code": code,
            "name": name,
            "bucket": "core-index",
            "bucket_label": "宽基",
            "manager": "—",
            "amount": 1000.0,
            "weight": 1.0,
            "ongoing_fee": 0.5,
            "notes": [],
            "allocation": {"stock": 1.0, "bond": 0.0, "cash": 0.0, "other": other},
        }

    def test_nan_metrics_render_as_dash(self) -> None:
        payload = self.build_payload()
        report = portfolio.render_review(payload)
        self.assertIn("夏普 —", report)
        self.assertIn("净值数据截止：—", report)
        self.assertIn("## 需在支付宝核验", report)
        self.assertNotIn("nan", report)

    def test_opaque_allocation_warning_for_etf_feeder(self) -> None:
        payload = self.build_payload([self.build_fund("易方达沪深300ETF联接A", "110020", 94.26)])
        report = portfolio.render_review(payload)
        self.assertIn("“其他”占 94.3%", report)
        self.assertIn("可能被低估", report)

    def test_no_opaque_warning_for_transparent_fund(self) -> None:
        payload = self.build_payload([self.build_fund("测试股票基金", "000001", 10.0)])
        report = portfolio.render_review(payload)
        self.assertNotIn("可能被低估", report)


if __name__ == "__main__":
    unittest.main()
