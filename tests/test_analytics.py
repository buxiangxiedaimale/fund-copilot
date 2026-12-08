from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from analytics import (  # noqa: E402
    HoldingLot,
    aggregate_amounts,
    bond_nav_stats,
    bond_stress_stats,
    classify_bond_name,
    estimate_rate_duration,
    lookthrough_allocation,
    manager_tenure_stats,
    parse_asset_allocation,
    parse_holdings_frame,
    parse_manager_history,
    parse_stock_holdings,
    peer_rank_stats,
    percentile_score,
    portfolio_nav,
    portfolio_weights,
    redemption_fee_amount,
    robust_z_score,
    stock_exposure,
    stock_overlap_pairs,
    summarize_bond_holdings,
    target_gaps,
    worst_rolling_return,
)


class RobustScoreTest(unittest.TestCase):
    def test_outlier_keeps_its_distance(self) -> None:
        values = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.30])
        scores = robust_z_score(values)
        self.assertAlmostEqual(float(scores.max()), 1.0)
        self.assertGreater(float(scores.iloc[-1]) - float(scores.iloc[-2]), 0.15)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_small_pool_falls_back_to_percentile(self) -> None:
        values = pd.Series([0.1, 0.2, 0.3, 0.4])
        expected = percentile_score(values)
        actual = robust_z_score(values)
        pd.testing.assert_series_equal(actual, expected)

    def test_identical_values_are_neutral(self) -> None:
        scores = robust_z_score(pd.Series([0.05] * 10))
        self.assertTrue((scores == 0.5).all())

    def test_missing_value_is_neutral_by_default(self) -> None:
        scores = robust_z_score(pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, None]))
        self.assertEqual(float(scores.iloc[-1]), 0.5)


class NavWindowTest(unittest.TestCase):
    def test_worst_rolling_return_finds_crisis(self) -> None:
        dates = pd.bdate_range("2019-01-01", periods=1500)
        base = 1.0001 ** np.arange(len(dates))
        factor = np.ones(len(dates))
        start = 700
        factor[start : start + 60] = np.linspace(1.0, 0.75, 60)
        factor[start + 60 :] = 0.75
        frame = pd.DataFrame({"date": dates, "nav": base * factor})
        worst = worst_rolling_return(frame, months=3, years=5)
        self.assertIsNotNone(worst)
        self.assertLess(worst, -0.20)

    def test_bond_stress_requires_both_edges(self) -> None:
        dates = pd.bdate_range("2022-01-03", "2023-12-29")
        nav = np.ones(len(dates))
        window = (dates >= "2022-11-01") & (dates <= "2022-12-31")
        nav[window] = np.linspace(1.0, 0.95, int(window.sum()))
        frame = pd.DataFrame({"date": dates, "nav": nav})
        stats = bond_stress_stats(frame)
        self.assertIsNotNone(stats)
        self.assertAlmostEqual(stats["return"], -0.05, delta=0.001)
        self.assertLess(stats["max_drawdown"], -0.04)

        late = pd.DataFrame(
            {"date": pd.bdate_range("2023-06-01", periods=300), "nav": np.linspace(1.0, 1.05, 300)}
        )
        self.assertIsNone(bond_stress_stats(late))

    def test_bond_nav_stats_bundles_worst_windows(self) -> None:
        dates = pd.bdate_range("2018-01-01", periods=2000)
        nav = 1.0 * (1.0002 ** np.arange(len(dates)))
        nav[1000:1100] *= np.linspace(1.0, 0.94, 100)
        nav[1100:] *= 0.94
        stats = bond_nav_stats(pd.DataFrame({"date": dates, "nav": nav}))
        self.assertLess(stats["worst_6m"], 0)
        self.assertLess(stats["worst_3m"], 0)
        self.assertIn("stress", stats)

    def test_duration_regression_recovers_beta(self) -> None:
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2019-01-01", periods=1000)
        changes = rng.normal(0.0, 0.02, len(dates))
        yields = 2.5 + np.cumsum(changes)
        returns = -0.04 * changes + rng.normal(0.0, 0.0002, len(dates))
        nav = np.cumprod(1.0 + returns)
        nav_frame = pd.DataFrame({"date": dates, "nav": nav})
        yield_frame = pd.DataFrame({"日期": dates, "中国国债收益率10年": yields})
        result = estimate_rate_duration(nav_frame, yield_frame)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["duration_years"], 4.0, delta=0.5)
        self.assertGreater(result["r2"], 0.8)

    def test_duration_is_hidden_when_fit_is_noise(self) -> None:
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2019-01-01", periods=1000)
        yields = 2.5 + np.cumsum(rng.normal(0.0, 0.02, len(dates)))
        nav = np.cumprod(1.0 + rng.normal(0.0, 0.001, len(dates)))
        result = estimate_rate_duration(
            pd.DataFrame({"date": dates, "nav": nav}),
            pd.DataFrame({"日期": dates, "中国国债收益率10年": yields}),
        )
        self.assertIsNone(result)

    def test_duration_skips_days_without_a_new_yield_quote(self) -> None:
        rng = np.random.default_rng(23)
        dates = pd.bdate_range("2019-01-01", periods=1000)
        yield_dates = dates[::2]
        changes = rng.normal(0.0, 0.02, len(yield_dates))
        yields = 2.5 + np.cumsum(changes)
        returns = np.zeros(len(dates))
        returns[2::2] = -0.04 * changes[1:]
        nav = np.cumprod(1.0 + returns)
        result = estimate_rate_duration(
            pd.DataFrame({"date": dates, "nav": nav}),
            pd.DataFrame({"日期": yield_dates, "中国国债收益率10年": yields}),
        )
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["duration_years"], 4.0, delta=0.6)
        self.assertGreater(result["r2"], 0.9)


class ManagerTest(unittest.TestCase):
    def _history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "起始期": ["2012-09-28", "2026-06-27", "2026-06-27", "2008-06-19"],
                "截止期": ["2026-06-26", "至今", "至今", "2012-09-27"],
                "基金经理": ["张坤", "张坤", "彭珂", "何云峰"],
            }
        )

    def test_current_team_and_previous_manager(self) -> None:
        history = parse_manager_history(self._history_frame(), as_of="2026-12-08")
        self.assertIsNotNone(history)
        self.assertEqual(history["names"], "张坤 彭珂")
        self.assertEqual(history["manager_count"], 2)
        self.assertEqual(history["tenure_start"], "2012-09-28")
        self.assertEqual(history["team_start"], "2026-06-27")
        self.assertTrue(history["recent_change"])
        self.assertEqual(history["previous_manager"], "何云峰")
        self.assertEqual(history["previous_end"], "2012-09-27")

    def test_team_names_share_one_f10_row(self) -> None:
        frame = pd.DataFrame(
            {
                "起始期": ["2018-09-05", "2026-05-23"],
                "截止期": ["2026-05-22", "至今"],
                "基金经理": ["张坤", "张坤 杨思亮 何一铖"],
            }
        )
        history = parse_manager_history(frame, as_of="2026-12-08")
        self.assertIsNotNone(history)
        self.assertEqual(history["names"], "张坤 杨思亮 何一铖")
        self.assertEqual(history["manager_count"], 3)
        self.assertEqual(history["tenure_start"], "2018-09-05")
        self.assertEqual(history["team_start"], "2026-05-23")
        self.assertEqual(history["previous_manager"], "")

    def test_tenure_return_uses_team_start(self) -> None:
        dates = pd.bdate_range("2024-01-01", "2026-12-07")
        nav = np.linspace(1.0, 1.5, len(dates))
        frame = pd.DataFrame({"date": dates, "nav": nav})
        history = {"team_start": "2025-01-01"}
        stats = manager_tenure_stats(frame, history)
        self.assertIsNotNone(stats)
        self.assertTrue(stats["sufficient"])
        self.assertGreater(stats["total_return"], 0)
        self.assertGreater(stats["annualized"], 0)
        self.assertGreaterEqual(stats["observations"], 60)

    def test_short_team_window_is_not_annualized(self) -> None:
        dates = pd.bdate_range("2024-01-01", "2026-12-07")
        frame = pd.DataFrame({"date": dates, "nav": np.linspace(1.0, 1.5, len(dates))})
        stats = manager_tenure_stats(frame, {"team_start": "2026-11-20"})
        self.assertIsNotNone(stats)
        self.assertFalse(stats["sufficient"])
        self.assertIsNone(stats["annualized"])

    def test_team_younger_than_one_year_is_not_annualized(self) -> None:
        dates = pd.bdate_range("2024-01-01", "2026-12-07")
        frame = pd.DataFrame({"date": dates, "nav": np.linspace(1.0, 1.5, len(dates))})
        stats = manager_tenure_stats(frame, {"team_start": "2026-06-27"})
        self.assertIsNotNone(stats)
        self.assertGreaterEqual(stats["observations"], 60)
        self.assertFalse(stats["sufficient"])
        self.assertIsNone(stats["annualized"])


class PeerRankTest(unittest.TestCase):
    def test_latest_average_and_top_half_share(self) -> None:
        dates = pd.bdate_range("2025-12-01", "2026-12-07")
        values = np.linspace(80, 20, len(dates))
        raw = pd.DataFrame({"报告日期": dates, "同类型排名-每日近3月收益排名百分比": values})
        stats = peer_rank_stats(raw, as_of="2026-12-08")
        self.assertIsNotNone(stats)
        self.assertAlmostEqual(stats["latest"], 20.0, delta=0.2)
        self.assertGreater(stats["average_1y"], 20.0)
        self.assertGreater(stats["top_half_share_1y"], 0.4)


class HoldingsParseTest(unittest.TestCase):
    def test_asset_allocation_allows_bond_leverage(self) -> None:
        raw = pd.DataFrame(
            {
                "资产类型": ["股票", "债券", "现金", "其他"],
                "仓位占比": [16.62, 118.91, 0.60, 2.19],
            }
        )
        allocation = parse_asset_allocation(raw)
        self.assertAlmostEqual(allocation["bond"], 118.91)
        self.assertAlmostEqual(allocation["stock"], 16.62)
        self.assertAlmostEqual(allocation["total"], 138.32)

    def test_stock_holdings_use_latest_quarter_only(self) -> None:
        raw = pd.DataFrame(
            {
                "序号": [1, 2, 1, 1],
                "股票代码": ["600519", "300750", "000001", "600519"],
                "股票名称": ["贵州茅台", "宁德时代", "平安银行", "贵州茅台"],
                "占净值比例": [9.5, 8.0, 2.0, 9.8],
                "季度": ["2026年3季度", "2026年3季度", "2026年4季度", "2026年4季度"],
            }
        )
        holdings = parse_stock_holdings(raw)
        self.assertEqual([row["name"] for row in holdings], ["贵州茅台", "平安银行"])
        self.assertAlmostEqual(holdings[0]["pct"], 9.8)

    def test_bond_name_classification(self) -> None:
        self.assertEqual(classify_bond_name("22附息国债01"), "利率债")
        self.assertEqual(classify_bond_name("21XX银行二级资本债"), "资本债/永续债")
        self.assertEqual(classify_bond_name("XX转债"), "转债")
        self.assertEqual(classify_bond_name("22XX同业存单"), "同业存单")
        self.assertEqual(classify_bond_name("22XX企业债"), "信用债")
        self.assertEqual(classify_bond_name("22XXMTN"), "信用债")
        self.assertEqual(classify_bond_name("22XXSCP001"), "信用债")
        self.assertEqual(classify_bond_name("22XXPPN001"), "信用债")
        self.assertEqual(classify_bond_name("22XXABS优先"), "其他")

    def test_bond_mix_sums_to_holding_total(self) -> None:
        raw = pd.DataFrame(
            {
                "债券名称": ["22附息国债01", "21XX银行二级资本债", "XX转债", "22XX同业存单", "22XX企业债", "22XXMTN"],
                "占净值比例": [10.0, 8.0, 2.0, 5.0, 20.0, 1.0],
                "季度": ["2026年4季度"] * 6,
            }
        )
        summary = summarize_bond_holdings(raw)
        self.assertIsNotNone(summary)
        self.assertEqual(summary["holdings"], 6)
        self.assertAlmostEqual(sum(summary["mix"].values()), 46.0)
        self.assertEqual(summary["quarter"], "2026年4季度")

    def test_holdings_csv_aliases_and_errors(self) -> None:
        frame = pd.DataFrame(
            {
                "基金代码": ["110020", "000032"],
                "持仓金额": ["10,000", "20000"],
                "买入日期": ["2024-03-15", ""],
            }
        )
        lots = parse_holdings_frame(frame)
        self.assertEqual(lots[0].code, "110020")
        self.assertAlmostEqual(lots[0].amount, 10000.0)
        self.assertEqual(lots[0].purchase_date, "2024-03-15")
        self.assertEqual(lots[1].purchase_date, "")

        bad = pd.DataFrame({"code": ["abc"], "amount": ["100"]})
        with self.assertRaises(ValueError):
            parse_holdings_frame(bad)

    def test_target_gaps(self) -> None:
        rows = target_gaps(
            {"core-index": 0.40, "bond": 0.30, "active": 0.30},
            "bond=30,core-index=40,active=30",
        )
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertAlmostEqual(row["gap"], 0.0, places=9)


class PortfolioMathTest(unittest.TestCase):
    def test_weights_and_aggregation(self) -> None:
        lots = [
            HoldingLot("110020", 6000.0, "2024-01-01"),
            HoldingLot("110020", 4000.0, "2025-01-01"),
            HoldingLot("000032", 5000.0, "2023-01-01"),
        ]
        amounts = aggregate_amounts(lots)
        self.assertEqual(amounts["110020"], 10000.0)
        weights = portfolio_weights(amounts)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertAlmostEqual(weights["110020"], 2 / 3)

    def test_missing_allocation_lowers_coverage(self) -> None:
        allocation = lookthrough_allocation(
            {"a": 0.6, "b": 0.4},
            {
                "a": {"stock": 80.0, "bond": 10.0, "cash": 10.0, "other": 0.0},
                "b": None,
            },
        )
        self.assertAlmostEqual(allocation["stock"], 0.48)
        self.assertAlmostEqual(allocation["coverage"], 0.6)

    def test_stock_exposure_and_overlap(self) -> None:
        weights = {"a": 0.5, "b": 0.5}
        holdings = {
            "a": [
                {"code": "600519", "name": "贵州茅台", "pct": 10.0},
                {"code": "300750", "name": "宁德时代", "pct": 5.0},
            ],
            "b": [
                {"code": "600519", "name": "贵州茅台", "pct": 8.0},
                {"code": "600036", "name": "招商银行", "pct": 6.0},
            ],
        }
        exposure = stock_exposure(weights, holdings)
        self.assertAlmostEqual(exposure["top"][0]["weight"], 0.09)
        pairs = stock_overlap_pairs(weights, holdings)
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0]["overlap_pct"], 8.0)
        self.assertEqual(pairs[0]["common_names"], ["贵州茅台"])

    def test_portfolio_nav_uses_fixed_weights(self) -> None:
        dates = pd.bdate_range("2020-01-01", periods=700)
        frames = {
            "a": pd.DataFrame({"date": dates, "nav": np.linspace(1.0, 2.0, len(dates))}),
            "b": pd.DataFrame({"date": dates, "nav": np.linspace(1.0, 1.5, len(dates))}),
        }
        nav, coverage = portfolio_nav(frames, {"a": 0.5, "b": 0.5})
        self.assertAlmostEqual(coverage, 1.0)
        self.assertAlmostEqual(float(nav["nav"].iloc[0]), 1.0)
        self.assertAlmostEqual(float(nav["nav"].iloc[-1]), 1.75)

    def test_redemption_fee_uses_purchase_dates(self) -> None:
        lots = [
            HoldingLot("000001", 1000.0, "2026-11-01"),
            HoldingLot("000002", 500.0, ""),
        ]
        schedule = {
            "sell_tiers": [
                (0.0, 7.0, 1.50),
                (7.0, 30.0, 0.50),
                (30.0, 365.0, 0.10),
                (365.0, None, 0.00),
            ]
        }
        result = redemption_fee_amount(lots, {"000001": schedule, "000002": schedule}, as_of="2026-12-08")
        self.assertAlmostEqual(result["fee"], 1.0)
        self.assertAlmostEqual(result["known_amount"], 1000.0)
        self.assertAlmostEqual(result["unknown_amount"], 500.0)


if __name__ == "__main__":
    unittest.main()
