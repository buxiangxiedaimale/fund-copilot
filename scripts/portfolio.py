#!/usr/bin/env python3
"""Review an existing fund portfolio from a local CSV.

The output is descriptive: current weights applied to past NAV, look-through
asset/stock exposure, target gaps and fee estimates. It never places orders and
never reads an Alipay account.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analytics import (
    HoldingLot,
    aggregate_amounts,
    lookthrough_allocation,
    parse_holdings_frame,
    portfolio_nav,
    portfolio_weights,
    redemption_fee_amount,
    stock_exposure,
    stock_overlap_pairs,
    target_gaps,
)
from fund_picker import (
    BUCKET_LABELS,
    DEFAULT_CONFIG,
    DISCLAIMER_TEXT,
    classify_bucket,
    json_safe,
    load_adjusted_nav,
    load_asset_allocation,
    load_basic_info,
    load_bond_holdings,
    load_fee_schedule,
    load_stock_holdings,
    parse_fee,
)
from metrics import compute_metrics


BUCKET_ALIASES = {
    "宽基": "core-index",
    "宽基指数": "core-index",
    "a股宽基": "core-index",
    "指数": "core-index",
    "债券": "bond",
    "债基": "bond",
    "纯债": "bond",
    "主动": "active",
    "主动权益": "active",
    "股票": "active",
    "主题": "thematic-index",
    "行业": "thematic-index",
    "策略": "thematic-index",
    "主题指数": "thematic-index",
    "qdii": "qdii",
    "海外": "qdii",
    "其他": "other",
}


def bucket_alias(key: str) -> str:
    text = str(key).strip()
    return BUCKET_ALIASES.get(text.lower(), BUCKET_ALIASES.get(text, text))


def normalize_target_text(text: str | None) -> str:
    """Translate user-friendly bucket labels to internal bucket keys."""
    if not text:
        return ""
    tokens: list[str] = []
    for token in re.split(r"[,，;；\s]+", text.strip()):
        if not token:
            continue
        if "=" in token:
            key, value = token.split("=", 1)
        elif ":" in token:
            key, value = token.split(":", 1)
        else:
            raise ValueError(f"目标配置格式应为 bucket=百分比: {token!r}")
        tokens.append(f"{bucket_alias(key)}={value}")
    return ",".join(tokens)


def format_amount(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"¥{value:,.0f}"


def format_pct(value: float | None, digits: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}%}"


def format_number(value: float | None, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _nav_last_date(nav_frames: dict[str, pd.DataFrame]) -> str | None:
    dates: list[pd.Timestamp] = []
    for frame in nav_frames.values():
        if frame is None or frame.empty or "date" not in frame.columns:
            continue
        parsed = pd.to_datetime(frame["date"], errors="coerce").dropna()
        if not parsed.empty:
            dates.append(parsed.max())
    if not dates:
        return None
    return max(dates).date().isoformat()


def collect_funds(
    lots: list[HoldingLot],
    weights: dict[str, float],
    *,
    ttl_hours: float,
) -> dict[str, Any]:
    amounts = aggregate_amounts(lots)
    funds: list[dict[str, Any]] = []
    allocations: dict[str, dict[str, Any] | None] = {}
    holdings_by_code: dict[str, list[dict[str, Any]]] = {}
    nav_frames: dict[str, pd.DataFrame] = {}
    schedules: dict[str, dict[str, Any] | None] = {}
    errors: list[dict[str, str]] = []

    for code in sorted(amounts, key=lambda key: amounts[key], reverse=True):
        info = load_basic_info(code, ttl_hours)
        name = info.get("基金简称") or ""
        fund_type = info.get("投资类型") or info.get("基金类型") or ""
        manager = str(info.get("基金经理", "") or "").replace(",", "、").replace("，", "、")
        bucket = classify_bucket(name, fund_type, DEFAULT_CONFIG)
        row: dict[str, Any] = {
            "code": code,
            "name": name or "未知基金",
            "fund_type": fund_type,
            "bucket": bucket,
            "bucket_label": BUCKET_LABELS.get(bucket, bucket),
            "amount": amounts[code],
            "weight": weights[code],
            "manager": manager,
            "ongoing_fee": None,
            "share_size": info.get("份额规模", ""),
            "nav_source": "",
            "notes": [],
        }
        if not info:
            row["notes"].append("基础信息获取失败（名称/类别/费率缺失）")
        management = parse_fee(info.get("管理费"))
        custody = parse_fee(info.get("托管费"))
        known = [value for value in (management, custody) if value is not None]
        row["ongoing_fee"] = float(sum(known)) if known else None

        try:
            nav, source = load_adjusted_nav(code, ttl_hours)
            nav_frames[code] = nav
            row["nav_source"] = source
        except Exception as exc:
            row["notes"].append(f"净值获取失败: {type(exc).__name__}: {exc}")
            errors.append({"code": code, "stage": "nav", "error": f"{type(exc).__name__}: {exc}"})

        allocation = load_asset_allocation(code, ttl_hours)
        allocations[code] = allocation
        if not allocation:
            row["notes"].append("资产配置缺失")

        if bucket == "bond":
            holdings_by_code[code] = []
            row["stock_holdings"] = []
        else:
            stock_holdings = load_stock_holdings(code, ttl_hours)
            holdings_by_code[code] = stock_holdings
            if not stock_holdings:
                row["notes"].append("股票重仓缺失或未披露")
            row["stock_holdings"] = stock_holdings

        row["bond_holdings"] = load_bond_holdings(code, ttl_hours) if bucket == "bond" else None
        if bucket == "bond" and not row["bond_holdings"]:
            row["notes"].append("债券持仓明细缺失或未披露")

        has_dates = any(lot.code == code and lot.purchase_date for lot in lots)
        schedules[code] = load_fee_schedule(code, ttl_hours) if has_dates else None
        funds.append(row)

    return {
        "amounts": amounts,
        "funds": funds,
        "allocations": allocations,
        "holdings_by_code": holdings_by_code,
        "nav_frames": nav_frames,
        "schedules": schedules,
        "errors": errors,
    }


def build_risks(
    funds: list[dict[str, Any]],
    allocation: dict[str, Any],
    stock_top: list[dict[str, Any]],
    overlap: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    as_of: str | None,
) -> list[str]:
    risks: list[str] = []
    for row in funds:
        if row["weight"] >= 0.40:
            risks.append(f"{row['name']}（{row['code']}）占组合 {row['weight']:.0%}，单只基金集中度较高")
        bond_weight = (row.get("allocation") or {}).get("bond")
        if bond_weight is not None and np.isfinite(bond_weight) and bond_weight > 100:
            risks.append(f"{row['name']} 债券仓位约 {bond_weight:.0f}%，使用杠杆放大波动")
    equity = allocation.get("stock")
    if equity is not None and np.isfinite(equity) and equity > 0.80:
        risks.append(f"穿透后股票仓位约 {equity:.0%}，组合整体波动接近权益类")
    if stock_top:
        top = stock_top[0]
        if top["weight"] >= 0.10:
            risks.append(f"穿透后第一大重仓股 {top['name']} 占组合约 {top['weight']:.1%}，个股集中度较高")
    for pair in overlap:
        if pair["overlap_pct"] >= 5.0:
            risks.append(
                f"{pair['code_a']} 与 {pair['code_b']} 前十大重仓重叠约 {pair['overlap_pct']:.1f}%，"
                "同时持有对分散风险帮助有限"
            )
    for gap in targets:
        if abs(gap["gap"]) >= 0.10:
            direction = "超配" if gap["gap"] > 0 else "低配"
            risks.append(
                f"{gap.get('label', gap['bucket'])} 当前 {gap['current']:.0%}，"
                f"目标 {gap['target']:.0%}，"
                f"{direction} {abs(gap['gap']):.0%}"
            )
    if allocation.get("coverage", 0) < 0.99:
        risks.append(f"资产配置穿透覆盖 {allocation.get('coverage', 0):.0%}，剩余持仓未纳入资产穿透")
    if not as_of:
        risks.append("未取得任何净值数据，组合历史指标无法计算")
    return risks


def review_portfolio(
    holdings_path: Path,
    *,
    target: str | None,
    years: int,
    ttl_hours: float,
) -> dict[str, Any]:
    frame = pd.read_csv(holdings_path, dtype=str, encoding="utf-8-sig")
    lots = parse_holdings_frame(frame)
    amounts = aggregate_amounts(lots)
    weights = portfolio_weights(amounts)
    collected = collect_funds(lots, weights, ttl_hours=ttl_hours)
    funds = collected["funds"]
    allocations = collected["allocations"]
    holdings_by_code = collected["holdings_by_code"]
    nav_frames = collected["nav_frames"]
    schedules = collected["schedules"]

    for row in funds:
        row["allocation"] = allocations.get(row["code"])

    allocation = lookthrough_allocation(weights, allocations)
    stock = stock_exposure(weights, holdings_by_code)
    overlap = stock_overlap_pairs(weights, holdings_by_code)

    nav, nav_coverage = portfolio_nav(nav_frames, weights)
    portfolio_metrics: dict[str, Any] | None = None
    if nav is not None and len(nav) >= 60:
        try:
            portfolio_metrics = compute_metrics(nav, evaluation_years=years, risk_free_rate=0.015).to_dict()
        except Exception as exc:
            collected["errors"].append({"code": "portfolio", "stage": "metrics", "error": str(exc)})

    current_by_bucket: dict[str, float] = {}
    for code, weight in weights.items():
        row = next(item for item in funds if item["code"] == code)
        bucket = row["bucket"]
        current_by_bucket[bucket] = current_by_bucket.get(bucket, 0.0) + weight
    targets = target_gaps(current_by_bucket, normalize_target_text(target)) if target else []
    for row in targets:
        row["label"] = BUCKET_LABELS.get(row["bucket"], row["bucket"])

    known_fee_weight = 0.0
    weighted_fee = 0.0
    for row in funds:
        if row["ongoing_fee"] is not None:
            known_fee_weight += row["weight"]
            weighted_fee += row["weight"] * row["ongoing_fee"]
    weighted_fee = weighted_fee / known_fee_weight if known_fee_weight > 0 else None

    nav_as_of = _nav_last_date(nav_frames)
    redemption_as_of = nav_as_of or datetime.now(timezone.utc).date().isoformat()
    redemption = redemption_fee_amount(lots, schedules, as_of=redemption_as_of)
    risks = build_risks(funds, allocation, stock["top"], overlap, targets, nav_as_of)

    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "holdings_path": str(holdings_path),
        "data_as_of": nav_as_of or "",
        "requested_years": years,
        "total_amount": float(sum(amounts.values())),
        "funds": funds,
        "allocation": allocation,
        "stock_exposure": stock,
        "overlap": overlap,
        "portfolio_metrics": portfolio_metrics,
        "portfolio_coverage": nav_coverage,
        "fees": {
            "weighted_ongoing_fee": weighted_fee,
            "known_weight": known_fee_weight,
            "redemption": redemption,
        },
        "targets": targets,
        "risks": risks,
        "errors": collected["errors"],
        "disclaimer": DISCLAIMER_TEXT,
    }


def render_review(payload: dict[str, Any]) -> str:
    metrics = payload.get("portfolio_metrics")
    allocation = payload.get("allocation") or {}
    fees = payload.get("fees") or {}
    lines = [
        "# 持仓基金复核报告",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 净值数据截止：{payload['data_as_of'] or '—'}",
        f"- 持仓总金额：{format_amount(payload['total_amount'])}",
        f"- 回看窗口：请求 {payload['requested_years']} 年"
        + (f"，实际共同窗口 {metrics['window_years']:.1f} 年" if metrics else "，历史数据不足"),
        "- 口径：按当前持仓权重回看历史净值，属于描述性情景，不代表你的实际历史收益。",
        "",
        "## 持仓总览",
        "",
        "| 基金代码 | 基金名称 | 类别 | 基金经理 | 金额 | 权重 | 持续费/年 | 备注 |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in payload["funds"]:
        note = "；".join(row["notes"][:3]) if row["notes"] else "—"
        fee_text = f"{row['ongoing_fee']:.2f}%" if row["ongoing_fee"] is not None else "—"
        lines.append(
            "| {code} | {name} | {bucket} | {manager} | {amount} | {weight} | {fee} | {note} |".format(
                code=row["code"],
                name=row["name"].replace("|", "/"),
                bucket=row["bucket_label"],
                manager=(row.get("manager") or "—").replace("|", "/"),
                amount=format_amount(row["amount"]),
                weight=format_pct(row["weight"]),
                fee=fee_text,
                note=note.replace("|", "/"),
            )
        )

    lines.extend(
        [
            "",
            "## 穿透后资产配置",
            "",
            "| 股票 | 债券 | 现金 | 其他 | 覆盖度 |",
            "|---:|---:|---:|---:|---:|",
            "| {stock} | {bond} | {cash} | {other} | {coverage} |".format(
                stock=format_pct(allocation.get("stock", 0)),
                bond=format_pct(allocation.get("bond", 0)),
                cash=format_pct(allocation.get("cash", 0)),
                other=format_pct(allocation.get("other", 0)),
                coverage=format_pct(allocation.get("coverage", 0), 0),
            ),
        ]
    )
    if allocation.get("bond") and allocation["bond"] > 1.0:
        lines.append("")
        lines.append("> 穿透后债券暴露超过 100%，说明组合内存在债券杠杆或债券仓位叠加。")

    opaque_rows = []
    for row in payload["funds"]:
        other = (row.get("allocation") or {}).get("other")
        if other is not None and np.isfinite(other) and other >= 50:
            opaque_rows.append((row, float(other)))
    if opaque_rows:
        lines.append("")
        for row, other in opaque_rows:
            lines.append(
                f"> {row['name']}（{row['code']}）资产配置中“其他”占 {other:.1f}%。"
                "ETF 联接或 FOF 可能把目标基金计入其他，当前穿透股票/债券暴露可能被低估。"
            )

    stock = payload.get("stock_exposure") or {}
    top = stock.get("top") or []
    if top:
        lines.extend(
            [
                "",
                "## 穿透后前十大重仓股",
                "",
                f"仅覆盖各基金最近披露的前十大股票，股票披露覆盖组合权重 {format_pct(stock.get('coverage', 0), 0)}。",
                "",
                "| 股票 | 代码 | 组合权重 |",
                "|---|---|---:|",
            ]
        )
        for row in top:
            lines.append(f"| {row['name'].replace('|', '/')} | {row['code']} | {format_pct(row['weight'])} |")

    overlap = payload.get("overlap") or []
    if overlap:
        lines.extend(
            [
                "",
                "## 重仓股重叠",
                "",
                "| 基金 A | 基金 B | 重叠（净值百分点） | 共同重仓 |",
                "|---|---|---:|---|",
            ]
        )
        for pair in overlap:
            lines.append(
                f"| {pair['code_a']} | {pair['code_b']} | {pair['overlap_pct']:.1f} | "
                f"{'、'.join(pair['common_names'])} |"
            )

    lines.extend(["", "## 组合历史表现", ""])
    if metrics:
        lines.extend(
            [
                f"- 评估窗口：{metrics['window_start']} → {metrics['as_of']}"
                f"（{metrics['window_years']:.1f} 年，覆盖权重 {format_pct(payload.get('portfolio_coverage', 0), 0)}）。",
                f"- 年化收益 {format_pct(metrics['annualized_return'])}；最大回撤 {format_pct(metrics['max_drawdown'])}；"
                f"年化波动 {format_pct(metrics['volatility'])}；夏普 {format_number(metrics['sharpe'])}。",
                f"- 正收益月份占比 {format_pct(metrics['positive_month_ratio'])}；最差单月 {format_pct(metrics['worst_month'])}。",
            ]
        )
    else:
        lines.append("- 历史净值不足，未计算组合收益与回撤。")

    lines.extend(["", "## 费用估算", ""])
    weighted_fee = fees.get("weighted_ongoing_fee")
    if weighted_fee is not None:
        lines.append(
            f"- 加权持续费（管理费+托管费）：{weighted_fee:.2f}%/年，"
            f"覆盖 {format_pct(fees.get('known_weight', 0), 0)} 的持仓。"
        )
    else:
        lines.append("- 未取得管理费/托管费，无法计算加权持续费。")
    redemption = fees.get("redemption") or {}
    if redemption:
        lines.append(
            f"- 若按净值截止日全部赎回，估算赎回费 {format_amount(redemption.get('fee'))}，"
            f"已知买入日期的金额 {format_amount(redemption.get('known_amount'))}，"
            f"未知买入日期的金额 {format_amount(redemption.get('unknown_amount'))}。"
        )
        lines.append("- 赎回费按买入日期分档估算，支付宝实际费用以交易页面为准。")

    targets = payload.get("targets") or []
    if targets:
        lines.extend(
            [
                "",
                "## 目标配置差距",
                "",
                "| 类别 | 当前 | 目标 | 差距 | 状态 |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for row in targets:
            status = "超配" if row["gap"] > 0.005 else ("低配" if row["gap"] < -0.005 else "接近")
            lines.append(
                f"| {row['label']} | {format_pct(row['current'], 0)} | {format_pct(row['target'], 0)} | "
                f"{row['gap']:+.0%} | {status} |"
            )
        lines.append("")
        lines.append("> 目标差距只描述当前配置与目标的偏离，不构成买卖指令。调整时还要考虑赎回费和税费。")

    risks = payload.get("risks") or []
    if risks:
        lines.extend(["", "## 风险提示", ""])
        for risk in risks:
            lines.append(f"- {risk}。")

    errors = payload.get("errors") or []
    notes = [note for row in payload["funds"] for note in row["notes"]]
    if errors or notes:
        lines.extend(["", "## 数据失败与缺失", ""])
        for error in errors:
            lines.append(f"- {error['code']}（{error['stage']}）：{error['error']}")
        for note in dict.fromkeys(notes):
            if note not in {error["error"] for error in errors}:
                lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "## 需在支付宝核验",
            "",
            "- CSV 中的金额与份额是否和支付宝持仓页一致，金额建议按当前市值填写。",
            "- 买入日期决定赎回费档位，未填写日期的金额只能单列未知。",
            "- 基金代码与 A/C 份额类别是否对应同一只产品。",
            "- 调整目标配置前，先看赎回费和持有时间，避免为了再平衡支付不必要的费用。",
            "- 平台是否实际销售、单日限额、风险等级与你的风险测评是否匹配。",
            "",
            "## 方法边界",
            "",
            "- 持仓按当前权重回看，不是你的真实交易记录，也不是定期再平衡回测。",
            "- 资产配置与重仓股来自基金最近披露的季度报告，可能滞后于当前持仓。",
            "- 未知买入日期时无法估算赎回费，报告会单列未知金额。",
            "- 目标配置差距是描述性分析，不构成投资建议或买卖指令。",
            "",
            "## 免责声明",
            "",
            payload["disclaimer"],
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review an existing fund portfolio from a local CSV.")
    parser.add_argument("--holdings", type=Path, required=True, help="CSV with code and amount columns.")
    parser.add_argument("--target", help='Target mix, e.g. "债券=30,宽基=40,主动=30".')
    parser.add_argument("--years", type=int, default=3, help="Look-back window for portfolio metrics.")
    parser.add_argument("--cache-ttl-hours", type=float, default=8.0)
    parser.add_argument("--output", type=Path, default=Path("cache/portfolio_review.md"))
    parser.add_argument("--json-output", type=Path, default=Path("cache/portfolio_review.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.years <= 0:
        parser.error("years must be positive")
    if not args.holdings.exists():
        parser.error(f"holdings file not found: {args.holdings}")
    try:
        payload = review_portfolio(
            args.holdings,
            target=args.target,
            years=args.years,
            ttl_hours=args.cache_ttl_hours,
        )
    except (ValueError, UnicodeDecodeError) as exc:
        parser.error(f"无法解析持仓文件或目标配置: {exc}")
    report = render_review(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(report)
    print(f"Markdown report: {args.output}", file=sys.stderr)
    print(f"JSON report: {args.json_output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
