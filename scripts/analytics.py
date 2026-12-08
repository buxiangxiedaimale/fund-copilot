"""Pure analytical helpers shared by the screener and the portfolio review.

This module deliberately has no network or cache access. It turns raw AKShare
frames and NAV series into deterministic numbers that can be unit-tested
offline. All user-facing labels stay in fund_picker.py / portfolio.py.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Iterable

import numpy as np
import pandas as pd

# The November-December 2022 wealth-management redemption wave is the most
# recent broad stress episode for Chinese bond funds. It is a fixed, ex-ante
# window, not a period selected after looking at today's rankings.
BOND_STRESS_START = "2022-11-01"
BOND_STRESS_END = "2022-12-31"

# Below this group size a percentile rank is more stable than a robust z-score.
ROBUST_Z_MIN_OBS = 8
ROBUST_Z_CLIP = 3.0

BOND_MIX_LABELS = ("利率债", "信用债", "资本债/永续债", "转债", "同业存单", "其他")


def percentile_score(
    series: pd.Series, *, higher_is_better: bool = True, na_fill: float | None = 0.25
) -> pd.Series:
    """Percentile-rank a metric; NaN rows get na_fill (None = mean of observed ranks)."""
    values = pd.to_numeric(series, errors="coerce")
    if values.notna().sum() <= 1:
        return pd.Series(0.5, index=series.index)
    ranked = values.rank(pct=True, method="average")
    if not higher_is_better:
        ranked = 1.0 - ranked + (1.0 / max(values.notna().sum(), 1))
    if na_fill is None:
        # Ranks span [1/n, 1], so a constant 0.5 is bottom-of-range in small
        # pools; the observed mean is the genuinely neutral fill.
        na_fill = float(ranked.mean()) if ranked.notna().any() else 0.5
    return ranked.fillna(na_fill).clip(0.0, 1.0)


def robust_z_score(
    series: pd.Series,
    *,
    higher_is_better: bool = True,
    na_fill: float | None = 0.5,
    min_obs: int = ROBUST_Z_MIN_OBS,
    clip: float = ROBUST_Z_CLIP,
) -> pd.Series:
    """Median/MAD z-score mapped to [0, 1], with a percentile fallback.

    Percentiles throw away magnitude: the best fund and the second-best fund
    look equally far from the median even when one is an outlier. A robust
    z-score keeps that distance while resisting fat tails. Small pools still
    use percentile ranks because a MAD estimated from <8 funds is noise.
    """
    values = pd.to_numeric(series, errors="coerce")
    observed = values.dropna()
    if len(observed) < min_obs:
        return percentile_score(values, higher_is_better=higher_is_better, na_fill=na_fill)

    median = float(observed.median())
    mad = float((observed - median).abs().median())
    scale = 1.4826 * mad
    tolerance = 1e-12 * max(abs(median), 1.0)
    if not np.isfinite(scale) or scale <= tolerance:
        # All observed values are effectively identical: no cross-sectional
        # information, so every observed fund gets the neutral score.
        scores = pd.Series(0.5, index=series.index)
        if na_fill is None:
            return scores
        return scores.mask(values.isna(), float(na_fill)).clip(0.0, 1.0)

    z = (values - median) / scale
    if not higher_is_better:
        z = -z
    z = z.clip(-clip, clip)
    scores = (z + clip) / (2.0 * clip)
    fill = float(scores.mean()) if na_fill is None and scores.notna().any() else (0.5 if na_fill is None else na_fill)
    return scores.fillna(fill).clip(0.0, 1.0)


def _clean_nav(nav_frame: pd.DataFrame, *, date_col: str = "date", nav_col: str = "nav") -> pd.Series:
    if date_col not in nav_frame.columns or nav_col not in nav_frame.columns:
        raise ValueError(f"NAV data must contain columns: {date_col!r}, {nav_col!r}")
    data = nav_frame[[date_col, nav_col]].copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data[nav_col] = pd.to_numeric(data[nav_col], errors="coerce")
    data = data.dropna().drop_duplicates(subset=[date_col]).sort_values(date_col)
    data = data[data[nav_col] > 0]
    return data.set_index(date_col)[nav_col].astype(float)


def worst_rolling_return(
    nav_frame: pd.DataFrame,
    *,
    months: int,
    years: int = 5,
    max_gap_days: int = 15,
) -> float | None:
    """Worst return over every overlapping ``months``-long window in the last
    ``years``. Returns None when no complete window exists."""
    nav = _clean_nav(nav_frame)
    if len(nav) < 2:
        return None
    dates = nav.index
    values = nav.to_numpy()
    end = dates[-1]
    start_limit = end - pd.DateOffset(years=years)
    worst: float | None = None
    for i in range(len(dates)):
        if dates[i] < start_limit:
            continue
        target = dates[i] + pd.DateOffset(months=months)
        pos = int(dates.searchsorted(target, side="left"))
        if pos >= len(dates):
            break
        if (dates[pos] - target).days > max_gap_days:
            continue
        ret = float(values[pos] / values[i] - 1.0)
        if np.isfinite(ret):
            worst = ret if worst is None else min(worst, ret)
    return worst


def bond_stress_stats(
    nav_frame: pd.DataFrame,
    *,
    start: str = BOND_STRESS_START,
    end: str = BOND_STRESS_END,
    max_edge_gap_days: int = 15,
    min_observations: int = 20,
) -> dict[str, Any] | None:
    """Return and max drawdown inside the 2022 bond stress window.

    A fund must cover both edges of the window; funds launched after the
    stress episode get None instead of a misleading partial number.
    """
    nav = _clean_nav(nav_frame)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    window = nav[(nav.index >= start_ts) & (nav.index <= end_ts)]
    if len(window) < min_observations:
        return None
    if window.index[0] > start_ts + pd.Timedelta(days=max_edge_gap_days):
        return None
    if window.index[-1] < end_ts - pd.Timedelta(days=max_edge_gap_days):
        return None
    total = float(window.iloc[-1] / window.iloc[0] - 1.0)
    drawdown = float((window / window.cummax() - 1.0).min())
    return {
        "start": window.index[0].date().isoformat(),
        "end": window.index[-1].date().isoformat(),
        "return": total,
        "max_drawdown": drawdown,
        "observations": int(len(window)),
    }


def bond_nav_stats(nav_frame: pd.DataFrame) -> dict[str, Any]:
    """Stress-window and worst rolling returns used by the bond score/report."""
    stress = bond_stress_stats(nav_frame)
    return {
        "worst_3m": worst_rolling_return(nav_frame, months=3, years=5),
        "worst_6m": worst_rolling_return(nav_frame, months=6, years=5),
        "stress": stress,
    }


def estimate_rate_duration(
    nav_frame: pd.DataFrame,
    yield_frame: pd.DataFrame,
    *,
    years: int = 3,
    min_observations: int = 120,
    min_r2: float = 0.05,
    max_duration: float = 30.0,
) -> dict[str, Any] | None:
    """Estimate interest-rate duration from a regression of fund returns on
    daily changes in the 10-year China government bond yield.

    A bond's price return is approximately ``-duration * Δyield``. With yields
    expressed in percentage points, duration ≈ -100 × beta. The R² gate keeps
    a noisy slope from being presented as a precise duration.
    """
    if yield_frame is None or yield_frame.empty:
        return None
    date_col = next((c for c in yield_frame.columns if "日期" in str(c)), None)
    yield_col = next(
        (
            c
            for c in yield_frame.columns
            if "中国" in str(c) and "10年" in str(c) and "收益率" in str(c)
        ),
        None,
    )
    if date_col is None or yield_col is None:
        return None

    nav = _clean_nav(nav_frame)
    if len(nav) < min_observations:
        return None
    cutoff = nav.index[-1] - pd.DateOffset(years=years)
    nav = nav[nav.index >= cutoff]
    returns = nav.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < min_observations:
        return None

    yields = yield_frame[[date_col, yield_col]].copy()
    yields[date_col] = pd.to_datetime(yields[date_col], errors="coerce")
    yields[yield_col] = pd.to_numeric(yields[yield_col], errors="coerce")
    yields = yields.dropna().drop_duplicates(subset=[date_col]).sort_values(date_col)
    if len(yields) < 2:
        return None

    left = pd.DataFrame({"date": returns.index, "fund_return": returns.to_numpy()}).sort_values("date")
    right = pd.DataFrame({"date": yields[date_col], "bond_yield": yields[yield_col]}).sort_values("date")
    right["yield_date"] = right["date"]
    merged = pd.merge_asof(
        left,
        right,
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    ).dropna()
    # When two NAV dates map to the same yield observation, the second row has a
    # mechanically zero yield change but a real fund return. Keeping it adds
    # noise and depresses R², so retain one row per distinct yield date.
    merged = merged[~merged["yield_date"].eq(merged["yield_date"].shift())]
    merged["yield_change"] = merged["bond_yield"].diff()
    data = merged.dropna()
    if len(data) < min_observations:
        return None

    x = np.clip(data["yield_change"].to_numpy(dtype=float), -0.5, 0.5)
    y = np.clip(data["fund_return"].to_numpy(dtype=float), -0.2, 0.2)
    variance = float(np.var(x, ddof=1))
    if not np.isfinite(variance) or variance <= 0:
        return None
    beta = float(np.cov(x, y, ddof=1)[0, 1] / variance)
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr):
        return None
    r2 = corr * corr
    duration = -100.0 * beta
    if r2 < min_r2 or not (0.0 < duration <= max_duration):
        return None
    return {
        "duration_years": duration,
        "r2": r2,
        "observations": int(len(data)),
        "beta": beta,
    }


def manager_tenure_stats(
    nav_frame: pd.DataFrame,
    history: dict[str, Any] | None,
    *,
    min_observations: int = 60,
    min_days: int = 365,
) -> dict[str, Any] | None:
    """Return since the current manager team was assembled.

    The start date is the latest start among currently serving managers, so a
    newly added co-manager resets the window. Older NAV belongs to earlier
    teams and is deliberately excluded. Annualising a team that has served
    less than a year would produce a headline number dominated by noise, so
    ``sufficient`` also requires ``min_days`` of calendar coverage.
    """
    if not history:
        return None
    start_text = history.get("team_start")
    if not start_text:
        return None
    nav = _clean_nav(nav_frame)
    start = pd.Timestamp(start_text)
    window = nav[nav.index >= start]
    if len(window) < 2:
        return None
    end = window.index[-1]
    days = max((end - window.index[0]).days, 0)
    total = float(window.iloc[-1] / window.iloc[0] - 1.0)
    drawdown = float((window / window.cummax() - 1.0).min())
    sufficient = len(window) >= min_observations and days >= min_days
    annualized = None
    if sufficient:
        annualized = float((1.0 + total) ** (365.25 / days) - 1.0)
    return {
        "start": window.index[0].date().isoformat(),
        "end": end.date().isoformat(),
        "observations": int(len(window)),
        "total_return": total,
        "annualized": annualized,
        "max_drawdown": drawdown,
        "sufficient": sufficient,
    }


def parse_manager_history(raw: pd.DataFrame, *, as_of: str | None = None) -> dict[str, Any] | None:
    """Parse the Eastmoney F10 历任基金经理 table into current-team facts."""
    if raw is None or raw.empty:
        return None
    columns = {str(c).strip(): c for c in raw.columns}
    start_col = next((c for name, c in columns.items() if "起始期" in name), None)
    end_col = next((c for name, c in columns.items() if "截止期" in name), None)
    name_col = next((c for name, c in columns.items() if "基金经理" in name), None)
    if start_col is None or end_col is None or name_col is None:
        return None

    frame = raw[[start_col, end_col, name_col]].copy()
    frame.columns = ["start", "end", "manager"]
    frame["start"] = pd.to_datetime(frame["start"], errors="coerce")
    frame["manager"] = frame["manager"].fillna("").astype(str).str.strip()
    # One F10 row can list a whole team, e.g. "张坤 杨思亮 何一铖".
    frame["managers"] = frame["manager"].map(
        lambda text: tuple(
            dict.fromkeys(part for part in re.split(r"[\s、,，/]+", str(text)) if part)
        )
    )
    frame = frame[frame["managers"].map(len) > 0]
    if frame.empty:
        return None

    end_text = frame["end"].fillna("").astype(str).str.strip()
    current = frame[end_text.str.contains("至今", na=False) | frame["end"].isna()]
    current = current.dropna(subset=["start"]).sort_values("start", kind="stable")
    if current.empty:
        return None

    names = list(dict.fromkeys(name for team in current["managers"] for name in team))
    current_names = set(names)
    current_starts = [ts.date() for ts in current["start"]]
    all_current_rows = frame[
        frame["managers"].map(lambda team: bool(current_names.intersection(team)))
    ].dropna(subset=["start"])
    tenure_start = min(ts.date() for ts in all_current_rows["start"])
    team_start = max(current_starts)
    as_of_date = pd.Timestamp(as_of).date() if as_of else date.today()
    tenure_years = max(0.0, (as_of_date - tenure_start).days / 365.25)
    team_years = max(0.0, (as_of_date - team_start).days / 365.25)

    previous = frame[
        ~frame.index.isin(current.index)
        & frame["managers"].map(lambda team: not current_names.intersection(team))
    ].dropna(subset=["start"]).sort_values("start")
    previous_row = previous.iloc[-1] if not previous.empty else None
    previous_name = "、".join(previous_row["managers"]) if previous_row is not None else ""
    previous_end = ""
    if previous_row is not None and not pd.isna(previous_row["end"]):
        parsed_end = pd.to_datetime(previous_row["end"], errors="coerce")
        if not pd.isna(parsed_end):
            previous_end = parsed_end.date().isoformat()

    return {
        "names": " ".join(names),
        "manager_count": len(names),
        "tenure_start": tenure_start.isoformat(),
        "tenure_years": tenure_years,
        "team_start": team_start.isoformat(),
        "team_years": team_years,
        "recent_change": (as_of_date - team_start).days <= 365,
        "previous_manager": previous_name,
        "previous_end": previous_end,
    }


def peer_rank_stats(
    raw: pd.DataFrame,
    *,
    as_of: str | None = None,
    years: int = 1,
    top_half_cutoff: float = 50.0,
) -> dict[str, Any] | None:
    """Summarise the daily 3-month peer-rank percentile series.

    Lower is better: 5 means top 5% of the peer group, 95 means bottom 5%.
    """
    if raw is None or raw.empty:
        return None
    date_col = next((c for c in raw.columns if "报告日期" in str(c) or "日期" in str(c)), None)
    pct_col = next((c for c in raw.columns if "排名百分比" in str(c)), None)
    if date_col is None or pct_col is None:
        return None
    frame = raw[[date_col, pct_col]].copy()
    frame.columns = ["date", "pct"]
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["pct"] = pd.to_numeric(frame["pct"], errors="coerce")
    frame = frame.dropna().drop_duplicates(subset=["date"]).sort_values("date")
    if frame.empty:
        return None
    end = pd.Timestamp(as_of).date() if as_of else frame["date"].iloc[-1].date()
    cutoff = pd.Timestamp(end) - pd.DateOffset(years=years)
    window = frame[frame["date"] >= cutoff]
    if window.empty:
        window = frame
    latest = float(window["pct"].iloc[-1])
    average = float(window["pct"].mean())
    top_half_share = float((window["pct"] <= top_half_cutoff).mean())
    return {
        "latest": latest,
        "average_1y": average,
        "top_half_share_1y": top_half_share,
        "observations": int(len(window)),
        "as_of": window["date"].iloc[-1].date().isoformat(),
    }


def parse_asset_allocation(raw: pd.DataFrame) -> dict[str, Any] | None:
    """Parse 雪球 资产类型/仓位占比 into equity/bond/cash/other percentages."""
    if raw is None or raw.empty:
        return None
    type_col = next((c for c in raw.columns if "资产类型" in str(c)), None)
    pct_col = next((c for c in raw.columns if "仓位占比" in str(c) or "比例" in str(c)), None)
    if type_col is None or pct_col is None:
        return None
    totals = {"stock": 0.0, "bond": 0.0, "cash": 0.0, "other": 0.0}
    found = False
    for _, row in raw[[type_col, pct_col]].iterrows():
        label = str(row[type_col]).strip()
        value = pd.to_numeric(row[pct_col], errors="coerce")
        if not np.isfinite(value):
            continue
        found = True
        if "股票" in label:
            totals["stock"] += float(value)
        elif "债券" in label:
            totals["bond"] += float(value)
        elif "现金" in label:
            totals["cash"] += float(value)
        else:
            totals["other"] += float(value)
    if not found:
        return None
    totals["total"] = sum(totals.values())
    return totals


def latest_quarter(frame: pd.DataFrame) -> str | None:
    if frame is None or frame.empty:
        return None
    col = next((c for c in frame.columns if "季度" in str(c)), None)
    if col is None:
        return None
    keys: list[tuple[tuple[int, int], str]] = []
    for text in frame[col].dropna().astype(str).unique():
        match = re.search(r"(\d{4})年(\d)季度", text)
        if match:
            keys.append(((int(match.group(1)), int(match.group(2))), text))
    return max(keys)[1] if keys else None


def parse_stock_holdings(raw: pd.DataFrame, *, top_n: int = 10) -> list[dict[str, Any]]:
    """Latest-quarter top stock holdings, percentages of fund NAV."""
    if raw is None or raw.empty:
        return []
    quarter = latest_quarter(raw)
    frame = raw.copy()
    if quarter:
        col = next((c for c in frame.columns if "季度" in str(c)), None)
        if col:
            frame = frame[frame[col].astype(str) == quarter]
    code_col = next((c for c in frame.columns if "股票代码" in str(c)), None)
    name_col = next((c for c in frame.columns if "股票名称" in str(c)), None)
    pct_col = next((c for c in frame.columns if "占净值比例" in str(c)), None)
    if code_col is None or name_col is None or pct_col is None:
        return []
    frame = frame[[code_col, name_col, pct_col]].copy()
    frame.columns = ["code", "name", "pct"]
    frame["code"] = frame["code"].astype(str).str.strip()
    frame["name"] = frame["name"].astype(str).str.strip()
    frame["pct"] = pd.to_numeric(frame["pct"], errors="coerce")
    frame = frame.dropna(subset=["pct"])
    frame = frame[frame["pct"] > 0]
    frame = frame.sort_values("pct", ascending=False).drop_duplicates(subset=["code"], keep="first")
    return [
        {"code": str(row["code"]), "name": str(row["name"]), "pct": float(row["pct"])}
        for _, row in frame.head(top_n).iterrows()
    ]


def classify_bond_name(name: str) -> str:
    text = str(name)
    if re.search(r"转债|可转", text):
        return "转债"
    if "存单" in text:
        return "同业存单"
    if re.search(r"二级资本债|永续债|资本债", text):
        return "资本债/永续债"
    if re.search(r"国债|国开|进出口|农发|口行|地方政府债|特别国债|政金债", text):
        return "利率债"
    if re.search(r"MTN|中票|中期票据|SCP|超短期融资券|短融|PPN|定向工具|CP\d", text.upper()):
        return "信用债"
    if "债" in text or re.search(r"银行\d", text):
        return "信用债"
    return "其他"


def summarize_bond_holdings(raw: pd.DataFrame) -> dict[str, Any] | None:
    """Latest-quarter bond holdings grouped by rate/credit/capital/convertible/CD."""
    if raw is None or raw.empty:
        return None
    quarter = latest_quarter(raw)
    frame = raw.copy()
    if quarter:
        col = next((c for c in frame.columns if "季度" in str(c)), None)
        if col:
            frame = frame[frame[col].astype(str) == quarter]
    name_col = next((c for c in frame.columns if "债券名称" in str(c)), None)
    pct_col = next((c for c in frame.columns if "占净值比例" in str(c)), None)
    if name_col is None or pct_col is None:
        return None
    frame = frame[[name_col, pct_col]].copy()
    frame.columns = ["name", "pct"]
    frame["name"] = frame["name"].astype(str).str.strip()
    frame["pct"] = pd.to_numeric(frame["pct"], errors="coerce")
    frame = frame.dropna(subset=["pct"])
    frame = frame[frame["pct"] > 0]
    if frame.empty:
        return None
    mix = {label: 0.0 for label in BOND_MIX_LABELS}
    for _, row in frame.iterrows():
        mix[classify_bond_name(str(row["name"]))] += float(row["pct"])
    top = frame.sort_values("pct", ascending=False).head(5)
    return {
        "quarter": quarter or "",
        "mix": mix,
        "top_bond": f"{top.iloc[0]['name']} {float(top.iloc[0]['pct']):.2f}%" if not top.empty else "",
        "top5_pct": float(top["pct"].sum()),
        "total_pct": float(frame["pct"].sum()),
        "holdings": int(len(frame)),
    }


@dataclass(frozen=True)
class HoldingLot:
    code: str
    amount: float
    purchase_date: str = ""


def _normalize_code(value: Any) -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    return digits[-6:].zfill(6) if digits else ""


def _parse_amount(value: Any) -> float:
    text = str(value or "").replace(",", "").replace("￥", "").replace("¥", "").replace("元", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        raise ValueError(f"无法解析持仓金额: {value!r}")
    return float(match.group())


def parse_holdings_frame(frame: pd.DataFrame) -> list[HoldingLot]:
    """Parse a holdings CSV into lots. Same code may appear in multiple lots
    with different purchase dates; amounts are kept separate for FIFO fees."""
    if frame is None or frame.empty:
        raise ValueError("持仓文件为空")
    aliases = {
        "code": {"code", "fund_code", "基金代码", "代码"},
        "amount": {"amount", "market_value", "value", "金额", "持仓金额", "市值", "持有金额"},
        "date": {"purchase_date", "date", "buy_date", "买入日期", "申购日期", "持仓日期"},
    }
    normalized = {str(c).strip().lower(): c for c in frame.columns}
    code_col = next((normalized[a] for a in aliases["code"] if a in normalized), None)
    amount_col = next((normalized[a] for a in aliases["amount"] if a in normalized), None)
    date_col = next((normalized[a] for a in aliases["date"] if a in normalized), None)
    if code_col is None or amount_col is None:
        raise ValueError("持仓文件必须包含 code/基金代码 和 amount/金额 两列")

    lots: list[HoldingLot] = []
    for index, row in frame.iterrows():
        code = _normalize_code(row[code_col])
        if not code:
            raise ValueError(f"第 {index + 2} 行基金代码无效: {row[code_col]!r}")
        amount = _parse_amount(row[amount_col])
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError(f"第 {index + 2} 行持仓金额必须为正数: {row[amount_col]!r}")
        purchase = ""
        if date_col is not None:
            raw_date = str(row[date_col]).strip()
            if raw_date and raw_date.lower() not in {"nan", "none"}:
                parsed = pd.to_datetime(raw_date, errors="coerce")
                if pd.isna(parsed):
                    raise ValueError(f"第 {index + 2} 行买入日期无法解析: {raw_date!r}")
                purchase = parsed.date().isoformat()
        lots.append(HoldingLot(code=code, amount=amount, purchase_date=purchase))
    if not lots:
        raise ValueError("持仓文件没有有效行")
    return lots


def aggregate_amounts(lots: Iterable[HoldingLot]) -> dict[str, float]:
    amounts: dict[str, float] = {}
    for lot in lots:
        amounts[lot.code] = amounts.get(lot.code, 0.0) + lot.amount
    return amounts


def portfolio_weights(amounts: dict[str, float]) -> dict[str, float]:
    total = sum(value for value in amounts.values() if value > 0)
    if total <= 0:
        raise ValueError("持仓总金额必须为正数")
    return {code: value / total for code, value in amounts.items() if value > 0}


def lookthrough_allocation(
    weights: dict[str, float], allocations: dict[str, dict[str, Any] | None]
) -> dict[str, Any]:
    """Weighted asset mix. Missing allocations are excluded from the numerator
    and disclosed through ``coverage`` instead of being imputed."""
    totals = {"stock": 0.0, "bond": 0.0, "cash": 0.0, "other": 0.0}
    coverage = 0.0
    for code, weight in weights.items():
        allocation = allocations.get(code)
        if not allocation:
            continue
        coverage += weight
        for key in totals:
            value = allocation.get(key)
            if value is not None and np.isfinite(value):
                totals[key] += weight * float(value) / 100.0
    totals["coverage"] = coverage
    return totals


def stock_exposure(
    weights: dict[str, float],
    holdings_by_code: dict[str, list[dict[str, Any]]],
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    """Aggregate look-through stock exposure and coverage of the portfolio."""
    aggregated: dict[str, dict[str, Any]] = {}
    coverage = 0.0
    for code, weight in weights.items():
        holdings = holdings_by_code.get(code) or []
        if holdings:
            coverage += weight
        for holding in holdings:
            name = str(holding.get("name", ""))
            pct = holding.get("pct")
            if not name or pct is None or not np.isfinite(pct):
                continue
            entry = aggregated.setdefault(name, {"code": str(holding.get("code", "")), "name": name, "weight": 0.0})
            entry["weight"] += weight * float(pct) / 100.0
    ranked = sorted(aggregated.values(), key=lambda item: item["weight"], reverse=True)
    return {"top": ranked[:top_n], "coverage": coverage}


def stock_overlap_pairs(
    weights: dict[str, float],
    holdings_by_code: dict[str, list[dict[str, Any]]],
    *,
    min_overlap_pct: float = 1.0,
) -> list[dict[str, Any]]:
    """Pairwise top-holding overlap in NAV percentage points.

    ``overlap_pct`` is sum(min(weight_a, weight_b)) over common stocks: two
    funds each holding 10% in the same stock contribute 10, not 20.
    """
    codes = [code for code in weights if holdings_by_code.get(code)]
    pairs: list[dict[str, Any]] = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            a = {str(h["name"]): float(h["pct"]) for h in holdings_by_code[codes[i]] if h.get("pct") is not None}
            b = {str(h["name"]): float(h["pct"]) for h in holdings_by_code[codes[j]] if h.get("pct") is not None}
            common = set(a) & set(b)
            overlap = sum(min(a[name], b[name]) for name in common)
            if overlap >= min_overlap_pct:
                pairs.append(
                    {
                        "code_a": codes[i],
                        "code_b": codes[j],
                        "overlap_pct": overlap,
                        "common_names": sorted(common)[:5],
                    }
                )
    return sorted(pairs, key=lambda item: item["overlap_pct"], reverse=True)


def portfolio_nav(
    nav_by_code: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> tuple[pd.DataFrame | None, float]:
    """Fixed-weight look-back portfolio NAV on the common date range.

    This is a descriptive approximation of holding today's weights over the
    past, not a rebalanced backtest. Only dates where every included fund has
    a quote are used, and ``coverage`` reports the weight actually covered.
    """
    series: dict[str, pd.Series] = {}
    for code, frame in nav_by_code.items():
        if frame is None or frame.empty:
            continue
        try:
            series[code] = _clean_nav(frame)
        except Exception:
            continue
    if not series:
        return None, 0.0
    combined = pd.concat(series, axis=1, join="inner").dropna()
    if combined.empty or len(combined) < 2:
        return None, 0.0
    included = [code for code in combined.columns if code in weights and weights[code] > 0]
    if not included:
        return None, 0.0
    coverage = sum(weights[code] for code in included)
    if coverage <= 0:
        return None, 0.0
    normalized = combined[included] / combined[included].iloc[0]
    scaled = normalized.mul(pd.Series({code: weights[code] / coverage for code in included}), axis=1)
    nav = scaled.sum(axis=1)
    return pd.DataFrame({"date": nav.index, "nav": nav.to_numpy()}), coverage


def _sell_fee_at(schedule: dict[str, Any], days: float) -> float:
    for low, high, fee in schedule.get("sell_tiers", []):
        if low <= days and (high is None or days < high):
            return float(fee)
    return 0.0


def redemption_fee_amount(
    lots: Iterable[HoldingLot],
    schedules: dict[str, dict[str, Any] | None],
    as_of: str,
) -> dict[str, Any]:
    """Estimated redemption fee if every lot were sold at ``as_of``."""
    as_of_date = pd.Timestamp(as_of).date()
    known_amount = 0.0
    unknown_amount = 0.0
    total_fee = 0.0
    details: list[dict[str, Any]] = []
    for lot in lots:
        schedule = schedules.get(lot.code)
        if not lot.purchase_date or not schedule:
            unknown_amount += lot.amount
            details.append({"code": lot.code, "amount": lot.amount, "fee_pct": None, "fee": None})
            continue
        purchase = pd.Timestamp(lot.purchase_date).date()
        days = (as_of_date - purchase).days
        if days < 0:
            unknown_amount += lot.amount
            details.append({"code": lot.code, "amount": lot.amount, "fee_pct": None, "fee": None})
            continue
        fee_pct = _sell_fee_at(schedule, float(days))
        fee = lot.amount * fee_pct / 100.0
        known_amount += lot.amount
        total_fee += fee
        details.append(
            {
                "code": lot.code,
                "amount": lot.amount,
                "holding_days": days,
                "fee_pct": fee_pct,
                "fee": fee,
            }
        )
    return {
        "known_amount": known_amount,
        "unknown_amount": unknown_amount,
        "fee": total_fee,
        "fee_pct_of_known": (total_fee / known_amount) if known_amount > 0 else None,
        "details": details,
    }


def target_gaps(
    current_by_bucket: dict[str, float], target_text: str | None
) -> list[dict[str, Any]]:
    """Compare current bucket weights with a user-supplied target string."""
    if not target_text:
        return []
    target: dict[str, float] = {}
    for token in re.split(r"[,，;；\s]+", target_text.strip()):
        if not token:
            continue
        if "=" in token:
            key, value = token.split("=", 1)
        elif ":" in token:
            key, value = token.split(":", 1)
        else:
            raise ValueError(f"目标配置格式应为 bucket=百分比: {token!r}")
        value = value.replace("%", "").strip()
        try:
            pct = float(value)
        except ValueError as exc:
            raise ValueError(f"目标配置百分比无法解析: {token!r}") from exc
        if pct < 0:
            raise ValueError(f"目标配置不能为负数: {token!r}")
        target[key.strip()] = target.get(key.strip(), 0.0) + pct
    total = sum(target.values())
    if total <= 0:
        raise ValueError("目标配置合计必须为正数")
    rows = []
    for key in sorted(set(current_by_bucket) | set(target)):
        current = current_by_bucket.get(key, 0.0)
        wanted = target.get(key, 0.0) / total
        rows.append(
            {
                "bucket": key,
                "current": current,
                "target": wanted,
                "gap": current - wanted,
            }
        )
    return rows

