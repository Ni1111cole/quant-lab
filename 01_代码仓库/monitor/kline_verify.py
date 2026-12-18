# -*- coding: utf-8 -*-
"""K 线逐只复核：F3 连板数与炸板判定的唯一实现（P0 规则 1/2）。

口径：
- F3 连板数(s,T) = max{k≥1: T, T-1, ..., T-k+1 每日均涨停}；T 日非涨停 → 0。
- T-1 破板（触板未封住）→ T-1 非涨停日 → T 日连板数 = 1（禁止跨断裂累积计数）。
- 停牌日（无 K 线bar）→ 连板断裂。
- 无涨跌停限制日（新股上市初期等，单日涨幅超该板阈值 0.5pct 以上）→ 连板断裂并标注 no_limit_day。
- 涨停判定（F1 应用细则）：close == round(前收×(1+L),2, 四舍五入) OR pct_chg ≥ L。
- 炸板（F12 口径）：当日最高价 ≥ 涨停价 且 收盘价 < 涨停价。
"""
from decimal import Decimal
from typing import Optional

import pandas as pd

from . import config as C


def _pct(close: float, prev_close: float) -> float:
    if prev_close <= 0:
        return 0.0
    return close / prev_close - 1.0


def is_limit_up(close: float, prev_close: float, lpct: float) -> bool:
    """F1 涨停判定：价格法优先，pct 法等价校验。"""
    if prev_close <= 0:
        return False
    lp = float(C.limit_price(prev_close, lpct))
    if abs(close - lp) <= 0.005:
        return True
    return _pct(close, prev_close) >= lpct - C.F1_PCT_EPS


def is_limit_down(close: float, prev_close: float, lpct: float) -> bool:
    """跌停判定（F1 阈值对称口径：pct_chg ≤ −L）。"""
    if prev_close <= 0:
        return False
    lp = float(C.limit_price(prev_close, -lpct))
    if abs(close - lp) <= 0.005:
        return True
    return _pct(close, prev_close) <= -lpct + C.F1_PCT_EPS


def touched_limit_up(high: float, prev_close: float, lpct: float) -> bool:
    """盘中是否触及涨停价。"""
    if prev_close <= 0:
        return False
    lp = float(C.limit_price(prev_close, lpct))
    return high >= lp - 0.005


def verify_stock(df: Optional[pd.DataFrame], end_date: str, lpct: float,
                 code: str = "", name: str = "") -> dict:
    """对单只股票复核截至 end_date（含）的连板数与当日炸板状态。

    返回 dict:
      streak        : int，end_date 日连板数（0=当日未涨停）
      zt            : bool，end_date 是否收盘涨停
      zb            : bool，end_date 是否炸板（触板未封住）
      no_limit_day  : bool，回溯中是否遇到无涨跌停限制日（断裂原因）
      suspended     : bool，回溯中是否遇到停牌断裂
      detail        : list[dict]，逐日审计明细（date/close/prev_close/pct/limit_price/flag）
      error         : str|None
    """
    out = {"code": code, "name": name, "streak": 0, "zt": False, "zb": False,
           "no_limit_day": False, "suspended": False, "detail": [], "error": None}
    if df is None or len(df) == 0:
        out["error"] = f"K线缺失({code})"
        return out
    df = df.sort_values("date").reset_index(drop=True)
    dates = df["date"].tolist()
    if end_date not in dates:
        # end_date 非交易日或数据未更新：取 end_date 之前最后一个交易日
        idx = max([i for i, d in enumerate(dates) if d <= end_date], default=None)
        if idx is None:
            out["error"] = f"K线无 {end_date} 及之前数据({code})"
            return out
    else:
        idx = dates.index(end_date)

    # 当日状态
    row = df.iloc[idx]
    prev_close = float(df.iloc[idx - 1]["close"]) if idx >= 1 else 0.0
    if prev_close > 0:
        out["zt"] = is_limit_up(float(row["close"]), prev_close, lpct)
        out["zb"] = touched_limit_up(float(row["high"]), prev_close, lpct) and float(row["close"]) < float(
            C.limit_price(prev_close, lpct)
        )

    # 逐日回溯连板
    streak = 0
    for i in range(idx, -1, -1):
        r = df.iloc[i]
        pc = float(df.iloc[i - 1]["close"]) if i >= 1 else 0.0
        if pc <= 0:
            out["suspended"] = True  # 无前收（上市首日或数据断档）→ 断裂
            out["detail"].append({"date": r["date"], "close": float(r["close"]), "prev_close": None,
                                  "pct": None, "limit_price": None, "flag": "break:no_prev_close"})
            break
        p = _pct(float(r["close"]), pc)
        lp = float(C.limit_price(pc, lpct))
        if p > lpct + 0.005:
            # 单日涨幅超出该板阈值：无涨跌停限制日（如新股上市初期）→ 断裂
            out["no_limit_day"] = True
            out["detail"].append({"date": r["date"], "close": float(r["close"]), "prev_close": pc,
                                  "pct": round(p, 6), "limit_price": lp, "flag": "break:no_limit_day"})
            break
        if is_limit_up(float(r["close"]), pc, lpct):
            streak += 1
            out["detail"].append({"date": r["date"], "close": float(r["close"]), "prev_close": pc,
                                  "pct": round(p, 6), "limit_price": lp, "flag": "limit_up"})
        else:
            out["detail"].append({"date": r["date"], "close": float(r["close"]), "prev_close": pc,
                                  "pct": round(p, 6), "limit_price": lp, "flag": "break:not_limit_up"})
            break
    out["streak"] = streak
    return out


def verify_batch(codes: list, names: Optional[dict], klines: dict, end_date: str,
                 lpct_fn) -> dict:
    """批量复核。klines: {code: DataFrame}；lpct_fn(code, name) -> float。

    返回 {code: verify_stock 结果}。kline 缺失的股票记 error，不计入梯队。
    """
    names = names or {}
    out = {}
    for code in codes:
        name = names.get(code, "")
        out[code] = verify_stock(klines.get(code), end_date, lpct_fn(code, name), code, name)
    return out


def spot_limit_flags(spot_row: pd.Series, lpct: float) -> dict:
    """用全市场快照行计算当日涨停/炸板/跌停标志（方法B，独立口径）。

    spot_row 需含: 最新价/涨跌幅/最高/昨收。
    """
    close = float(spot_row.get("最新价", float("nan")))
    high = float(spot_row.get("最高", float("nan")))
    prev_close = float(spot_row.get("昨收", float("nan")))
    if pd.isna(close) or pd.isna(prev_close) or prev_close <= 0:
        return {"zt": False, "zb": False, "dt": False}
    lp_up = float(C.limit_price(prev_close, lpct))
    pct = close / prev_close - 1.0
    zt = abs(close - lp_up) <= 0.005 or pct >= lpct - C.F1_PCT_EPS
    zb = (not pd.isna(high)) and high >= lp_up - 0.005 and close < lp_up - 0.005
    dt = is_limit_down(close, prev_close, lpct)
    return {"zt": zt, "zb": zb, "dt": dt}


def spot_limit_flags_batch(spot_df: pd.DataFrame) -> pd.DataFrame:
    """全市场快照批量打标（板块阈值逐行判定）。返回带 zt/zb/dt/lpct/board 列的 DataFrame。"""
    if spot_df is None or len(spot_df) == 0:
        return pd.DataFrame()
    rows = []
    for _, r in spot_df.iterrows():
        code = str(r["代码"]).zfill(6)
        lpct = C.limit_pct(code, r.get("名称", ""))
        flags = spot_limit_flags(r, lpct)
        flags.update({"代码": code, "名称": r.get("名称", ""), "lpct": lpct,
                      "board": C.board_label(code, r.get("名称", "")),
                      "最新价": r.get("最新价"), "涨跌幅": r.get("涨跌幅"),
                      "最高": r.get("最高"), "昨收": r.get("昨收"), "成交额": r.get("成交额")})
        rows.append(flags)
    return pd.DataFrame(rows)
