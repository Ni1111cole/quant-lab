# -*- coding: utf-8 -*-
"""任务层：6 个时点任务的编排（07:00/08:30/10:25/11:30/15:05/15:30）。

每个任务：
1. 交易日校验（日历不可得或非交易日 → 跳过并记 skip_log，不产报告）；
2. 公式示例自检（P0 规则 3，失败即阻断输出）；
3. 取数（DataResult 链，失败按 DATA_GAP 传递，禁止静默填充）；
4. 指标计算（口径见 monitor.indicators 与 config.py 钉死参数）；
5. 报告渲染（MD + HTML 双份落盘 reports/）；
6. 状态更新（history / cache / drift / skip_log）。

尾盘指令（15:05）只输出「条件判定结果」，非下单信号；执行前必须经模块 D
风控审查（quant-risk-officer 出具 risk_verdict，REJECT 一票否决）。
"""
import json
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from . import config as C
from . import data_feed as df
from . import indicators as IND
from . import reports as RP
from . import state as ST
from .kline_verify import verify_stock

TZ = timezone(timedelta(hours=8))

TASK_DEFS = {
    "morning_brief": {"hhmm": "07:00", "cn": "早盘简报", "basis": "prev_close"},
    "stock_select": {"hhmm": "08:30", "cn": "选股", "basis": "prev_close"},
    "intraday_snapshot": {"hhmm": "10:25", "cn": "盘中快照", "basis": "intraday"},
    "midday_anchor": {"hhmm": "11:30", "cn": "午盘锚定", "basis": "intraday"},
    "closing_signal": {"hhmm": "15:05", "cn": "尾盘指令", "basis": "close"},
    "post_review": {"hhmm": "15:30", "cn": "盘后复盘", "basis": "close"},
}

TASK_CN = {k: v["cn"] for k, v in TASK_DEFS.items()}


# ================= 基础工具 =================
def _now() -> datetime:
    return datetime.now(TZ)


def _gap(indicator: str, impact: str, tried: str, suggest: str) -> str:
    return (f"DATA_GAP: [{indicator}] | 影响范围: {impact} | 已尝试: {tried} | "
            f"建议补充: {suggest}")


def _fmt_pct(x: Optional[float], digits: int = 2) -> str:
    return "DATA_GAP" if x is None else f"{x * 100:.{digits}f}%"


def _fmt_score(x: Optional[float]) -> str:
    return "DATA_GAP" if x is None else f"{x:.2f}"


def _norm_pool(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    out = df.copy()
    out["代码"] = out["代码"].astype(str).str.zfill(6)
    return out


def _pool_names(df: pd.DataFrame) -> dict:
    if df is None or len(df) == 0 or "名称" not in df.columns:
        return {}
    return {str(r["代码"]).zfill(6): str(r["名称"]) for _, r in df.iterrows()}


def _selftest() -> Optional[str]:
    """P0 规则 3：公式示例自检，失败返回错误信息（调用方必须阻断）。"""
    bad = [name for name, ok, _ in IND.verify_examples() if not ok]
    if bad:
        return ("公式示例自检失败: " + ", ".join(bad) +
                " —— 按 P0 规则 3 禁止输出报告，请核对 formulas.md / formulas-monitor.md")
    return None


def _trading_day_ctx(task_id: str, date: str) -> tuple:
    """返回 (ok, basis_date, error_msg)。非交易日/日历不可得 → (False, None, msg)。"""
    cal = df.fetch_calendar()
    if not cal.ok:
        return False, None, cal.gap()
    if date not in cal.value:
        nxt = df.next_trading_day(date, cal.value)
        return False, None, (f"{date} 非交易日（A股交易日历，源: akshare:tool_trade_date_hist_sina，"
                             f"拉取: {cal.pull_time}）；下一交易日: {nxt or '未知'}。跳过，不产报告。")
    return True, date, ""


def _basis_date(task_id: str, today: str, cal: set) -> Optional[str]:
    if TASK_DEFS[task_id]["basis"] == "prev_close":
        return df.prev_trading_day(today, cal)
    return today


# ================= 数据集获取 =================
def _fetch_pools(D: str) -> dict:
    """拉取某日涨跌停/炸板池 + legu。返回 {zt, zb, dt, legu, gaps, sources}。"""
    ds = {"date": D, "zt": None, "zb": None, "dt": None, "legu": None,
          "gaps": [], "sources": [], "pulls": {}}
    for key, fn, label, impact in (
        ("zt", df.fetch_zt_pool, "涨停", "涨停家数/梯队/晋级率分子"),
        ("zb", df.fetch_zb_pool, "炸板", "炸板率F12/方向分/温度"),
        ("dt", df.fetch_dt_pool, "跌停", "跌停家数"),
    ):
        r = fn(D)
        if r.ok:
            ds[key] = _norm_pool(r.value)
            ds["sources"].append((f"{label}池", r.source, r.pull_time))
            ds["pulls"][f"{label}池"] = (r.source, r.pull_time)
            if r.note:
                ds["gaps"].append(f"注意: {label}池为空（{D} 可能确实无{label}股）— 源: {r.source}，拉取: {r.pull_time}")
        else:
            ds[key] = None
            ds["gaps"].append(r.gap())
    r = df.fetch_legu()
    if r.ok:
        ds["legu"] = r.value
        ds["sources"].append(("市场涨跌家数(legu)", r.source, r.pull_time))
        ds["pulls"]["legu"] = (r.source, r.pull_time)
        ds["legu_as_of"] = str(r.value.get("统计日期", ""))
    else:
        ds["gaps"].append(r.gap())
    return ds


def _verify_klines(codes: list, D: str, names: dict) -> tuple:
    """逐只 K 线复核连板数（P0 规则 1）。返回 (streaks, verified_detail, gaps, src, pull)。"""
    streaks, detail, gaps = {}, {}, []
    src, pull = "", ""
    for code in codes:
        r = df.fetch_kline(code, D)
        if not r.ok:
            gaps.append(r.gap())
            continue
        src, pull = r.source, r.pull_time
        v = verify_stock(r.value, D, C.limit_pct(code, names.get(code, "")), code, names.get(code, ""))
        streaks[code] = v["streak"]
        detail[code] = v
    if not src:
        src, pull = "akshare:stock_zh_a_daily(Sina,不复权)等3通道", "全部失败"
    return streaks, detail, gaps, src, pull


def _verified_streaks_for(D: str, ds: dict) -> tuple:
    """D 日涨停股的 K 线复核连板数。优先用 15:30 任务的结转缓存（as-of 标注），否则现算。"""
    cached = ST.load_pools(D)
    if cached and cached.get("verified_streaks") is not None:
        return (cached["verified_streaks"], cached.get("verified_detail", {}),
                [], f"结转缓存({cached.get('computed_at', '?')})",
                cached.get("kline_pull", "?"), True)
    zt = ds.get("zt")
    if zt is None or len(zt) == 0:
        return {}, {}, [], "", "", False
    names = _pool_names(zt)
    streaks, detail, gaps, src, pull = _verify_klines(zt["代码"].tolist(), D, names)
    return streaks, detail, gaps, src, pull, False


def _static_list_codes(D: str) -> tuple:
    """D 日收盘静态连板名单（= D 涨停池成员，池口径成员资格）。返回 (codes, source, pull, gap)。"""
    cached = ST.load_pools(D)
    if cached and cached.get("zt_codes"):
        return cached["zt_codes"], f"结转缓存({cached.get('computed_at', '?')})", cached.get("zt_pull", "?"), ""
    r = df.fetch_zt_pool(D)
    if not r.ok:
        return [], "", "", r.gap()
    zt = _norm_pool(r.value)
    return zt["代码"].tolist(), r.source, r.pull_time, ""


# ================= 指标计算（带 DATA_GAP 传递） =================
def _compute_core(D: str, ds: dict, streaks: dict, prev_list: list,
                  intraday: bool = False) -> dict:
    """计算方向分/温度/炸板率/梯队高度。任一组件缺失 → 该指标 DATA_GAP（P1，不填充）。"""
    out = {"gaps": [], "zt_count": None, "zb_count": None, "dt_count": None,
           "zb_rate": None, "direction": None, "temperature": None,
           "max_height": None, "height_basis": "", "L": None, "P": None, "H": None, "Z": None,
           "total_promo": None}
    zt, zb, dt = ds.get("zt"), ds.get("zb"), ds.get("dt")
    out["zt_count"] = len(zt) if zt is not None else None
    out["zb_count"] = len(zb) if zb is not None else None
    out["dt_count"] = len(dt) if dt is not None else None

    # Z = F12 炸板率
    out["Z"] = IND.f12_zb_rate(out["zt_count"], out["zb_count"])
    if out["Z"] is None and (out["zt_count"] is None or out["zb_count"] is None):
        out["gaps"].append(_gap("炸板率F12", "方向分/温度", "涨停池+炸板池", "检查网络/代理后重试"))

    # L = 涨停广度
    if out["zt_count"] is not None:
        out["L"] = min(out["zt_count"] / C.DIR_LU_FULL, 1.0)

    # P = 总晋级率（分母锁定 T-1 静态名单，P0 规则 4）
    if prev_list:
        still = set(zt["代码"]) if (zt is not None and len(zt)) else set()
        numer = len(still & set(prev_list))
        out["P"] = numer / len(prev_list)
        out["total_promo"] = {"denom": len(prev_list), "numer": numer}
    else:
        out["gaps"].append(_gap("总晋级率(静态名单)", "方向分", "T-1涨停池",
                                "检查 T-1 涨停池接口；名单为空时方向分不可计算"))

    # H = 梯队高度
    if streaks:
        out["max_height"] = max(streaks.values())
        out["height_basis"] = "K线复核(P0规则1)"
    elif intraday and zt is not None and len(zt) and "连板数" in zt.columns:
        out["max_height"] = int(pd.to_numeric(zt["连板数"], errors="coerce").max())
        out["height_basis"] = "池口径·未经K线复核(15:30任务复核)"
    if out["max_height"] is not None:
        out["H"] = min(out["max_height"] / C.DIR_HEIGHT_FULL, 1.0)
    else:
        out["gaps"].append(_gap("最高连板(梯队高度)", "方向分", "K线复核/涨停池连板数字段",
                                "检查 K 线接口；盘中任务以池口径递推"))

    # F13 方向分
    if all(out[k] is not None for k in ("L", "P", "H", "Z")):
        out["direction"] = IND.f13_direction(out["L"], out["P"], out["H"], out["Z"])
    else:
        miss = [k for k in ("L", "P", "H", "Z") if out[k] is None]
        out["gaps"].append(_gap("方向分F13", "尾盘指令/风控触发", f"组件缺失: {miss}",
                                "见各组件 DATA_GAP；禁止用前值填充"))

    # F14 温度（B 来自 legu）
    legu = ds.get("legu") or {}
    up = legu.get("上涨")
    down = legu.get("下跌")
    if up is not None and down is not None and (up + down) > 0:
        B = up / (up + down)
        out["breadth"] = B
        if out["L"] is not None and out["Z"] is not None:
            out["temperature"] = IND.f14_temperature(B, out["L"], out["Z"])
        else:
            miss = [k for k in ("L", "Z") if out[k] is None]
            out["gaps"].append(_gap("市场温度F14", "午盘锚定/风控防守档", f"组件缺失: {miss}",
                                    "见各组件 DATA_GAP"))
    else:
        out["gaps"].append(_gap("市场涨跌家数(legu)", "市场温度F14/市场广度",
                                "akshare:stock_market_activity_legu×3", "检查网络后重试"))
    return out


# ================= 风控检查（模块 D 口径，条件判定用） =================
def _risk_checks(core: dict, positions: Optional[dict], quotes: Optional[dict],
                 index_data: Optional[dict], quotes_pull: str = "") -> tuple:
    """返回 (checks: list[dict], portfolio: dict, gaps: list)。

    checks 每项: {item, threshold, actual, status(触发/正常/不可判定), note}
    阈值口径来自 quant-risk-officer 基线（RISK_* 常量），参数缺失按最严默认值。
    """
    checks, gaps = [], []
    zb, d, h, temp = core.get("Z"), core.get("direction"), core.get("max_height"), core.get("temperature")

    def _add(item, threshold, actual, status, note=""):
        checks.append({"item": item, "threshold": threshold, "actual": actual,
                       "status": status, "note": note})

    if zb is not None:
        _add("炸板率禁开仓线", f"≥ {C.RISK_ZB_HIGH:.0%}", _fmt_pct(zb),
             "触发" if zb >= C.RISK_ZB_HIGH else "正常",
             "炸板率≥35% → 禁止新开仓" if zb >= C.RISK_ZB_HIGH else "")
        _add("炸板率降档线", f"≥ {C.RISK_ZB_WARN:.0%}", _fmt_pct(zb),
             "触发" if zb >= C.RISK_ZB_WARN else "正常",
             "炸板率≥25% → 开仓降档提示" if zb >= C.RISK_ZB_WARN else "")
    else:
        _add("炸板率禁开仓线", f"≥ {C.RISK_ZB_HIGH:.0%}", "DATA_GAP", "不可判定", "炸板率不可得")
    if d is not None:
        _add("方向分禁开仓线", f"≤ {C.RISK_DIR_LOW:.0f}", _fmt_score(d),
             "触发" if d <= C.RISK_DIR_LOW else "正常",
             "方向分≤-10 → 禁止新开仓" if d <= C.RISK_DIR_LOW else "")
    else:
        _add("方向分禁开仓线", f"≤ {C.RISK_DIR_LOW:.0f}", "DATA_GAP", "不可判定", "方向分不可得")
    if temp is not None:
        _add("温度防守线", f"≤ {C.RISK_TEMP_LOW:.0f}", _fmt_score(temp),
             "触发" if temp <= C.RISK_TEMP_LOW else "正常",
             "温度≤20 → 防守档" if temp <= C.RISK_TEMP_LOW else "")
    else:
        _add("温度防守线", f"≤ {C.RISK_TEMP_LOW:.0f}", "DATA_GAP", "不可判定", "温度不可得")
    if h is not None:
        _add("高标禁开仓线", f"连板 > {C.RISK_HIGH_BOARD}", str(h),
             "触发" if h > C.RISK_HIGH_BOARD else "正常",
             "连板>4 仅观察、禁止开仓" if h > C.RISK_HIGH_BOARD else "")
    else:
        _add("高标禁开仓线", f"连板 > {C.RISK_HIGH_BOARD}", "DATA_GAP", "不可判定", "梯队高度不可得")

    # 指数日内参考
    if index_data:
        for secid, q in index_data.items():
            pct = q.get("pct")
            if pct is not None and pct == pct:
                _add(f"指数日内跌幅参考({q.get('name', secid)})", "≥ 2.0% 提示", _fmt_pct(pct),
                     "提示" if pct <= -0.02 else "正常",
                     "指数日内跌幅≥2% → 降低新开仓意愿" if pct <= -0.02 else "")

    # 持仓层
    portfolio = {"nav": None, "nav_chg": None, "total_pos": None, "holdings": [], "meltdown": False}
    if positions is None:
        gaps.append(_gap("持仓文件", "持仓风险提示/尾盘指令个股层", "state/positions.json",
                         "按模板创建持仓配置"))
        return checks, portfolio, gaps
    holdings = positions.get("holdings") or []
    if not holdings:
        portfolio["note_empty"] = True
        return checks, portfolio, gaps
    if not quotes:
        gaps.append(_gap("个股报价(Sina)", "持仓盯控/止损距离", "hq.sinajs.cn×3", "检查网络后重试"))
        return checks, portfolio, gaps

    cash = float(positions.get("cash") or 0.0)
    mv, mv_prev = 0.0, 0.0
    for hd in holdings:
        code = str(hd.get("code", "")).zfill(6)
        q = quotes.get(code) or {}
        if q.get("suspended"):
            portfolio["holdings"].append({"code": code, "name": hd.get("name", ""),
                                          "status": "停牌/无报价", "stop_dist": None, "weight": None})
            continue
        last = q.get("last")
        prev = q.get("prev_close")
        if last is None or last != last:
            portfolio["holdings"].append({"code": code, "name": hd.get("name", ""),
                                          "status": "无报价", "stop_dist": None, "weight": None})
            continue
        shares = float(hd.get("shares") or 0.0)
        cost = float(hd.get("cost") or 0.0)
        sl = hd.get("stop_loss")
        mv += shares * last
        mv_prev += shares * (prev if (prev is not None and prev == prev) else last)
        stop_dist = None
        stop_status = "未设止损"
        if sl is not None and float(sl) > 0 and last > 0:
            stop_dist = (last - float(sl)) / last
            stop_status = "触发" if last <= float(sl) else "正常"
        portfolio["holdings"].append({
            "code": code, "name": hd.get("name", ""), "last": last,
            "pct": q.get("pct"), "stop_loss": sl, "stop_dist": stop_dist,
            "stop_status": stop_status, "cost": cost, "shares": shares,
            "qtime": f"{q.get('qdate', '')} {q.get('qtime', '')}",
        })
    total_assets = positions.get("total_assets")
    nav = float(total_assets) if total_assets else (cash + mv)
    nav_prev = cash + mv_prev
    portfolio["nav"] = nav
    portfolio["nav_chg"] = (nav / nav_prev - 1.0) if nav_prev > 0 else None
    portfolio["total_pos"] = (mv / nav) if nav > 0 else None
    portfolio["meltdown"] = bool(portfolio["nav_chg"] is not None and portfolio["nav_chg"] <= -0.03)
    _add("组合日内回撤熔断", "≥ 3.0%", _fmt_pct(portfolio["nav_chg"]),
         "触发" if portfolio["meltdown"] else "正常",
         "单日回撤≥3% → 当日禁止新开仓" if portfolio["meltdown"] else "")
    _add("总仓位上限", f"≤ {C.RISK_TOTAL_MAX:.0%}", _fmt_pct(portfolio["total_pos"]),
         "触发" if (portfolio["total_pos"] or 0) > C.RISK_TOTAL_MAX else "正常")
    for hd in portfolio["holdings"]:
        w = (hd.get("shares") or 0) * (hd.get("last") or 0) / nav if nav > 0 and hd.get("last") else None
        hd["weight"] = w
        if w is not None:
            _add(f"单票权重({hd['code']} {hd.get('name', '')})", f"≤ {C.RISK_SINGLE_MAX:.0%}",
                 _fmt_pct(w), "触发" if w > C.RISK_SINGLE_MAX else "正常")
        if hd.get("stop_status") == "未设止损":
            _add(f"持仓无止损({hd['code']})", "开仓必须带止损", "未设止损价", "触发",
                 "结构性硬约束：无止损持仓需补设止损价")
        elif hd.get("stop_status") == "触发":
            _add(f"个股止损({hd['code']})", "现价 ≤ 止损价",
                 f"现价{hd.get('last')} vs 止损{hd.get('stop_loss')}", "触发",
                 "个股止损条件触发(需风控审查后执行)")
    return checks, portfolio, gaps


# ================= 报告公共块 =================
def _meta_blocks(task_id: str, basis: str, basis_desc: str, sources: list, extra: list = None) -> tuple:
    meta = [
        ("任务", f"{TASK_DEFS[task_id]['cn']}（{task_id}）"),
        ("生成时间", _now().strftime("%Y-%m-%d %H:%M (GMT+8)")),
        ("数据基准", basis_desc),
        ("报告类型", "Markdown + HTML 双份（reports/ 目录）"),
    ]
    if extra:
        meta += extra
    blocks = [("h2", "口径声明")]
    blocks.append(("table", ["项", "值"], [
        ["数据区间", f"{basis}（基准日）｜盘中任务另标注截止时间"],
        ["频率", "日频（池/K线）+ 实时快照（legu/指数/报价）"],
        ["复权方式", "不复权（F1/F3 涨跌停判定口径；后复权仅用于展示）"],
        ["成本假设", "本任务不含交易执行，无成本项"],
        ["数据源", "；".join(f"{n}: {s}" for n, s, _ in sources) if sources else "见各节标注"],
        ["拉取时间", "；".join(f"{n}: {t}" for n, _, t in sources) if sources else "见各节标注"],
        ["样本数量", "全 A 涨跌停池成员 + 持仓（如有）"],
    ]))
    blocks.append(("table", ["指标", "数据源", "拉取时间(GMT+8)"],
                   [[n, s, t] for n, s, t in sources]))
    return meta, blocks


def _gap_blocks(gaps: list) -> list:
    if not gaps:
        return []
    return [("h2", "数据缺口（DATA_GAP）")] + [("gap", g) for g in gaps]


def _footer(task_id: str) -> str:
    return ("口径来源：quant-research-dispatch-hub/references/formulas.md（F1/F3/F4）｜"
            "a-share-monitor-scheduler/references/formulas-monitor.md（F12/F13/F14）｜"
            "风控基线：quant-risk-officer（baseline 见 quant-risk-officer 技能）。"
            "尾盘指令为条件判定结果，非下单信号。")


# ================= 任务 1：07:00 早盘简报（数据基准 T-1 收盘） =================
def task_morning_brief(date: Optional[str] = None, hhmm: Optional[str] = None) -> dict:
    hhmm = hhmm or TASK_DEFS["morning_brief"]["hhmm"]
    today = date or _now().strftime("%Y-%m-%d")
    err = _selftest()
    if err:
        return {"task": "morning_brief", "blocked": err, "gaps": [err], "alerts": []}
    ok, _, msg = _trading_day_ctx("morning_brief", today)
    if not ok:
        ST.append_skip_log({"task": "morning_brief", "date": today, "reason": msg,
                            "at": _now().strftime("%Y-%m-%d %H:%M:%S (GMT+8)")})
        return {"task": "morning_brief", "skipped": msg, "gaps": [], "alerts": []}
    cal = df.fetch_calendar().value
    D = df.prev_trading_day(today, cal)
    if not D:
        return {"task": "morning_brief", "blocked": "无法确定前一交易日", "gaps": ["DATA_GAP: [交易日历]"], "alerts": []}

    ds = _fetch_pools(D)
    streaks, detail, kgaps, ksrc, kpull, from_cache = _verified_streaks_for(D, ds)
    names = _pool_names(ds["zt"]) if ds["zt"] is not None else {}
    D_prev = df.prev_trading_day(D, cal)
    prev_codes, prev_src, prev_pull, prev_gap = _static_list_codes(D_prev) if D_prev else ([], "", "", "")
    if prev_gap:
        ds["gaps"].append(prev_gap)

    core = _compute_core(D, ds, streaks, prev_codes, intraday=False)
    gaps = ds["gaps"] + kgaps + core["gaps"]

    # 漂移状态（只读展示，不更新——更新只在 15:05/15:30 收盘任务）
    drift = IND.DriftMachine(ST.load_drift())
    degraded = drift.degraded_indicators()

    # 持仓
    positions, perr = ST.load_positions()
    quotes, qerr = None, ""
    if positions and (positions.get("holdings") or []):
        qr = df.fetch_quotes_sina([str(h["code"]).zfill(6) for h in positions["holdings"]])
        quotes = qr.value if qr.ok else None
        if not qr.ok:
            qerr = qr.gap()
    checks, portfolio, rgaps = _risk_checks(core, positions, quotes, None)
    gaps += ([perr] if perr else []) + ([qerr] if qerr else []) + rgaps

    # ---- 报告块 ----
    basis_desc = f"{D}（T-1 收盘，T={today}）"
    sources = ds["sources"] + ([("K线复核(连板数)", ksrc, kpull)] if ksrc else [])
    if from_cache:
        sources.append(("K线复核(连板数)", f"结转缓存 computed_at={ST.load_pools(D).get('computed_at', '?')}", "-"))
    if prev_codes:
        sources.append((f"静态连板名单({D_prev})", prev_src, prev_pull))
    if quotes is not None:
        sources.append(("个股报价(持仓)", "hq.sinajs.cn(实时)", df.now_str()))
    meta, blocks = _meta_blocks("morning_brief", D, basis_desc, sources)

    blocks.append(("h2", f"{D} 市场概览（T-1 收盘口径）"))
    blocks.append(("table",
                   ["指标", "数值", "口径"],
                   [["涨停家数", str(core["zt_count"]) if core["zt_count"] is not None else "DATA_GAP", "涨停池成员数（收盘涨停）"],
                    ["跌停家数", str(core["dt_count"]) if core["dt_count"] is not None else "DATA_GAP", "跌停池成员数"],
                    ["炸板家数", str(core["zb_count"]) if core["zb_count"] is not None else "DATA_GAP", "炸板池成员数（触板未封住，F12）"],
                    ["炸板率", _fmt_pct(core["Z"]), "F12 = 炸板/(涨停+炸板)"],
                    ["最高连板", f"{core['max_height']} 板" if core["max_height"] is not None else "DATA_GAP", core["height_basis"]],
                    ["方向分", _fmt_score(core["direction"]) + self_degrade_suffix(degraded, "方向分"), "F13 = 100×(0.40L+0.30P+0.20H−0.10Z)"],
                    ["市场温度", _fmt_score(core["temperature"]), "F14 = 100×(0.50B+0.30L+0.20(1−Z))"],
                    ["总晋级率(T-2→T-1)", _fmt_pct(core["P"]), "F4：分母=T-2 收盘静态连板名单（P0规则4）"]]))
    if core["total_promo"]:
        tp = core["total_promo"]
        blocks.append(("p", f"总晋级率明细：{D_prev} 静态名单 **{tp['denom']}** 只，{D} 仍涨停 **{tp['numer']}** 只"
                            f"（源: {prev_src}；拉取: {prev_pull}）。"))

    # 连板梯队
    ladder = IND.ladder_stats(streaks)
    blocks.append(("h2", "连板梯队（K 线逐只复核，P0 规则 1）"))
    if ladder["by_level"]:
        rows = []
        for lv in sorted(ladder["by_level"], reverse=True):
            codes = ladder["by_level"][lv]
            reps = "、".join(f"{names.get(c, c)}" for c in codes[:6]) + ("…" if len(codes) > 6 else "")
            rows.append([f"{lv} 板", str(len(codes)), reps])
        blocks.append(("table", ["连板数", "家数", "代表个股"], rows))
    else:
        blocks.append(("p", f"{D} 无涨停股或 K 线复核不可得（见 DATA_GAP）。"))

    # 持仓风险提示
    blocks.append(("h2", "持仓风险提示"))
    if perr:
        blocks.append(("gap", perr))
    elif not (positions.get("holdings") or []):
        blocks.append(("p", "当前无持仓记录（state/positions.json holdings 为空）——持仓风险提示不适用。"))
    elif portfolio["holdings"]:
        rows = []
        for hd in portfolio["holdings"]:
            rows.append([hd["code"], hd.get("name", ""),
                         f"{hd['last']:.2f}" if hd.get("last") else "-",
                         _fmt_pct(hd.get("pct")),
                         str(hd.get("stop_loss") or "未设"),
                         _fmt_pct(hd["stop_dist"]) if hd.get("stop_dist") is not None else "-",
                         hd.get("stop_status", "-"),
                         _fmt_pct(hd.get("weight")) if hd.get("weight") is not None else "-",
                         hd.get("qtime", "")])
        blocks.append(("table",
                       ["代码", "名称", "最新价", "涨跌幅", "止损价", "距止损", "止损状态", "权重", "报价时间"],
                       rows))
        blocks.append(("p", f"组合净值 {portfolio['nav']:.2f}｜日内变动 {_fmt_pct(portfolio['nav_chg'])}｜"
                            f"总仓位 {_fmt_pct(portfolio['total_pos'])}（阈值: 单票≤{C.RISK_SINGLE_MAX:.0%}、"
                            f"总仓≤{C.RISK_TOTAL_MAX:.0%}、日回撤≥3% 熔断）。"))
        trig = [c for c in checks if c["status"] == "触发"]
        if trig:
            blocks.append(("list", [f"**{c['item']}**：{c['note'] or c['actual']}" for c in trig]))

    # 今日关注
    blocks.append(("h2", "今日关注"))
    watch = []
    if core["max_height"]:
        top_codes = [c for c, s in streaks.items() if s == core["max_height"]]
        watch.append(f"最高板 {core['max_height']} 板：" + "、".join(names.get(c, c) for c in top_codes[:8]))
    hi3 = [c for c, s in streaks.items() if s >= 3]
    if hi3:
        watch.append(f"3 板以上梯队 {len(hi3)} 只：" + "、".join(f"{names.get(c, c)}({streaks[c]}板)" for c in hi3[:12]))
    if core["Z"] is not None and core["Z"] >= C.RISK_ZB_WARN:
        watch.append(f"炸板率 {_fmt_pct(core['Z'])} ≥ {C.RISK_ZB_WARN:.0%} → 开仓降档提示（风控基线）")
    watch.append("以上为观察提示，非交易指令；开仓前须经模块 D 风控审查。")
    blocks.append(("list", watch))

    blocks += _gap_blocks(gaps)
    blocks += _degrade_blocks(degraded, drift)
    blocks.append(("hr",))
    blocks.append(("p", _footer("morning_brief")))

    title = f"早盘简报 — {today}（数据基准 {D}）"
    md, hp = RP.save_dual("morning_brief", today, hhmm, title, meta, blocks, _footer("morning_brief"))
    summary = {"task": "morning_brief", "date": today, "basis": D,
               "zt": core["zt_count"], "dt": core["dt_count"], "zb_rate": core["Z"],
               "max_height": core["max_height"], "direction": core["direction"],
               "temperature": core["temperature"], "gaps": gaps, "alerts": [],
               "reports": [str(md), str(hp)]}
    ST.append_skip_log({"task": "morning_brief", "date": today, "status": "done",
                        "at": _now().strftime("%Y-%m-%d %H:%M:%S (GMT+8)")})
    return summary


# ================= 任务 2：08:30 选股（数据基准 T-1 收盘） =================
def task_stock_select(date: Optional[str] = None, hhmm: Optional[str] = None) -> dict:
    hhmm = hhmm or TASK_DEFS["stock_select"]["hhmm"]
    today = date or _now().strftime("%Y-%m-%d")
    err = _selftest()
    if err:
        return {"task": "stock_select", "blocked": err, "gaps": [err], "alerts": []}
    ok, _, msg = _trading_day_ctx("stock_select", today)
    if not ok:
        ST.append_skip_log({"task": "stock_select", "date": today, "reason": msg,
                            "at": _now().strftime("%Y-%m-%d %H:%M:%S (GMT+8)")})
        return {"task": "stock_select", "skipped": msg, "gaps": [], "alerts": []}
    cal = df.fetch_calendar().value
    D = df.prev_trading_day(today, cal)
    if not D:
        return {"task": "stock_select", "blocked": "无法确定前一交易日", "gaps": ["DATA_GAP: [交易日历]"], "alerts": []}

    ds = _fetch_pools(D)
    streaks, detail, kgaps, ksrc, kpull, from_cache = _verified_streaks_for(D, ds)
    gaps = ds["gaps"] + kgaps
    zt = ds["zt"]
    zb = ds["zb"]

    blocks_src = ds["sources"] + ([("K线复核(连板数)", ksrc, kpull)] if ksrc else [])
    meta, blocks = _meta_blocks("stock_select", D, f"{D}（T-1 收盘，为 {today} 选股提供候选）", blocks_src)

    def _col(df_, name):
        return df_[name] if (df_ is not None and len(df_) and name in df_.columns) else None

    # ---- 连板池（2~4 板，K 线复核口径） ----
    blocks.append(("h2", f"连板池（{D} 收盘，K 线复核 2~{C.CAND_MAX_BOARD} 板）"))
    if zt is not None and len(zt):
        need = ["封板资金", "首次封板时间", "所属行业"]
        missing_cols = [c for c in need if c not in zt.columns]
        for mc in missing_cols:
            gaps.append(_gap(f"涨停池字段[{mc}]", "选股筛选/展示", f"akshare:stock_zt_pool_em({D})",
                             "升级 akshare 或人工核对东财页面"))
        pool_map = {str(r["代码"]).zfill(6): r for _, r in zt.iterrows()}
        cont = [(c, s) for c, s in streaks.items() if 2 <= s <= C.CAND_MAX_BOARD]
        cont.sort(key=lambda x: (-x[1], -float(pool_map[x[0]].get("封板资金") or 0)))
        rows = []
        for c, s in cont[:C.CAND_TOP_N]:
            r = pool_map[c]
            rows.append([c, str(r.get("名称", "")), f"{s} 板",
                         f"{float(r.get('封板资金') or 0) / 1e4:.2f}",
                         str(r.get("首次封板时间", "-")),
                         str(r.get("所属行业", "-"))])
        blocks.append(("table", ["代码", "名称", "连板数(复核)", "封板资金(万)", "首次封板", "所属行业"], rows))
        blocks.append(("p", f"连板池共 {len(cont)} 只（2~{C.CAND_MAX_BOARD} 板，K 线复核口径），"
                            f"表中取前 {min(C.CAND_TOP_N, len(cont))} 只（连板数降序、封板资金降序）。"))
    else:
        blocks.append(("gap", _gap(f"涨停池({D})", "连板池选股", "akshare:stock_zt_pool_em", "检查网络/代理后重试")))

    # ---- 首板池（早封 + 封板资金门槛） ----
    blocks.append(("h2", f"首板池（{D} 收盘首板，首次封板 ≤ {C.CAND_FIRST_SEAL_CUTOFF[:2]}:{C.CAND_FIRST_SEAL_CUTOFF[2:4]} 且封板资金 ≥ {C.CAND_MIN_SEAL_FUND / 1e4:.0f} 万）"))
    if zt is not None and len(zt) and "首次封板时间" in zt.columns and "封板资金" in zt.columns:
        pool_map = {str(r["代码"]).zfill(6): r for _, r in zt.iterrows()}
        firsts = []
        for c, s in streaks.items():
            if s != 1:
                continue
            r = pool_map.get(c)
            if r is None:
                continue
            t = str(r.get("首次封板时间") or "")
            fund = float(r.get("封板资金") or 0)
            if t and t <= C.CAND_FIRST_SEAL_CUTOFF and fund >= C.CAND_MIN_SEAL_FUND:
                firsts.append((c, fund, t, r))
        firsts.sort(key=lambda x: -x[1])
        rows = [[c, str(r.get("名称", "")), f"{fund / 1e4:.2f}", t, str(r.get("所属行业", "-"))]
                for c, fund, t, r in firsts[:C.CAND_TOP_N]]
        blocks.append(("table", ["代码", "名称", "封板资金(万)", "首次封板", "所属行业"], rows))
        blocks.append(("p", f"首板池共 {len(firsts)} 只满足三重条件（K 线复核 streak=1 + 早封 + 资金门槛），"
                            f"表中取前 {min(C.CAND_TOP_N, len(firsts))} 只。"))
    else:
        blocks.append(("gap", _gap("涨停池字段[首次封板时间/封板资金]", "首板池筛选",
                                   f"akshare:stock_zt_pool_em({D})", "升级 akshare 后重试")))

    # ---- 弱转强观察块（T-1 炸板但收盘仍强） ----
    blocks.append(("h2", f"弱转强观察块（{D} 炸板 且 收盘涨幅 ≥ {C.WEAK_MIN_PCT:.0f}% 且 成交额 ≥ {C.WEAK_MIN_AMOUNT / 1e8:.0f} 亿）"))
    if zb is not None and len(zb) and "涨跌幅" in zb.columns and "成交额" in zb.columns:
        rows = []
        weak_codes = []
        for _, r in zb.iterrows():
            pct = float(r.get("涨跌幅") or 0)
            amt = float(r.get("成交额") or 0)
            if pct >= C.WEAK_MIN_PCT and amt >= C.WEAK_MIN_AMOUNT:
                c = str(r["代码"]).zfill(6)
                weak_codes.append(c)
                rows.append([c, str(r.get("名称", "")), f"{pct:.2f}%", f"{amt / 1e8:.2f}",
                             str(r.get("炸板次数", "-")), str(r.get("所属行业", "-"))])
        rows.sort(key=lambda x: -float(x[3]))
        blocks.append(("table", ["代码", "名称", "收盘涨幅", "成交额(亿)", "炸板次数", "所属行业"], rows))
        blocks.append(("p", f"弱转强观察共 {len(rows)} 只；10:25 盘中快照将对本块做「涨幅 ≥ +{C.WEAK_CONFIRM_PCT:.0f}%」确认。"))
        ST.save_snapshot(today, "watch_0830", {"weak_codes": weak_codes, "date": today,
                                               "saved_at": df.now_str()})
    else:
        blocks.append(("gap", _gap(f"炸板池({D})/字段", "弱转强观察块", "akshare:stock_zt_pool_zbgc_em",
                                   "检查网络/代理后重试")))

    # 风控联动
    blocks.append(("h2", "风控联动提示"))
    blocks.append(("list", [
        "本报告全部候选为**观察标的**，非交易指令；进入交易提案前必须经模块 D 风控审查（quant-risk-officer 出具 risk_verdict）。",
        f"连板 > {C.RISK_HIGH_BOARD} 板的标的仅观察、禁止开仓（风控基线 RISK_HIGH_BOARD）。",
        "候选池标的未通过反过拟合验证的，只能标注【待验证】，不得作为开仓依据。",
    ]))
    blocks += _gap_blocks(gaps)
    blocks.append(("hr",))
    blocks.append(("p", _footer("stock_select")))

    title = f"选股候选池 — {today}（数据基准 {D}）"
    md, hp = RP.save_dual("stock_select", today, hhmm, title, meta, blocks, _footer("stock_select"))
    return {"task": "stock_select", "date": today, "basis": D,
            "cont_pool": len(cont) if zt is not None and len(zt) else 0,
            "first_pool": len(firsts) if (zt is not None and len(zt) and "首次封板时间" in zt.columns) else 0,
            "weak_pool": len(rows) if (zb is not None and len(zb)) else 0,
            "gaps": gaps, "alerts": [], "reports": [str(md), str(hp)]}
