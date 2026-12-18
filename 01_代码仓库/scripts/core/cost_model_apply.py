#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 F8 成本模型接到「业绩预告五文本因子 + 后复权三传统因子」两份合并 CSV 上。

复用项目既有事件口径（threeway_fusion.py / backtest_factors.py，不自行发明）:
  - 事件聚合: (code6, ann_date) 分组，归母/扣非背离取扣非（扣除/扣非 关键字识别）
  - 入场: 公告日之后第一个交易日开盘买入；出场: 第 20 个交易日后开盘卖出（HOLD=20）
  - 因子值: 直接读用户文件里已标注/已计算的列，不重新标注、不重新计算
      * 文本 5: direction / strength / Surprise_Score / Purity_Score / Tail_Risk_Flag
      * 传统 3: mom20 / rev5 / vol20（在日线文件里，按入场日前一交易日 T-1 对齐，T 日开盘可用）
  - 评分: 类别因子按符号映射(+1/-1/0)，数值因子用均值归一化；方向由全样本 IC 符号定
    （注意: 方向用全样本 IC 属样本内信息，仅用于成本模型净/毛对照演示，不作因子有效性结论）
  - 权重: 按入场日分桶，多空各半(score>0 做多 / <0 做空)，等权 gross=1

成本: 每笔买入按 F8_EXAMPLE(默认)计费，卖出按对应费率；空头开仓按卖出侧近似(项目既定)。
输出: reports/cost_model/ 下的 factor_cost.csv / cost_attribution.json / summary.json

纪律: 事实与【判断】分离；不宣称因子有效；因子方向污染与 OOS 不足显式列为 DATA_GAP/局限。
"""
from __future__ import annotations
from pathlib import Path
import os
import sys
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd

BASE = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(BASE, "scripts"))
from cost_model import (CostConfig, DEFAULT, STRICT, commission_rate,
                        apply_cost_to_trade, daily_turnover, cost_attribution,
                        scaled_config, self_check)

DATA_DIR = os.path.join(BASE, "data", "export")
FCAST = os.path.join(DATA_DIR, "业绩预告_2022-2024_合并.csv")
PRICE = os.path.join(DATA_DIR, "后复权日线_229只_合并.csv")
OUT = os.path.join(BASE, "reports", "cost_model")
os.makedirs(OUT, exist_ok=True)

HOLD = 20
MIN_HIST = 21
INIT_CAPITAL = 10_000_000.0
TRADING_DAYS = 252

TEXT_FACTORS = ["direction", "strength", "Surprise_Score", "Purity_Score", "Tail_Risk_Flag"]
TECH_FACTORS = ["mom20", "rev5", "vol20"]
ALL_FACTORS = TEXT_FACTORS + TECH_FACTORS

LABELS = {
    "direction": "预告方向文本", "strength": "预告强度文本",
    "Surprise_Score": "超预期标注", "Purity_Score": "一次性项目纯度标注",
    "Tail_Risk_Flag": "尾部风险标注", "mom20": "20日动量",
    "rev5": "5日反转", "vol20": "20日波动",
}


def log(*a):
    print("[cost_apply]", *a, flush=True)


# --------------------------------------------------------------------------- #
# 1) 载入行情，构建日历
# --------------------------------------------------------------------------- #
def load_prices():
    d = pd.read_csv(PRICE, encoding="utf-8-sig", dtype={"code6": str})
    d["code6"] = d["code6"].str.zfill(6)
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values(["code6", "date"])
    px = {c: g.set_index("date") for c, g in d.groupby("code6")}
    cal = sorted(set().union(*[set(g.index) for g in px.values()]))
    idx = {dt: i for i, dt in enumerate(cal)}
    log("行情: %d 只, %d 交易日 (%s~%s)" %
        (len(px), len(cal), cal[0].date(), cal[-1].date()))
    return px, cal, idx


# --------------------------------------------------------------------------- #
# 2) 构建事件面板（因子读现成列）
# --------------------------------------------------------------------------- #
def cat_to_num(s):
    """类别因子 -> 数值方向: positive/strong=+1, negative=-1, neutral/weak/medium=0。"""
    m = {"positive": 1.0, "negative": -1.0, "neutral": 0.0,
         "strong": 1.0, "medium": 0.0, "weak": -1.0}
    return s.astype(str).str.strip().str.lower().map(m)


def build_panel(px, cal):
    d = pd.read_csv(FCAST, encoding="utf-8-sig", dtype={"股票代码": str})
    d["code6"] = d["股票代码"].str.zfill(6)
    d["ann"] = pd.to_datetime(d["公告日期"], errors="coerce")
    d = d.dropna(subset=["ann"])
    d["is_deduct"] = d["预测指标"].astype(str).str.contains("扣除|扣非")

    px_codes = set(px)
    rows = []
    gap = defaultdict(int)
    # 事件聚合: (code6, ann_date)
    for (code, adate_s), g in d.groupby(["code6", d["ann"].dt.strftime("%Y-%m-%d")]):
        if code not in px_codes:
            gap["预告股票无行情"] += 1
            continue
        adate = pd.Timestamp(adate_s)
        pm = px[code]
        dates = list(pm.index)
        future = [i for i, x in enumerate(dates) if x > adate]
        if not future:
            gap["无入场日"] += 1
            continue
        ei = future[0]
        if ei < MIN_HIST or ei + HOLD >= len(dates):
            gap["历史或前瞻不足"] += 1
            continue

        # 扣非优先: 若有扣非行取第一行，否则取第一行
        sub = g[g.is_deduct] if g.is_deduct.any() else g
        r = sub.iloc[0]

        row = {"code": code, "ann_date": adate.strftime("%Y-%m-%d"),
               "entry_date": dates[ei], "exit_date": dates[ei + HOLD]}

        # 文本 5 因子（取扣非行的现成标注）
        for f in ["direction", "strength"]:
            v = cat_to_num(pd.Series([r.get(f)]))
            row[f] = float(v.iloc[0]) if np.isfinite(v.iloc[0]) else np.nan
        for f in ["Surprise_Score", "Purity_Score", "Tail_Risk_Flag"]:
            row[f] = float(r.get(f, np.nan))

        # 传统 3 因子: 必须用 T-1 收盘及以前数据，供 T 日开盘成交使用（F10）
        # 旧版误读 iloc[ei]（T 日收盘），会造成未来函数；2026-12-09 修正为 iloc[ei-1]。
        for f in TECH_FACTORS:
            row[f] = float(pm[f].iloc[ei - 1]) if f in pm.columns and np.isfinite(pm[f].iloc[ei - 1]) else np.nan

        # 前瞻收益: 开盘入 -> T+20 开盘出
        eo = float(pm["open"].iloc[ei])
        xo = float(pm["open"].iloc[ei + HOLD])
        row["fwd_ret"] = xo / eo - 1.0 if eo > 0 else np.nan
        row["entry_open"] = eo
        row["exit_open"] = xo
        rows.append(row)

    panel = pd.DataFrame(rows).dropna(subset=["fwd_ret"])
    log("事件面板: %d 行; 入场日 %d 个; 年份分布 %s" %
        (len(panel), panel.entry_date.nunique(),
         pd.to_datetime(panel.ann_date).dt.year.value_counts().sort_index().to_dict()))
    log("DATA_GAP(跳过事件): %s" % dict(gap))
    return panel, dict(gap)


# --------------------------------------------------------------------------- #
# 3) 单因子毛/净对照（复用 backtest_factors 的权重与成本机制）
# --------------------------------------------------------------------------- #
def factor_scores(panel, f):
    """因子 -> 标准化 score(带方向)。方向由全样本 IC 符号定（样本内，仅作成本演示）。"""
    v = panel[[f, "fwd_ret"]].dropna()
    if len(v) < 10:
        return None
    ic = float(np.corrcoef(v[f].values, v["fwd_ret"].values)[0, 1]) if v[f].std() > 0 else np.nan
    direction = 1.0 if (not np.isfinite(ic) or ic >= 0) else -1.0
    mu = float(panel[f].mean())
    sd = float(panel[f].std(ddof=0)) + 1e-12
    s = direction * (panel[f] - mu) / sd
    return s, ic, direction


def event_period_return(eo, xo, open_rate, close_rate, sign):
    """单笔 open-to-open 毛/净收益（多头形式，供 sign 乘算方向）。

    滑点方向按头寸方向区分: 买入价上移(多付)、卖出价下移(少收)。
      - 多头(sign>0): 开仓买入 eo*(1+open_rate), 平仓卖出 xo*(1-close_rate)
      - 空头(sign<0): 开仓卖出 eo*(1-open_rate), 平仓买入 xo*(1+close_rate)
    注意 open_rate/close_rate 已含滑点+费税，勿重复加减。
    """
    gross = xo / eo - 1.0  # 多头形式（下跌为负）
    if sign > 0:
        net_ls = xo * (1 - close_rate) / (eo * (1 + open_rate)) - 1.0
    else:
        # 空头也统一为「多头形式」（组合贡献再乘 sign），否则符号反了
        net_ls = xo * (1 + close_rate) / (eo * (1 - open_rate)) - 1.0
    return gross, net_ls


def run_factor(panel, f, cfg):
    sc = factor_scores(panel, f)
    if sc is None:
        return None
    s, ic, direction = sc
    tmp = panel.copy()
    tmp["score"] = s
    tmp = tmp[tmp.score.notna()]

    trades = []
    daily_pnl_g = defaultdict(float)
    daily_pnl_n = defaultdict(float)

    for ed, grp in tmp.groupby("entry_date"):
        pos = grp[grp.score > 0]
        neg = grp[grp.score < 0]
        n_bucket = max(1, grp.entry_date.nunique())  # =1 per group
        # 按入场日分桶: 该入场日事件为一组，多空各 0.5（gross=1）
        for sub, sign in ((pos, 1.0), (neg, -1.0)):
            if len(sub) == 0:
                continue
            w = 0.5 / len(sub)  # 每腿 0.5，多空合计 gross=1
            for _, r in sub.iterrows():
                notional = abs(w) * INIT_CAPITAL
                bs = "buy" if sign > 0 else "sell"   # 空头开仓按卖出侧近似
                br = commission_rate(notional, bs, cfg)
                sr = commission_rate(notional, "sell" if sign > 0 else "buy", cfg)
                gross, net = event_period_return(r.entry_open, r.exit_open, br, sr, sign)
                # 组合贡献: 权重×方向×收益（多头 sign=+1 原样；空头 sign=-1 反向）
                contrib_g = sign * w * gross
                contrib_n = sign * w * net
                daily_pnl_g[r.entry_date] += contrib_g
                daily_pnl_n[r.entry_date] += contrib_n
                trades.append({
                    "factor": f, "code": r.code, "entry_date": r.entry_date,
                    "exit_date": r.exit_date, "sign": sign, "weight": w,
                    "entry_open": r.entry_open, "exit_open": r.exit_open,
                    "gross_ret": gross, "net_ret": net,
                    "cost_rate": br + sr,
                    "contrib_gross": contrib_g, "contrib_net": contrib_n,
                })

    trades = pd.DataFrame(trades)
    # 以每个入场日为观测点，序列 -> 年化指标（按 252 日换算：假设每 event 桶独立持有期）
    g_series = pd.Series(daily_pnl_g).sort_index()
    n_series = pd.Series(daily_pnl_n).sort_index()
    if len(g_series) < 2:
        return None

    def ann_stats(s):
        mu = float(s.mean())
        sd = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        # 每个桶=一次持有事件，按事件频率年化（事件数/年 ~ 用 span 年数估）
        span_days = (s.index.max() - s.index.min()).days
        years = max(span_days / 365.25, 1e-9)
        n_per_year = len(s) / years
        ann = mu * n_per_year
        vol = sd * math.sqrt(n_per_year)
        sharpe = ann / vol if vol > 0 else np.nan
        nav = (1 + s).cumprod()
        mdd = float((nav / nav.cummax() - 1).min()) if len(nav) else np.nan
        return {"ann_return": ann, "ann_vol": vol, "sharpe": sharpe, "max_drawdown": mdd}

    sg, sn = ann_stats(g_series), ann_stats(n_series)
    drag = sg["ann_return"] - sn["ann_return"]
    cost_total = float((trades.weight * INIT_CAPITAL * trades.cost_rate).sum())

    return {
        "factor": f, "label": LABELS[f], "n_events": int(len(tmp)),
        "n_trades": int(len(trades)), "ic_sign": ic, "direction": direction,
        "gross": sg, "net": sn, "cost_drag": drag,
        "cost_total": cost_total,
        "avg_cost_rate": float(trades.cost_rate.mean()) if len(trades) else 0.0,
        "trades": trades,
    }


def run_sensitivity(panel, f, cfg):
    """佣金×{0.5,1,2} × 滑点×{0.5,1,2} 的 cost_drag 矩阵。"""
    mat = {}
    for cm in (0.5, 1.0, 2.0):
        for sm in (0.5, 1.0, 2.0):
            c = scaled_config(cfg, comm_mult=cm, slip_mult=sm)
            r = run_factor(panel, f, c)
            mat[(cm, sm)] = r["cost_drag"] if r else np.nan
    return mat


def main():
    self_check(verbose=True)
    px, cal, idx = load_prices()
    panel, gaps = build_panel(px, cal)
    panel.to_csv(os.path.join(OUT, "event_panel.csv"), index=False, encoding="utf-8-sig")

    results = []
    all_trades = []
    for f in ALL_FACTORS:
        r = run_factor(panel, f, DEFAULT)
        if r is None:
            log("DATA_GAP: %s 样本不足，跳过" % f)
            continue
        results.append(r)
        all_trades.append(r["trades"])
        log("%-16s 事件=%4d 毛年化=%7.2f%% 净年化=%7.2f%% drag=%6.2fpp Sharpe(毛/净)=%.2f/%.2f" %
            (f, r["n_events"], r["gross"]["ann_return"] * 100,
             r["net"]["ann_return"] * 100, r["cost_drag"] * 100,
             r["gross"]["sharpe"], r["net"]["sharpe"]))

    # 成本归因（汇总所有因子的逐笔流水，按 F8 明细重算）
    if all_trades:
        tr = pd.concat(all_trades, ignore_index=True)
        details = []
        for _, t in tr.iterrows():
            # 开仓: 多头买入 / 空头卖出（空头开仓按卖出侧近似，项目既定）
            open_side = "buy" if t.sign > 0 else "sell"
            close_side = "sell" if t.sign > 0 else "buy"
            # 名义金额按各自价格计（平仓用出场价）
            open_notional = t.weight * INIT_CAPITAL
            close_notional = t.weight * INIT_CAPITAL * (t.exit_open / t.entry_open)
            for label, side, notion, dt in (
                ("open", open_side, open_notional, t.entry_date),
                ("close", close_side, close_notional, t.exit_date),
            ):
                d = apply_cost_to_trade(notion, side, DEFAULT)
                details.append({
                    "factor": t.factor, "code": t.code, "leg": label,
                    "date": dt, "side": side, "notional": notion,
                    "fee_commission": d["fee_commission"], "fee_stamp_tax": d["fee_stamp_tax"],
                    "fee_transfer": d["fee_transfer"], "cost_slippage": d["cost_slippage"],
                    "total_cost": d["total_cost"],
                })
        det = pd.DataFrame(details)
        attr = cost_attribution(det)
        det.to_csv(os.path.join(OUT, "cost_detail.csv"), index=False, encoding="utf-8-sig")
        tr.drop(columns=["trades"], errors="ignore").to_csv(
            os.path.join(OUT, "trades_by_factor.csv"), index=False, encoding="utf-8-sig")
    else:
        attr = {}

    # 敏感性（对每个因子）
    sens = {}
    for f in ALL_FACTORS:
        sens[f] = run_sensitivity(panel, f, DEFAULT)

    # 汇总 JSON
    summary = {
        "config": "F8_EXAMPLE(默认); 买入侧不计过户费, 往返3.01‰",
        "n_events": int(len(panel)),
        "n_stocks": int(panel.code.nunique()),
        "event_span": [str(panel.entry_date.min()), str(panel.entry_date.max())],
        "gaps": gaps,
        "factors": [{k: v for k, v in r.items() if k != "trades"} for r in results],
        "cost_attribution": attr,
        "sensitivity": {f: {"%s_x%s" % (cm, sm): v for (cm, sm), v in m.items()}
                        for f, m in sens.items()},
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    log("完成。输出: reports/cost_model/{event_panel,trades_by_factor,cost_detail}.csv + summary.json")


if __name__ == "__main__":
    main()
