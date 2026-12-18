#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""加成本前后绩效对比：walk-forward（训练期定方向）+ 毛/净两遍。

与 cost_model_apply.py 的区别：
  - cost_model_apply.py：全样本 IC 定方向 → 样本内演示，标【待验证】
  - 本脚本：训练期(2023)定方向 + OOS(2024/2025)评估 → 无方向污染，可谈样本外

输入: reports/cost_model/event_panel.csv（由 cost_model_apply.py 生成，口径一致）
因子: 5 文本 + 3 传统（值已在文件里标注/计算好，不重新算）
切分: 2023 训练定方向/阈值；2024=OOS1、2025=OOS2（2 段，不足 F9.1 的 3 段 → DATA_GAP）
成本: F8_EXAMPLE（默认）；可用 --mode F8_STRICT 切严格双边
输出: reports/cost_model/with_cost/ 下 compare.csv / compare.json

符号纪律（上轮教训）：净收益统一用「多头形式」，方向只在组合贡献层乘一次。
"""
from __future__ import annotations
from pathlib import Path
import os
import sys
import json
import math
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

BASE = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(BASE, "scripts"))
from cost_model import CostConfig, DEFAULT, STRICT, commission_rate, self_check

PANEL = os.path.join(BASE, "reports", "cost_model", "event_panel.csv")
OUT = os.path.join(BASE, "reports", "cost_model", "with_cost")
os.makedirs(OUT, exist_ok=True)

INIT_CAPITAL = 10_000_000.0
TEXT_FACTORS = ["direction", "strength", "Surprise_Score", "Purity_Score", "Tail_Risk_Flag"]
TECH_FACTORS = ["mom20", "rev5", "vol20"]
ALL_FACTORS = TEXT_FACTORS + TECH_FACTORS
LABELS = {"direction": "预告方向", "strength": "预告强度", "Surprise_Score": "超预期标注",
          "Purity_Score": "一次性项目纯度", "Tail_Risk_Flag": "尾部风险标注",
          "mom20": "20日动量", "rev5": "5日反转", "vol20": "20日波动"}
TRAIN_YEAR = 2023
OOS_YEARS = [2024, 2025]


def log(*a):
    print("[with_cost]", *a, flush=True)


def load_panel():
    d = pd.read_csv(PANEL)
    d["entry_date"] = pd.to_datetime(d["entry_date"])
    d["exit_date"] = pd.to_datetime(d["exit_date"])
    d["year"] = d.entry_date.dt.year
    return d


def annual_factor(dates):
    """入场桶/年 = 桶数 / 跨度年数。"""
    span = (dates.max() - dates.min()).days / 365.25
    return len(dates) / max(span, 1e-9), span


def event_returns(eo, xo, open_rate, close_rate, sign):
    """多头形式毛/净收益。净收益与毛收益同口径，方向只在贡献层乘。"""
    gross = xo / eo - 1.0
    if sign > 0:   # 多头: 开仓买入价上移, 平仓卖出价下移
        net = xo * (1 - close_rate) / (eo * (1 + open_rate)) - 1.0
    else:          # 空头: 开仓卖出价下移, 平仓买入价上移, 仍多头形式
        net = xo * (1 + close_rate) / (eo * (1 - open_rate)) - 1.0
    return gross, net


def build_oos_signal(train, oos, factor):
    """训练期 IC 定方向 + 训练期均值/std 标准化；返回带 score 的 OOS。"""
    t = train[[factor, "fwd_ret"]].dropna()
    if len(t) < 10 or t[factor].std() <= 0:
        return None, None
    ic = float(np.corrcoef(t[factor].values, t.fwd_ret.values)[0, 1])
    direction = 1.0 if (not np.isfinite(ic) or ic >= 0) else -1.0
    mu, sd = float(t[factor].mean()), float(t[factor].std(ddof=0)) + 1e-12
    d = oos.copy()
    d["score"] = direction * (d[factor] - mu) / sd
    return d[["code", "entry_date", "exit_date", "entry_open", "exit_open", "score"]], {
        "train_ic": ic, "direction": direction, "train_n": int(len(t))}


def run_buckets(sig, cfg, apply_cost):
    """按入场日分桶，多空各半等权 gross=1，返回每桶毛/净贡献 + 逐笔明细。"""
    gross_b, net_b = defaultdict(float), defaultdict(float)
    trades = []
    for ed, grp in sig.groupby("entry_date"):
        pos, neg = grp[grp.score > 0], grp[grp.score < 0]
        for sub, sign in ((pos, 1.0), (neg, -1.0)):
            if len(sub) == 0:
                continue
            w = 0.5 / len(sub)
            for _, r in sub.iterrows():
                notional = w * INIT_CAPITAL
                if apply_cost:
                    if sign > 0:
                        op = commission_rate(notional, "buy", cfg)
                        cl = commission_rate(notional * (r.exit_open / r.entry_open), "sell", cfg)
                    else:
                        op = commission_rate(notional, "sell", cfg)
                        cl = commission_rate(notional * (r.exit_open / r.entry_open), "buy", cfg)
                else:
                    op = cl = 0.0
                g, n = event_returns(r.entry_open, r.exit_open, op, cl, int(sign))
                gross_b[ed] += sign * w * g
                net_b[ed] += sign * w * n
                trades.append({"entry_date": ed, "code": r.code, "sign": sign,
                               "weight": w, "gross": sign * w * g, "net": sign * w * n})
    return (pd.Series(gross_b).sort_index(), pd.Series(net_b).sort_index(),
            pd.DataFrame(trades))


def perf(bucket_s, af):
    if len(bucket_s) < 2:
        return {k: None for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown",
                                  "win_rate", "n_buckets", "cost_drag")}
    mu, sd = float(bucket_s.mean()), float(bucket_s.std(ddof=1))
    ann = mu * af
    vol = sd * math.sqrt(af)
    nav = (1 + bucket_s).cumprod()
    mdd = float((nav / nav.cummax() - 1).min())
    return {"ann_return": ann, "ann_vol": vol, "sharpe": ann / vol if vol > 0 else None,
            "max_drawdown": mdd, "win_rate": float((bucket_s > 0).mean()),
            "n_buckets": int(len(bucket_s)), "cost_drag": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="F8_EXAMPLE", choices=["F8_EXAMPLE", "F8_STRICT"])
    args = ap.parse_args()
    cfg = DEFAULT if args.mode == "F8_EXAMPLE" else STRICT

    self_check(verbose=True)
    d = load_panel()
    train = d[d.year == TRAIN_YEAR]
    log("训练期 %d: %d 事件 | OOS %s: %s" %
        (TRAIN_YEAR, len(train), OOS_YEARS,
         {int(y): int((d.year == y).sum()) for y in OOS_YEARS}))

    rows = []
    detail_frames = []
    for f in ALL_FACTORS:
        sig, meta = build_oos_signal(train, d[d.year.isin(OOS_YEARS)], f)
        if sig is None:
            log("DATA_GAP: %s 训练期样本不足，跳过" % f)
            continue
        # 年化因子用唯一入场桶数（不是事件数），否则 af 虚高 10 倍
        af, span = annual_factor(sig.entry_date.drop_duplicates())
        gb, _, _ = run_buckets(sig, cfg, apply_cost=False)   # 毛桶
        _, nb2, tr2 = run_buckets(sig, cfg, apply_cost=True)  # 净桶
        # 毛口径两遍应完全一致（成本开关只影响净）
        gb2, _, _ = run_buckets(sig, cfg, apply_cost=True)
        assert np.allclose(gb.values, gb2.values), "毛口径不应受 apply_cost 影响"
        pg, pn = perf(gb, af), perf(nb2, af)
        pn["cost_drag"] = pg["ann_return"] - pn["ann_return"]
        detail_frames.append(tr2.assign(factor=f))
        rows.append({
            "factor": f, "label": LABELS[f], "train_ic": meta["train_ic"],
            "direction": meta["direction"], "train_n": meta["train_n"],
            "oos_events": len(sig), "oos_buckets": len(gb), "af": af,
            "gross_ann": pg["ann_return"], "net_ann": pn["ann_return"],
            "gross_vol": pg["ann_vol"], "net_vol": pn["ann_vol"],
            "gross_sharpe": pg["sharpe"], "net_sharpe": pn["sharpe"],
            "gross_mdd": pg["max_drawdown"], "net_mdd": pn["max_drawdown"],
            "gross_win": pg["win_rate"], "net_win": pn["win_rate"],
            "cost_drag": pn["cost_drag"],
        })
        log("%-16s OOS事件=%3d 毛年化=%+7.2f%% 净年化=%+7.2f%% drag=%5.2fpp Sharpe %.2f→%.2f" %
            (f, len(sig), 100 * pg["ann_return"], 100 * pn["ann_return"],
             100 * pn["cost_drag"], pg["sharpe"], pn["sharpe"]))

    cmp = pd.DataFrame(rows)
    cmp.to_csv(os.path.join(OUT, "compare.csv"), index=False, encoding="utf-8-sig")
    pd.concat(detail_frames, ignore_index=True).to_csv(
        os.path.join(OUT, "trades_oos.csv"), index=False, encoding="utf-8-sig")

    report = {
        "mode": args.mode,
        "train_year": TRAIN_YEAR, "oos_years": OOS_YEARS,
        "direction_source": "训练期(2023) IC 符号，无未来函数",
        "annualization": "入场桶/年（OOS 桶数 / 跨度年数）",
        "oos_segments": 2,
        "oos_gap": "OOS 仅 2 段，不足 F9.1 要求的 3 段 → 【待验证】，不得称有效",
        "factors": rows,
    }
    with open(os.path.join(OUT, "compare.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    log("完成。输出: reports/cost_model/with_cost/{compare.csv,compare.json,trades_oos.csv}")


if __name__ == "__main__":
    main()
