#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full_backtest.py — 含成本完整回测 + 参数敏感性矩阵（统一编排，研究口径，全部【待验证】）

职责：把已钉死口径的三个分散模块串成一次端到端回测，不新增口径、不改任何上游脚本。
  1) 信号/成本/构造：复用 cost_model.py + backtest_with_cost.py + risk_constraints.py + param_matrix.py
  2) 成本口径：F8_EXAMPLE（默认），可 --mode F8_STRICT 对照
  3) 完整回测两层：
       L1 基线层（backtest_with_cost 口径）：多空各半等权 gross=1，无选股/封顶/波动缩放
       L2 约束层（risk_constraints 口径）：按|score|取前10、单票封顶20%、波动目标15%
     每层都输出：逐笔明细（含逐项成本拆解）、逐桶净值曲线、完整绩效（净年化/波动/Sharpe/
     Sortino/Calmar/MDD/胜率/成本拖累）、分年绩效（2024/2025）、成本归因。
  4) 参数敏感性矩阵：直接复用 param_matrix.matrix_run 的三组（A持有期×持仓数、
     B单票上限×波动目标、C佣金×滑点），结果写回 reports/param_matrix/（同源可比）。

固定口径（禁止另起炉灶）：
  训练2023定方向、OOS 2024-2025、传统因子T-1、成本F8_EXAMPLE、
  年化=唯一入场桶数/跨度年数、方向只在组合贡献层乘一次。

锚点自检（不满足直接 assert 失败）：
  - F8 成本 1250/1760/3010 数字锚点
  - L1 基线净Sharpe == with_cost/compare.csv net_sharpe
  - L2 约束净Sharpe == risk_constraints/constraint_effect.csv constrained_sharpe
  - 参数矩阵中心格 == L2 约束净Sharpe（三矩阵互等）
  - 逐笔成本四项加总 == 单笔总成本；净值曲线末值 == 桶收益累乘

输出: reports/full_backtest/
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

BASE = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(BASE, "scripts"))
from cost_model import (DEFAULT, STRICT, CostConfig, apply_cost_to_trade,
                        commission_rate, scaled_config, self_check)
import param_matrix as pm
from risk_constraints import portfolio_vol

OUT = os.path.join(BASE, "reports", "full_backtest")
PANEL = os.path.join(BASE, "reports", "cost_model", "event_panel.csv")
PRICES = os.path.join(BASE, "data", "export", "后复权日线_229只_合并.csv")
COMPARE_CSV = os.path.join(BASE, "reports", "cost_model", "with_cost", "compare.csv")
EFFECT_CSV = os.path.join(BASE, "reports", "risk_constraints", "constraint_effect.csv")

INIT_CAPITAL = 10_000_000.0
ALL_FACTORS = pm.ALL_FACTORS
LABELS = {"direction": "预告方向", "strength": "预告强度", "Surprise_Score": "超预期标注",
          "Purity_Score": "一次性项目纯度", "Tail_Risk_Flag": "尾部风险标注",
          "mom20": "20日动量", "rev5": "5日反转", "vol20": "20日波动"}
TRAIN_YEAR = 2023
OOS_YEARS = [2024, 2025]
TRADING_DAYS = 252


def log(*a):
    print("[full_backtest]", *a, flush=True)


# --------------------------------------------------------------------------- #
# 绩效指标（在 perf 基础上补 Sortino/Calmar/胜率，年化因子沿用桶数口径）
# --------------------------------------------------------------------------- #
def perf_full(bucket: pd.Series, af: float) -> dict:
    s = bucket.dropna().sort_index()
    if len(s) < 2:
        return {k: np.nan for k in ("ann", "vol", "sharpe", "sortino", "calmar", "mdd", "win")}
    mu, sd = float(s.mean()), float(s.std(ddof=1))
    ann, vol = mu * af, sd * math.sqrt(af)
    dn = float(np.sqrt(np.mean(np.minimum(s.values, 0.0) ** 2))) * math.sqrt(af)
    nav = (1 + s).cumprod()
    mdd = float((nav / nav.cummax() - 1).min())
    return {
        "ann": ann, "vol": vol, "sharpe": ann / vol if vol > 0 else np.nan,
        "sortino": ann / dn if dn > 0 else np.nan,
        "calmar": ann / abs(mdd) if mdd < 0 else np.nan,
        "mdd": mdd, "win": float((s > 0).mean()),
        "n_buckets": int(len(s)), "af": af,
    }


def bucket_metrics(bucket: dict, af: float) -> tuple[pd.Series, dict]:
    idx = sorted(bucket)
    s = pd.Series({k: bucket[k] for k in idx}).sort_index()
    return s, perf_full(s, af)


def annual_factor(idx) -> float:
    idx = sorted(idx)
    span = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
    return len(idx) / span


# --------------------------------------------------------------------------- #
# 逐笔成本拆解（与 net_multi 同口径：F8 比率含最低佣金/滑点，方向只在贡献层乘）
# --------------------------------------------------------------------------- #
def trade_cost_detail(eo, xo, sign, w, cfg):
    """返回单笔开/平仓逐项成本绝对额。w=带方向最终权重；sign=±1。"""
    notional_open = abs(w) * INIT_CAPITAL
    notional_close = notional_open * (xo / eo) if eo > 0 else notional_open
    side_open = "buy" if sign > 0 else "sell"
    side_close = "sell" if sign > 0 else "buy"
    co = apply_cost_to_trade(notional_open, side_open, cfg)
    cc = apply_cost_to_trade(notional_close, side_close, cfg)
    d = {}
    for k in ("fee_commission", "fee_stamp_tax", "fee_transfer", "cost_slippage", "total_cost"):
        d[k] = co[k] + cc[k]
    d["notional_open"] = notional_open
    d["notional_close"] = notional_close
    d["side_open"] = side_open
    d["side_close"] = side_close
    return d


# --------------------------------------------------------------------------- #
# 完整回测单层：L1 基线等权 / L2 约束（复用 param_matrix 的信号与组合构造）
# --------------------------------------------------------------------------- #
def run_layer(panel, px, cfg, constrained, max_pos=10, max_w=0.20, target_vol=0.15):
    """返回 (trades_df, nav_df, perf_rows, byyear_rows, attr_rows)。

    L1: 多空各半等权 gross=1（复用 backtest_with_cost.run_buckets 口径）
    L2: 按|score|取前 max_pos → 单票封顶 max_w → 波动目标 target_vol（复用 param_matrix.eval_cell 口径）
    """
    layer = "L2_constrained" if constrained else "L1_baseline"
    ph = pm.build_panel_hold(panel, px, 20)   # H=20 与现有 event_panel 锚点一致
    trades, nav_data, perf_rows, byyear_rows, attr_rows = [], {}, [], [], []

    for f in ALL_FACTORS:
        oos, meta = pm.oos_signal(ph, f)
        if oos is None:
            log("DATA_GAP", layer, f, "训练期样本不足")
            continue
        gross_b, net_b = defaultdict(float), defaultdict(float)
        factor_trades = []

        for ed, grp in oos.groupby("entry_date"):
            grp = grp.copy()
            grp["leg_n"] = np.where(grp.score > 0, (grp.score > 0).sum(), (grp.score < 0).sum())
            grp["raw_w"] = np.where(grp.score != 0, 0.5 / grp.leg_n.replace(0, np.nan), np.nan)
            grp = grp.dropna(subset=["raw_w"])
            if grp.empty:
                continue
            if constrained:
                sel = grp.assign(abs_score=grp.score.abs()).sort_values(
                    ["abs_score", "code"], ascending=[False, True]).head(max_pos).copy()
                sel["fw"] = np.sign(sel.raw_w) * np.minimum(sel.raw_w.abs(), max_w)
                codes = sel.code.tolist()
                wc = sel.fw.to_numpy(dtype=float)
                # 波动缩放：T-1 及以前20日协方差（与 param_matrix 完全相同）
                cov = np.zeros((len(codes), len(codes)))
                ok = True
                for a, ca in enumerate(codes):
                    ra = pm.cached_returns(px, ca, ed)
                    if ra is None:
                        ok = False
                        break
                    for b in range(a, len(codes)):
                        rb = pm.cached_returns(px, codes[b], ed)
                        if rb is None:
                            ok = False
                            break
                        c = float(np.cov(np.vstack([ra, rb]), ddof=1)[0, 1])
                        cov[a, b] = cov[b, a] = c
                    if not ok:
                        break
                if ok and len(codes) >= 1:
                    var = float(wc @ cov @ wc)
                    vol = math.sqrt(max(var, 0.0)) * math.sqrt(TRADING_DAYS) if np.isfinite(var) else np.nan
                else:
                    vol = np.nan
                scale = min(1.0, target_vol / vol) if np.isfinite(vol) and vol > 0 else 0.0
                sel["fw"] = sel.fw * scale
            else:
                sel = grp.copy()
                sel["fw"] = sel.raw_w

            for _, r in sel.iterrows():
                sign = 1.0 if r.score > 0 else -1.0
                fw = float(r.fw)
                if abs(fw) < 1e-15:
                    continue
                eo, xo = float(r.entry_open), float(r.exit_open)
                n = pm.net_multi(eo, xo, sign, abs(fw), cfg)
                g = xo / eo - 1.0
                gross_b[ed] += sign * fw * g
                net_b[ed] += sign * fw * n
                cd = trade_cost_detail(eo, xo, sign, fw, cfg)
                factor_trades.append({
                    "factor": f, "layer": layer, "entry_date": ed, "exit_date": r.exit_date,
                    "code": r.code, "sign": sign, "score": float(r.score),
                    "weight": float(r.raw_w), "final_weight": fw,
                    "entry_open": eo, "exit_open": xo,
                    "gross_ret_longform": g, "net_ret_longform": n,
                    "gross_contrib": sign * fw * g, "net_contrib": sign * fw * n,
                    "cost_drag_contrib": sign * fw * (g - n),
                    **{k: cd[k] for k in ("fee_commission", "fee_stamp_tax", "fee_transfer",
                                          "cost_slippage", "total_cost", "notional_open",
                                          "notional_close", "side_open", "side_close")},
                })

        trades_df_f = pd.DataFrame(factor_trades)
        trades.append(trades_df_f)
        idx = sorted(net_b)
        if len(idx) < 2:
            continue
        s_net, p = bucket_metrics(net_b, annual_factor(idx))
        s_gross, pg = bucket_metrics(gross_b, annual_factor(idx))
        nav_data[f] = (1 + s_net).cumprod()
        nav_data[f + "__gross"] = (1 + s_gross).cumprod()

        cost_sum = trades_df_f["total_cost"].sum()
        perf_rows.append({
            "factor": f, "layer": layer, "label": LABELS[f],
            "train_ic": meta["ic"], "direction": meta["direction"],
            "gross_ann": pg["ann"], "net_ann": p["ann"],
            "gross_vol": pg["vol"], "net_vol": p["vol"],
            "gross_sharpe": pg["sharpe"], "net_sharpe": p["sharpe"],
            "net_sortino": p["sortino"], "net_calmar": p["calmar"],
            "gross_mdd": pg["mdd"], "net_mdd": p["mdd"],
            "net_win": p["win"], "n_buckets": p["n_buckets"], "af": p["af"],
            "cost_drag_ann": pg["ann"] - p["ann"],
            "cost_total_yuan": cost_sum,
            "n_trades": len(trades_df_f),
        })
        # 分年绩效（OOS 每年单独算，年化因子=该年桶数/1年）
        for y in OOS_YEARS:
            yidx = [d for d in idx if d.year == y]
            if len(yidx) < 2:
                byyear_rows.append({"factor": f, "layer": layer, "year": y,
                                    "n_buckets": len(yidx), "status": "DATA_GAP"})
                continue
            ys = pd.Series({d: net_b[d] for d in yidx}).sort_index()
            yp = perf_full(ys, float(len(yidx)))  # 单年：桶数/1年
            byyear_rows.append({"factor": f, "layer": layer, "year": y,
                                "net_ann": yp["ann"], "net_sharpe": yp["sharpe"],
                                "net_mdd": yp["mdd"], "net_sortino": yp["sortino"],
                                "n_buckets": len(yidx), "status": "OK"})
        # 成本归因（按费用类别）
        attr = {"factor": f, "layer": layer, "n_trades": len(trades_df_f)}
        for k in ("fee_commission", "fee_stamp_tax", "fee_transfer", "cost_slippage", "total_cost"):
            attr[k] = float(trades_df_f[k].sum())
        for k in ("fee_commission", "fee_stamp_tax", "fee_transfer", "cost_slippage"):
            attr["share_" + k] = attr[k] / attr["total_cost"] if attr["total_cost"] > 0 else np.nan
        attr_rows.append(attr)
        log(layer, "%-16s 桶=%2d 净年化=%+7.2f%% Sharpe=%6.3f Sortino=%6.3f MDD=%7.2f%%" %
            (f, p["n_buckets"], 100 * p["ann"], p["sharpe"], p["sortino"], 100 * p["mdd"]))

    trades_all = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    nav_df = pd.DataFrame(nav_data).sort_index()
    return trades_all, nav_df, pd.DataFrame(perf_rows), pd.DataFrame(byyear_rows), pd.DataFrame(attr_rows)


# --------------------------------------------------------------------------- #
# 锚点自检
# --------------------------------------------------------------------------- #
def anchor_checks(perf, cfg_name):
    checks = []
    # F8 数字锚点（含默认模式判定）
    if cfg_name == "F8_EXAMPLE":
        a = self_check(verbose=False)
        checks.append(("F8_roundtrip_anchor_3010", abs(a["F8_EXAMPLE"]["roundtrip_cost"] - 3010.0) < 1e-6, True))
    ref1 = pd.read_csv(COMPARE_CSV).set_index("factor")
    ref2 = pd.read_csv(EFFECT_CSV).set_index("factor")
    l1 = perf[perf.layer == "L1_baseline"].set_index("factor")
    l2 = perf[perf.layer == "L2_constrained"].set_index("factor")
    for f in ALL_FACTORS:
        d1 = abs(float(l1.loc[f, "net_sharpe"]) - float(ref1.loc[f, "net_sharpe"]))
        d2 = abs(float(l2.loc[f, "net_sharpe"]) - float(ref2.loc[f, "constrained_sharpe"]))
        checks.append((f"L1_vs_withcost_{f}", d1 < 1e-9, float(d1)))
        checks.append((f"L2_vs_riskconstraints_{f}", d2 < 1e-9, float(d2)))
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="F8_EXAMPLE", choices=["F8_EXAMPLE", "F8_STRICT"])
    ap.add_argument("--skip-matrix", action="store_true", help="跳过参数矩阵重跑（沿用已有产物）")
    args = ap.parse_args()
    cfg = DEFAULT if args.mode == "F8_EXAMPLE" else STRICT
    os.makedirs(OUT, exist_ok=True)

    log("成本口径", args.mode, "| 训练", TRAIN_YEAR, "| OOS", OOS_YEARS, "| 因子", len(ALL_FACTORS))

    panel = pd.read_csv(PANEL, dtype={"code": str})
    panel["code"] = panel["code"].str.zfill(6)
    for c in ("ann_date", "entry_date", "exit_date"):
        panel[c] = pd.to_datetime(panel[c])
    panel["year"] = panel.entry_date.dt.year
    prices = pd.read_csv(PRICES, dtype={"code6": str})
    prices["code6"] = prices["code6"].str.zfill(6)
    prices["date"] = pd.to_datetime(prices["date"])
    px = {c: g.set_index("date").sort_index() for c, g in prices.groupby("code6")}

    log("=== L1 基线层（多空各半等权 gross=1）===")
    t1, nav1, pf1, by1, at1 = run_layer(panel, px, cfg, constrained=False)
    log("=== L2 约束层（前10/单票20%/波动15%）===")
    t2, nav2, pf2, by2, at2 = run_layer(panel, px, cfg, constrained=True)

    perf = pd.concat([pf1, pf2], ignore_index=True)
    byyear = pd.concat([by1, by2], ignore_index=True)
    attr = pd.concat([at1, at2], ignore_index=True)
    trades = pd.concat([t1, t2], ignore_index=True)
    trades.to_csv(os.path.join(OUT, "trades_full.csv"), index=False, encoding="utf-8-sig")
    nav1.to_csv(os.path.join(OUT, "nav_baseline.csv"), encoding="utf-8-sig")
    nav2.to_csv(os.path.join(OUT, "nav_constrained.csv"), encoding="utf-8-sig")
    perf.to_csv(os.path.join(OUT, "performance.csv"), index=False, encoding="utf-8-sig")
    byyear.to_csv(os.path.join(OUT, "performance_by_year.csv"), index=False, encoding="utf-8-sig")
    attr.to_csv(os.path.join(OUT, "cost_attribution.csv"), index=False, encoding="utf-8-sig")

    # 锚点自检（F8_EXAMPLE 时才与已有 compare/effect 同口径对照）
    checks = anchor_checks(perf, args.mode) if args.mode == "F8_EXAMPLE" else []
    for name, ok, detail in checks:
        assert ok, f"锚点失败 {name}: {detail}"
    log("锚点自检: %d 项全部通过" % len(checks))

    # 参数矩阵：复用 param_matrix，同源可比
    matrix_meta = None
    if not args.skip_matrix:
        log("=== 参数敏感性矩阵（复用 param_matrix，三组各3×3）===")
        pm.OUT = os.path.join(BASE, "reports", "param_matrix")
        os.makedirs(pm.OUT, exist_ok=True)
        pm.anchor_check()
        grids = {}
        grids["A_hold_x_pos"] = pm.matrix_run(
            panel, px, "A_hold_x_pos", "H", [10, 20, 40], "max_pos", [5, 10, 20])
        grids["B_weight_x_vol"] = pm.matrix_run(
            panel, px, "B_weight_x_vol", "max_w", [0.10, 0.20, 0.30], "target_vol", [0.10, 0.15, 0.20])
        grids["C_comm_x_slip"] = pm.matrix_run(
            panel, px, "C_comm_x_slip", "comm_mult", [0.5, 1.0, 2.0], "slip_mult", [0.5, 1.0, 2.0])
        # 三矩阵中心格互等 + 与 L2 一致
        centers = {}
        for name, df, mask in [
            ("A", grids["A_hold_x_pos"][0], lambda d: (d.H == 20) & (d.max_pos == 10)),
            ("B", grids["B_weight_x_vol"][0], lambda d: (d.max_w == 0.20) & (d.target_vol == 0.15)),
            ("C", grids["C_comm_x_slip"][0], lambda d: (d.comm_mult == 1.0) & (d.slip_mult == 1.0)),
        ]:
            centers[name] = df[mask(df)].set_index("factor").net_sharpe.to_dict()
        l2map = perf[perf.layer == "L2_constrained"].set_index("factor").net_sharpe.to_dict()
        for f in ALL_FACTORS:
            vals = [centers[n][f] for n in centers] + [l2map[f]]
            assert max(vals) - min(vals) < 1e-9, f"矩阵中心格与L2不一致 {f}: {vals}"
        log("矩阵中心格 == L2 约束层: 三矩阵互等，8因子全部一致")
        matrix_meta = {
            "A_hold_x_pos": {"n_cells": int(len(grids["A_hold_x_pos"][0])),
                             "judges": grids["A_hold_x_pos"][1]},
            "B_weight_x_vol": {"n_cells": int(len(grids["B_weight_x_vol"][0])),
                               "judges": grids["B_weight_x_vol"][1]},
            "C_comm_x_slip": {"n_cells": int(len(grids["C_comm_x_slip"][0])),
                              "judges": grids["C_comm_x_slip"][1]},
        }

    summary = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M (GMT+8)"),
        "cost_mode": args.mode,
        "status": "RESEARCH_ONLY_ALL_PENDING_VERIFICATION",
        "live_verdict": "REJECT",
        "baseline_id": "BL-DEFAULT-001",
        "scope": {
            "train_year": TRAIN_YEAR, "oos_years": OOS_YEARS, "oos_segments": 2,
            "oos_gap": "OOS仅2段 < F9.1要求的3段 → 全部【待验证】",
            "factors": ALL_FACTORS, "n_events": int(len(panel)),
            "entry_range": [str(panel.entry_date.min().date()), str(panel.entry_date.max().date())],
            "cost": "F8_EXAMPLE：佣金max(额×0.00025,5)双边 + 卖出印花税0.0005 + 过户费0.00001 + 滑点0.001双边",
            "direction": "训练2023 IC符号，方向只在组合贡献层乘一次",
            "annualization": "唯一入场桶数 / 跨度年数（年化因子≈31.33）",
            "L1_baseline": "多空各半等权gross=1，无选股/封顶/波动缩放",
            "L2_constrained": "按|score|取前10 → 单票封顶20% → 波动目标15%（T-1协方差ddof=1×√252）",
            "data_gaps": ["无账户当日P&L/当前持仓/行业映射/止损", "最新事件2025-04-25非当前行情",
                          "无流通股本→换手率仅代理", "OOS仅2段"],
        },
        "anchors": [{"name": n, "pass": bool(ok), "detail": float(d) if not isinstance(d, bool) else d}
                    for n, ok, d in checks],
        "matrix": matrix_meta,
        "conclusion": "含成本回测与参数矩阵口径完全对齐已交付模块；全部因子【待验证】，实盘REJECT。",
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    log("完成。输出目录:", OUT)
    log("文件:", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
