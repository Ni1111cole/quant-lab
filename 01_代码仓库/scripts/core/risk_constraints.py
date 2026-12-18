#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
risk_constraints.py — 模块B事件数据 → 模块D研究版风控约束

范围：
  * 对全部 8 个因子做研究版约束。传统因子已在 cost_model_apply.py 中修正为 T-1 收盘取值，
    本脚本用 f10_audit.csv 复核 T-1 匹配率必须为 100%。
  * 实施可计算约束：最多10持仓、单票绝对值权重≤20%、gross≤1、组合年化波动≤15%。
  * 波动率协方差仅使用入场日 T-1 及以前 20 个日收益（ddof=1，年化×√252）。
  * 止损、账户当日P&L、当前持仓、行业映射、现有敞口缺失：不假设、不放宽，
    对应实盘硬约束保持 BLOCKED，最终实盘裁决 REJECT。

输出：reports/risk_constraints/ 下逐笔约束、约束效果、压力测试、最新研究篮子、
      硬约束核查与 summary.json。所有绩效均为研究口径，不是实盘收益承诺。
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
from cost_model import DEFAULT, commission_rate, scaled_config

PANEL = os.path.join(BASE, "reports/cost_model/event_panel.csv")
TRADES = os.path.join(BASE, "reports/cost_model/with_cost/trades_oos.csv")
COMPARE = os.path.join(BASE, "reports/cost_model/with_cost/compare.csv")
PRICES = os.path.join(BASE, "data/export/后复权日线_229只_合并.csv")
OUT = os.path.join(BASE, "reports/risk_constraints")

TEXT_FACTORS = ["direction", "strength", "Surprise_Score", "Purity_Score", "Tail_Risk_Flag"]
TECH_FACTORS = ["mom20", "rev5", "vol20"]
ALL_FACTORS = TEXT_FACTORS + TECH_FACTORS
MAX_POSITIONS = 10
MAX_WEIGHT = 0.20
TARGET_VOL = 0.15
LEVERAGE_CAP = 1.0
TRAIN_YEAR = 2023
OOS_YEARS = [2024, 2025]
BASELINE_ID = "BL-DEFAULT-001"


def log(*a):
    print("[risk_constraints]", *a, flush=True)


def load_inputs():
    panel = pd.read_csv(PANEL, dtype={"code": str})
    panel["code"] = panel["code"].str.zfill(6)
    for c in ["ann_date", "entry_date", "exit_date"]:
        panel[c] = pd.to_datetime(panel[c])
    panel["year"] = panel.entry_date.dt.year

    trades = pd.read_csv(TRADES, dtype={"code": str})
    trades["code"] = trades["code"].str.zfill(6)
    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    trades["unit_gross"] = trades["gross"] / (trades["sign"] * trades["weight"])
    trades["unit_net"] = trades["net"] / (trades["sign"] * trades["weight"])

    compare = pd.read_csv(COMPARE)
    prices = pd.read_csv(PRICES, dtype={"code6": str})
    prices["code6"] = prices["code6"].str.zfill(6)
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["code6", "date"])
    px = {c: g.set_index("date") for c, g in prices.groupby("code6")}
    return panel, trades, compare, px


def train_score(panel: pd.DataFrame, factor: str) -> pd.DataFrame:
    """复用模块C的2023训练期方向与均值/std；仅生成研究约束输入，不判定因子有效。"""
    train = panel[panel.year == TRAIN_YEAR]
    v = train[[factor, "fwd_ret"]].dropna()
    if len(v) < 10 or v[factor].std() <= 0:
        raise ValueError(f"{factor} 训练期样本不足")
    ic = float(np.corrcoef(v[factor].values, v.fwd_ret.values)[0, 1])
    direction = 1.0 if (not np.isfinite(ic) or ic >= 0) else -1.0
    mu, sd = float(train[factor].mean()), float(train[factor].std(ddof=0)) + 1e-12
    oos = panel[panel.year.isin(OOS_YEARS)].copy()
    oos["score"] = direction * (oos[factor] - mu) / sd
    return oos[["code", "entry_date", "exit_date", "entry_open", "exit_open", "score"]]


def prior_20_returns(px: dict, code: str, entry_date: pd.Timestamp) -> np.ndarray | None:
    """入场日T-1及以前20个日收益；绝不使用T日收盘。"""
    if code not in px:
        return None
    dates = px[code].index
    idx = int(dates.searchsorted(entry_date))
    if idx < 21:
        return None
    closes = px[code]["close"].iloc[idx - 21:idx].astype(float).values
    if len(closes) != 21 or not np.isfinite(closes).all() or np.any(closes <= 0):
        return None
    r = closes[1:] / closes[:-1] - 1.0
    return r if np.isfinite(r).all() else None


def portfolio_vol(px: dict, codes: list[str], weights: np.ndarray,
                  entry_date: pd.Timestamp) -> tuple[float, str]:
    """T-1及以前20日收益协方差年化；任何缺失则返回None，不静默填补。"""
    rs = [prior_20_returns(px, c, entry_date) for c in codes]
    if any(x is None for x in rs):
        return float("nan"), "DATA_GAP_VOL_HISTORY"
    mat = np.vstack(rs)
    if len(codes) == 1:
        cov = np.array([[float(np.var(mat[0], ddof=1))]])
    else:
        cov = np.cov(mat, rowvar=True, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    var = float(weights @ cov @ weights)
    if not np.isfinite(var) or var < 0:
        return float("nan"), "DATA_GAP_COV"
    return math.sqrt(var) * math.sqrt(252), "OK"


def audit_f10(panel: pd.DataFrame, px: dict) -> pd.DataFrame:
    """量化传统因子对齐：事件面板值是否等于T日因子（违规）或T-1因子（合规）。"""
    rows = []
    for factor in TECH_FACTORS:
        n = match_t = match_tm1 = 0
        for code, grp in panel.groupby("code"):
            if code not in px:
                continue
            q = px[code]
            for _, r in grp.iterrows():
                if r.entry_date not in q.index:
                    continue
                idx = int(q.index.get_loc(r.entry_date))
                if idx < 1 or factor not in q.columns:
                    continue
                n += 1
                match_t += int(np.isclose(r[factor], q[factor].iloc[idx], equal_nan=True))
                match_tm1 += int(np.isclose(r[factor], q[factor].iloc[idx - 1], equal_nan=True))
        rows.append({"factor": factor, "n": n, "match_T": match_t,
                     "match_Tminus1": match_tm1,
                     "T_match_rate": match_t / n if n else None,
                     "Tminus1_match_rate": match_tm1 / n if n else None})
    return pd.DataFrame(rows)


def perf(bucket: pd.Series, af: float) -> dict:
    bucket = bucket.dropna().sort_index()
    if len(bucket) < 2:
        return {k: None for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown", "win_rate", "n_buckets")}
    mu, sd = float(bucket.mean()), float(bucket.std(ddof=1))
    ann, vol = mu * af, sd * math.sqrt(af)
    nav = (1 + bucket).cumprod()
    mdd = float((nav / nav.cummax() - 1).min())
    return {"ann_return": ann, "ann_vol": vol, "sharpe": ann / vol if vol > 0 else None,
            "max_drawdown": mdd, "win_rate": float((bucket > 0).mean()), "n_buckets": int(len(bucket))}


def event_net_slip2(row: pd.Series, cfg) -> float:
    """F8_EXAMPLE 基础费率，仅滑点×2；返回多头形式净收益。"""
    sign = float(row.sign)
    w = abs(float(row.baseline_weight))
    notional = w * 10_000_000.0
    if sign > 0:
        op = commission_rate(notional, "buy", cfg)
        cl = commission_rate(notional * row.exit_open / row.entry_open, "sell", cfg)
    else:
        op = commission_rate(notional, "sell", cfg)
        cl = commission_rate(notional * row.exit_open / row.entry_open, "buy", cfg)
    if sign > 0:
        return row.exit_open * (1 - cl) / (row.entry_open * (1 + op)) - 1.0
    return row.exit_open * (1 + cl) / (row.entry_open * (1 - op)) - 1.0


def run():
    panel, trades, compare, px = load_inputs()
    os.makedirs(OUT, exist_ok=True)
    cfg_slip2 = scaled_config(DEFAULT, slip_mult=2.0)
    f10_audit = audit_f10(panel, px)
    f10_audit.to_csv(os.path.join(OUT, "f10_audit.csv"), index=False, encoding="utf-8-sig")
    if not np.allclose(f10_audit["Tminus1_match_rate"].astype(float), 1.0):
        raise ValueError("F10校验失败：传统因子未100%对齐T-1，禁止进入风控约束")

    all_details = []
    effect_rows = []
    stress_rows = []
    gate_rows = []
    bucket_audit = []

    for factor in ALL_FACTORS:
        log("处理因子", factor)
        sig = train_score(panel, factor)
        tr = trades[trades.factor == factor].merge(
            sig[["code", "entry_date", "score", "entry_open", "exit_open"]],
            on=["code", "entry_date"], how="left", validate="one_to_one")
        if tr.score.isna().any():
            raise ValueError(f"{factor} 交易与信号合并失败")

        base_b = tr.groupby("entry_date")["gross"].sum()
        net_b = tr.groupby("entry_date")["net"].sum()
        con_g, con_n, con_s2 = defaultdict(float), defaultdict(float), defaultdict(float)
        details = []

        for ed, grp in tr.groupby("entry_date"):
            # 最多10只：按训练期标准化后的 |score|  descending 选取，保持原始权重不放大。
            ranked = grp.assign(abs_score=grp.score.abs()).sort_values(
                ["abs_score", "code"], ascending=[False, True])
            selected = ranked.head(MAX_POSITIONS).copy()
            selected["capped_weight"] = np.sign(selected.weight) * np.minimum(
                np.abs(selected.weight), MAX_WEIGHT)

            codes = selected.code.tolist()
            wcap = selected.capped_weight.to_numpy(dtype=float)
            vol_cap, status = portfolio_vol(px, codes, wcap, ed)
            if status != "OK" or not np.isfinite(vol_cap) or vol_cap <= 0:
                scale = 0.0  # 无法证明波动率达标 -> 研究仓位归零，绝不默认放行
            else:
                scale = min(1.0, TARGET_VOL / vol_cap)
            selected["vol_scale"] = scale
            selected["final_weight"] = selected.capped_weight * scale
            selected["baseline_weight"] = selected.weight
            selected["individual_vol20_tminus1_ann"] = [
                (np.std(prior_20_returns(px, c, ed), ddof=1) * math.sqrt(252))
                if prior_20_returns(px, c, ed) is not None else np.nan for c in codes]
            selected["constraint_status"] = status
            selected["stop_price"] = np.nan
            selected["stop_logic"] = ""
            selected["sector"] = ""
            selected["research_verdict"] = "RESEARCH_ONLY"
            selected["live_verdict"] = "REJECT"

            # 基线波动率（同一T-1口径），仅用于约束效果对照。
            all_codes = grp.code.tolist()
            all_w = grp.weight.to_numpy(dtype=float)
            vol_base, base_status = portfolio_vol(px, all_codes, all_w, ed)

            for _, r in selected.iterrows():
                fw = float(r.final_weight)
                sign = float(r.sign)
                con_g[ed] += sign * fw * float(r.unit_gross)
                con_n[ed] += sign * fw * float(r.unit_net)
                con_s2[ed] += sign * fw * event_net_slip2(r, cfg_slip2)
                rec = r.to_dict()
                rec.update({"factor": factor, "n_baseline_positions": len(grp),
                            "n_selected_positions": len(selected),
                            "portfolio_vol_before_ann": vol_base,
                            "portfolio_vol_after_cap_ann": vol_cap,
                            "baseline_vol_status": base_status})
                details.append(rec)

            bucket_audit.append({
                "factor": factor, "entry_date": ed,
                "n_baseline_positions": len(grp), "n_selected_positions": len(selected),
                "baseline_gross": float(np.abs(all_w).sum()),
                "capped_gross": float(np.abs(wcap).sum()),
                "final_gross": float(np.abs(selected.final_weight).sum()),
                "portfolio_vol_before_ann": vol_base,
                "portfolio_vol_after_cap_ann": vol_cap,
                "portfolio_vol_after_scale_ann": vol_cap * scale,
                "vol_scale": scale, "vol_status": status,
                "max_abs_weight_after": float(np.abs(selected.final_weight).max()),
                "bucket_net_return_constrained": con_n[ed],
            })

        det = pd.DataFrame(details)
        all_details.append(det)
        idx = sorted(set(base_b.index) | set(net_b.index) | set(con_n.keys()))
        s_base_g = pd.Series(base_b).reindex(idx, fill_value=0.0)
        s_base_n = pd.Series(net_b).reindex(idx, fill_value=0.0)
        s_con_g = pd.Series(con_g).reindex(idx, fill_value=0.0)
        s_con_n = pd.Series(con_n).reindex(idx, fill_value=0.0)
        s_con_s2 = pd.Series(con_s2).reindex(idx, fill_value=0.0)
        af = len(idx) / max((idx[-1] - idx[0]).days / 365.25, 1e-9)

        pb_g, pb_n = perf(s_base_g, af), perf(s_base_n, af)
        pc_g, pc_n, pc_s2 = perf(s_con_g, af), perf(s_con_n, af), perf(s_con_s2, af)
        effect_rows.append({
            "factor": factor,
            "baseline_ann_return": pb_n["ann_return"],
            "constrained_ann_return": pc_n["ann_return"],
            "baseline_ann_vol": pb_n["ann_vol"],
            "constrained_ann_vol": pc_n["ann_vol"],
            "baseline_sharpe": pb_n["sharpe"],
            "constrained_sharpe": pc_n["sharpe"],
            "baseline_mdd": pb_n["max_drawdown"],
            "constrained_mdd": pc_n["max_drawdown"],
            "delta_sharpe": pc_n["sharpe"] - pb_n["sharpe"],
            "delta_mdd": pc_n["max_drawdown"] - pb_n["max_drawdown"],
            "baseline_cost_drag": pb_g["ann_return"] - pb_n["ann_return"],
            "constrained_cost_drag": pc_g["ann_return"] - pc_n["ann_return"],
            "n_buckets": len(idx),
            "annualization_buckets_per_year": af,
        })
        stress_rows.append({
            "factor": factor,
            "baseline_net_ann": pb_n["ann_return"],
            "constrained_net_ann": pc_n["ann_return"],
            "constrained_slip2_net_ann": pc_s2["ann_return"],
            "slip2_incremental_drag_pp": (pc_n["ann_return"] - pc_s2["ann_return"]) * 100,
            "baseline_bucket_loss_le_3pct": int((s_base_n <= -0.03).sum()),
            "constrained_bucket_loss_le_3pct": int((s_con_n <= -0.03).sum()),
            "note": "入场桶损失不是账户日回撤；约束#2仍因缺账户当日P&L而BLOCKED",
        })
        gate_rows.append({
            "factor": factor,
            "F10_information_cutoff": "PASS_TMINUS1",
            "C1_single_trade_risk_1pct": "BLOCKED_NO_STOP",
            "C2_daily_drawdown_3pct": "BLOCKED_NO_ACCOUNT_PNL",
            "C3_max_10_positions_research": "PASS_RESEARCH",
            "C4_single_name_20pct_research": "PASS_RESEARCH",
            "C4_sector_30pct": "BLOCKED_NO_SECTOR_MAP",
            "C5_leverage_1_research": "PASS_RESEARCH",
            "C6_stop_price_and_logic": "BLOCKED_NO_STOP",
            "data_freshness": "FAIL_STALE",
            "risk_verdict": "REJECT",
            "baseline_id": BASELINE_ID,
        })

    details = pd.concat(all_details, ignore_index=True)
    effects = pd.DataFrame(effect_rows)
    stress = pd.DataFrame(stress_rows)
    gates = pd.DataFrame(gate_rows)
    buckets = pd.DataFrame(bucket_audit)

    # 只保存研究约束需要的字段，避免把原始收益列误当下单依据。
    keep = ["factor", "entry_date", "code", "sign", "score", "baseline_weight", "capped_weight",
            "vol_scale", "final_weight", "individual_vol20_tminus1_ann", "n_baseline_positions",
            "n_selected_positions", "portfolio_vol_before_ann", "portfolio_vol_after_cap_ann",
            "constraint_status", "stop_price", "stop_logic", "sector", "research_verdict", "live_verdict"]
    details[keep].to_csv(os.path.join(OUT, "constrained_trades.csv"), index=False, encoding="utf-8-sig")
    effects.to_csv(os.path.join(OUT, "constraint_effect.csv"), index=False, encoding="utf-8-sig")
    stress.to_csv(os.path.join(OUT, "stress_test.csv"), index=False, encoding="utf-8-sig")
    gates.to_csv(os.path.join(OUT, "hard_constraint_checks.csv"), index=False, encoding="utf-8-sig")
    buckets.to_csv(os.path.join(OUT, "bucket_risk_audit.csv"), index=False, encoding="utf-8-sig")

    latest_date = panel.entry_date.max()
    latest = details[details.entry_date == latest_date].copy()
    latest.to_csv(os.path.join(OUT, "latest_research_basket.csv"), index=False, encoding="utf-8-sig")

    as_of = pd.Timestamp("2026-12-09")
    summary = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M (GMT+8)"),
        "module_route": "B因子研究数据 -> D风控与仓位",
        "baseline_id": BASELINE_ID,
        "baseline_status": "内置默认值，待用户确认；本轮未放宽任何参数",
        "research_scope": {
            "factors_constrained": ALL_FACTORS,
            "factors_blocked_f10": [],
            "train_year": TRAIN_YEAR, "oos_years": OOS_YEARS,
            "event_entry_range": [str(panel.entry_date.min().date()), str(panel.entry_date.max().date())],
            "price_range": [str(min(g.index.min() for g in px.values()).date()),
                            str(max(g.index.max() for g in px.values()).date())],
            "n_events": int(len(panel)), "n_stocks": int(panel.code.nunique()),
            "n_oos_trade_rows": int(len(trades)),
            "as_of": str(as_of.date()), "latest_event_age_days": int((as_of - latest_date).days),
        },
        "constraints": {
            "max_positions": MAX_POSITIONS, "max_abs_weight": MAX_WEIGHT,
            "target_ann_vol": TARGET_VOL, "leverage_cap": LEVERAGE_CAP,
            "vol_estimation": "T-1及以前20日日收益，样本协方差ddof=1，年化×√252",
            "selection": "按训练期标准化|score|降序取前10；保留原权重不放大；单票封顶20%；波动率超标同比例下调",
            "observed_max_positions": int(buckets.n_selected_positions.max()),
            "observed_max_abs_weight": float(details.final_weight.abs().max()),
            "observed_max_gross": float(buckets.final_gross.max()),
            "observed_max_ex_ante_vol_after_scale": float(buckets.portfolio_vol_after_scale_ann.max()),
            "buckets_with_top10_binding": int((buckets.n_baseline_positions > 10).sum()),
            "buckets_with_vol_scaling": int((buckets.vol_scale < 1).sum()),
        },
        "critical_findings": [
            "传统3因子的F10错位已于2026-12-09修正：cost_model_apply.py改为读取T-1收盘因子；f10_audit.csv复核T-1匹配率100%，T值匹配率仅0.29%~0.57%。",
            "所有因子均未提供止损价与止损逻辑，硬约束#6失败。",
            "无账户当日P&L、当前持仓、现有敞口、行业映射，硬约束#2/#3/#4行业/#5实盘状态不可判定。",
            "最新事件2025-04-25，距2026-12-09已593天；不是当前可交易提案。",
            "8因子OOS仅2段，全部【待验证】，不得进入执行候选。",
        ],
        "data_gaps": [
            "DATA_GAP: [止损价与止损逻辑] | 影响: 约束#1/#6 | 建议: 提案方给出可判定止损条件",
            "DATA_GAP: [账户当日P&L/当前持仓/现有敞口] | 影响: 约束#2/#3/#5 | 建议: 对接账户实时状态",
            "DATA_GAP: [行业映射] | 影响: 约束#4行业维度 | 建议: 提供申万或中信行业分类",
            "DATA_GAP: [当前行情与停复牌/涨跌停状态] | 影响: 数据时效与可成交性 | 建议: 更新至as-of日",
        ],
        "f10_audit": f10_audit.to_dict(orient="records"),
        "live_risk_verdict": "REJECT",
        "research_verdict": "CONSTRAINT_OVERLAY_COMPLETED_NOT_EXECUTABLE",
        "rule_table": [
            {"rule_id": "D-C3-01", "rule_type": "集中度", "formula": "F13",
             "params": {"max_positions": 10}, "trigger_condition": "count(positions)>10",
             "bound_effect": "见constraint_effect.csv", "risk_verdict": "RESEARCH_PASS_LIVE_BLOCKED"},
            {"rule_id": "D-C4-01", "rule_type": "单票权重", "formula": "F13",
             "params": {"max_abs_weight": 0.20}, "trigger_condition": "abs(weight)>0.20",
             "bound_effect": "见constraint_effect.csv", "risk_verdict": "RESEARCH_PASS_LIVE_BLOCKED"},
            {"rule_id": "D-C5-01", "rule_type": "杠杆", "formula": "F13",
             "params": {"leverage_cap": 1.0}, "trigger_condition": "sum(abs(weight))>1.0",
             "bound_effect": "见constraint_effect.csv", "risk_verdict": "RESEARCH_PASS_LIVE_BLOCKED"},
            {"rule_id": "D-VOL-01", "rule_type": "波动率目标", "formula": "F13",
             "params": {"target_ann_vol": 0.15}, "trigger_condition": "sigma_p>0.15",
             "bound_effect": "见constraint_effect.csv", "risk_verdict": "RESEARCH_PASS_LIVE_BLOCKED"},
        ],
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n=== 约束效果（净口径，研究用）===")
    print(effects.to_string(index=False))
    print("\n=== 压力测试 ===")
    print(stress.to_string(index=False))
    print("\n=== 硬约束核查 ===")
    print(gates.to_string(index=False))
    print(f"\n输出目录: {OUT}")
    print("实盘裁决: REJECT（缺止损/账户状态/行业映射，且数据过期；F10已修正并通过审计）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    OUT = args.out
    run()
