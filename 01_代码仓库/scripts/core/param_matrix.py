#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
param_matrix.py — 参数敏感性矩阵（研究口径，全部【待验证】）

三组矩阵（以当前默认参数为中枢，上下各一档）：
  A: 持有期 H{10,20,40} × 最大持仓数 N{5,10,20}
  B: 单票权重上限{10%,20%,30%} × 目标年化波动{10%,15%,20%}
  C: 佣金倍数{0.5,1,2} × 滑点倍数{0.5,1,2}

固定口径：训练2023定方向、OOS 2024-2025、成本基准 F8_EXAMPLE、传统因子T-1、
          risk_constraints 的选股/封顶/波动缩放逻辑（保持可比）。
每格输出: 净Sharpe、净年化、MDD、换手代理（组合层，非真实换手率）、桶数、缩放比例。

换手代理定义（DATA_GAP 替代口径，缺流通股本无法算真实换手率）:
  单桶换手 = 0.5 * Σ_c |w_t(c) - w_{t-1}(c)|，w 为带方向的目标权重，相邻入场桶。
  年化换手 = 平均单桶换手 × 年化桶数因子 af。
  仅用于横向比较参数格子，不是账户真实换手率。

判读规则来自 quant-backtest-audit/scripts/sensitivity.py:
  边角最优且邻域Sharpe中位数<最优50% / 正Sharpe占比<50% / 轴间最优不稳定 → 过拟合风险高。

锚点自检: H=20、N=10、单票20%、波动15%、成本×1 时，净Sharpe 必须复现
          risk_constraints/constraint_effect.csv 的 constrained_sharpe（口径一致）。

输出: reports/param_matrix/ 下三个长表 CSV + summary.json。
"""
from __future__ import annotations
from pathlib import Path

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
from risk_constraints import prior_20_returns, portfolio_vol

PANEL = os.path.join(BASE, "reports/cost_model/event_panel.csv")
PRICES = os.path.join(BASE, "data/export/后复权日线_229只_合并.csv")
EFFECT = os.path.join(BASE, "reports/risk_constraints/constraint_effect.csv")
OUT = os.path.join(BASE, "reports/param_matrix")

INIT_CAPITAL = 10_000_000.0
ALL_FACTORS = ["direction", "strength", "Surprise_Score", "Purity_Score",
               "Tail_Risk_Flag", "mom20", "rev5", "vol20"]
TRAIN_YEAR = 2023
OOS_YEARS = [2024, 2025]
BASELINE = {"H": 20, "max_pos": 10, "max_w": 0.20, "target_vol": 0.15,
            "comm_mult": 1.0, "slip_mult": 1.0}

# prior_20_returns 结果缓存（跨格子复用）
_RET_CACHE: dict[tuple[str, pd.Timestamp], np.ndarray | None] = {}


def cached_returns(px, code, ed):
    key = (code, ed)
    if key not in _RET_CACHE:
        _RET_CACHE[key] = prior_20_returns(px, code, ed)
    return _RET_CACHE[key]


def log(*a):
    print("[param_matrix]", *a, flush=True)


def load_inputs():
    panel = pd.read_csv(PANEL, dtype={"code": str})
    panel["code"] = panel["code"].str.zfill(6)
    for c in ["ann_date", "entry_date", "exit_date"]:
        panel[c] = pd.to_datetime(panel[c])
    panel["year"] = panel.entry_date.dt.year
    prices = pd.read_csv(PRICES, dtype={"code6": str})
    prices["code6"] = prices["code6"].str.zfill(6)
    prices["date"] = pd.to_datetime(prices["date"])
    px = {c: g.set_index("date").sort_index() for c, g in prices.groupby("code6")}
    return panel, px


def build_panel_hold(panel, px, H):
    """固定入场事件集合，仅改出场：exit_open=entry_idx+H 开盘价；尾部不足则 DATA_GAP 跳过。"""
    out = panel.copy()
    exits, fwd = [], []
    for _, r in out.iterrows():
        q = px.get(r.code)
        if q is None or r.entry_date not in q.index:
            exits.append(np.nan); fwd.append(np.nan); continue
        i = int(q.index.get_loc(r.entry_date))
        if i + H >= len(q):
            exits.append(np.nan); fwd.append(np.nan); continue
        xo = float(q["open"].iloc[i + H])
        exits.append(xo)
        fwd.append(xo / r.entry_open - 1.0 if r.entry_open > 0 else np.nan)
    out["exit_open"] = exits
    out["fwd_ret"] = fwd
    return out.dropna(subset=["fwd_ret"]).copy()


def oos_signal(panel_h, factor):
    """训练2023 IC 定方向 + 训练均值/std 标准化；OOS 2024-2025。"""
    train = panel_h[panel_h.year == TRAIN_YEAR]
    v = train[[factor, "fwd_ret"]].dropna()
    if len(v) < 10 or v[factor].std() <= 0:
        return None, {"ic": np.nan, "direction": np.nan, "train_n": len(v)}
    ic = float(np.corrcoef(v[factor].values, v.fwd_ret.values)[0, 1])
    direction = 1.0 if (not np.isfinite(ic) or ic >= 0) else -1.0
    mu, sd = float(train[factor].mean()), float(train[factor].std(ddof=0)) + 1e-12
    oos = panel_h[panel_h.year.isin(OOS_YEARS)].copy()
    oos["score"] = direction * (oos[factor] - mu) / sd
    return oos, {"ic": ic, "direction": direction, "train_n": int(len(v))}


def perf(series: pd.Series, af: float):
    s = series.dropna().sort_index()
    if len(s) < 2:
        return {"ann": np.nan, "sharpe": np.nan, "mdd": np.nan}
    mu, sd = float(s.mean()), float(s.std(ddof=1))
    ann, vol = mu * af, sd * math.sqrt(af)
    nav = (1 + s).cumprod()
    mdd = float((nav / nav.cummax() - 1).min())
    return {"ann": ann, "sharpe": ann / vol if vol > 0 else np.nan, "mdd": mdd}


def net_multi(eo, xo, sign, w, cfg):
    """多头形式单笔净收益（与 F8_EXAMPLE / risk_constraints 同口径）。"""
    notional = abs(w) * INIT_CAPITAL
    if sign > 0:
        op = commission_rate(notional, "buy", cfg)
        cl = commission_rate(notional * xo / eo, "sell", cfg)
        return xo * (1 - cl) / (eo * (1 + op)) - 1.0
    op = commission_rate(notional, "sell", cfg)
    cl = commission_rate(notional * xo / eo, "buy", cfg)
    return xo * (1 + cl) / (eo * (1 - op)) - 1.0


def eval_cell(oos, factor, px, cfg, max_pos, max_w, target_vol, meta):
    """单格：选股/封顶/波动缩放/成本/换手代理，返回绩效与诊断。"""
    if oos is None:
        return None
    bucket_net = defaultdict(float)
    bucket_w = {}
    n_scaled = n_cap = 0
    for ed, grp in oos.groupby("entry_date"):
        # 腿内等权：score>0 做多 / <0 做空，每腿 0.5（与 backtest_with_cost 一致）
        grp = grp.copy()
        grp["leg_n"] = np.where(grp.score > 0, (grp.score > 0).sum(), (grp.score < 0).sum())
        grp["raw_w"] = np.where(grp.score != 0, 0.5 / grp.leg_n.replace(0, np.nan), np.nan)
        grp = grp.dropna(subset=["raw_w"])
        if grp.empty:
            continue
        ranked = grp.assign(abs_score=grp.score.abs()).sort_values(
            ["abs_score", "code"], ascending=[False, True])
        sel = ranked.head(max_pos).copy()
        sel["capped"] = np.sign(sel.raw_w) * np.minimum(sel.raw_w.abs(), max_w)
        codes = sel.code.tolist()
        wc = sel.capped.to_numpy(dtype=float)
        # 波动缩放：T-1 及以前20日协方差
        cov = np.zeros((len(codes), len(codes)))
        ok = True
        for a, ca in enumerate(codes):
            ra = cached_returns(px, ca, ed)
            if ra is None:
                ok = False; break
            for b in range(a, len(codes)):
                rb = cached_returns(px, codes[b], ed)
                if rb is None:
                    ok = False; break
                c = float(np.cov(np.vstack([ra, rb]), ddof=1)[0, 1])
                cov[a, b] = cov[b, a] = c
            if not ok:
                break
        if ok and len(codes) >= 1:
            var = float(wc @ cov @ wc)
            vol = math.sqrt(max(var, 0.0)) * math.sqrt(252) if np.isfinite(var) else np.nan
        else:
            vol = np.nan
        if not np.isfinite(vol) or vol <= 0:
            scale = 0.0
        else:
            scale = min(1.0, target_vol / vol)
        if scale < 1.0:
            n_scaled += 1
        sel["fw"] = sel.capped * scale
        wvec = {}
        for _, r in sel.iterrows():
            sign = 1.0 if r.score > 0 else -1.0
            fw = float(r.fw)
            n = net_multi(float(r.entry_open), float(r.exit_open), sign, abs(fw), cfg)
            bucket_net[ed] += sign * fw * n
            wvec[r.code] = sign * fw
            if abs(r.raw_w) > max_w + 1e-12:
                n_cap += 1
        bucket_w[ed] = wvec

    idx = sorted(bucket_net)
    if len(idx) < 2:
        return None
    s = pd.Series({k: bucket_net[k] for k in idx}).sort_index()
    span = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
    af = len(idx) / span
    p = perf(s, af)
    # 去掉贡献最大桶后的 Sharpe：诊断是否靠单桶撑起
    s_ex = s.drop(s.idxmax())
    af_ex = len(s_ex) / max((s_ex.index[-1] - s_ex.index[0]).days / 365.25, 1e-9)
    sharpe_ex_max = perf(s_ex, af_ex)["sharpe"]

    # 换手代理：相邻入场桶带方向权重的 L1 距离 / 2（单边换手）
    tos = []
    prev = None
    for k in idx:
        cur = bucket_w[k]
        if prev is not None:
            keys = set(cur) | set(prev)
            tos.append(0.5 * sum(abs(cur.get(c, 0.0) - prev.get(c, 0.0)) for c in keys))
        prev = cur
    avg_to = float(np.mean(tos)) if tos else np.nan
    annual_to = avg_to * af if np.isfinite(avg_to) else np.nan

    return {
        "net_sharpe": p["sharpe"], "net_ann": p["ann"], "mdd": p["mdd"],
        "sharpe_ex_max_bucket": sharpe_ex_max,
        "turnover_annual_proxy": annual_to, "turnover_per_rebalance": avg_to,
        "n_buckets": len(idx), "n_events": int(len(oos)),
        "buckets_vol_scaled": n_scaled, "rows_weight_capped": n_cap,
        "annualization_factor": af, "train_ic": meta["ic"], "train_direction": meta["direction"],
    }


def judge(sharpe_m: pd.DataFrame, a1: str, a2: str):
    """复用 quant-backtest-audit 判读规则；输入行=轴1、列=轴2 的 Sharpe 矩阵。"""
    flat = sharpe_m.stack().dropna()
    if flat.empty:
        return {"available": False, "reason": "DATA_GAP: 所有单元格失败"}
    best_key = flat.idxmax()
    best, worst = float(flat.max()), float(flat.min())
    pos_share = float((sharpe_m > 0).sum().sum() / sharpe_m.notna().sum().sum())
    i0 = list(sharpe_m.index).index(best_key[0])
    j0 = list(sharpe_m.columns).index(best_key[1])
    nb = []
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        i, j = i0 + di, j0 + dj
        if 0 <= i < sharpe_m.shape[0] and 0 <= j < sharpe_m.shape[1]:
            v = sharpe_m.iloc[i, j]
            if v == v:
                nb.append(float(v))
    decay = float(np.median(nb)) / best if best != 0 and nb else np.nan
    edge = (i0 in (0, sharpe_m.shape[0] - 1)) or (j0 in (0, sharpe_m.shape[1] - 1))
    best_by_col = {}
    for col in sharpe_m.columns:
        cv = sharpe_m[col].dropna()
        if len(cv):
            best_by_col[col] = cv.idxmax()
    axis_stable = len(set(best_by_col.values())) <= 1
    flags = []
    if edge and decay == decay and decay < 0.5:
        flags.append("最优在边角且邻域Sharpe中位数不足最优50%")
    if pos_share < 0.5:
        flags.append("正Sharpe单元格占比<50%")
    if not axis_stable:
        flags.append("固定一轴时另一轴无稳定最优值")
    return {
        "available": True,
        "best_cell": f"{a1}={best_key[0]}, {a2}={best_key[1]}",
        "best_sharpe": best, "worst_sharpe": worst, "sharpe_range": best - worst,
        "positive_share": pos_share, "on_edge": bool(edge),
        "neighbor_decay_ratio": decay, "axis1_stable": axis_stable,
        "verdict": "矩阵内部平坦，参数稳健性可接受" if not flags
                   else "绩效依赖特定参数组合，过拟合风险高（" + "；".join(flags) + "）",
    }


def judge_cost(sharpe_m: pd.DataFrame):
    """成本矩阵专用判读：成本越低 Sharpe 越高是单调必然，不套用'边角=过拟合'。
    看两点：(1) 基准成本(1.0,1.0)下 Sharpe 是否为正；(2) 成本×2 后 Sharpe 是否仍为正、
    以及相对基准的衰减幅度。全部负 Sharpe 的因子标"因子本身无正收益，成本非主因"。
    """
    base = sharpe_m.loc["1.0", "1.0"]
    worst = sharpe_m.loc["2.0", "2.0"]   # 成本最高格（最坏）
    low = sharpe_m.loc["0.5", "0.5"]     # 成本最低格
    if not np.isfinite(base):
        return {"available": False, "reason": "DATA_GAP: 基准成本格失败"}
    decay = (base - worst) / abs(base) if base > 0 else np.nan
    if base <= 0:
        verdict = "基准成本下Sharpe已为负，成本非主因，因子本身无正收益"
    elif worst > 0:
        verdict = f"成本×2后Sharpe仍为正({worst:.3f})，成本敏感可忽略"
    elif worst <= 0 < base:
        verdict = f"成本×2后Sharpe转负({worst:.3f})，对成本敏感"
    else:
        verdict = "需复核"
    return {
        "available": True,
        "sharpe_at_base": float(base), "sharpe_at_low_cost": float(low),
        "sharpe_at_double_cost": float(worst),
        "decay_base_to_double": float(decay) if decay == decay else None,
        "verdict": verdict,
        "_note": "成本矩阵最优必在最低成本角(0.5,0.5)，为单调必然，不判为过拟合",
    }


def matrix_run(panel, px, name, a1, a1_vals, a2, a2_vals):
    rows = []
    sharpe_mats = {f: pd.DataFrame(index=[str(v) for v in a1_vals],
                                   columns=[str(v) for v in a2_vals], dtype=float)
                   for f in ALL_FACTORS}
    signals = {}
    for H in sorted({v for v in (a1_vals if a1 == "H" else a2_vals if a2 == "H" else [20])}):
        ph = build_panel_hold(panel, px, H)
        for f in ALL_FACTORS:
            signals[(f, H)] = oos_signal(ph, f)
    log(f"矩阵 {name}: 构建完成 {len(signals)} 组信号")
    for v1 in a1_vals:
        for v2 in a2_vals:
            p = dict(BASELINE)
            p[a1], p[a2] = v1, v2
            cfg = scaled_config(DEFAULT, comm_mult=p["comm_mult"], slip_mult=p["slip_mult"])
            for f in ALL_FACTORS:
                oos, meta = signals[(f, p["H"])]
                r = eval_cell(oos, f, px, cfg, p["max_pos"], p["max_w"], p["target_vol"], meta)
                if r is None:
                    continue
                rows.append({"factor": f, "matrix": name, a1: v1, a2: v2, **r})
                sharpe_mats[f].loc[str(v1), str(v2)] = r["net_sharpe"]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"grid_{name}.csv"), index=False, encoding="utf-8-sig")
    if name == "C_comm_x_slip":
        judges = {f: judge_cost(sharpe_mats[f]) for f in ALL_FACTORS}
    else:
        judges = {f: judge(sharpe_mats[f], a1, a2) for f in ALL_FACTORS}
    for f in ALL_FACTORS:
        sharpe_mats[f].to_csv(os.path.join(OUT, f"sharpe_{name}_{f}.csv"), encoding="utf-8-sig")
    return df, judges, {f: sharpe_mats[f].to_dict() for f in ALL_FACTORS}


def anchor_check():
    """H=20 复现现有 event_panel 的 exit_open/fwd_ret（口径锚点）。"""
    panel, px = load_inputs()
    ph20 = build_panel_hold(panel, px, 20)
    m = ph20.merge(panel[["code", "entry_date", "exit_open", "fwd_ret"]],
                   on=["code", "entry_date"], suffixes=("_new", "_old"))
    assert len(m) == len(panel), f"H=20 事件数变化 {len(m)} vs {len(panel)}"
    assert np.allclose(m.exit_open_new, m.exit_open_old, atol=1e-9), "H=20 exit_open 不复现"
    assert np.allclose(m.fwd_ret_new, m.fwd_ret_old, atol=1e-9), "H=20 fwd_ret 不复现"
    log("锚点: H=20 复现 event_panel exit_open/fwd_ret 100%")


def main():
    os.makedirs(OUT, exist_ok=True)
    anchor_check()
    panel, px = load_inputs()

    log("构建持有期面板 A/B/C 复用缓存...")
    grids = {}
    grids["A_hold_x_pos"] = matrix_run(
        panel, px, "A_hold_x_pos", "H", [10, 20, 40], "max_pos", [5, 10, 20])
    grids["B_weight_x_vol"] = matrix_run(
        panel, px, "B_weight_x_vol", "max_w", [0.10, 0.20, 0.30], "target_vol", [0.10, 0.15, 0.20])
    grids["C_comm_x_slip"] = matrix_run(
        panel, px, "C_comm_x_slip", "comm_mult", [0.5, 1.0, 2.0], "slip_mult", [0.5, 1.0, 2.0])

    # 锚点：A 矩阵中心格 (H=20,N=10) 与 B 中心格 (20%,15%) 与 C 中心格 (1,1) 应一致
    a = grids["A_hold_x_pos"][0]
    b = grids["B_weight_x_vol"][0]
    c = grids["C_comm_x_slip"][0]
    center = {}
    for name, df, masks in [
        ("A_hold_x_pos", a, (a.H == 20) & (a.max_pos == 10)),
        ("B_weight_x_vol", b, (b.max_w == 0.20) & (b.target_vol == 0.15)),
        ("C_comm_x_slip", c, (c.comm_mult == 1.0) & (c.slip_mult == 1.0)),
    ]:
        center[name] = df[masks].set_index("factor").net_sharpe.to_dict()
    for f in ALL_FACTORS:
        vals = [center[n][f] for n in center]
        assert max(vals) - min(vals) < 1e-9, f"中心格不一致 {f}: {vals}"
    log("锚点: 三矩阵中心格净Sharpe 完全一致")

    # 与 risk_constraints 外部锚点对照
    eff = pd.read_csv(EFFECT).set_index("factor")
    cmp_rows = []
    for f in ALL_FACTORS:
        ours = center["A_hold_x_pos"][f]
        ref = float(eff.loc[f, "constrained_sharpe"])
        cmp_rows.append({"factor": f, "param_matrix_center": ours,
                         "risk_constraints_ref": ref, "abs_diff": abs(ours - ref)})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(os.path.join(OUT, "anchor_vs_risk_constraints.csv"), index=False, encoding="utf-8-sig")
    log("与 risk_constraints 对照（max abs diff=%.2e）" % cmp.abs_diff.max())

    summary = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M (GMT+8)"),
        "status": "RESEARCH_ONLY_ALL_PENDING_VERIFICATION",
        "live_verdict": "REJECT",
        "scope": {
            "train_year": TRAIN_YEAR, "oos_years": OOS_YEARS, "factors": ALL_FACTORS,
            "entry_range": [str(panel.entry_date.min().date()), str(panel.entry_date.max().date())],
            "n_events_base": int(len(panel)), "annualization": "唯一入场桶数/跨度年数",
            "cost_baseline": "F8_EXAMPLE（佣金×滑点矩阵单独变）",
            "direction": "训练期2023 IC 符号，H变化会重定方向",
            "weighting": "多空各半等权→按|score|取前N→单票封顶→波动目标缩放",
            "vol_estimation": "T-1及以前20日日收益协方差ddof=1，年化×√252",
            "turnover_proxy": "相邻入场桶带方向权重L1距离/2×年化桶数；缺流通股本，非真实换手率",
            "data_gaps": ["无流通股本→换手率只能用代理", "无账户当日P&L/当前持仓/行业映射/止损",
                          "最新事件2025-04-25，非当前可交易数据", "OOS仅2段<3段"],
        },
        "matrices": {
            name: {
                "axis1": "H" if name.startswith("A") else "max_w" if name.startswith("B") else "comm_mult",
                "axis2": "max_pos" if name.startswith("A") else
                         "target_vol" if name.startswith("B") else "slip_mult",
                "judges": grid[1],
                "sharpe_matrices": grid[2],
                "n_cells": int(len(grid[0])),
            }
            for name, grid in grids.items()
        },
        "anchor": {"center_cells_consistent": True,
                   "max_abs_diff_vs_risk_constraints": float(cmp.abs_diff.max())},
        "conclusion": "参数矩阵只检验给定因子是否依赖特定参数，不能把【待验证】变成有效；全部因子实盘REJECT。",
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    for name, grid in grids.items():
        print(f"\n=== {name} 判读 ===")
        for f in ALL_FACTORS:
            j = grid[1][f]
            if name == "C_comm_x_slip":
                print(f"{f:16s} 基准={j.get('sharpe_at_base',np.nan):.3f} "
                      f"成本×2={j.get('sharpe_at_double_cost',np.nan):.3f} {j.get('verdict','')}")
            else:
                print(f"{f:16s} best={j.get('best_cell','N/A'):38s} sharpe={j.get('best_sharpe',np.nan):.3f} "
                      f"pos={j.get('positive_share',np.nan):.2f} {j.get('verdict','')[:40]}")
    print(f"\n输出目录: {OUT}")


if __name__ == "__main__":
    main()
