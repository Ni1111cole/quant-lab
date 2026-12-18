#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
factor_rev.py — 单因子研究全流程（dispatch-hub 模块B + 用户研究工作流）

因子（预注册主因子）：短期反转 REV20
  经济逻辑：A股散户占比高、注意力驱动过度反应——过去20日跌幅大的股票被过度抛售，
            未来短期存在流动性提供者补偿的修复性反弹；过去涨多的股票被过度追高，未来回落。
  表达式：F_t = -1.0 * ( (close_t / close_{t-w}) - 1.0 )   # 后复权收盘价，t-w = 前w个有效交易日
  信号口径：T日收盘后可得（信息截止T日收盘，F10无未来函数），预测 T+1 日收益 r_{T+1}=P_{T+1}/P_T-1
  股票池：中证500(000905)最新成分股，剔除上市不足60个有效交易日；停牌日剔除
  标准化：截面 rank()（Spearman IC 对单调变换不变；分组/换手按 rank，免标准化）

流程：1设计→2语法验证→3评分(IC/IR/RankIC/单调性/换手)→4反过拟合(子样本/滚动WF/安慰剂)→5诊断
用法: python factor_rev.py --window 20 [--panel data/csi500_hfq/csi500_hfq.parquet] [--out reports]
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

TZ_CN = timezone(timedelta(hours=8))
NOW = datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M (GMT+8)")
MIN_XS = 50          # 单日截面最少股票数
MIN_AGE = 60         # 上市最少有效交易日
N_GROUPS = 10        # 分组数
TOPK = 0.10          # 多头组合取因子排名前10%


def log(msg):
    print("[%s] %s" % (datetime.now(TZ_CN).strftime("%H:%M:%S"), msg), flush=True)


def row_corr(A, B):
    """逐行 Pearson 相关（成对剔除 NaN）。A/B: T×N。截面不足 MIN_XS 的行输出 NaN。"""
    mask = np.isfinite(A) & np.isfinite(B)
    n = mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        am = np.nanmean(np.where(mask, A, np.nan), axis=1, keepdims=True)
        bm = np.nanmean(np.where(mask, B, np.nan), axis=1, keepdims=True)
        ac = np.where(mask, A - am, 0.0)
        bc = np.where(mask, B - bm, 0.0)
        num = (ac * bc).sum(axis=1)
        den = np.sqrt((ac ** 2).sum(axis=1) * (bc ** 2).sum(axis=1))
    out = np.full(A.shape[0], np.nan)
    ok = (n >= MIN_XS) & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out, n


def rank2d(M):
    """逐行排名（平均秩），NaN 保持 NaN。"""
    return pd.DataFrame(M).rank(axis=1, method="average").to_numpy()


# ---------------------------------------------------------------- 数据层
def load_panel(path):
    panel = pd.read_parquet(path)
    panel["trade_date"] = panel["trade_date"].astype(str)
    log("面板载入: %d 行, %d 只, %s ~ %s"
        % (len(panel), panel["ts_code"].nunique(),
           panel["trade_date"].min(), panel["trade_date"].max()))
    return panel


def build_matrices(panel):
    """收盘矩阵 P（日历×股票，NaN=停牌/缺失）；收益矩阵 R：每票按自身有效bar算pct_change
    （停牌复牌日得到缺口复合收益），再贴回交易日历。"""
    valid = panel[~panel["data_missing"]].copy()
    P = valid.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
    R = P.apply(lambda s: s.dropna().pct_change()).reindex(P.index)
    log("价格矩阵 %s，收益矩阵 %s" % (P.shape, R.shape))
    return P, R


def listing_age(P):
    """每只股票截至各交易日的有效bar计数（上市年龄）。"""
    return P.notna().cumsum()


# ---------------------------------------------------------------- 因子层
FACTOR_EXPR = "-1.0 * ((close / close_prev_w) - 1.0)"   # close_prev_w = 前w个有效交易日收盘


def _valid_bar_shift(s, w):
    """在个股有效bar序列上回看w个交易日，贴回原日历索引。"""
    return s.dropna().shift(w).reindex(s.index)


def syntax_validate(P, window, variant="raw", smooth_days=5):
    """步骤2 语法验证：表达式可解析 + 样本上产出有限值 + 无 inf。"""
    sample = P.iloc[:150].copy()
    close_prev_w = sample.apply(lambda s: _valid_bar_shift(s, window))
    try:
        if variant == "raw":
            F_test = pd.eval(FACTOR_EXPR, local_dict={"close": sample, "close_prev_w": close_prev_w})
        elif variant == "volscale":
            rv = sample.apply(lambda s: s.dropna().pct_change())
            sig = rv.apply(lambda s: s.rolling(window, min_periods=window).std()).reindex(sample.index)
            F_test = pd.eval("-1.0 * ((close / close_prev_w) - 1.0) / sigma",
                             local_dict={"close": sample, "close_prev_w": close_prev_w, "sigma": sig})
        elif variant == "smooth":
            F_raw = -1.0 * ((sample / close_prev_w) - 1.0)
            F_test = F_raw.rolling(smooth_days, min_periods=smooth_days).mean()
        else:
            raise ValueError("unknown variant %s" % variant)
        assert isinstance(F_test, pd.DataFrame)
        arr = F_test.to_numpy()
        assert not np.isinf(arr).any(), "存在 inf"
        assert np.isfinite(arr).mean() > 0.3, "有限值占比过低"
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("因子表达式语法验证失败: %s" % e)
    log("语法验证通过: variant=%s w=%d （pandas.eval 可解析；样本无 inf；有限值占比 %.1f%%）"
        % (variant, window, np.isfinite(F_test.to_numpy()).mean() * 100))


def compute_factor(P, window, variant="raw", smooth_days=5):
    """单维度变体（相对 REV20 每次只改一个维度）：
    raw      — F = -(P_t/P_{t-w} - 1)                      基准
    volscale — F = -(P_t/P_{t-w} - 1) / σ_w               算子维度：波动率调整（去彩票股污染）
    smooth   — F = mean_{i<s}(F_raw_{t-i})                组合维度：s日平滑（降换手）
    """
    close_prev_w = P.apply(lambda s: _valid_bar_shift(s, window))
    F_raw = -1.0 * ((P / close_prev_w) - 1.0)
    if variant == "raw":
        return F_raw
    if variant == "volscale":
        rv = P.apply(lambda s: s.dropna().pct_change())
        sig = rv.apply(lambda s: s.rolling(window, min_periods=window).std()).reindex(P.index)
        return F_raw / sig
    if variant == "smooth":
        return F_raw.rolling(smooth_days, min_periods=smooth_days).mean()
    raise ValueError("unknown variant %s" % variant)


def variant_formula(variant, window, smooth_days=5):
    if variant == "raw":
        return FACTOR_EXPR.replace("close_prev_w", "close.shift(%d)" % window)
    if variant == "volscale":
        return "-1.0 * ((close / close.shift(%d)) - 1.0) / std(ret_1d, %d)" % (window, window)
    return "mean_{-1..-%d}( -1.0 * ((close / close.shift(%d)) - 1.0) )" % (smooth_days, window)


# ---------------------------------------------------------------- 评分层
def score_factor(F, R):
    """IC 序列：Spearman（=RankIC，主口径）+ Pearson（辅助）。"""
    Fv = F.to_numpy()
    Rnext = np.full_like(R, np.nan)
    Rnext[:-1] = R.to_numpy()[1:]                    # r_{T+1} = P_{T+1}/P_T - 1
    rankF = rank2d(Fv)
    rankR = rank2d(Rnext)
    ic_rank, n = row_corr(rankF, rankR)
    ic_pear, _ = row_corr(Fv, Rnext)
    ic = pd.DataFrame({"date": F.index, "ic": ic_rank, "ic_pearson": ic_pear, "n": n})
    ic = ic.dropna(subset=["ic"]).reset_index(drop=True)
    return ic, Fv, Rnext, rankF, rankR


def ic_stats(ic):
    x = ic["ic"].to_numpy()
    mean, std = x.mean(), x.std(ddof=1)
    return {
        "ic_mean": float(mean),
        "ic_std": float(std),
        "icir": float(mean / std) if std > 0 else np.nan,
        "t_stat": float(mean / (std / np.sqrt(len(x)))) if std > 0 else np.nan,
        "ic_win_rate": float((x > 0).mean()),
        "ic_pearson_mean": float(ic["ic_pearson"].mean()),
        "n_days": int(len(x)),
        "avg_xs_n": float(ic["n"].mean()),
    }


def group_analysis(F, Rnext):
    """10分组（按因子值升序，组1=过去涨最多/组10=过去跌最多），各组未来1日平均收益（全期聚合）。
    单调性得分 = Spearman(组序号, 组均收益)；反转因子预期得分→+1。"""
    Fv, Rv = F.to_numpy(), Rnext
    T = Fv.shape[0]
    grp_ret = np.full((T, N_GROUPS), np.nan)
    for t in range(T):
        row, ret = Fv[t], Rv[t]
        m = np.isfinite(row) & np.isfinite(ret)
        if m.sum() < MIN_XS:
            continue
        rr = ret[m][np.argsort(row[m], kind="stable")]     # 按因子升序排列的收益
        k = m.sum() // N_GROUPS
        if k < 5:
            continue
        grp_ret[t] = [rr[i * k:(i + 1) * k].mean() for i in range(N_GROUPS)]
    G = np.nanmean(grp_ret, axis=0)
    rk = pd.Series(np.arange(1, N_GROUPS + 1)).rank().to_numpy()
    rg = pd.Series(G).rank().to_numpy()
    mono = float(np.corrcoef(rk, rg)[0, 1])
    spread = float(G[-1] - G[0])                          # 组10-组1：反转因子应为正
    return {
        "group_mean_ret_bp": [round(x * 1e4, 3) for x in G],   # 基点/日
        "monotonicity_score": mono,
        "spread_g10_g1_bp": round(spread * 1e4, 3),
        "days_used": int(np.isfinite(grp_ret[:, 0]).sum()),
    }


def turnover_analysis(F, R, topk=TOPK):
    """多头组合（因子top10%等权）日换手，F11口径。
    停牌导致无法交易的持仓当日不计换手；组合收益按可交易持仓归一。"""
    Fv, Rv = F.to_numpy(), R.to_numpy()
    T, N = Fv.shape
    W = np.zeros((T, N))
    for t in range(T):
        row = Fv[t]
        m = np.isfinite(row)
        if m.sum() >= MIN_XS:
            k = max(int(np.floor(m.sum() * topk)), 5)
            idx = np.where(m)[0]
            sel = idx[np.argsort(-row[idx], kind="stable")][:k]   # 因子最高k只
            W[t, sel] = 1.0 / k
    tos = []
    for t in range(1, T):
        w_prev, w_cur, r = W[t - 1], W[t], Rv[t]
        tradable = np.isfinite(r)
        hw = np.where(tradable, w_prev, 0.0)
        s = hw.sum()
        if s <= 0:
            continue
        rp = float((hw * (1.0 + np.nan_to_num(r))).sum() / s - 1.0)
        nat = np.where(tradable, w_prev * (1.0 + np.nan_to_num(r)) / (1.0 + rp), 0.0)
        tos.append(0.5 * np.abs(w_cur - nat).sum())
    tos = np.array(tos, dtype=float)
    daily_mean = float(np.nanmean(tos))
    return {
        "turnover_daily_mean": daily_mean,
        "turnover_annualized": daily_mean * 252,
        "turnover_daily_median": float(np.nanmedian(tos)),
        "n_days": int(np.isfinite(tos).sum()),
    }


# ---------------------------------------------------------------- 反过拟合
def subsample_stability(ic):
    """F9.2 子样本稳定性：按自然年度切分，各年IC符号一致且 |IC_y| ≥ 50%×|IC_full|。"""
    ic = ic.copy()
    ic["year"] = ic["date"].str[:4]
    full = ic["ic"].mean()
    rows = []
    for y, g in ic.groupby("year"):
        m = float(g["ic"].mean())
        rows.append({"year": y, "n_days": int(len(g)), "ic_mean": round(m, 4),
                     "sign_ok": bool(np.sign(m) == np.sign(full)),
                     "mag_ok": bool(abs(m) >= 0.5 * abs(full))})
    return {"full_ic_mean": round(float(full), 4), "by_year": rows,
            "pass_sign": all(r["sign_ok"] for r in rows),
            "pass_mag": all(r["mag_ok"] for r in rows),
            "pass": bool(all(r["sign_ok"] for r in rows) and all(r["mag_ok"] for r in rows))}


def walk_forward(ic, train=252, test=63, step=63, fine_step=21):
    """F9.1 滚动样本外：训练252/测试63/步长63（互不重叠OOS段）；
    另用 step=21 细粒度滚动检测系统性衰减（后半段-前半段IC、时间斜率）。"""
    x = ic["ic"].to_numpy()
    d = pd.to_datetime(ic["date"])
    segs, start = [], 0
    while start + train + test <= len(x):
        oos = x[start + train:start + train + test]
        segs.append({"seg": len(segs) + 1,
                     "start": str(d.iloc[start + train].date()),
                     "end": str(d.iloc[start + train + test - 1].date()),
                     "ic_mean": round(float(np.mean(oos)), 4),
                     "icir": round(float(np.mean(oos) / np.std(oos, ddof=1)), 4)
                     if np.std(oos, ddof=1) > 0 else None,
                     "n": int(len(oos))})
        start += step
    fine, start = [], 0
    while start + train + test <= len(x):
        oos = x[start + train:start + train + test]
        fine.append(float(np.mean(oos)))
        start += fine_step
    if len(fine) >= 4:
        half = len(fine) // 2
        decay = float(np.mean(fine[half:]) - np.mean(fine[:half]))
        slope = float(np.polyfit(np.arange(len(fine)), fine, 1)[0])
    else:
        decay, slope = np.nan, np.nan
    arr = np.array([s["ic_mean"] for s in segs])
    sign_ok = bool(len(segs) >= 3 and all(np.sign(v) == np.sign(arr.mean()) for v in arr))
    return {
        "n_segments": len(segs),
        "segments": segs,
        "sign_consistency": sign_ok,
        "pooled_oos_ic_mean": round(float(arr.mean()), 4) if len(arr) else None,
        "pooled_oos_icir": round(float(arr.mean() / arr.std(ddof=1)), 4)
        if len(arr) > 1 and arr.std(ddof=1) > 0 else None,
        "late_minus_early_ic": round(decay, 4) if np.isfinite(decay) else None,
        "decay_slope_per_segment": round(slope, 5) if np.isfinite(slope) else None,
        "systematic_decay": bool(np.isfinite(decay) and decay < -0.005),
    }


def placebo_test(rankF, rankR, n_perm=200, seed=42):
    """F9 安慰剂检验：每日截面内随机打乱未来收益标签（破坏因子-收益对应关系），
    IC Mean 应回到 0 附近；报告零分布与 |实际IC| 在零分布中的分位。"""
    rng = np.random.default_rng(seed)
    T, N = rankR.shape
    null_means = np.empty(n_perm)
    for i in range(n_perm):
        idx = np.argsort(rng.random((T, N)), axis=1)
        Rp = np.take_along_axis(rankR, idx, axis=1)
        ic, _ = row_corr(rankF, Rp)
        null_means[i] = np.nanmean(ic)
    return {
        "n_perm": n_perm,
        "null_ic_mean": round(float(null_means.mean()), 5),
        "null_ic_std": round(float(null_means.std(ddof=1)), 5),
        "null_abs_mean": round(float(np.abs(null_means).mean()), 5),
        "null_max_abs": round(float(np.abs(null_means).max()), 5),
    }


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/csi500_hfq/csi500_hfq.parquet")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--variant", default="raw", choices=["raw", "volscale", "smooth"])
    ap.add_argument("--smooth-days", type=int, default=5)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    W = args.window
    V = args.variant

    panel = load_panel(args.panel)
    P, R = build_matrices(panel)
    age = listing_age(P)

    # 步骤1-2: 设计 + 语法验证
    syntax_validate(P, W, V, args.smooth_days)

    # 因子计算 + 上市年龄过滤 + 要求T+1有收益
    F = compute_factor(P, W, V, args.smooth_days)
    F = F.where(age >= MIN_AGE)
    F = F.where(R.shift(-1).notna())
    log("因子矩阵 %s，有效值占比 %.2f%%" % (F.shape, np.isfinite(F.to_numpy()).mean() * 100))

    # 步骤3: 评分
    ic, Fv, Rnext, rankF, rankR = score_factor(F, R)
    stats = ic_stats(ic)
    grp = group_analysis(F, Rnext)
    to = turnover_analysis(F, R)
    log("IC Mean=%.4f | ICIR=%.4f | t=%.2f | 单调性=%.4f | 年化换手=%.1f倍"
        % (stats["ic_mean"], stats["icir"], stats["t_stat"],
           grp["monotonicity_score"], to["turnover_annualized"]))

    # 步骤4: 反过拟合（三项全做）
    sub = subsample_stability(ic)
    wf = walk_forward(ic)
    pla = placebo_test(rankF, rankR)
    log("子样本: pass=%s | WF: %d段 符号一致=%s 衰减=%s | 安慰剂 null_mean=%.5f"
        % (sub["pass"], wf["n_segments"], wf["sign_consistency"],
           wf["systematic_decay"], pla["null_ic_mean"]))

    # 步骤5: 硬性阈值判定（单调性要求方向与IC一致）
    mono_sign_ok = np.sign(grp["monotonicity_score"]) == np.sign(stats["ic_mean"])
    th = {
        "ic_mean_abs_ge_0.03": bool(abs(stats["ic_mean"]) >= 0.03),
        "icir_abs_ge_0.5": bool(abs(stats["icir"]) >= 0.5),
        "monotonicity_ge_0.6_dir_ok": bool(abs(grp["monotonicity_score"]) >= 0.6 and mono_sign_ok),
        "turnover_le_20x": bool(to["turnover_annualized"] <= 20.0),
    }
    hard_pass = all(th.values())
    if hard_pass and sub["pass"] and wf["sign_consistency"] and not wf["systematic_decay"]:
        grade = "A"
    elif sum(th.values()) >= 3 and (sub["pass"] or wf["sign_consistency"]):
        grade = "B"
    elif sum(th.values()) >= 2:
        grade = "C"
    else:
        grade = "D"

    result = {
        "factor_id": "REV%d-%s-CSI500" % (W, V.upper() if V != "raw" else "RAW"),
        "formula": variant_formula(V, W, args.smooth_days),
        "universe": "中证500(000905)最新成分股，剔除上市<60有效交易日与停牌日",
        "signal_timing": "T日收盘后形成信号，预测T+1收益（F10无未来函数）",
        "panel": os.path.abspath(args.panel),
        "window": W,
        "variant": V,
        "run_time": NOW,
        "ic": stats,
        "groups": grp,
        "turnover": to,
        "thresholds": th,
        "hard_pass": hard_pass,
        "grade": grade,
        "antioverfit": {"subsample": sub, "walk_forward": wf, "placebo": pla},
    }
    tag = V if V == "raw" else "%s%d" % (V, args.smooth_days if V == "smooth" else W)
    out_json = os.path.join(args.out, "factor_rev%d_%s_result.json" % (W, tag))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    log("结果已写入 %s" % out_json)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
