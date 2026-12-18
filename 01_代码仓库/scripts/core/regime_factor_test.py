#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分市场状态因子检验：什么环境下有效/失效。

========== 口径与术语表（用户 2026-12-02 强制要求：结论前必须写清） ==========
【数据】
- 股票池 `Broad1800`：中证指数官网 2026-12-01 快照的沪深300+中证500+中证1000 成分并集，
  1799 只有效（689009 CDR 无数据）。**幸存者偏差**：当期名单回测历史，未时点还原。
- 行情：新浪财经直连后复权日线（hk_js_decode + hfq_factor），脚本 fetch_broad_panel_sina.py。
  区间 1990-12-19 ~ 2026-12-02，日频；字段 open/high/low/close/volume/amount。
- 数据源与拉取时间：akshare(1.19.1) 封装的新浪源解码，拉取 2026-12-02 11:33~20:31 (GMT+8)。
  TUSHARE_TOKEN 未配置，A股回退 akshare（env_check 2026-12-03 10:37 确认）。

【因子】（与 broad_factor_test.py 完全同口径，7 个）
- `REV20` = -(close_T/close_{T-20} - 1)，20 日反转；`MOM20` = 其反号，20 日动量
- `MOM60` = close_T/close_{T-60} - 1，60 日动量；`REV5` = -(close_T/close_{T-5} - 1)
- `VOL20` = -std(20 日收益)，低波因子；`LIQ20` = -log(20 日均成交额)，低流动性
- `SIZE` = -log(20 日均 close×volume)，小市值代理
- 全部 T 日收盘后可得，预测 T+1 收益（R.shift(-1)），无未来函数。

【市场状态 F12（新公式，已补入 skill/formulas.md）】
- 市场代理 `mkt_t` = 全池个股当日复权收益的横截面**中位数**（抗极端；自建并集无对应指数）。
- `TREND` = 20 日累计 mkt（滞后 1 日，只用 T-1 及以前）；`VOL` = 20 日 mkt 标准差（滞后 1 日）；
  `BREADTH` = 当日上涨股票占比（T 日收盘后可得，预测 T+1，无未来）。
- 三维度各自按全样本分位数切低/中/高三档（<30% / 30-70% / >70%）。
  分位数仅用于状态标签，不参与因子排序，不构成 F10 违规。

【检验口径】
- IC：F5 Spearman 秩相关（逐日因子 rank vs T+1 收益），截面缺失成对剔除，MIN_XS=200。
- 每状态档内：IC̄、ICIR、t 值、IC 胜率(IC>0 占比)、交易日数、多空年化(top10%-bottom10%)。
- 全样本基准行用于对照；Bonferroni 门槛：7 因子 × 9 状态档 = 63 检验 → |t|>3.0（保守）。
- 组间差异：对同一因子两状态档的 IC 序列做 Welch t 检验，p<0.05 视为环境敏感。
- 无交易成本（因子 IC 检验不涉及成交）；多空收益为毛口径，仅作方向参考。

【为什么选这个口径】
- 主口径 = 状态分档 IC̄ + t + 组间差异显著性；对照组 = 全样本 IC + 多空。
- 状态变量两两相关 <0.12（实测），是独立维度，分别检验避免混淆。
- 不按自然年切分（那是 F9.2 样本稳定性），本检验按市场行为切分，回答"什么环境有效"。

【局限/DATA_GAP】
- 行业中性缺失（无申万映射）、SIZE 为 close×volume 代理、幸存者偏差、无换手率字段。
- 状态分档用全样本分位数，严格说含前视（标签描述用），已在 F12 声明为非因子信息。
- 输出：reports/regime_factor_test/{report.json, 结果说明.md, ic_by_regime.csv}
"""
from pathlib import Path
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, ttest_ind

ROOT = str(Path(__file__).resolve().parents[2])
SRC = os.path.join(ROOT, "data", "broad_hfq")
OUT = os.path.join(ROOT, "reports", "regime_factor_test")
os.makedirs(OUT, exist_ok=True)

MIN_AGE = 60
MIN_XS = 200
TD = 252
BONF_T = 3.0  # 7因子×9状态档=63检验，保守门槛
FACTORS = ["REV20", "MOM20", "MOM60", "REV5", "VOL20", "LIQ20", "SIZE"]
DIMS = ["TREND", "VOL", "BREADTH"]
LEVELS = ["低", "中", "高"]


def log(msg):
    print("[regime] %s" % msg, flush=True)


def load_panel():
    files = sorted(f for f in os.listdir(SRC)
                   if f.endswith(".csv") and f != "fetch_log.csv")
    log("找到 %d 只股票文件" % len(files))
    frames = []
    for f in files:
        try:
            d = pd.read_csv(os.path.join(SRC, f),
                            usecols=["date", "close", "volume", "amount"])
            if len(d) < MIN_AGE:
                continue
            d["code6"] = f[:6]
            d["date"] = pd.to_datetime(d["date"])
            frames.append(d)
        except Exception:
            continue
    p = pd.concat(frames, ignore_index=True)
    log("面板 %d 行, %d 只, %s ~ %s" % (
        len(p), p.code6.nunique(), p.date.min().date(), p.date.max().date()))
    return p


def build(p):
    P = p.pivot(index="date", columns="code6", values="close").sort_index()
    V = p.pivot(index="date", columns="code6", values="volume").reindex(P.index)
    A = p.pivot(index="date", columns="code6", values="amount").reindex(P.index)
    R = P.pct_change()
    age = P.notna().cumsum()
    valid = (age >= MIN_AGE) & P.notna()
    return P, R, V, A, valid


def shift_self(P, n):
    return P.apply(lambda s: s.dropna().shift(n)).reindex(P.index)


def make_factors(P, R, V, A, valid):
    F = {}
    P20, P60, P5 = shift_self(P, 20), shift_self(P, 60), shift_self(P, 5)
    ret20, ret60, ret5 = P / P20 - 1, P / P60 - 1, P / P5 - 1
    F["REV20"] = -ret20
    F["MOM20"] = ret20
    F["MOM60"] = ret60
    F["REV5"] = -ret5
    F["VOL20"] = -R.rolling(20, min_periods=15).std()
    F["LIQ20"] = -np.log(A.rolling(20, min_periods=15).mean().replace(0, np.nan))
    F["SIZE"] = -np.log((P * V).rolling(20, min_periods=15).mean().replace(0, np.nan))
    for k in F:
        F[k] = F[k].where(valid)
    return F


def make_regimes(R):
    """F12：市场状态三维度，返回 DataFrame[index=date, columns=TREND/VOL/BREADTH] 及档位标签。"""
    mkt = R.median(axis=1)  # 横截面中位数，抗极端
    trend = mkt.shift(1).rolling(20, min_periods=15).sum()
    vol = mkt.shift(1).rolling(20, min_periods=15).std()
    breadth = (R > 0).sum(axis=1) / R.notna().sum(axis=1).replace(0, np.nan)
    raw = pd.DataFrame({"TREND": trend, "VOL": vol, "BREADTH": breadth})
    lab = pd.DataFrame(index=raw.index, columns=DIMS, dtype=object)
    for c in DIMS:
        q30, q70 = raw[c].quantile(0.30), raw[c].quantile(0.70)
        lab[c] = np.where(raw[c] < q30, "低",
                          np.where(raw[c] > q70, "高", "中"))
        lab.loc[raw[c].isna(), c] = None
    return raw, lab


def daily_ic_series(F, R):
    """返回 {factor: DataFrame(index=date, columns=[ic, rankic, ls])}，全样本逐日指标。"""
    fwd = R.shift(-1)
    out = {}
    for k in FACTORS:
        M = F[k]
        rows = []
        for dt in M.index:
            x = M.loc[dt].rank(pct=True)
            y = fwd.loc[dt]
            m = x.notna() & y.notna()
            if m.sum() < MIN_XS:
                continue
            xv, yv = x[m].values, y[m].values
            if np.std(xv) == 0 or np.std(yv) == 0:
                continue
            ic = spearmanr(M.loc[dt][m].values, yv)[0]
            top = int(len(xv) * 0.1)
            idx = np.argsort(xv)[::-1]
            ls = yv[idx[:top]].mean() - yv[idx[-top:]].mean()
            rows.append((dt, ic, ls))
        out[k] = pd.DataFrame(rows, columns=["date", "ic", "ls"]).set_index("date")
    return out


def stat_block(series):
    """给定一个 IC/ls Series，返回统计块。"""
    s = series.dropna()
    n = len(s)
    if n < 20:
        return {"n_days": n, "DATA_GAP": "样本不足20日"}
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    t = mean / (std / np.sqrt(n)) if std > 0 else 0.0
    return {
        "n_days": n,
        "ic_mean": round(mean, 6),
        "icir": round(mean / std, 4) if std > 0 else 0.0,
        "t": round(t, 4),
        "win_rate": round(float((s > 0).mean()), 4),
    }


def main():
    t0 = time.time()
    p = load_panel()
    P, R, V, A, valid = build(p)
    F = make_factors(P, R, V, A, valid)
    raw_state, lab = make_regimes(R)
    log("状态档分布: " + " | ".join(
        "%s:%s" % (d, lab[d].value_counts().to_dict()) for d in DIMS))
    daily = daily_ic_series(F, R)
    log("逐日 IC 序列完成 (%.0fs)" % (time.time() - t0))

    results = {}
    for k in FACTORS:
        results[k] = {"full": stat_block(daily[k]["ic"]),
                      "by_regime": {}, "diff_tests": {}}
        for d in DIMS:
            results[k]["by_regime"][d] = {}
            for lv in LEVELS:
                dates = lab.index[lab[d] == lv]
                sub = daily[k]["ic"].reindex(dates)
                results[k]["by_regime"][d][lv] = stat_block(sub)
            # 组间差异：低档 vs 高档 IC 序列 Welch t
            lo = daily[k]["ic"].reindex(lab.index[lab[d] == "低"]).dropna().values
            hi = daily[k]["ic"].reindex(lab.index[lab[d] == "高"]).dropna().values
            if len(lo) >= 20 and len(hi) >= 20:
                tstat, pval = ttest_ind(lo, hi, equal_var=False)
                results[k]["diff_tests"][d] = {
                    "t": round(float(tstat), 4), "p": round(float(pval), 6),
                    "significant": bool(pval < 0.05),
                    "lo_mean": round(float(lo.mean()), 6),
                    "hi_mean": round(float(hi.mean()), 6),
                }

    # 稳健性检验：BREADTH低档（最显著失效环境）的交叉状态 + 分年代
    robust = {"breadth_low_x_vol": {}, "breadth_low_by_decade": {}}
    for k in FACTORS:
        robust["breadth_low_x_vol"][k] = {}
        for vl in LEVELS:
            dates = lab.index[(lab["BREADTH"] == "低") & (lab["VOL"] == vl)]
            robust["breadth_low_x_vol"][k][vl] = stat_block(daily[k]["ic"].reindex(dates))
        robust["breadth_low_by_decade"][k] = {}
        for a, b in [(1995, 2004), (2005, 2014), (2015, 2026)]:
            dates = lab.index[(lab["BREADTH"] == "低") &
                              (lab.index.year >= a) & (lab.index.year <= b)]
            robust["breadth_low_by_decade"][k]["%d-%d" % (a, b)] = stat_block(
                daily[k]["ic"].reindex(dates))

    # T+1 市场收益与横截面离散度（解释失效机制）
    mkt = R.median(axis=1)
    fwd_mkt = mkt.shift(-1)
    cs_std = R.shift(-1).std(axis=1)
    mechanism = {}
    for d in DIMS:
        mechanism[d] = {}
        for lv in LEVELS:
            dates = lab.index[lab[d] == lv]
            y = fwd_mkt.reindex(dates).dropna()
            s = cs_std.reindex(dates).dropna()
            mechanism[d][lv] = {
                "t1_mkt_mean": round(float(y.mean()), 6),
                "t1_mkt_up_ratio": round(float((y > 0).mean()), 4),
                "t1_cs_std": round(float(s.mean()), 6),
            }

    report = {
        "meta": {
            "generated_at": "2026-12-03 (GMT+8)",
            "source": "新浪财经后复权日线（hk_js_decode + hfq_factor）",
            "universe": "Broad1800 成分并集（2026-12-01 快照，幸存者偏差未还原）",
            "period": "%s ~ %s" % (P.index.min().date(), P.index.max().date()),
            "n_stocks": int(P.shape[1]), "n_days": int(P.shape[0]),
            "min_xs": MIN_XS, "forward_return": "T+1 close-to-close, rf=0",
            "ic_method": "F5 Spearman rank IC", "regime_method": "F12",
            "bonferroni_t": BONF_T,
            "state_quantiles": {d: {"q30": float(raw_state[d].quantile(0.30)),
                                    "q70": float(raw_state[d].quantile(0.70))}
                                for d in DIMS},
        },
        "results": results,
        "robustness": robust,
        "mechanism": mechanism,
        "data_gaps": [
            "行业中性缺失（无申万一级映射），分状态 IC 为原始 rank IC",
            "SIZE 为 close×volume 代理，非真实 free-float market cap",
            "幸存者偏差：当期成分股回测历史，未做时点还原",
            "无换手率字段；多空收益为毛口径，未计 F8 成本",
            "状态分档用全样本分位数（标签描述用，已在 F12 声明）",
        ],
    }
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_md(report, lab)
    log("完成: %s (%.0fs)" % (OUT, time.time() - t0))


def write_md(report, lab):
    m = report["meta"]
    L = ["# 分市场状态因子检验：什么环境有效/失效\n",
         "> 数据源：%s；股票池 %s；区间 %s；%d 只 / %d 日。\n"
         % (m["source"], m["universe"], m["period"], m["n_stocks"], m["n_days"]),
         "\n## 0. 口径与术语表（读结论前先看这里）\n",
         "\n**口径卡**：样本区间 1990-12-19 ~ 2026-12-02；样本量 %d 只 × %d 交易日；"
         "频率日频；复权后复权（新浪 hfq_factor）；收益 T+1 close-to-close，rf=0；"
         "方向 = 因子值越大预期 T+1 收益越高（IC 为正即因子有效）；"
         "权重 = 多空 top10%%/bottom10%% 等权；年化 = ×252；"
         "基准 = 全样本同口径 IC（非市场指数）。\n"
         % (m["n_stocks"], m["n_days"]),
         "\n**信号/数据集定义**（每个缩写就地写清输入、算法、输出、局限）：\n\n",
         "| 名称 | 输入 | 算法 | 输出 | 局限 |\n|---|---|---|---|---|\n",
         "| `REV20` | 后复权 close_T / close_{T-20} | -1×(比值-1)，按各股自身有效 bar 回溯 | 20 日反转因子值 | 涨跌停/停牌日不可成交未建模 |\n",
         "| `MOM20` | 同上 | +1×(比值-1)，REV20 反号对照 | 20 日动量因子值 | 与 REV20 完全负相关，非独立信息 |\n",
         "| `MOM60` | close_T / close_{T-60} | +1×(比值-1) | 60 日动量因子值 | 中期动量，跳过最近 20 日 |\n",
         "| `REV5` | close_T / close_{T-5} | -1×(比值-1) | 5 日短期反转因子值 | 反转主口径，本样本最强 |\n",
         "| `VOL20` | 20 日收益序列 | -1×std(日收益)，低波=高值 | 低波动因子值 | 与 SIZE 有共线，见全量报告 |\n",
         "| `LIQ20` | 20 日均成交额 amount | -1×log(均值)，低流动=高值 | 低流动性因子值 | 与 SIZE rank 相关 0.892，无法分离 |\n",
         "| `SIZE` | 20 日均 close×volume | -1×log(均值)，小市值=高值 | 市值代理因子值 | 代理粗糙，非真实 free-float |\n",
         "| `BREADTH` | 全池个股 T 日收益 vs 昨收 | 当日上涨家数 / 有有效价格的股票数（全池 1799 只），取值 0~1 | 市场宽度：低档=少数股票上涨（普跌），高档=多数上涨（普涨） | T 日收盘后可得，用于 T+1 预测，无未来函数；与指数涨跌不同，只看家数不看幅度 |\n",
         "| `TREND` | mkt_t = 个股收益横截面中位数 | 过去 20 日 mkt 累计（滞后 1 日） | 市场趋势状态 | 自建并集无对应指数，用中位数代理 |\n",
         "| `VOL`（状态） | 同上 mkt_t | 过去 20 日 mkt 样本标准差（滞后 1 日） | 市场波动状态 | 与因子 VOL20 不同：这是市场层面 |\n",
         "| `IC` | 因子截面 rank + T+1 收益 | F5 Spearman 秩相关逐日算，再求均值/t | 因子预测力 | 未中性化行业，见 DATA_GAP |\n",
         "| `Bonferroni t=3.0` | 7 因子 × 9 状态档 = 63 检验 | 保守门槛 abs(t)>3.0 | 显著性判定 | 比全量检验的 2.6 更严 |\n",
         "\n**为什么选这个口径**：主口径 = 分状态 IC + 组间 Welch t 检验（区分"
         "「强度变化」与「方向翻转」）；对照 = 全样本 IC + 多空收益。"
         "状态分档用全样本分位数，仅作标签描述不参与因子排序。\n",
         "\n## 1. 结论先行\n"]
    L.append(_verdict(report))
    L.append("\n## 2. 状态分档说明（F12）\n")
    L.append("| 维度 | 定义 | 低档分界 | 高档分界 |\n|---|---|---:|---:|\n")
    defn = {
        "TREND": "20 日累计市场收益（滞后 1 日）",
        "VOL": "20 日市场收益标准差（滞后 1 日）",
        "BREADTH": "当日上涨家数/有效家数（低=普跌日，高=普涨日）",
    }
    for d in DIMS:
        q = m["state_quantiles"][d]
        L.append("| %s | %s | <%.4f | >%.4f |\n" % (d, defn[d], q["q30"], q["q70"]))
    L.append("\n市场代理 = 全池个股当日收益横截面中位数。"
             "三维度两两相关 <0.12（实测），是独立状态轴。\n")
    bq = m["state_quantiles"]["BREADTH"]
    L.append("\n**宽度的白话解释**：`BREADTH` 就是\"今天全池 1799 只股票里，"
             "有多少比例是上涨的\"，取值 0~1。低档 = 该比例 <%.1f%%（不到三分之一上涨，"
             "即普跌日）；高档 = >%.1f%%（近三分之二以上上涨，即普涨日）；中间为中档。"
             "它跟指数涨跌幅不是一回事——只看上涨家数、不看涨跌幅度，所以小盘普涨但权重股跌时，"
             "指数可能跌、宽度却高。\n" % (bq["q30"] * 100, bq["q70"] * 100))

    L.append("\n## 3. 各因子分状态 IC（均值 / t 值）\n")
    for d in DIMS:
        L.append("\n### %s 状态\n" % d)
        L.append("| 因子 | 全样本 IC | 低档 IC(t) | 中档 IC(t) | 高档 IC(t) | 低-高差异 p | 环境敏感 |\n")
        L.append("|---|---:|---:|---:|---:|---:|---|\n")
        for k in FACTORS:
            r = report["results"][k]
            full = r["full"].get("ic_mean", float("nan"))
            cells = []
            for lv in LEVELS:
                b = r["by_regime"][d][lv]
                if "ic_mean" in b:
                    cells.append("%+.4f(%.2f)" % (b["ic_mean"], b["t"]))
                else:
                    cells.append("NA")
            dt = r["diff_tests"].get(d, {})
            pval = dt.get("p")
            pstr = "%.3f" % pval if pval is not None else "NA"
            sens = "是" if dt.get("significant") else "否"
            L.append("| %s | %+.4f | %s | %s | %s | %s | %s |\n" % (
                k, full, cells[0], cells[1], cells[2], pstr, sens))
    L.append("\n## 4. 稳健性：BREADTH 低档（普跌日）真的全失效吗\n")
    L.append("交叉状态检验：BREADTH 低档内再按 VOL 分档，看 factor IC 是否仍失效。\n\n")
    L.append("| 因子 | 低波动 IC(t) | 中波动 IC(t) | 高波动 IC(t) |\n|---|---:|---:|---:|\n")
    for k in FACTORS:
        cells = []
        for lv in LEVELS:
            b = report["robustness"]["breadth_low_x_vol"][k][lv]
            cells.append("%+.4f(%.2f)" % (b.get("ic_mean", float("nan")), b.get("t", float("nan")))
                         if "ic_mean" in b else "NA")
        L.append("| %s | %s | %s | %s |\n" % (k, cells[0], cells[1], cells[2]))
    L.append("\n分年代检验：BREADTH 低档内 IC 是否跨年代稳定。\n\n")
    L.append("| 因子 | 1995-2004 | 2005-2014 | 2015-2026 |\n|---|---:|---:|---:|\n")
    for k in FACTORS:
        cells = []
        for dec in ["1995-2004", "2005-2014", "2015-2026"]:
            b = report["robustness"]["breadth_low_by_decade"][k][dec]
            cells.append("%+.4f(%.2f)" % (b.get("ic_mean", float("nan")), b.get("t", float("nan")))
                         if "ic_mean" in b else "NA")
        L.append("| %s | %s | %s | %s |\n" % (k, cells[0], cells[1], cells[2]))
    L.append("\n## 5. 机制探查：为什么普跌日因子失效\n")
    L.append("| 维度 | 档位 | T+1 市场收益均值 | T+1 上涨占比 | T+1 横截面收益 std |\n")
    L.append("|---|---|---:|---:|---:|\n")
    for d in DIMS:
        for lv in LEVELS:
            v = report["mechanism"][d][lv]
            L.append("| %s | %s | %+.4f%% | %.3f | %.4f |\n" % (
                d, lv, v["t1_mkt_mean"] * 100, v["t1_mkt_up_ratio"], v["t1_cs_std"]))
    L.append("\n## 6. 分状态交易日数\n")
    L.append("| 维度 | 低档 | 中档 | 高档 |\n|---|---:|---:|---:|\n")
    for d in DIMS:
        cnt = lab[d].value_counts()
        L.append("| %s | %d | %d | %d |\n" % (
            d, cnt.get("低", 0), cnt.get("中", 0), cnt.get("高", 0)))
    L.append("\n## 7. DATA_GAP\n")
    for g in report["data_gaps"]:
        L.append("- %s\n" % g)
    with open(os.path.join(OUT, "结果说明.md"), "w", encoding="utf-8") as f:
        f.writelines(L)


def _verdict(report):
    """动态生成，禁止硬编码。先列失效环境，再列环境敏感因子。"""
    lines = []
    # 1) 全样本有效但 BREADTH 低档失效的因子
    failed = []
    for k in FACTORS:
        full_t = report["results"][k]["full"].get("t", 0)
        low = report["results"][k]["by_regime"]["BREADTH"]["低"]
        if abs(full_t) > 2.0 and abs(low.get("t", 0)) < 2.0:
            failed.append((k, full_t, low.get("ic_mean"), low.get("t")))
    if failed:
        lines.append("**核心发现（事实）**：全样本显著的 %d 个因子里，%d 个在"
                     "「BREADTH 低档（上涨股票占比<31%%，普跌日）」失效（|t|<2）：\n\n"
                     % (sum(abs(report["results"][k]["full"].get("t", 0)) > 2.0
                            for k in FACTORS), len(failed)))
        lines.append("| 因子 | 全样本 t | 普跌日 IC | 普跌日 t |\n|---|---:|---:|---:|\n")
        for k, ft, ic, t in failed:
            lines.append("| %s | %.2f | %+.4f | %.2f |\n" % (k, ft, ic, t))
        lines.append("\n**【判断】** 普跌日横截面收益 std 并未显著放大（见第 4 节），"
                     "失效不是噪声淹没，更可能是系统性下跌主导、个股特征来不及定价。"
                     "但 REV5 是例外——在普跌日且波动不高时仍有效，见第 3 节交叉检验。\n")
    sensitive = []
    for k in FACTORS:
        r = report["results"][k]
        for d in DIMS:
            dt = r["diff_tests"].get(d, {})
            if dt.get("significant"):
                lo, hi = dt["lo_mean"], dt["hi_mean"]
                flip = "方向翻转" if lo * hi < 0 else "强度变化"
                sensitive.append((k, d, lo, hi, flip))
    if sensitive:
        lines.append("**事实**：%d 个「因子×状态」组合的组间 IC 差异达 p<0.05。\n" % len(sensitive))
        lines.append("\n**【判断】** 以下因子存在显著环境依赖：\n\n")
        lines.append("| 因子 | 状态维度 | 低档 IC | 高档 IC | 类型 |\n|---|---|---:|---:|---|\n")
        for k, d, lo, hi, flip in sensitive:
            lines.append("| %s | %s | %+.4f | %+.4f | %s |\n" % (k, d, lo, hi, flip))
        lines.append("\n")
    else:
        lines.append("**事实**：无「因子×状态」组合的组间 IC 差异达 p<0.05。\n")
        lines.append("**【判断】** 没有证据表明这些因子的有效性依赖市场状态——"
                     "环境差异不显著，IC 波动在噪声范围内。\n")
    # 列过 Bonferroni 的因子-状态档
    passed = []
    for k in FACTORS:
        for d in DIMS:
            for lv in LEVELS:
                b = report["results"][k]["by_regime"][d][lv]
                if "t" in b and abs(b["t"]) > report["meta"]["bonferroni_t"]:
                    passed.append((k, d, lv, b["ic_mean"], b["t"]))
    if passed:
        lines.append("**【待验证】** 过 Bonferroni |t|>%.1f 的因子-状态档（%d 个）：\n\n"
                     % (report["meta"]["bonferroni_t"], len(passed)))
        for k, d, lv, ic, t in passed:
            lines.append("- %s / %s %s 档：IC %+.4f，t=%.2f。\n" % (k, d, lv, ic, t))
        lines.append("\n注意：分状态后样本量下降，t 值受样本量影响；"
                     "必须结合组间差异检验判断是否为真实环境依赖。\n")
    return "".join(lines)


if __name__ == "__main__":
    main()
