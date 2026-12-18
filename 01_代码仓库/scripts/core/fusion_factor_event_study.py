#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
"""
=============================================================================
2023 A股业绩预告「五因子融合因子」事件研究 + 20日动量基准对比
=============================================================================
输入文件（严格使用附件文件名与表头，不重命名任何列）：
  1) data_full_五因子标注.csv
     表头: row_id, stock_code, ann_date, publish_time, signal_available_time,
           direction, strength, Surprise_Score, Purity_Score, Tail_Risk_Flag, data_source
  2) event_full_stocks_2023.csv
     表头: date, open, close, volume, ticker

口径（先钉死再计算，全部写进输出报告）：
  · 代码对齐: stock_code -> zfill(6) 后与 ticker 匹配（标注表无前导零，交易表有）
  · 入场日/入场价:
      - data_source=正文 且 signal_available_time 非空 -> 该时点当日开盘 open 买入
        （signal_available_time 语义为 09:30，开盘时刻可知，无前视）
      - data_source=结构化（signal_available_time 空）-> ann_date 之后第一个交易日 open 买入
        （保守假设公告日盘后可知，次日入场）
  · 前瞻收益: fwd_N = close[entry+N] / open[entry] - 1，N ∈ {5,20,60}，默认20
  · 融合因子（默认权重，可改）:
        dir_score  = {positive:+1, neutral:0, negative:-1}
        str_weight = {strong:1.0, medium:0.6, weak:0.3}
        SURPRISE / PURITY 按原值 {-1,0,1}（经验证与 direction 非完全同向，作独立维度）
        TAIL 惩罚 flag=1 扣 0.5
        FUSION = dir*str_w + W_SUR*Surprise + W_PUR*Purity - W_TAIL*Tail
        再对 FUSION 做全样本 zscore -> FUSION_z（用于 IC / 分组，避免量纲问题）
  · 20日动量基准: MOM20 = close[entry] / close[entry-20] - 1
        （与融合因子用同一批事件、同一入场日、同一持有期，保证可比）
  · IC  = Pearson(FUSION_z, fwd_N) 的截面均值；RankIC = Spearman 相同
        主口径 = pooled（全事件合并）；辅助口径 = 逐日截面（仅截面数 >= MIN_CS 的交易日）
  · 选股收益 = 按因子值分 5 组的多空价差（top20% - bottom20%）+ 各组均值（单调性）

运行:
  python3 \
      scripts/fusion_factor_event_study.py --hold 20 --out reports/fusion_event_2023
=============================================================================
"""
import os
import json
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ 字体
for _f in ["Arial Unicode MS", "PingFang SC", "Heiti TC", "Songti SC"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ------------------------------------------------------------------ 常量：严格照抄附件的文件名与表头
LABEL_FILE = "data_full_五因子标注.csv"
TRADE_FILE = "event_full_stocks_2023.csv"

LABEL_COLS = ["row_id", "stock_code", "ann_date", "publish_time", "signal_available_time",
              "direction", "strength", "Surprise_Score", "Purity_Score", "Tail_Risk_Flag", "data_source"]
TRADE_COLS = ["date", "open", "close", "volume", "ticker"]

DIR_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
STR_WEIGHT = {"strong": 1.0, "medium": 0.6, "weak": 0.3}
W_SUR, W_PUR, W_TAIL = 0.5, 0.5, 0.5      # 融合权重（改这里即可做单维度实验）

MIN_CS = 5                                  # 逐日截面 IC 的最小股票数
HOLD_DEFAULT = 20
N_GROUPS = 5


def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------ 数据加载与校验
def load_data(label_path, trade_path):
    lab = pd.read_csv(label_path, dtype={"stock_code": str})
    trd = pd.read_csv(trade_path, dtype={"ticker": str})

    missing_l = [c for c in LABEL_COLS if c not in lab.columns]
    missing_t = [c for c in TRADE_COLS if c not in trd.columns]
    if missing_l or missing_t:
        raise RuntimeError("附件缺少表头列: 标注=%s 交易=%s" % (missing_l, missing_t))

    # 只保留附件里的列，绝不新增/重命名原始字段；派生列单独命名
    lab = lab[LABEL_COLS].copy()
    trd = trd[TRADE_COLS].copy()

    lab["code6"] = lab["stock_code"].str.zfill(6)      # 派生列：补零对齐
    lab["ann_dt"] = pd.to_datetime(lab["ann_date"], errors="coerce")
    lab["avail_dt"] = pd.to_datetime(lab["signal_available_time"], errors="coerce")
    lab["avail_date"] = lab["avail_dt"].dt.normalize()

    trd["date"] = trd["date"].astype(str)
    trd = trd.sort_values(["ticker", "date"]).reset_index(drop=True)
    trd["pos"] = trd.groupby("ticker").cumcount()      # 派生列：个股交易日序号
    for c in ["open", "close", "volume"]:
        trd[c] = pd.to_numeric(trd[c], errors="coerce")

    return lab, trd


# ------------------------------------------------------------------ 融合因子
def build_fusion(lab):
    d = lab["direction"].map(DIR_SCORE)
    s = lab["strength"].map(STR_WEIGHT)
    if d.isna().any() or s.isna().any():
        raise RuntimeError("direction/strength 出现未映射取值，请核对表头取值域")

    raw = (d.values * s.values
           + W_SUR * lab["Surprise_Score"].values
           + W_PUR * lab["Purity_Score"].values
           - W_TAIL * lab["Tail_Risk_Flag"].values)
    lab = lab.copy()
    lab["FUSION_raw"] = raw
    lab["FUSION_z"] = (raw - np.nanmean(raw)) / np.nanstd(raw)
    return lab


# ------------------------------------------------------------------ 入场日与前瞻收益
def build_events(lab, trd, hold):
    tickers = set(trd["ticker"].unique())
    all_dates = sorted(trd["date"].unique())

    # 每只股票: date -> pos 映射
    pos_map = {(r.ticker, r.date): int(r.pos) for r in trd.itertuples(index=False)}
    close_by = {t: g.set_index("date")["close"].to_dict() for t, g in trd.groupby("ticker")}
    open_by = {t: g.set_index("date")["open"].to_dict() for t, g in trd.groupby("ticker")}
    maxpos = trd.groupby("ticker")["pos"].max().to_dict()

    rows = []
    for r in lab.itertuples(index=False):
        if r.code6 not in tickers:
            continue
        # 入场日
        if pd.notna(r.avail_date):
            candidates = [x for x in all_dates if x >= r.avail_date.strftime("%Y-%m-%d")]
        else:
            candidates = [x for x in all_dates if x > r.ann_dt.strftime("%Y-%m-%d")]
        if not candidates:
            continue
        entry_date = candidates[0]
        p = pos_map.get((r.code6, entry_date))
        if p is None or p + hold > maxpos[r.code6]:
            continue

        cmap, omap = close_by[r.code6], open_by[r.code6]
        entry_open = omap[entry_date]
        if not np.isfinite(entry_open) or entry_open <= 0:
            continue
        fwd = cmap.get(all_dates[p + hold], np.nan) / entry_open - 1.0
        if not np.isfinite(fwd):
            continue

        # 20日动量（与融合因子同一入场日）
        mom = np.nan
        if p - 20 >= 0:
            p256 = cmap.get(all_dates[p - 20], np.nan)
            if np.isfinite(p256) and p256 > 0:
                mom = cmap[entry_date] / p256 - 1.0

        # 当日收益（入场日 open->close，用于参考）
        r_day = cmap[entry_date] / entry_open - 1.0

        rows.append({
            "row_id": r.row_id, "code6": r.code6, "entry_date": entry_date,
            "data_source": r.data_source, "direction": r.direction,
            "FUSION_z": r.FUSION_z, "FUSION_raw": r.FUSION_raw,
            "MOM20": mom, "fwd": fwd, "ret_entry_day": r_day,
        })

    ev = pd.DataFrame(rows)
    return ev


# ------------------------------------------------------------------ IC / RankIC
def safe_corr(x, y, method="pearson"):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    if np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return np.nan
    return st.pearsonr(x[m], y[m])[0] if method == "pearson" else st.spearmanr(x[m], y[m])[0]


def ic_analysis(ev, factor_col):
    f, r = ev[factor_col].values, ev["fwd"].values
    out = {
        "pooled_ic": safe_corr(f, r, "pearson"),
        "pooled_rankic": safe_corr(f, r, "spearman"),
        "n_events": int(np.isfinite(f).sum()),
    }
    # 逐日截面
    daily = []
    for d, g in ev.groupby("entry_date"):
        if len(g) >= MIN_CS:
            ic = safe_corr(g[factor_col].values, g["fwd"].values, "pearson")
            rk = safe_corr(g[factor_col].values, g["fwd"].values, "spearman")
            if np.isfinite(ic):
                daily.append({"date": d, "ic": ic, "rankic": rk, "n": len(g)})
    ddf = pd.DataFrame(daily)
    if len(ddf):
        out.update({
            "daily_ic_mean": ddf["ic"].mean(),
            "daily_ic_ir": ddf["ic"].mean() / ddf["ic"].std() if ddf["ic"].std() > 0 else np.nan,
            "daily_rankic_mean": ddf["rankic"].mean(),
            "daily_rankic_ir": (ddf["rankic"].mean() / ddf["rankic"].std()
                                if ddf["rankic"].std() > 0 else np.nan),
            "n_valid_days": len(ddf),
        })
    else:
        out.update({"daily_ic_mean": np.nan, "daily_ic_ir": np.nan,
                    "daily_rankic_mean": np.nan, "daily_rankic_ir": np.nan,
                    "n_valid_days": 0})
    return out, ddf


# ------------------------------------------------------------------ 分组收益 / 多空
def group_returns(ev, factor_col, n_groups=N_GROUPS):
    d = ev[np.isfinite(ev[factor_col]) & np.isfinite(ev["fwd"])].copy()
    if len(d) < n_groups * 2:
        return {}, d
    d["grp"] = pd.qcut(d[factor_col], n_groups, labels=False, duplicates="drop")
    g = d.groupby("grp")["fwd"].agg(["mean", "median", "count"])
    top = g["mean"].iloc[-1]
    bot = g["mean"].iloc[0]
    spread = top - bot
    tstat = np.nan
    ls = d[d["grp"] == g.index[-1]]["fwd"].values - bot  # 近似多空序列
    if len(ls) > 2 and np.nanstd(ls) > 0:
        tstat = np.nanmean(ls) / (np.nanstd(ls) / np.sqrt(len(ls)))
    return {
        "group_mean": g["mean"].tolist(),
        "group_count": g["count"].astype(int).tolist(),
        "top_minus_bottom": float(spread),
        "t_stat_approx": float(tstat),
        "n_events": int(len(d)),
    }, d


def time_series_ls(ev, factor_col, n_groups=N_GROUPS):
    """逐日截面多空收益（只取截面数>=MIN_CS的交易日），用于画累计曲线。"""
    rows = []
    for d, g in ev.groupby("entry_date"):
        if len(g) < MIN_CS:
            continue
        g = g[np.isfinite(g[factor_col]) & np.isfinite(g["fwd"])]
        if len(g) < MIN_CS:
            continue
        try:
            bins = pd.qcut(g[factor_col], n_groups, labels=False, duplicates="drop")
        except Exception:
            continue
        if bins.nunique() < 2:
            continue
        top = g["fwd"][bins == bins.max()].mean()
        bot = g["fwd"][bins == bins.min()].mean()
        rows.append({"date": d, "ls": top - bot, "top": top, "bottom": bot, "n": len(g)})
    return pd.DataFrame(rows).sort_values("date")


# ------------------------------------------------------------------ 可视化
def make_plots(ev, ic_f, ic_m, grp_f, grp_m, ls_f, ls_m, daily_f, out_dir):
    paths = {}

    # 1) 分组收益对比
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(1, len(grp_f.get("group_mean", [])) + 1)
    if len(x):
        ax.plot(x, np.array(grp_f["group_mean"]) * 1e4, "o-", lw=2, ms=7,
                color="#c0392b", label="五因子融合")
    xm = np.arange(1, len(grp_m.get("group_mean", [])) + 1)
    if len(xm):
        ax.plot(xm, np.array(grp_m["group_mean"]) * 1e4, "s--", lw=2, ms=6,
                color="#2c3e50", label="20日动量")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("分组（1=因子值最低 → 5=最高）")
    ax.set_ylabel("平均前瞻收益 (bp)")
    ax.set_title("五因子融合 vs 20日动量：分组单调性")
    ax.legend(); ax.grid(alpha=0.3)
    p = os.path.join(out_dir, "01_分组收益对比.png"); fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
    paths["group"] = p

    # 2) 多空累计收益（逐日截面）
    fig, ax = plt.subplots(figsize=(10, 5))
    for ls, name, color in [(ls_f, "五因子融合", "#c0392b"), (ls_m, "20日动量", "#2c3e50")]:
        if len(ls):
            cum = (1 + ls["ls"]).cumprod() - 1
            ax.plot(pd.to_datetime(ls["date"]), cum * 100, lw=2, label=name, color=color)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("累计收益 (%)"); ax.set_title("逐日截面多空组合累计收益（仅截面数≥%d的交易日）" % MIN_CS)
    ax.legend(); ax.grid(alpha=0.3)
    p = os.path.join(out_dir, "02_多空累计收益.png"); fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
    paths["cum"] = p

    # 3) 逐日 IC / RankIC（融合）
    fig, ax = plt.subplots(figsize=(10, 5))
    if len(daily_f):
        ax.bar(pd.to_datetime(daily_f["date"]), daily_f["ic"], width=2,
               alpha=0.6, color="#2980b9", label="IC")
        ax.bar(pd.to_datetime(daily_f["date"]), daily_f["rankic"], width=2,
               alpha=0.5, color="#e67e22", label="RankIC")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("IC"); ax.set_title("五因子融合因子：逐日截面 IC / RankIC")
    ax.legend(); ax.grid(alpha=0.3)
    p = os.path.join(out_dir, "03_逐日IC.png"); fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
    paths["ic"] = p

    # 4) IC 汇总对比条形图
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["融合 IC", "融合 RankIC", "动量 IC", "动量 RankIC"]
    vals = [ic_f["pooled_ic"], ic_f["pooled_rankic"], ic_m["pooled_ic"], ic_m["pooled_rankic"]]
    cols = ["#c0392b", "#e74c3c", "#2c3e50", "#34495e"]
    bars = ax.bar(labels, [v if np.isfinite(v) else 0 for v in vals], color=cols, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height(), "%.4f" % v if np.isfinite(v) else "NA",
                ha="center", va="bottom", fontsize=10)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("Pooled IC"); ax.set_title("Pooled IC / RankIC 对比（全事件合并）")
    ax.grid(alpha=0.3, axis="y")
    p = os.path.join(out_dir, "04_IC汇总对比.png"); fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
    paths["ic_summary"] = p

    return paths


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-dir",
                    default=str(Path(__file__).resolve().parents[2] / "data" / "raw" / "week5"),
                    help="两个附件所在目录（DATA_GAP: 原始周快照未入仓，需外部指定）")
    ap.add_argument("--hold", type=int, default=HOLD_DEFAULT, help="持有交易日数")
    ap.add_argument("--out", default="reports/fusion_event_2023", help="输出目录")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    label_path = os.path.join(args.label_dir, LABEL_FILE)
    trade_path = os.path.join(args.label_dir, TRADE_FILE)
    if not os.path.exists(label_path) or not os.path.exists(trade_path):
        raise FileNotFoundError("附件不存在: %s / %s" % (label_path, trade_path))

    log("读取附件: %s / %s" % (LABEL_FILE, TRADE_FILE))
    lab, trd = load_data(label_path, trade_path)
    log("标注 %d 行 (%d 只) | 交易 %d 行 (%d 只, %d 交易日)"
        % (len(lab), lab.code6.nunique(), len(trd), trd.ticker.nunique(), trd.date.nunique()))

    lab = build_fusion(lab)
    ev = build_events(lab, trd, args.hold)
    log("有效事件 %d 条 | 入场日 %d 个 | 动量可用 %d 条"
        % (len(ev), ev.entry_date.nunique(), ev.MOM20.notna().sum()))

    # IC
    ic_f, daily_f = ic_analysis(ev, "FUSION_z")
    mom_ev = ev[np.isfinite(ev["MOM20"])].copy()
    ic_m, daily_m = ic_analysis(mom_ev, "MOM20")

    # 分组收益
    grp_f, _ = group_returns(ev, "FUSION_z")
    grp_m, _ = group_returns(mom_ev, "MOM20")

    # 稳健性：剔除样本量最大的截面日（防止单日主导 pooled 结果）
    robustness = {}
    if ev.entry_date.nunique() >= 3:
        top_date = ev.entry_date.value_counts().idxmax()
        ev_ex = ev[ev.entry_date != top_date].copy()
        mom_ex = ev_ex[np.isfinite(ev_ex["MOM20"])].copy()
        ic_f_ex, _ = ic_analysis(ev_ex, "FUSION_z")
        ic_m_ex, _ = ic_analysis(mom_ex, "MOM20")
        grp_f_ex, _ = group_returns(ev_ex, "FUSION_z")
        grp_m_ex, _ = group_returns(mom_ex, "MOM20")
        robustness = {
            "excluded_date": top_date,
            "excluded_n": int((ev.entry_date == top_date).sum()),
            "remaining_n": int(len(ev_ex)),
            "fusion": {"ic": ic_f_ex, "group": grp_f_ex},
            "momentum20": {"ic": ic_m_ex, "group": grp_m_ex},
        }
        log("稳健性检验: 剔除 %s (%d 条, 占%.0f%%), 剩余 %d 条"
            % (top_date, robustness["excluded_n"],
               100.0 * robustness["excluded_n"] / len(ev), len(ev_ex)))

    # 逐日多空
    ls_f = time_series_ls(ev, "FUSION_z")
    ls_m = time_series_ls(mom_ev, "MOM20")

    # 可视化
    plot_paths = make_plots(ev, ic_f, ic_m, grp_f, grp_m, ls_f, ls_m, daily_f, args.out)

    # 报告
    report = {
        "meta": {
            "label_file": LABEL_FILE, "trade_file": TRADE_FILE,
            "label_cols": LABEL_COLS, "trade_cols": TRADE_COLS,
            "hold_days": args.hold,
            "fusion_weights": {"W_SUR": W_SUR, "W_PUR": W_PUR, "W_TAIL": W_TAIL,
                               "dir_score": DIR_SCORE, "str_weight": STR_WEIGHT},
            "entry_rule": "正文用signal_available_time当日open; 结构化用ann_date后首个交易日open",
            "fwd_rule": "close[entry+hold]/open[entry]-1",
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "data": {
            "label_rows": int(len(lab)), "label_stocks": int(lab.code6.nunique()),
            "trade_rows": int(len(trd)), "trade_stocks": int(trd.ticker.nunique()),
            "trade_days": int(trd.date.nunique()),
            "matched_events": int(lab.code6.isin(set(trd.ticker)).sum()),
            "valid_events": int(len(ev)), "entry_dates": int(ev.entry_date.nunique()),
            "mom20_available": int(ev.MOM20.notna().sum()),
            "event_date_top": ev.entry_date.value_counts().head(5).to_dict(),
        },
        "fusion": {"ic": ic_f, "group": grp_f,
                   "ls_mean_daily": float(ls_f["ls"].mean()) if len(ls_f) else None},
        "momentum20": {"ic": ic_m, "group": grp_m,
                       "ls_mean_daily": float(ls_m["ls"].mean()) if len(ls_m) else None},
        "robustness_exclude_top_date": robustness,
        "plots": plot_paths,
    }
    rp = os.path.join(args.out, "report.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    # 控制台摘要
    print("\n" + "=" * 70)
    print("有效事件 %d | 入场日 %d | 动量可用 %d | 持有 %d 日"
          % (len(ev), ev.entry_date.nunique(), ev.MOM20.notna().sum(), args.hold))
    print("-" * 70)
    print("%-14s %10s %10s %10s %12s" % ("因子", "PooledIC", "RankIC", "多空价差", "分5组均值(1→5)"))
    for name, ic, g in [("五因子融合", ic_f, grp_f), ("20日动量", ic_m, grp_m)]:
        gm = " ".join("%.1f" % (v*1e4) for v in g.get("group_mean", []))
        print("%-14s %10.4f %10.4f %10.1fbp %s"
              % (name, ic["pooled_ic"], ic["pooled_rankic"],
                 g.get("top_minus_bottom", np.nan)*1e4, gm))
    print("-" * 70)
    print("逐日截面(≥%d只) 有效天数: 融合 %d 天, IC均值 %.4f / IR %.3f | 动量 %d 天, IC均值 %.4f / IR %.3f"
          % (MIN_CS, ic_f["n_valid_days"], ic_f["daily_ic_mean"], ic_f["daily_ic_ir"],
             ic_m["n_valid_days"], ic_m["daily_ic_mean"], ic_m["daily_ic_ir"]))
    if robustness:
        rb = robustness
        print("-" * 70)
        print("稳健性(剔除 %s, %d条占%.0f%%): 融合 IC %.4f / RankIC %.4f / 多空 %.1fbp | 动量 IC %.4f / 多空 %.1fbp"
              % (rb["excluded_date"], rb["excluded_n"],
                 100.0 * rb["excluded_n"] / len(ev),
                 rb["fusion"]["ic"]["pooled_ic"], rb["fusion"]["ic"]["pooled_rankic"],
                 rb["fusion"]["group"].get("top_minus_bottom", np.nan) * 1e4,
                 rb["momentum20"]["ic"]["pooled_ic"],
                 rb["momentum20"]["group"].get("top_minus_bottom", np.nan) * 1e4))
    print("图表: %s" % ", ".join(os.path.basename(v) for v in plot_paths.values()))
    print("报告: %s" % rp)
    print("=" * 70)


if __name__ == "__main__":
    main()
