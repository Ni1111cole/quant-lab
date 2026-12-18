#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨年验证：2022/2023/2024 年报业绩预告 × 五因子融合因子

数据源：
  · 预告：akshare stock_yjyg_em(date=YYYY1231)，已缓存 data/forecast_ext/yjyg_*.csv
  · 行情：akshare stock_zh_a_daily(adjust=hfq) 新浪源，data/forecast_ext/prices/{code6}.csv

标注规则（【重建标注】——原标注 prompt 不可得，此处用透明规则复现五因子）：
  direction: 预增/略增/扭亏/减亏/续盈 → positive；预减/略减/首亏/增亏 → negative；不确定 → neutral
  strength : |业绩变动幅度| < 20 → weak；20~100 → medium；>= 100 → strong
  Surprise : 扭亏/首亏/增亏 且方向明确 → +1/1（与方向同号）；其余 0
  Purity   : 业绩变动文本含"扣除非经常性损益" → 0；含"不含有/扣除"等限定 → -1；否则 1
  Tail     : 首亏/增亏/不确定/业绩变脸 → 1；其余 0

融合公式与单年研究一致：
  FUSION = dir×str_w + 0.5×Surprise + 0.5×Purity − 0.5×Tail，全样本 zscore

口径：
  入场日 = 公告日期之后第一个交易日 open（保守，公告盘后可知）
  fwd_N  = close[entry+N] / open[entry] − 1，N=20
  MOM20  = close[entry] / close[entry−20] − 1（同事件、同入场日）

输出：按年 IC/RankIC/分组收益/多空 + 三年合并 + 逐年稳健性 + 可视化
"""
from pathlib import Path
import os, json, argparse, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
for _f in ["Arial Unicode MS", "PingFang SC", "Heiti TC"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

ROOT = str(Path(__file__).resolve().parents[2])
FC = os.path.join(ROOT, "data/forecast_ext")
PRICES = os.path.join(FC, "prices")
YEARS = ["20221231", "20231231", "20241231"]
DIR_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
STR_W = {"strong": 1.0, "medium": 0.6, "weak": 0.3}
W_SUR, W_PUR, W_TAIL = 0.5, 0.5, 0.5
HOLD = 20

def log(m): print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), m), flush=True)

# ---------------------------------------------------------------- 标注规则
POS_TYPES = {"预增", "略增", "扭亏", "减亏", "续盈"}
NEG_TYPES = {"预减", "略减", "首亏", "增亏", "续亏"}
TAIL_TYPES = {"首亏", "增亏", "不确定", "续亏"}
SUR_TYPES = {"扭亏": 1, "首亏": -1, "增亏": -1}

def label_one(row):
    t = str(row["预告类型"])
    mag = row["业绩变动幅度"]
    mag = float(mag) if pd.notna(mag) else np.nan
    txt = str(row["业绩变动"]) if pd.notna(row["业绩变动"]) else ""

    if t in POS_TYPES:
        direction = "positive"; sign = 1
    elif t in NEG_TYPES:
        direction = "negative"; sign = -1
    else:
        direction = "neutral"; sign = 0

    if not np.isfinite(mag):
        strength = "weak"
    elif abs(mag) >= 100:
        strength = "strong"
    elif abs(mag) >= 20:
        strength = "medium"
    else:
        strength = "weak"

    surprise = sign if t in SUR_TYPES else 0
    if "扣除非经常性损益" in txt or "扣非" in txt:
        purity = 0
    elif "不包含" in txt or "不含" in txt:
        purity = -1
    else:
        purity = 1
    tail = 1 if t in TAIL_TYPES else 0
    return pd.Series({"direction": direction, "strength": strength,
                      "Surprise_Score": surprise, "Purity_Score": purity,
                      "Tail_Risk_Flag": tail})

def load_forecasts():
    frames = []
    for y in YEARS:
        fp = os.path.join(FC, "yjyg_%s.csv" % y)
        d = pd.read_csv(fp, dtype={"股票代码": str})
        d["code6"] = d.股票代码.str.zfill(6)
        d["ann_dt"] = pd.to_datetime(d.公告日期, errors="coerce")
        d["year"] = y[:4]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)

def build_labels(fr):
    lab = pd.DataFrame(fr[["code6", "ann_dt", "year", "业绩变动幅度", "预告类型", "业绩变动"]])
    lab = pd.concat([lab, fr.apply(label_one, axis=1)], axis=1)
    core = lab.direction.map(DIR_SCORE) * lab.strength.map(STR_W)
    raw = (core.values + W_SUR * lab.Surprise_Score.values
           + W_PUR * lab.Purity_Score.values - W_TAIL * lab.Tail_Risk_Flag.values)
    lab["FUSION_raw"] = raw
    # 同一股票同一公告日多条指标 -> 取均值（与原研究一致）
    lab = (lab.groupby(["code6", "ann_dt", "year"], as_index=False)
              .agg(FUSION_raw=("FUSION_raw", "mean")))
    lab["FUSION_z"] = (lab.FUSION_raw - lab.FUSION_raw.mean()) / lab.FUSION_raw.std()
    return lab

# ---------------------------------------------------------------- 行情
def load_prices():
    px = {}
    for fn in os.listdir(PRICES):
        if not fn.endswith(".csv"):
            continue
        code = fn[:-4]
        try:
            d = pd.read_csv(os.path.join(PRICES, fn), dtype={"date": str})
            if len(d) > 100:
                px[code] = d.sort_values("date").reset_index(drop=True)
        except Exception:
            pass
    return px

# ---------------------------------------------------------------- 事件构造
def build_events(lab, px, hold=HOLD):
    rows = []
    for r in lab.itertuples(index=False):
        if r.code6 not in px or pd.isna(r.ann_dt):
            continue
        d = px[r.code6]
        dates = d.date.tolist()
        # 入场=公告日之后第一个交易日
        lo = r.ann_dt.strftime("%Y-%m-%d")
        cand = [i for i, x in enumerate(dates) if x > lo]
        if not cand:
            continue
        p = cand[0]
        if p + hold >= len(d):
            continue
        entry_open = d.open.iloc[p]
        if not np.isfinite(entry_open) or entry_open <= 0:
            continue
        fwd = d.close.iloc[p + hold] / entry_open - 1
        if not np.isfinite(fwd):
            continue
        mom = np.nan
        if p >= 20:
            base = d.close.iloc[p - 20]
            if np.isfinite(base) and base > 0:
                mom = d.close.iloc[p] / base - 1
        rows.append({"year": r.year, "code6": r.code6,
                     "ann_date": r.ann_dt.strftime("%Y-%m-%d"),
                     "entry_date": dates[p], "FUSION_z": r.FUSION_z,
                     "MOM20": mom, "fwd": fwd})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- 统计
def corr(x, y, method="pearson"):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    if np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return np.nan
    f = st.pearsonr if method == "pearson" else st.spearmanr
    return f(x[m], y[m])[0]

def stats_for(df, col):
    if len(df) < 10:
        return {}
    ic, rk = corr(df[col].values, df.fwd.values), corr(df[col].values, df.fwd.values, "spearman")
    n = len(df)
    t = ic * np.sqrt((n - 2) / (1 - ic ** 2)) if np.isfinite(ic) else np.nan
    # 逐日截面
    daily = []
    for d, g in df.groupby("entry_date"):
        if len(g) >= 5:
            v = corr(g[col].values, g.fwd.values)
            if np.isfinite(v):
                daily.append(v)
    daily = np.array(daily)
    # 分组
    g = df[np.isfinite(df[col]) & np.isfinite(df.fwd)].copy()
    grp = []
    if len(g) >= 25:
        try:
            q = pd.qcut(g[col], 5, labels=False, duplicates="drop")
            grp = [g.fwd[q == i].mean() for i in sorted(q.unique())]
        except Exception:
            pass
    return {"n": n, "ic": ic, "rankic": rk, "t": t,
            "n_days": len(daily), "ic_daily_mean": daily.mean() if len(daily) else np.nan,
            "ic_daily_ir": (daily.mean() / daily.std() if len(daily) > 1 and daily.std() > 0 else np.nan),
            "pos_day_ratio": (daily > 0).mean() if len(daily) else np.nan,
            "groups_bp": [x * 1e4 for x in grp],
            "ls_bp": (grp[-1] - grp[0]) * 1e4 if len(grp) >= 2 else np.nan}

# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "reports/fusion_event_multiyear"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    log("加载预告数据...")
    fr = load_forecasts()
    log("预告 %d 条 (2022:%d 2023:%d 2024:%d)"
        % (len(fr), *[int((fr.year == y[:4]).sum()) for y in YEARS]))
    rawlab = pd.concat([fr, fr.apply(label_one, axis=1)], axis=1)
    log("标注规则已应用，取值分布:")
    for c in ["direction", "strength", "Surprise_Score", "Purity_Score", "Tail_Risk_Flag"]:
        log("  %-18s %s" % (c, dict(rawlab[c].value_counts())))
    lab = build_labels(fr)

    log("加载行情...")
    px = load_prices()
    log("行情股票 %d 只" % len(px))

    ev = build_events(lab, px)
    if len(ev) == 0:
        raise RuntimeError("无有效事件，检查行情数据")
    log("有效事件 %d 条，入场日 %d 个" % (len(ev), ev.entry_date.nunique()))
    log("按年: %s" % dict(ev.year.value_counts()))

    results = {}
    for y in ["2022", "2023", "2024"]:
        sub = ev[ev.year == y]
        m = sub[np.isfinite(sub.MOM20)]
        results[y] = {
            "fusion": stats_for(sub, "FUSION_z"),
            "momentum20": stats_for(m, "MOM20"),
            "n_events": int(len(sub)),
            "n_days": int(sub.entry_date.nunique()),
        }
        log("%s: 事件%d 入场日%d | 融合 IC=%.4f RankIC=%.4f t=%.2f IR=%.3f 正日占比=%.2f | 动量 IC=%.4f"
            % (y, len(sub), sub.entry_date.nunique(),
               results[y]["fusion"].get("ic", np.nan), results[y]["fusion"].get("rankic", np.nan),
               results[y]["fusion"].get("t", np.nan), results[y]["fusion"].get("ic_daily_ir", np.nan),
               results[y]["fusion"].get("pos_day_ratio", np.nan),
               results[y]["momentum20"].get("ic", np.nan)))

    # 三年合并
    m = ev[np.isfinite(ev.MOM20)]
    results["ALL"] = {"fusion": stats_for(ev, "FUSION_z"),
                      "momentum20": stats_for(m, "MOM20"),
                      "n_events": int(len(ev)), "n_days": int(ev.entry_date.nunique())}
    log("合并: 事件%d 入场日%d | 融合 IC=%.4f RankIC=%.4f t=%.2f | 动量 IC=%.4f"
        % (len(ev), ev.entry_date.nunique(),
           results["ALL"]["fusion"].get("ic", np.nan),
           results["ALL"]["fusion"].get("rankic", np.nan),
           results["ALL"]["fusion"].get("t", np.nan),
           results["ALL"]["momentum20"].get("ic", np.nan)))

    # 可视化
    years = ["2022", "2023", "2024", "ALL"]
    f_ic = [results[y]["fusion"].get("ic", np.nan) for y in years]
    f_rk = [results[y]["fusion"].get("rankic", np.nan) for y in years]
    m_ic = [results[y]["momentum20"].get("ic", np.nan) for y in years]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(years)); w = 0.25
    ax.bar(x - w, f_ic, w, label="融合 IC", color="#c0392b")
    ax.bar(x, f_rk, w, label="融合 RankIC", color="#e67e22")
    ax.bar(x + w, m_ic, w, label="动量 IC", color="#2c3e50")
    ax.set_xticks(x); ax.set_xticklabels(years)
    ax.axhline(0, color="gray", lw=0.8); ax.legend(); ax.grid(alpha=0.3, axis="y")
    ax.set_ylabel("IC"); ax.set_title("跨年验证：融合因子 vs 20日动量（重建标注）")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "01_跨年IC对比.png"), dpi=130); plt.close(fig)

    # 分组收益
    fig, ax = plt.subplots(figsize=(10, 5))
    for y in years:
        g = results[y]["fusion"].get("groups_bp", [])
        if g:
            ax.plot(range(1, len(g) + 1), g, "o-", lw=2, label=y)
    ax.axhline(0, color="gray", lw=0.8); ax.legend(); ax.grid(alpha=0.3)
    ax.set_xlabel("分组 (1→5)"); ax.set_ylabel("20日前瞻收益 (bp)")
    ax.set_title("融合因子分组收益（逐年）")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "02_逐年分组收益.png"), dpi=130); plt.close(fig)

    # 保存
    report = {"meta": {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "label_rule": "重建标注：预告类型→direction, |变动幅度|→strength, 文本→purity/tail",
        "entry_rule": "公告日之后首个交易日 open",
        "fwd_rule": "close[entry+20]/open[entry]-1",
        "years": YEARS, "hold": HOLD,
        "n_prices": len(px),
    }, "results": results}
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    ev.to_csv(os.path.join(args.out, "events.csv"), index=False)
    print("\n" + "=" * 76)
    print("%-8s %6s %6s %9s %9s %7s %8s %8s %10s" %
          ("年份", "事件", "入场日", "融合IC", "融合RankIC", "t值", "IC_IR", "正日占比", "动量IC"))
    print("-" * 76)
    for y in years:
        r = results[y]["fusion"]
        print("%-8s %6d %6d %9.4f %9.4f %7.2f %8.3f %8.2f %10.4f" %
              (y, results[y]["n_events"], results[y]["n_days"],
               r.get("ic", np.nan), r.get("rankic", np.nan), r.get("t", np.nan),
               r.get("ic_daily_ir", np.nan), r.get("pos_day_ratio", np.nan),
               results[y]["momentum20"].get("ic", np.nan)))
    print("=" * 76)
    log("报告: %s" % args.out)

if __name__ == "__main__":
    main()
