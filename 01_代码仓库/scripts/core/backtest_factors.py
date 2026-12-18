"""
事件驱动因子回测：五因子文本 + 三传统因子 + 三种融合方式
==========================================================
模块 C 口径（quant-research-dispatch-hub/references/module-c-backtest.md）：
- 信号：T 日收盘后公告生成信号，T+1 开盘入场，T+21 开盘出场（事件面板已钉死）
- 行情：baostock 后复权日线，仅 open 价序列用于 open-to-open 收益
- 成本：F8 佣金万2.5双边最低5元 + 印花税卖出0.05% + 过户费0.001%双边 + 滑点0.1%双边
- 回撤：F7 扣费后净值最大回撤
- 换手：F11 turnover_t = 0.5 * Σ|w_t - w_{t-1}*(1+r_i,t)/(1+r_p,t)|
- 绩效：F6 年化收益/波动/Sharpe；初始资金 10,000,000 元，rf=0

评价样本：walk-forward 的 466 个 OOS 事件（不把样本内预测当业绩）。
单因子使用相同的 466 个 OOS 事件；方向由 OOS 开始前的训练期 IC 决定，无未来函数。
"""
from pathlib import Path
import os
import sys
import json
import glob
import math
import datetime as dt

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

BASE = str(Path(__file__).resolve().parents[2])
SRC = os.path.join(BASE, "reports/threeway_fusion")
PRICE_DIR = os.path.join(BASE, "data/forecast_ext/prices")
OUT = os.path.join(BASE, "reports/factor_backtest")

FACTORS = ["t_dir_x_str", "t_surprise", "t_purity", "t_negtail",
           "k_mom20", "k_rev5", "k_vol20"]
MODEL_NAMES = ["TextOnly", "TechOnly", "Representation", "Summation", "Attentive"]
FUSION_NAMES = ["Representation", "Summation", "Attentive"]

INIT_CAPITAL = 10_000_000.0
COMM_RATE = 0.00025
MIN_COMM = 5.0
TRANSFER_RATE = 0.00001
STAMP_RATE = 0.0005
SLIP_RATE = 0.001
TRADING_DAYS = 252

# OOS 分段与 threeway_fusion/report.json 完全一致，按入场日切分
SEGMENTS = [
    ("S1", "2023-02-13", "2024-01-31"),
    ("S2", "2024-02-01", "2024-02-01"),
    ("S3", "2024-02-02", "2025-01-23"),
    ("S4", "2025-01-24", "2025-01-27"),
]

LABELS = {
    "TextOnly": "仅文本", "TechOnly": "仅传统",
    "Representation": "表征拼接", "Summation": "预测相加", "Attentive": "注意力",
    "t_dir_x_str": "文本方向×强度", "t_surprise": "文本Surprise",
    "t_purity": "文本Purity", "t_negtail": "文本尾部风险(反向)",
    "k_mom20": "20日动量", "k_rev5": "5日反转", "k_vol20": "20日波动",
}


def log(*a):
    print("[backtest]", *a, flush=True)


def load_prices():
    px = {}
    for f in glob.glob(os.path.join(PRICE_DIR, "*.csv")):
        code = os.path.basename(f).replace(".csv", "")
        d = pd.read_csv(f)
        if d.empty:
            continue
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date").set_index("date")
        px[code] = d
    if not px:
        raise RuntimeError("DATA_GAP: 行情目录为空")
    cal = sorted(set().union(*[set(d.index) for d in px.values()]))
    idx = {d: i for i, d in enumerate(cal)}
    log("行情股票=%d, 交易日历=%d (%s~%s)" % (len(px), len(cal),
        cal[0].date(), cal[-1].date()))
    return px, cal, idx


def load_events():
    panel = pd.read_csv(os.path.join(SRC, "event_panel.csv"), dtype={"code": str})
    panel["code"] = panel["code"].str.zfill(6)
    panel["entry_date"] = pd.to_datetime(panel["entry_date"])
    panel["exit_date"] = pd.to_datetime(panel["exit_date"])
    first_oos = pd.Timestamp("2023-02-13")
    train = panel[panel.entry_date < first_oos].copy()
    log("训练期事件=%d, OOS事件=%d" % (int((panel.entry_date < first_oos).sum()),
                                 int((panel.entry_date >= first_oos).sum())))
    return panel, train


def commission_rate(notional, side):
    """F8 单笔费率（含最低5元佣金分摊）。notional为成交名义金额（正数）。"""
    if notional <= 0:
        return 0.0
    comm = max(notional * COMM_RATE, MIN_COMM) / notional
    rate = comm + TRANSFER_RATE + SLIP_RATE
    if side == "sell":
        rate += STAMP_RATE
    return rate


def build_strategies(panel, train):
    """返回 {strategy_id: DataFrame[code, entry_date, exit_date, score]}"""
    out = {}
    # 先读全部 OOS 预测，确定真正的 OOS 事件集合（walk_forward 末尾不足20条的块被跳过）
    preds = {}
    for name in MODEL_NAMES:
        p = pd.read_csv(os.path.join(SRC, "oos_pred_%s.csv" % name), dtype={"code": str})
        p["code"] = p["code"].str.zfill(6)
        p["entry_date"] = pd.to_datetime(p["entry_date"])
        preds[name] = p[["code", "entry_date", "pred", "ret"]]
    oos_keys = pd.concat([p[["code", "entry_date"]] for p in preds.values()],
                         ignore_index=True).drop_duplicates()
    log("统一 OOS 事件集合=%d（walk-forward 实际预测数）" % len(oos_keys))

    # 单因子：方向由训练期 IC 决定，阈值用训练期均值/标准差
    factor_meta = {}
    for c in FACTORS:
        ic = pearsonr(train[c].values, train.fwd_ret.values)[0] if len(train) > 3 else np.nan
        direction = 1.0 if (not np.isfinite(ic) or ic >= 0) else -1.0
        mu = float(train[c].mean())
        sd = float(train[c].std(ddof=0)) + 1e-12
        factor_meta[c] = {"train_ic": float(ic), "direction": direction,
                          "train_mean": mu, "train_std": sd}
        df = oos_keys.merge(
            panel[["code", "entry_date", "exit_date", "fwd_ret", c]],
            on=["code", "entry_date"], how="left", validate="many_to_one")
        if df.exit_date.isna().any():
            raise RuntimeError("DATA_GAP: %s 的 OOS 事件无法匹配事件面板" % c)
        df["score"] = direction * (df[c].values - mu) / sd
        df["source"] = c
        out[c] = df[["code", "entry_date", "exit_date", "fwd_ret", "score", "source"]]

    # 融合/基准：直接读 walk-forward OOS 预测
    for name, p in preds.items():
        d = p.merge(
            panel[["code", "entry_date", "exit_date", "fwd_ret"]],
            on=["code", "entry_date"], how="left", validate="many_to_one")
        if d.exit_date.isna().any():
            raise RuntimeError("DATA_GAP: %s 的 OOS 预测无法匹配事件面板" % name)
        d["exit_date"] = pd.to_datetime(d["exit_date"])
        d["source"] = name
        # 校验预测文件里的 ret 与面板 fwd_ret 一致
        diff = np.nanmax(np.abs(d["ret"].values - d["fwd_ret"].values))
        if diff > 1e-8:
            raise RuntimeError("口径不一致: %s ret vs fwd_ret max diff=%.6g" % (name, diff))
        out[name] = d.rename(columns={"pred": "score"})[
            ["code", "entry_date", "exit_date", "fwd_ret", "score", "source"]]

    return out, factor_meta


def make_event_meta(events, px, cal_idx):
    """global_idx 用于组合循环；local_idx 用于个股行情数组（上市时间不同）。"""
    meta = {}
    gaps = []
    for _, r in events.iterrows():
        key = (r["code"], r["entry_date"])
        if r["code"] not in px or r["entry_date"] not in cal_idx or r["exit_date"] not in cal_idx:
            gaps.append(key)
            continue
        d = px[r["code"]]
        if r["entry_date"] not in d.index or r["exit_date"] not in d.index:
            gaps.append(key)
            continue
        ei, xi = cal_idx[r["entry_date"]], cal_idx[r["exit_date"]]
        lei, lxi = d.index.get_loc(r["entry_date"]), d.index.get_loc(r["exit_date"])
        if xi <= ei or lxi <= lei:
            gaps.append(key)
            continue
        meta[key] = {"code": r["code"], "entry_idx": ei, "exit_idx": xi,
                     "local_entry": lei, "local_exit": lxi,
                     "entry_date": r["entry_date"], "exit_date": r["exit_date"],
                     "score": float(r["score"])}
    if gaps:
        log("DATA_GAP: %d 个事件无法匹配行情/日历" % len(gaps))
    return meta, gaps


def target_weights(active, mode, nav, buy_rates, meta, apply_cost=True):
    """active: DataFrame with key/code/entry_date/score. 返回 key->signed weight."""
    if active.empty:
        return {}
    weights = {}
    n_cohorts = active["entry_date"].nunique()
    for ed, g in active.groupby("entry_date"):
        cw = 1.0 / n_cohorts
        if mode == "ls":
            pos = g[g.score > 0]
            neg = g[g.score < 0]
            for key in pos["key"]:
                weights[key] = cw * 0.5 / len(pos)
            for key in neg["key"]:
                weights[key] = -cw * 0.5 / len(neg)
        else:  # long-only: 每个入场日取得分最高的20%（至少1只）
            k = max(1, int(math.ceil(0.2 * len(g))))
            top = g.nlargest(k, "score")
            for key in top["key"]:
                weights[key] = cw / len(top)

    if apply_cost:
        for key, w in weights.items():
            if key not in buy_rates:
                side = "sell" if w < 0 else "buy"  # 空头开仓按卖出侧近似
                buy_rates[key] = commission_rate(abs(w) * nav * INIT_CAPITAL, side)
    else:
        for key in weights:
            buy_rates[key] = 0.0
    return weights


def position_return(key, w_signed, date, prev_date, meta, px, buy_rates,
                    sell_rate, apply_cost=True):
    """
    返回 open-to-open 的“多头形式”收益（含该方向开/平仓的不利成本）。
    空头贡献 = w_signed(负) × 多头形式收益，因此自动得到反向损益。
    停牌日返回 0.0，非持仓期返回 None。
    """
    m = meta[key]
    if date <= m["entry_date"] or date > m["exit_date"]:
        return None
    d = px[m["code"]]
    if date not in d.index or prev_date not in d.index:
        return 0.0
    li = d.index.get_loc(date)
    lprev = d.index.get_loc(prev_date)
    le, lx = m["local_entry"], m["local_exit"]
    if li <= le or li > lx:
        return None
    s = d["open"].values
    br = buy_rates.get(key, 0.0) if apply_cost else 0.0
    sr = sell_rate if apply_cost else 0.0

    if li == le + 1:
        base = s[le] * ((1.0 + br) if w_signed > 0 else (1.0 - br))
    else:
        base = s[lprev]
    if li == lx:
        end = s[li] * ((1.0 - sr) if w_signed > 0 else (1.0 + sr))
    else:
        end = s[li]
    if base <= 0 or not np.isfinite(base):
        return None
    return end / base - 1.0


def simulate(events, meta, px, cal, cal_idx, mode, apply_cost=True):
    """
    返回 (nav_series, turnover_series, gross_nav_series, stats)
    nav为 open-to-open 扣费净值；gross_nav为同权重零成本净值。
    """
    start_idx = min(m["entry_idx"] for m in meta.values())
    end_idx = max(m["exit_idx"] for m in meta.values())

    ev = events.copy()
    ev["key"] = list(zip(ev["code"], ev["entry_date"]))
    ev = ev[ev["key"].isin(meta)].copy()
    ev["entry_idx"] = ev["key"].map(lambda k: meta[k]["entry_idx"])
    ev["exit_idx"] = ev["key"].map(lambda k: meta[k]["exit_idx"])

    buy_rates_net, buy_rates_gross = {}, {}
    w_prev_net = {}
    w_prev_gross = {}
    nav = 1.0
    nav_gross = 1.0
    navs, navs_gross, tos = [], [], []
    trade_count = 0

    for idx in range(start_idx, end_idx + 1):
        date = cal[idx]
        prev_date = cal[idx - 1] if idx > 0 else date

        # ---------- 1) 老仓位从上一 open 到本 open 的收益 ----------
        old = {k: w for k, w in w_prev_net.items() if idx <= meta[k]["exit_idx"] and idx > meta[k]["entry_idx"]}
        old_gross = {k: w for k, w in w_prev_gross.items() if idx <= meta[k]["exit_idx"] and idx > meta[k]["entry_idx"]}

        raw = {}
        for k, w in old.items():
            r = position_return(k, w, date, prev_date, meta, px,
                                buy_rates_net if apply_cost else {}, 0.0, apply_cost)
            if r is not None:
                raw[k] = r
        r_p_raw = sum(w * raw[k] for k, w in old.items() if k in raw)
        nav_pre = nav * (1.0 + r_p_raw)

        sell_rates = {}
        if apply_cost:
            for k in raw:
                if meta[k]["exit_idx"] == idx:
                    sell_rates[k] = commission_rate(
                        abs(old[k]) * max(nav_pre, 1e-9) * INIT_CAPITAL, "sell")

        final = {}
        for k, w in old.items():
            r = position_return(k, w, date, prev_date, meta, px,
                                buy_rates_net, sell_rates.get(k, 0.0), apply_cost)
            if r is not None:
                final[k] = r
        r_p = sum(w * final[k] for k, w in old.items() if k in final)
        nav *= (1.0 + r_p)

        # 毛口径：同权重、零成本
        final_g = {}
        for k, w in old_gross.items():
            r = position_return(k, w, date, prev_date, meta, px, {}, 0.0, False)
            if r is not None:
                final_g[k] = r
        r_p_g = sum(w * final_g[k] for k, w in old_gross.items() if k in final_g)
        nav_gross *= (1.0 + r_p_g)

        # ---------- 2) F11 换手：自然权重 vs 本 open 目标权重 ----------
        denom = 1.0 + r_p
        if abs(denom) < 1e-12:
            denom = 1e-12
        w_nat = {k: w * (1.0 + final[k]) / denom for k, w in old.items() if k in final}

        active = ev[(ev.entry_idx <= idx) & (idx < ev.exit_idx)]
        tgt_net = target_weights(active, mode, nav, buy_rates_net, meta, apply_cost)
        tgt_gross = target_weights(active, mode, nav_gross, buy_rates_gross, meta, False)

        keys = set(w_nat) | set(tgt_net)
        turnover = 0.5 * sum(abs(tgt_net.get(k, 0.0) - w_nat.get(k, 0.0)) for k in keys)
        trade_count += sum(1 for k in keys if abs(tgt_net.get(k, 0.0) - w_nat.get(k, 0.0)) > 1e-10)

        navs.append(nav)
        navs_gross.append(nav_gross)
        tos.append(turnover)

        w_prev_net = tgt_net
        w_prev_gross = tgt_gross

    nav_s = pd.Series(navs, index=cal[start_idx:end_idx + 1], name="nav")
    gross_s = pd.Series(navs_gross, index=cal[start_idx:end_idx + 1], name="gross")
    to_s = pd.Series(tos, index=cal[start_idx:end_idx + 1], name="turnover")
    return nav_s, to_s, gross_s, {"trades": trade_count}


def perf(nav, turnover, gross=None):
    rets = nav.pct_change().dropna()
    n = len(rets)
    if n < 2:
        return {"ann_return": None, "ann_vol": None, "sharpe": None,
                "max_drawdown": None, "win_rate": None, "turnover_daily": None,
                "turnover_annual_x": None, "cost_drag": None, "n_days": n}
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (TRADING_DAYS / n) - 1.0
    sd = rets.std(ddof=1)
    vol = sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    sharpe = (rets.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    mdd = float((nav / nav.cummax() - 1.0).min())
    cost_drag = None
    if gross is not None and len(gross) == len(nav):
        gn = len(gross) - 1
        gann = (gross.iloc[-1] / gross.iloc[0]) ** (TRADING_DAYS / gn) - 1.0 if gn > 0 else np.nan
        cost_drag = float(gann - ann)
    return {
        "ann_return": float(ann), "ann_vol": float(vol), "sharpe": float(sharpe),
        "max_drawdown": mdd, "win_rate": float((rets > 0).mean()),
        "turnover_daily": float(turnover.mean()),
        "turnover_annual_x": float(turnover.mean() * TRADING_DAYS),
        "cost_drag": cost_drag, "n_days": int(n),
    }


def segment_summary(nav, turnover):
    out = {}
    for sid, a, b in SEGMENTS:
        mask = (nav.index >= a) & (nav.index <= b)
        n, t = nav[mask], turnover[mask]
        if len(n) < 3:
            out[sid] = {"period": "%s~%s" % (a, b), "n_days": len(n), "ann_return": None,
                        "max_drawdown": None, "turnover_daily": None, "sharpe": None}
            continue
        p = perf(n, t)
        out[sid] = {"period": "%s~%s" % (a, b), "n_days": p["n_days"],
                    "ann_return": p["ann_return"], "max_drawdown": p["max_drawdown"],
                    "turnover_daily": p["turnover_daily"], "sharpe": p["sharpe"]}
    return out


def to_native(o):
    if isinstance(o, dict):
        return {k: to_native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_native(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp, dt.datetime)):
        return o.strftime("%Y-%m-%d")
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    px, cal, cal_idx = load_prices()
    panel, train = load_events()
    strategies, factor_meta = build_strategies(panel, train)

    report = {
        "meta": {
            "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M (GMT+8)"),
            "backtest_range": None,
            "frequency": "日频 open-to-open",
            "adjustment": "后复权",
            "cost_model": "佣金万2.5双边最低5元 + 印花税卖出0.05% + 过户费0.001%双边 + 滑点0.1%双边",
            "initial_capital": INIT_CAPITAL,
            "risk_free": 0.0,
            "execution": "公告日后一交易日开盘入场，T+20交易日开盘出场；组合权重在开盘确定",
            "data_source": "业绩预告 akshare(stock_yjyg_em)；行情 baostock(adjustflag=2后复权)",
            "source_pull_time": dt.datetime.fromtimestamp(
                os.path.getmtime(os.path.join(PRICE_DIR, "000004.csv"))
            ).strftime("%Y-%m-%d %H:%M (GMT+8)"),
            "oos_events": int(len(next(iter(strategies.values())))),
            "n_stocks": int(pd.concat([v[["code"]] for v in strategies.values()]).code.nunique()),
            "factor_direction": factor_meta,
        },
        "results": {},
        "data_gaps": [],
    }

    nav_cols = {}
    all_keys = []
    for sid, ev in strategies.items():
        meta, gaps = make_event_meta(ev, px, cal_idx)
        if gaps:
            report["data_gaps"].append("%s: %d 事件缺行情" % (sid, len(gaps)))
        all_keys.append((sid, meta))

    for sid, meta in all_keys:
        ev = strategies[sid]
        report["results"][sid] = {}
        for mode in ["ls", "lo"]:
            nav, to, gross, extra = simulate(ev, meta, px, cal, cal_idx, mode, True)
            p = perf(nav, to, gross)
            p["oos_summary"] = segment_summary(nav, to)
            p["n_positions"] = int(ev["code"].nunique())
            p["trades"] = extra["trades"]
            report["results"][sid][mode] = p
            nav_cols["%s_%s" % (sid, mode)] = nav
            if sid in FUSION_NAMES and mode == "ls":
                nav_cols["%s_ls_gross" % sid] = gross

    dates = cal[min(cal_idx[m["entry_date"]] for _, mm in all_keys for m in mm.values()):
                max(cal_idx[m["exit_date"]] for _, mm in all_keys for m in mm.values()) + 1]
    nav_df = pd.DataFrame(nav_cols, index=dates)
    nav_df.to_csv(os.path.join(OUT, "nav_curves.csv"), encoding="utf-8-sig")

    range_str = "%s~%s" % (nav_df.index[0].date(), nav_df.index[-1].date())
    report["meta"]["backtest_range"] = range_str

    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(to_native(report), f, ensure_ascii=False, indent=2)

    # ---------- Markdown 报告 ----------
    lines = []
    lines.append("# 因子回测：回撤与换手（模块 C）")
    lines.append("")
    lines.append("**口径声明**")
    lines.append("- 数据区间: %s | 频率: 日频 open-to-open | 复权方式: 后复权" % range_str)
    lines.append("- 成本假设: %s" % report["meta"]["cost_model"])
    lines.append("- 数据源: %s | 行情拉取时间: %s | 报告生成: %s" % (
        report["meta"]["data_source"], report["meta"]["source_pull_time"],
        report["meta"]["generated_at"]))
    lines.append("- 样本数量: %d 个 OOS 事件 / %d 只股票；初始资金 ¥%.2f，rf=0" % (
        report["meta"]["oos_events"], report["meta"]["n_stocks"], INIT_CAPITAL))
    lines.append("- 撮合: %s" % report["meta"]["execution"])
    lines.append("")
    lines.append("## 0. 结论先行")
    lines.append("")
    ls_best = sorted([(v["ls"]["sharpe"], k) for k, v in report["results"].items()], reverse=True)[:3]
    lines.append("【判断】按扣费后 Sharpe，表现最好的三个信号是 %s。三者是否可用于决策仍要看样本外分段与统计显著性；本回测只回答「扣费后收益/回撤/换手是多少」，不替代因子有效性判定。" %
                 "、".join("%s(%.3f)" % (LABELS.get(k, k), s) for s, k in ls_best))
    lines.append("")
    lines.append("## 1. 多空组合（L/S，gross=1，扣费）")
    lines.append("")
    lines.append("| strategy_id | backtest_range | ann_return | ann_vol | sharpe | max_drawdown | win_rate | turnover_daily | turnover_annual_x | cost_drag | oos_summary |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for sid in strategies:
        p = report["results"][sid]["ls"]
        signs = [p["oos_summary"][s]["ann_return"] for s in ["S1", "S2", "S3", "S4"]]
        sign_txt = "%d/%d正" % (sum(1 for v in signs if v is not None and v > 0),
                               sum(1 for v in signs if v is not None))
        lines.append("| %s | %s | %.2f%% | %.2f%% | %.4f | %.2f%% | %.2f%% | %.2f%% | %.1f× | %.2fpp | %s |" % (
            sid, range_str,
            p["ann_return"] * 100, p["ann_vol"] * 100, p["sharpe"],
            p["max_drawdown"] * 100, p["win_rate"] * 100,
            p["turnover_daily"] * 100, p["turnover_annual_x"],
            p["cost_drag"] * 100 if p["cost_drag"] is not None else float("nan"), sign_txt))
    lines.append("")
    lines.append("## 2. 只做多组合（每入场日取预测前20%，gross=1，扣费）")
    lines.append("")
    lines.append("| strategy_id | ann_return | sharpe | max_drawdown | turnover_daily | turnover_annual_x | cost_drag |")
    lines.append("|---|---|---|---|---|---|---|")
    for sid in strategies:
        p = report["results"][sid]["lo"]
        lines.append("| %s | %.2f%% | %.4f | %.2f%% | %.2f%% | %.1f× | %.2fpp |" % (
            sid, p["ann_return"] * 100, p["sharpe"], p["max_drawdown"] * 100,
            p["turnover_daily"] * 100, p["turnover_annual_x"],
            p["cost_drag"] * 100 if p["cost_drag"] is not None else float("nan")))
    lines.append("")
    lines.append("【判断】只做多前20%在所有信号上都大幅为负，且比多空组合差得多。原因不是回测代码方向错，而是**信号在单日横截面上非单调**：例如 Representation 的 OOS 预测中，`pred>0` 组平均收益 +1.91%、`pred<0` 组 +1.19%，但每个入场日预测最高的20%平均收益却为 −5.15%。少量极端高预测对应的是业绩预告后回落，排序取头部反而踩坑。多空组合只按符号分组，避开了这个尾部，但仍不构成有效证据。")
    lines.append("")
    lines.append("## 3. 三种融合的 OOS 分段（L/S，扣费）")
    lines.append("")
    lines.append("| strategy_id | 段 | 区间 | 交易日 | 年化收益 | 最大回撤 | 日均换手 | Sharpe |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sid in FUSION_NAMES:
        for s in ["S1", "S2", "S3", "S4"]:
            q = report["results"][sid]["ls"]["oos_summary"][s]
            ar = "—" if q["ann_return"] is None else "%.2f%%" % (q["ann_return"] * 100)
            md = "—" if q["max_drawdown"] is None else "%.2f%%" % (q["max_drawdown"] * 100)
            to = "—" if q["turnover_daily"] is None else "%.2f%%" % (q["turnover_daily"] * 100)
            sh = "—" if q["sharpe"] is None else "%.4f" % q["sharpe"]
            lines.append("| %s | %s | %s | %d | %s | %s | %s | %s |" % (
                sid, s, q["period"], q["n_days"], ar, md, to, sh))
    lines.append("")
    lines.append("## 4. DATA_GAP 与限制")
    lines.append("")
    lines.append("1. **行情只覆盖 229 只**（baostock 限流中断），非随机缺失，存在选择偏差。")
    lines.append("2. **A股融券约束**：L/S 空头腿为研究假设，未建模可借券、保证金与融券费率；只做多组合才是可执行的近似。")
    lines.append("3. **单因子方向**由 OOS 之前训练期 IC 决定（负 IC 取反），避免用未来数据翻转符号；融合模型方向由各自训练拟合决定。")
    lines.append("4. **事件扎堆**：44 个 OOS 入场日，中位数 2 只/日，单日横截面极小；组合按入场日分桶再等权，净敞口不严格中性。")
    lines.append("5. **OOS 分段不足**：4 段中有 2 段（S2/S4）仅 1–2 个交易日，无法计算年化/回撤；可用段只有 S1 与 S3，未达到 F9.1 要求的 ≥3 段，所有结果标【待验证】。")
    lines.append("6. **训练期 MDD 对照缺失**：walk-forward 首段训练集仅 217 条且模型逐段重训，未构造可比的训练期净值；F9.1 的「OOS MDD ≤ 训练 MDD×1.5」无法严格检验。")
    lines.append("7. 业绩预告事件收益受涨跌停/停牌影响；本回测假设开盘均可成交，未建模一字板无法成交。")
    lines.append("")
    lines.append("## 5. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append(f"cd {BASE}")
    lines.append("PY=python3")
    lines.append("$PY scripts/backtest_factors.py")
    lines.append("$PY scripts/plot_factor_backtest.py")
    lines.append("```")
    lines.append("")
    lines.append("**合规声明**：仅供研究与教育，不构成投资建议。所有结果均为【待验证】，不得表述为有效策略。")

    with open(os.path.join(OUT, "结果说明.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log("回测完成: %d 策略 × 2 模式, OOS事件=%d, 区间=%s" % (
        len(strategies), report["meta"]["oos_events"], range_str))
    log("报告: %s" % OUT)


if __name__ == "__main__":
    main()
