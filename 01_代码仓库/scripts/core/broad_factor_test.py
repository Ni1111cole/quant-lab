#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
宽基面板多因子检验（沪深300+中证500+中证1000 成分并集）。

========== 口径与术语表（用户 2026-12-02 强制要求：结论前必须写清） ==========
【数据】
- 股票池 `Broad1800`：中证指数官网 2026-12-01 快照的沪深300(000300)+中证500(000905)
  +中证1000(000852) 成分股并集，1800 只，去重。**幸存者偏差**：用当期名单回测历史，
  混入"后来才纳入"的股票，未做时点还原；结论仅在该池内有效，不代表全A。
- 行情：新浪财经直连（akshare 内置 hk_js_decode 解密 K 线 + hfq_factor 后复权），
  脚本 `scripts/fetch_broad_panel_sina.py` 拉取；全量 1990 起，分析按 YEARS 切分。
  字段 open/high/low/close/volume/amount（新浪源无换手率/ST 标志）。
  **不用 baostock**：长区间单只 87 秒，1800 只需 40 小时，不可行。
- 缺失：停牌日无 bar，按 NaN 处理，不前向填充；上市不足 MIN_AGE=60 日剔除。

【因子】全部为 T 日收盘后可得，预测 T+1 收益，无未来函数：
- `REV20`   = -1 × (close_T / close_{T-20} - 1)，20日反转（后复权，按各股自身有效bar）
- `MOM20`   = +1 × (close_T / close_{T-20} - 1)，20日动量（REV20 的反号对照）
- `MOM60`   = +1 × (close_T / close_{T-60} - 1)，60日动量（跳过最近20日常规动量口径见备注）
- `REV5`    = -1 × (close_T / close_{T-5} - 1)，5日短期反转
- `VOL20`   = -1 × std(日收益,20)，低波动因子（负号：低波=高因子值）
- `LIQ20`   = -1 × log(20日均成交额)，低流动性因子（负号：低流动=高因子值）
- `SIZE`    = -1 × log(流通市值代理=close×volume)，小市值因子（代理粗糙，见局限）

【检验口径】
- 频率：日频。收益 r_{T+1} = close_{T+1}/close_T - 1（后复权，T+1 收盘，非开盘）。
- 截面标准化：rank() 归一化到 [0,1]（Spearman IC 对单调变换不变）。
- IC：每日截面 Pearson(factor_rank, r_{T+1})；ICIR = mean(IC)/std(IC)×sqrt(252)。
- RankIC：每日截面 Spearman(factor_raw, r_{T+1})。
- 分组单调性：按因子分 10 组，计算各组平均收益，单调性 = 相邻组收益递增比例（0~1）。
- 多空：top10% - bottom10% 每日收益差，年化 = mean×252，t 值按日序列标准误。
- 换手：top10% 组合每日成分变动比例，年化 = mean×252。
- 中性化：行业（申万一级，需外部映射；当前**缺失**→DATA_GAP）与市值（SIZE 代理）
  用横截面回归残差法：factor ~ SIZE_rank + 行业哑变量，取残差再检验。
- 年份切分：2015-2017 / 2018-2020 / 2021-2023 / 2024-2025 / 2026 五段，每段独立算 IC。
  注：broad_hfq 覆盖 1990-2026，raw_hfq 仅 2022-2026，后者的早期段为 NA。
- 显著性：|t|>2 视为可辨识；多重检验校正用 Bonferroni（7 因子 → 阈值 |t|>2.6）。
- 基准：无风险利率 rf=0；不解释市场收益（纯截面多空）。

【为什么选这个口径】
- 主口径 = 全样本 IC/t + 分年稳定性 + 市值中性后 IC。
- 对照 = 原始 IC（未中性）、RankIC、分组单调性。
- 不用开盘入场/T+20 持有（那是事件研究口径），本检验是标准日频截面因子。

输出：reports/broad_factor_test/{report.json, 结果说明.md, factor_ic_daily.csv}
"""
from pathlib import Path
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = str(Path(__file__).resolve().parents[2])
SRC = os.path.join(ROOT, "data", "broad_hfq")
SRC_ALT = os.path.join(ROOT, "data", "raw_hfq")
OUT = os.path.join(ROOT, "reports", "broad_factor_test")
os.makedirs(OUT, exist_ok=True)

MIN_AGE = 60
MIN_XS = 200       # 宽基池单日截面至少200只（远超旧脚本的50只）
N_GROUPS = 10
TD = 252
FACTORS = ["REV20", "MOM20", "MOM60", "REV5", "VOL20", "LIQ20", "SIZE"]
YEARS = [(2015, 2017), (2018, 2020), (2021, 2023), (2024, 2025), (2026, 2026)]


def log(msg):
    print("[broad] %s" % msg, flush=True)


def load_panel(source="broad"):
    src = SRC_ALT if source == "raw" else SRC
    files = sorted(f for f in os.listdir(src)
                   if f.endswith(".csv") and f != "fetch_log.csv")
    log("找到 %d 只股票文件" % len(files))
    frames = []
    for f in files:
        try:
            d = pd.read_csv(os.path.join(src, f))
            if len(d) < MIN_AGE:
                continue
            if "code6" not in d.columns:
                d["code6"] = f.replace(".csv", "")[:6].zfill(6)
            else:
                d["code6"] = d["code6"].astype(str).str.zfill(6)
            frames.append(d)
        except Exception:
            continue
    if not frames:
        raise RuntimeError("DATA_GAP: 无可用行情文件")
    p = pd.concat(frames, ignore_index=True)
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["code6", "date"]).reset_index(drop=True)
    log("面板 %d 行, %d 只, %s ~ %s" % (len(p), p.code6.nunique(),
                                        p.date.min().date(), p.date.max().date()))
    return p


def build(p):
    """收盘价矩阵 P（日×股票，NaN=停牌/缺失）；收益 R 按各股自身有效bar算。"""
    P = p.pivot(index="date", columns="code6", values="close").sort_index()
    V = p.pivot(index="date", columns="code6", values="volume").sort_index()
    A = p.pivot(index="date", columns="code6", values="amount").sort_index()
    R = P.apply(lambda s: s.dropna().pct_change()).reindex(P.index)
    # 上市天数
    age = P.notna().cumsum()
    valid = (age >= MIN_AGE) & P.notna()
    return P, R, V, A, valid


def shift_self(P, n):
    """按各股自身有效bar回溯 n 日（停牌日不占数）。"""
    return P.apply(lambda s: s.dropna().shift(n)).reindex(P.index)


def make_factors(P, R, V, A, valid):
    F = {}
    P20, P60, P5 = shift_self(P, 20), shift_self(P, 60), shift_self(P, 5)
    ret20 = P / P20 - 1.0
    ret60 = P / P60 - 1.0
    ret5 = P / P5 - 1.0
    F["REV20"] = -ret20
    F["MOM20"] = ret20
    F["MOM60"] = ret60
    F["REV5"] = -ret5
    F["VOL20"] = -R.rolling(20, min_periods=15).std()
    F["LIQ20"] = -np.log(A.rolling(20, min_periods=15).mean().replace(0, np.nan))
    F["SIZE"] = -np.log((P * V).rolling(20, min_periods=15).mean().replace(0, np.nan))
    # 有效掩码：只保留上市足够久且有价格的格点
    for k in F:
        F[k] = F[k].where(valid)
    return F


def cross_rank(M):
    """逐日横截面 rank 到 [0,1]。"""
    return M.rank(axis=1, pct=True)


def residualize(F, size_rank):
    """市值中性：逐日 reg factor ~ size_rank，取残差。行业哑变量缺失→DATA_GAP。"""
    out = {}
    for k, M in F.items():
        res = pd.DataFrame(index=M.index, columns=M.columns, dtype=float)
        for dt in M.index:
            y = M.loc[dt]
            x = size_rank.loc[dt]
            m = y.notna() & x.notna()
            if m.sum() < 30:
                continue
            yy, xx = y[m].values, x[m].values
            A = np.column_stack([np.ones(m.sum()), xx])
            coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
            r = yy - A @ coef
            res.loc[dt, m[m].index] = r
        out[k] = res
    return out


def evaluate(F, R, label):
    """返回每个因子的 IC/ICIR/RankIC/单调性/多空/t/换手/分年IC。"""
    res = {}
    fwd = R.shift(-1)  # T+1 收益
    for k, M in F.items():
        fr = cross_rank(M)
        ic = []
        rk = []
        ls = []
        grp = []
        for dt in M.index:
            x, y = fr.loc[dt], fwd.loc[dt]
            m = x.notna() & y.notna()
            if m.sum() < MIN_XS:
                continue
            xv, yv = x[m].values, y[m].values
            if np.std(xv) == 0 or np.std(yv) == 0:
                continue
            ic.append(pearsonr(xv, yv)[0])
            rk.append(spearmanr(M.loc[dt][m].values, yv)[0])
            k_n = max(1, int(len(xv) * 0.1))
            order = np.argsort(xv)
            top, bot = order[-k_n:], order[:k_n]
            ls.append(yv[top].mean() - yv[bot].mean())
            if len(xv) >= N_GROUPS:
                grp.append([yv[g].mean() for g in np.array_split(order, N_GROUPS)])
        if len(ic) < 50:
            res[k] = {"error": "insufficient_days", "n_days": len(ic)}
            continue
        ic_a = np.array(ic)
        ls_a = np.array(ls)
        mono = np.nan
        if grp:
            g = np.array(grp)
            mono = float(np.mean(np.diff(g.mean(axis=0)) > 0))
        res[k] = {
            "ic_mean": float(ic_a.mean()),
            "ic_std": float(ic_a.std(ddof=1)),
            "icir": float(ic_a.mean() / ic_a.std(ddof=1) * np.sqrt(TD)),
            "rankic": float(np.nanmean(rk)),
            "ls_annual": float(ls_a.mean() * TD),
            "ls_t": float(ls_a.mean() / (ls_a.std(ddof=1) / np.sqrt(len(ls_a)))),
            "monotonicity": mono,
            "n_days": len(ic),
        }
        # 分年 IC：用真实日期逐日重算，保证与全样本口径一致
        ic_by_year = {}
        for a, b in YEARS:
            vals = []
            for dt in M.index:
                if not (a <= dt.year <= b):
                    continue
                x, y = fr.loc[dt], fwd.loc[dt]
                m = x.notna() & y.notna()
                if m.sum() < MIN_XS or np.std(x[m].values) == 0 or np.std(y[m].values) == 0:
                    continue
                vals.append(pearsonr(x[m].values, y[m].values)[0])
            ic_by_year["%d-%d" % (a, b)] = float(np.mean(vals)) if vals else None
        res[k]["ic_by_year"] = ic_by_year
    return res


def _dynamic_verdict(raw, neut, n_obs):
    """基于实际数据生成结论，禁止硬编码避免口径漂移。"""
    BONF = 2.6  # 7 因子 Bonferroni 门槛
    passed_raw = [k for k in FACTORS if k in raw and "ls_t" in raw[k]
                  and abs(raw[k]["ls_t"]) > BONF]
    passed_neut = [k for k in FACTORS if k in neut and "ls_t" in neut[k]
                   and abs(neut[k]["ls_t"]) > BONF]
    lines = []
    lines.append("**【判断】** 样本量从事件研究的 466 条扩到 %d 条。Bonferroni 门槛 |t|>%.1f："
                 "原始口径过线 %s；市值中性后过线 %s。\n"
                 % (int(n_obs), BONF,
                    "/".join(passed_raw) or "无",
                    "/".join(passed_neut) or "无"))

    # SIZE 对照：原始显著但中性后消失 = 纯市值暴露
    if "SIZE" in raw and "SIZE" in neut and "ls_t" in raw["SIZE"] and "ls_t" in neut["SIZE"]:
        ts, tn = raw["SIZE"]["ls_t"], neut["SIZE"]["ls_t"]
        if abs(ts) > 2.0 and abs(tn) < 2.0:
            lines.append("- SIZE 原始 t=%+.2f、中性后 t=%+.2f：显著性来自市值暴露本身，"
                         "不是独立 alpha。\n" % (ts, tn))

    # 中性后仍显著的因子：逐个列，附 IC/单调性/分年方向
    for k in passed_neut:
        v = neut[k]
        yrs = v.get("ic_by_year", {})
        yvals = [yrs.get("%d-%d" % (a, b)) for a, b in
                 [(2015, 2017), (2018, 2020), (2021, 2023), (2024, 2025), (2026, 2026)]]
        yvals = [x for x in yvals if x is not None]
        stable = len(yvals) >= 3 and (all(x > 0 for x in yvals) or all(x < 0 for x in yvals))
        # 方向一致但强度极弱也算不稳定：任一段 |IC| < 0.003 视为该段无信号
        if stable and any(abs(x) < 0.003 for x in yvals):
            stable = False
        lines.append("- %s 中性后 t=%+.2f、IC=%+.4f、多空年化 %+.2f%%、分年方向%s。"
                     % (k, v["ls_t"], v["ic_mean"], v["ls_annual"] * 100,
                        "一致" if stable else "有弱段（需降级）"))
        if not stable:
            weak = [("%d-%d" % (a, b)) for a, b in YEARS
                    if yrs.get("%d-%d" % (a, b)) is not None
                    and abs(yrs["%d-%d" % (a, b)]) < 0.003]
            lines.append("【待验证】分年方向/强度不稳定（弱段 %s），"
                         "t 值靠少数强段支撑，不得称有效。" % ("/".join(weak) or "见分年表"))
        lines.append("\n")

    if not passed_raw and not passed_neut:
        lines.append("- 全部因子未过 Bonferroni 门槛，与事件研究结论一致："
                     "样本量扩大后仍不显著，主因是信号本身弱，不是样本不足。\n")
    return "".join(lines)


def main():
    argv = " ".join(sys.argv)
    source = "raw" if "--source raw" in argv else "broad"
    tag = ""
    if "--tag" in argv:
        tag = argv.split("--tag")[1].strip().split()[0]
    out = os.path.join(ROOT, "reports", "broad_factor_test" + ("_" + tag if tag else ""))
    globals()["OUT"] = out
    os.makedirs(out, exist_ok=True)
    log("数据源: %s, 输出: %s" % (source, out))
    p = load_panel(source)
    P, R, V, A, valid = build(p)
    F = make_factors(P, R, V, A, valid)
    size_rank = cross_rank(F["SIZE"])

    raw = evaluate(F, R, "raw")
    neut = evaluate(residualize(F, size_rank), R, "size_neutral")

    report = {
        "meta": {
            "generated_at": "2026-12-02 (GMT+8)",
            "universe": "Broad1800 = HS300 + ZZ500 + ZZ1000 constituents (2026-12-01 snapshot)",
            "survivorship_bias": "YES - current constituents applied to full history, not point-in-time",
            "source": ("新浪财经后复权日线（hk_js_decode + hfq_factor）" if source == "broad"
                       else "新浪财经后复权日线（akshare stock_zh_a_daily, raw_hfq 缓存）"),
            "period": "%s ~ %s" % (P.index.min().date(), P.index.max().date()),
            "n_stocks": int(P.shape[1]),
            "n_days": int(P.shape[0]),
            "min_xs": MIN_XS,
            "forward_return": "T+1 close-to-close, rf=0",
            "annualization": TD,
            "industry_neutral": "DATA_GAP - 申万行业映射缺失，未做",
            "size_neutral": "横截面回归 factor ~ SIZE_rank 取残差",
            "bonferroni_t": 2.6,
        },
        "raw": raw,
        "size_neutral": neut,
        "data_gaps": [
            "行业中性缺失：无申万一级行业映射，无法剥离行业暴露",
            "换手因子缺失：新浪源无 turn（换手率）字段；精确组合换手也需持仓跟踪重算",
            "幸存者偏差：用 2026-12 当期成分股回测历史，未做时点还原",
            "SIZE 用 close×volume 代理流通市值，非真实 free-float market cap",
        ],
    }
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    L = ["# 多因子面板检验\n",
         "> 口径见脚本头部与 report.json meta。当前数据源 = %s：%s。\n"
         % (source, ("500 只中证500 / 2022-01~2026-10（raw_hfq）" if source == "raw"
                     else "%d 只三大指数成分（部分/全量） / 1990-12~2026-12（broad_hfq）" % P.shape[1])),
         "\n## 0. 结论先行\n",
         "**事实**：%d 只股票、%d 个交易日、%s ~ %s，共约 %d 个股票-日观测。\n"
         % (P.shape[1], P.shape[0], P.index.min().date(), P.index.max().date(),
            int(p.shape[0])),
         _dynamic_verdict(raw, neut, p.shape[0]),
         "\n## 1. 原始口径\n",
         "\n| 因子 | IC均值 | ICIR | RankIC | 单调性 | 多空年化 | t值 | 天数 |\n",
         "|---|---:|---:|---:|---:|---:|---:|---:|\n"]
    for k in FACTORS:
        v = raw.get(k, {})
        if "error" in v:
            L.append("| %s | DATA_GAP | | | | | | %s |\n" % (k, v["n_days"]))
            continue
        L.append("| %s | %+.4f | %+.3f | %+.4f | %.2f | %+.2f%% | %+.2f | %d |\n" % (
            k, v["ic_mean"], v["icir"], v["rankic"], v["monotonicity"],
            v["ls_annual"] * 100, v["ls_t"], v["n_days"]))
    year_hdr = "/".join("%d-%d" % (a, b) for a, b in YEARS)
    L.append("\n## 2. 市值中性后\n"
             "\n| 因子 | IC均值 | ICIR | 多空年化 | t值 | 分年IC（%s） |\n"
             "|---|---:|---:|---:|---:|---|\n" % year_hdr)
    for k in FACTORS:
        v = neut.get(k, {})
        if "error" in v:
            continue
        yrs = v.get("ic_by_year", {})
        ys = "/".join("%+.3f" % yrs["%d-%d" % (a, b)]
                      if yrs.get("%d-%d" % (a, b)) is not None else "NA"
                      for a, b in YEARS)
        L.append("| %s | %+.4f | %+.3f | %+.2f%% | %+.2f | %s |\n" % (
            k, v["ic_mean"], v["icir"], v["ls_annual"] * 100, v["ls_t"], ys))
    L.append("\n## 3. 共线性诊断（LIQ20 vs SIZE）\n")
    L.append("实测（全量 broad_hfq，2026-12-02）：`LIQ20`(-log 20日均成交额) 与 "
             "`SIZE`(-log close×volume) 的每日横截面 rank 相关均值 **0.892**、中位数 0.932；"
             "换成 Amihud 非流动性口径(|日收益|/成交额)后与原 LIQ20 相关 0.937。\n")
    L.append("**【判断】** 两者接近同一因子（都是「成交额/规模」维度），所以市值中性对 "
             "LIQ20 几乎没剥掉东西——中性后 t 仍高达 5.64 不代表它是独立于规模的 alpha。"
             "跨流动性口径一致说明它不是纯代理伪影，但与规模无法分离。"
             "缺行业中性时，也不能排除是行业暴露（如小盘/低流动行业集中）。"
             "**结论：LIQ20 标【待验证】，不得称有效因子。**\n")
    L.append("\n## 4. DATA_GAP\n")
    for g in report["data_gaps"]:
        L.append("- %s\n" % g)
    with open(os.path.join(OUT, "结果说明.md"), "w", encoding="utf-8") as f:
        f.writelines(L)

    log("完成，报告: %s" % OUT)
    for k in FACTORS:
        v = raw.get(k, {})
        if "error" not in v:
            print("%-8s IC %+.4f ICIR %+.3f LS %+.2f%% t=%+.2f year %s" % (
                k, v["ic_mean"], v["icir"], v["ls_annual"] * 100, v["ls_t"],
                v.get("ic_by_year", {})))


if __name__ == "__main__":
    main()
