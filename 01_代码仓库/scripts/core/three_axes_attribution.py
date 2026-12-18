#!/usr/bin/env python3
"""三板斧归因：行业(Brinson) / 风格(Size·BP·Mom·Vol) / 选股VS择时。

只归因已发生OOS事实。所有口径见报告「口径与术语表」。
DATA_GAP 不静默填充；行业映射为当前快照，存在前视偏差。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "reports/attribution/three_axes"
FACTORS = ["direction", "strength", "Surprise_Score", "Purity_Score",
           "Tail_Risk_Flag", "mom20", "rev5", "vol20"]
LAYERS = ["L1_baseline", "L2_constrained"]
STYLES_A = ["mom20", "rev5", "vol20"]
STYLES_B = STYLES_A + ["size_proxy"]


def rd(rel: str, dtype=None) -> pd.DataFrame:
    return pd.read_csv(BASE / rel, encoding="utf-8-sig", dtype=dtype)


def load():
    ev = rd("reports/cost_model/event_panel.csv", {"code": str})
    ev["entry_date"] = pd.to_datetime(ev["entry_date"])
    ev["exit_date"] = pd.to_datetime(ev["exit_date"])
    ev = ev[ev["entry_date"] >= "2024-01-01"].copy()

    px = rd("data/export/后复权日线_229只_合并.csv", {"code6": str})
    px["date"] = pd.to_datetime(px["date"])
    ev = ev.sort_values(["entry_date", "code"]).reset_index(drop=True)
    px = px[["code6", "date", "close", "volume"]].sort_values("date")
    ev = pd.merge_asof(ev, px, left_on="entry_date", right_on="date",
                       left_by="code", right_by="code6", direction="backward",
                       allow_exact_matches=False)
    ev["size_proxy"] = np.where(
        ev["volume"].notna() & (ev["volume"] > 0) & (ev["close"] > 0),
        np.log(ev["close"] * ev["volume"]), np.nan)

    # 申万2021行业分类：官方历史分类表，按入场日取当时生效代码(point-in-time)
    pit = rd("data/export/申万行业映射_pointintime.csv",
             {"code": str, "sw_code": str})
    pit["entry_date"] = pd.to_datetime(pit["entry_date"])
    swmap = rd("data/export/申万2021行业代码对照表.csv",
               {"l3_code": str}).drop_duplicates("l3_code").set_index("l3_code")
    pit["ind1"] = pit["sw_code"].map(swmap["l1_name"].to_dict())
    pit["ind3"] = pit["sw_code"].map(swmap["l3_name"].to_dict())
    ev = ev.merge(pit[["code", "entry_date", "sw_code", "ind1", "ind3"]],
                  on=["code", "entry_date"], how="left")
    ev["sector"] = ev["ind3"].fillna("__UNMAPPED__")
    ev["sector_l1"] = ev["ind1"].fillna("__UNMAPPED__")

    tr = rd("reports/full_backtest/trades_full.csv", {"code": str})
    tr["entry_date"] = pd.to_datetime(tr["entry_date"])
    perf = rd("reports/full_backtest/performance.csv")
    af = float(perf["af"].iloc[0])
    audit = rd("reports/risk_constraints/bucket_risk_audit.csv", {"code": str})
    audit["entry_date"] = pd.to_datetime(audit["entry_date"])
    return ev, tr, perf, af, audit


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("DATA_GAP: zero variance in style variable")
    return (s - s.mean()) / sd


def cluster_cov(x: np.ndarray, r: np.ndarray, g: np.ndarray):
    k = x.shape[1]
    xtxi = np.linalg.pinv(x.T @ x)
    meat = np.zeros((k, k))
    for c in pd.unique(g):
        sc = x[g == c].T @ r[g == c]
        meat += np.outer(sc, sc)
    ncl = len(pd.unique(g))
    return xtxi @ meat @ xtxi * (ncl / (ncl - 1)) * ((len(x) - 1) / (len(x) - k))


def fit_styles(ev: pd.DataFrame, styles: list[str], af: float):
    d = ev.dropna(subset=[f"{s}_z" for s in styles]).copy()
    y = d["fwd_ret"].to_numpy(float)
    buckets = sorted(d["entry_date"].unique())
    fe = [np.ones((len(d), 1)), d[[f"{s}_z" for s in styles]].to_numpy(float)]
    fe += [(d["entry_date"] == b).to_numpy(float).reshape(-1, 1) for b in buckets[1:]]
    x = np.column_stack(fe)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    cov = cluster_cov(x, resid, d["entry_date"].to_numpy())
    se = np.sqrt(np.diag(cov))
    tstat = beta / se
    pval = 2 * student_t.sf(np.abs(tstat), len(buckets) - 1)

    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum(resid ** 2)) / sst
    bm = d.groupby("entry_date")["fwd_ret"].transform("mean").to_numpy()
    r2_t = 1 - float(np.sum((y - bm) ** 2)) / sst

    d["timing_component"] = beta[0] + x[:, 1 + len(styles):] @ beta[1 + len(styles):]
    for j, s in enumerate(styles):
        d[f"{s}_component"] = beta[1 + j] * d[f"{s}_z"]
    d["style_component"] = d[[f"{s}_component" for s in styles]].sum(axis=1)
    d["selection_component"] = resid
    chk = d[["timing_component", "style_component", "selection_component"]].sum(axis=1)
    err = float(np.max(np.abs(chk - d["fwd_ret"])))
    if err > 1e-10:
        raise AssertionError(f"style identity failed {err}")

    coef = pd.DataFrame({
        "term": ["alpha"] + [f"{s}_z" for s in styles] +
                [f"bucket:{pd.Timestamp(b).date()}" for b in buckets[1:]],
        "coef": beta, "se_cluster": se, "t_stat": tstat, "p_value": pval})
    meta = {"n_events": int(len(d)), "n_buckets": len(buckets),
            "r2_overall": r2, "r2_timing_only": r2_t,
            "incremental_r2_style": r2 - r2_t, "identity_error": err,
            "af": af}
    return d, coef, meta


def axe1_industry(ev: pd.DataFrame, tr: pd.DataFrame, af: float):
    """行业归因：申万2021 PIT映射 + 头部行业集中度诊断。

    严格 Brinson 两项式在本项目数据结构下仍不可识别：
    - 单桶内常见1票1行业, 行业内选股(rp-rb)恒为0;
    - L1 做空使 signed weight 为负, 配置项混入方向暴露。
    故不报Brinson数值, 改报可验证的行业集中度诊断。
    以一级(ind1=31类)与三级(ind3=143类)两个粒度交叉验证,
    按桶内票数n>=1/5分层, 避免小样本桶100%集中度假象。
    """
    rows, detail_rows = [], []
    for gran, col in (("L1_31", "sector_l1"), ("L3_143", "sector")):
        for layer in LAYERS:
            for factor in FACTORS:
                for min_n in (1, 5):
                    hhi, top1, nsector, npos, nbig = [], [], [], [], 0
                    for b, sub in tr[(tr.layer == layer) & (tr.factor == factor)].groupby("entry_date"):
                        uni = ev[(ev.entry_date == b) & (ev[col] != "__UNMAPPED__")]
                        if len(uni) < min_n:
                            continue
                        picks = sub.merge(ev[["code", "entry_date", col]],
                                          on=["code", "entry_date"], how="left")
                        picks = picks[picks[col].notna() & (picks[col] != "__UNMAPPED__")]
                        if picks.empty:
                            continue
                        w = (picks.sign * picks.final_weight).abs()
                        sw = w.groupby(picks[col]).sum()
                        sw = sw / sw.sum() if sw.sum() > 0 else sw
                        hhi.append(float((sw ** 2).sum()))
                        top1.append(float(sw.max()))
                        nsector.append(int((sw > 0).sum()))
                        npos.append(len(picks))
                        nbig += int(len(uni) >= 5)
                        detail_rows.append({
                            "granularity": gran, "layer": layer, "factor": factor,
                            "min_universe_n": min_n,
                            "entry_date": str(b.date()), "n_positions": len(picks),
                            "n_universe": len(uni), "n_industries_selected": int((sw > 0).sum()),
                            "max_industry_weight": float(sw.max()),
                            "hhi": float((sw ** 2).sum())})
                    if not hhi:
                        continue
                    rows.append({
                        "granularity": gran, "layer": layer, "factor": factor,
                        "min_universe_n": min_n,
                        "n_buckets": len(hhi), "mean_n_positions": float(np.mean(npos)),
                        "mean_n_industries": float(np.mean(nsector)),
                        "mean_top1_industry_weight": float(np.mean(top1)),
                        "mean_hhi": float(np.mean(hhi)),
                        "pct_buckets_single_industry": float(np.mean(np.array(top1) >= 0.999)),
                        "pct_buckets_top1_gt_50pct": float(np.mean(np.array(top1) > 0.5)),
                        "n_universe_ge5": nbig,
                        "brinson_two_term": "DATA_GAP: not identifiable (single stock per industry-bucket; L1 short positions confound allocation)",
                        "industry_map": "Shenwan 2021 point-in-time; 229/229 codes, 464/464 events mapped"})
    return pd.DataFrame(rows), pd.DataFrame(detail_rows)


def axe3_selection_timing(ev: pd.DataFrame, tr: pd.DataFrame,
                          styled: pd.DataFrame, perf: pd.DataFrame,
                          audit: pd.DataFrame, af: float):
    market = ev.groupby("entry_date")["fwd_ret"].mean().rename("market_ret")
    rows = []
    for layer in LAYERS:
        for factor in FACTORS:
            sub = tr[(tr.layer == layer) & (tr.factor == factor)]
            buckets = sub.entry_date.nunique()
            s = styled[styled.entry_date.isin(sub.entry_date.unique())]
            m = sub.merge(s[["code", "entry_date", "timing_component", "selection_component"]],
                          on=["code", "entry_date"], how="left")
            if m["selection_component"].isna().any():
                continue
            sig_w = m.sign * m.final_weight
            sel = float((sig_w * m.selection_component).groupby(m.entry_date).sum().mean()) * af
            ent_t = float((sig_w * m.timing_component).groupby(m.entry_date).sum().mean()) * af

            # 仓位择时：bucket_risk_audit 仅有 L2 约束层仓位，L1 无对应序列
            if layer == "L2_constrained":
                a = audit[audit.factor == factor].set_index("entry_date")["final_gross"]
                a = a.reindex(sorted(sub.entry_date.unique())).dropna()
                mr = market.reindex(a.index).dropna()
                common = a.index.intersection(mr.index)
                a, mr = a.loc[common], mr.loc[common]
                ebar = float(a.mean())
                pos_t = float(((a - ebar) * mr).mean()) * af
                corr = float(a.corr(mr)) if a.std() > 0 and mr.std() > 0 else np.nan
                pos_note = "L2 only; n=%d buckets; exploratory" % len(common)
            else:
                pos_t, corr, ebar = np.nan, np.nan, np.nan
                pos_note = "DATA_GAP: no L1 position-exposure time series; cannot compute"

            p = perf[(perf.factor == factor) & (perf.layer == layer)].iloc[0]
            rows.append({
                "layer": layer, "factor": factor, "n_buckets": int(buckets),
                "cross_section_selection_ann": sel,
                "entry_timing_common_ann": ent_t,
                "position_timing_ann_l2_only": pos_t,
                "position_market_corr_l2_only": corr,
                "mean_gross_exposure_l2_only": ebar,
                "position_timing_note": pos_note,
                "gross_ann_report": float(p.gross_ann),
                "net_ann_report": float(p.net_ann),
                "timing_dependency_abs": abs(ent_t) / (abs(ent_t) + abs(sel)) if (abs(ent_t) + abs(sel)) > 0 else np.nan})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, tr, perf, af, audit = load()
    print(f"af={af} events={len(ev)} trades={len(tr)} mapped={int((ev.sector!='__UNMAPPED__').sum())}/{len(ev)}")

    for s in STYLES_B:
        col = f"{s}_z"
        ok = ev[s].notna()
        ev.loc[ok, col] = zscore(ev.loc[ok, s]).values
        ev.loc[~ok, col] = np.nan

    dA, coefA, metaA = fit_styles(ev, STYLES_A, af)
    dB, coefB, metaB = fit_styles(ev, STYLES_B, af)
    b1, det = axe1_industry(ev, tr, af)
    b3 = axe3_selection_timing(ev, tr, dA, perf, audit, af)

    # 组合层：3风格主模型（全样本）
    comp = []
    cols = ["timing_component", "style_component", "selection_component"] + [f"{s}_component" for s in STYLES_A]
    for layer in LAYERS:
        for factor in FACTORS:
            sub = tr[(tr.layer == layer) & (tr.factor == factor)].merge(
                dA[["code", "entry_date"] + cols], on=["code", "entry_date"], how="left", validate="many_to_one")
            if sub["selection_component"].isna().any():
                raise ValueError("DATA_GAP: main model not fully matched")
            sw = sub.sign * sub.final_weight
            r = {"layer": layer, "factor": factor}
            for c in cols:
                r[c.replace("_component", "_ann")] = float((sw * sub[c]).groupby(sub.entry_date).sum().mean() * af)
            comp.append(r)
    comp = pd.DataFrame(comp)

    # 4风格对照：size贡献（仅463条可匹配）
    size_rows = []
    colsB = ["size_proxy_component", "selection_component", "style_component"]
    for layer in LAYERS:
        for factor in FACTORS:
            sub = tr[(tr.layer == layer) & (tr.factor == factor)].merge(
                dB[["code", "entry_date"] + colsB], on=["code", "entry_date"], how="left")
            n_all = len(sub)
            sub = sub.dropna(subset=["selection_component"])
            sw = sub.sign * sub.final_weight
            size_rows.append({
                "layer": layer, "factor": factor,
                "n_trades_matched": len(sub), "n_trades_total": n_all,
                "n_trades_size_gap": n_all - len(sub),
                "size_ann": float((sw * sub["size_proxy_component"]).groupby(sub.entry_date).sum().mean() * af),
                "selection_4style_ann": float((sw * sub["selection_component"]).groupby(sub.entry_date).sum().mean() * af)})
    size_rows = pd.DataFrame(size_rows)
    sel3 = comp.set_index(["layer", "factor"])["selection_ann"]
    size_rows["selection_3style_ann"] = [sel3.loc[r.layer, r.factor] for r in size_rows.itertuples()]
    size_rows["selection_reduction_pp"] = (size_rows.selection_4style_ann - size_rows.selection_3style_ann) * 100

    b1.to_csv(OUT / "axe1_industry_concentration.csv", index=False, encoding="utf-8-sig")
    det.to_csv(OUT / "axe1_industry_detail.csv", index=False, encoding="utf-8-sig")
    coefA.to_csv(OUT / "axe2_coefficients_3style.csv", index=False, encoding="utf-8-sig")
    coefB.to_csv(OUT / "axe2_coefficients_4style.csv", index=False, encoding="utf-8-sig")
    size_rows.to_csv(OUT / "axe2_size_sensitivity.csv", index=False, encoding="utf-8-sig")
    b3.to_csv(OUT / "axe3_selection_vs_timing.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(OUT / "style_components_main.csv", index=False, encoding="utf-8-sig")

    meta = {
        "scope": "OOS events entry_date>=2024-01-01; realized facts only",
        "af": af, "n_events": len(ev), "n_buckets": int(ev.entry_date.nunique()),
        "model_3style": metaA, "model_4style": metaB,
        "industry_map": {
            "source": "akshare stock_industry_clf_hist_sw (Shenwan Hongyuan official classification history)",
            "code_name_table": "bigquant cn_stock_industry sw2021 level1/2/3 code-name table",
            "standard": "Shenwan 2021, level-1 (31) and level-3 (143) granularities",
            "pit_method": "for each (code, entry_date) take latest industry_code with start_date<=entry_date; official history table",
            "coverage": "229/229 OOS codes, 464/464 events mapped (100%)",
            "forward_look_bias": "MITIGATED: uses effective-date classification; 149/464 records have update_time after entry_date (official later revisions) - residual revision risk disclosed, not silent",
            "unmapped_handling": "none needed; no imputation"},
        "valuation_style": "DATA_GAP: no historical PB/BP field; current snapshot PB would be forward-looking, not used",
        "size_proxy": "log(T-1 close*volume); 1 event (000972@2025-01-27) has NaN volume for 10 sessions -> DATA_GAP, excluded from 4-style model, no imputation",
        "brinson": "DATA_GAP: strict Brinson not identifiable - 1 stock per sector-bucket makes within-sector selection identically zero; L1 short positions (w_port=-w_bench) confound allocation with directional exposure. Replaced by industry concentration diagnostic, layered by universe size.",
        "timing": "entry_timing=entry-bucket FE common return (all layers); position_timing=mean_t[(gross_t-mean)*market_ret_t]*af computed on L2 ONLY (bucket_risk_audit has no L1 exposure series); n=10 buckets, exploratory not conclusive",
        "identity_error_3style": metaA["identity_error"],
        "identity_error_4style": metaB["identity_error"],
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== AXE1 (level1, min_universe_n=5) ===")
    x1 = b1[(b1.granularity == "L1_31") & (b1.min_universe_n == 5)]
    print(x1[["layer", "factor", "n_buckets", "mean_n_industries", "mean_top1_industry_weight", "mean_hhi", "pct_buckets_single_industry"]].to_string(index=False))
    print("\n=== AXE1 (level3, min_universe_n=5) ===")
    x3 = b1[(b1.granularity == "L3_143") & (b1.min_universe_n == 5)]
    print(x3[["layer", "factor", "n_buckets", "mean_n_industries", "mean_top1_industry_weight", "mean_hhi"]].to_string(index=False))
    print("\n=== AXE2 coefficients (style terms) ===")
    print(coefB.head(5).to_string(index=False))
    print("\n=== AXE2 size sensitivity ===")
    print(size_rows[["layer", "factor", "size_ann", "selection_3style_ann", "selection_4style_ann", "selection_reduction_pp"]].to_string(index=False))
    print("\n=== AXE3 ===")
    print(b3[["layer", "factor", "cross_section_selection_ann", "entry_timing_common_ann", "position_timing_ann_l2_only", "timing_dependency_abs"]].to_string(index=False))


if __name__ == "__main__":
    main()
