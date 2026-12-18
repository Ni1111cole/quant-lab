#!/usr/bin/env python3
"""复盘：区分「能力」(横截面选股) 与「市场风格红利」(入场时点+风格暴露)。

口径：
  毛收益 = 入场时点(timing) + 风格暴露(style) + 选股残差(selection)
  能力 = 选股残差（剔除时点与已知风格后，同桶内选对个股的部分）
  市场风格红利 = 入场时点 + 风格暴露（承担系统性敞口/择时的部分）
  成本单列，不摊入能力/红利；净收益 = 毛收益 - 成本。

能力判定门槛（全部满足才算「能力」，否则一律【待验证】或「运气/红利」）：
  1) selection_ann > 0
  2) 桶级 selection 序列 t 检验显著(p<0.05)，含 Newey-West(lag=1) HAC 稳健口径
  3) 剥离 size_proxy 后仍为正
  4) L2 风控约束后仍为正
  5) 净额能力(selection - 成本) > 0

只归因已发生 OOS 事实，不改风控阈值，不给调仓建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "scripts"))
from three_axes_attribution import (load, fit_styles, zscore, STYLES_A, STYLES_B,
                                    FACTORS, LAYERS)  # noqa: E402

OUT = BASE / "reports/review"
OUT.mkdir(parents=True, exist_ok=True)


def nw_tstat(x: np.ndarray, lag: int = 1) -> tuple[float, float]:
    """Newey-West HAC 均值 t 检验。"""
    x = np.asarray(x, float)
    n = len(x)
    mu = float(x.mean())
    e = x - mu
    g0 = float(e @ e / n)
    var = g0
    for L in range(1, lag + 1):
        gl = float(e[L:] @ e[:-L] / n)
        var += 2 * (1 - L / (lag + 1)) * gl
    se = np.sqrt(max(var, 0) / n)
    t = mu / se if se > 0 else np.nan
    p = 2 * student_t.sf(abs(t), n - 1) if np.isfinite(t) else np.nan
    return float(t), float(p)


def bucket_contrib(sub: pd.DataFrame, col: str) -> np.ndarray:
    """按桶汇总 signed_weight × 组件。"""
    sig = sub.sign * sub.final_weight
    return (sig * sub[col]).groupby(sub.entry_date).sum().to_numpy(float)


def main():
    ev, tr, perf, af, audit = load()
    for s in STYLES_B:
        col = f"{s}_z"
        ok = ev[s].notna()
        ev.loc[ok, col] = zscore(ev.loc[ok, s]).values
        ev.loc[~ok, col] = np.nan
    styled3, coef3, meta3 = fit_styles(ev, STYLES_A, af)
    styled4, coef4, meta4 = fit_styles(ev, STYLES_B, af)

    rows, detail = [], []
    for layer in LAYERS:
        for factor in FACTORS:
            sub = tr[(tr.layer == layer) & (tr.factor == factor)].copy()
            s3 = sub.merge(styled3[["code", "entry_date", "timing_component",
                                   "style_component", "selection_component"]],
                           on=["code", "entry_date"], how="left")
            s4 = sub.merge(styled4[["code", "entry_date", "selection_component"]]
                           .rename(columns={"selection_component": "selection_4s"}),
                           on=["code", "entry_date"], how="left")
            # 主口径=3风格(全覆盖464条)；4风格仅稳健性检验，允许1条size缺失
            if s3["selection_component"].isna().any():
                continue

            sig = s3.sign * s3.final_weight
            sel_t = bucket_contrib(s3, "selection_component")
            tim_t = bucket_contrib(s3, "timing_component")
            sty_t = bucket_contrib(s3, "style_component")
            s4v = s4.dropna(subset=["selection_4s"])
            sel4_t = bucket_contrib(s4v, "selection_4s")

            sel_ann, tim_ann, sty_ann = sel_t.mean() * af, tim_t.mean() * af, sty_t.mean() * af
            sel4_ann = sel4_t.mean() * af
            # 用报告毛收益作分母，避免权重×收益的近似误差
            p = perf[(perf.factor == factor) & (perf.layer == layer)].iloc[0]
            gross = float(p.gross_ann)
            cost = float(p.cost_drag_ann)
            net = float(p.net_ann)

            sel_tstat, sel_p = nw_tstat(sel_t)
            sel_plain = float(sel_t.mean() / (sel_t.std(ddof=1) / np.sqrt(len(sel_t))))
            tim_tstat, tim_p = nw_tstat(tim_t)
            sty_tstat, sty_p = nw_tstat(sty_t)

            # 能力/红利二分（以报告毛收益为分母）
            ability_share = sel_ann / gross if gross != 0 else np.nan
            dividend_share = (tim_ann + sty_ann) / gross if gross != 0 else np.nan
            dividend_ann = tim_ann + sty_ann

            # 判定门槛
            cond = {
                "选股为正": bool(sel_ann > 0),
                "HAC显著(p<0.05)": bool(np.isfinite(sel_p) and sel_p < 0.05),
                "剥离size后仍正": bool(sel4_ann > 0),
                "净额能力为正": bool(sel_ann - cost > 0),
            }
            verdict = "能力成立" if all(cond.values()) else (
                "红利主导" if dividend_share > 0.5 and abs(ability_share) < abs(dividend_share) else
                "运气/噪声" if not cond["HAC显著(p<0.05)"] and sel_ann > 0 else
                "负选股" if sel_ann < 0 else "未达标")

            rows.append({
                "layer": layer, "factor": factor,
                "gross_ann": gross, "cost_ann": cost, "net_ann": net,
                "timing_ann": tim_ann, "style_ann": sty_ann,
                "dividend_ann": dividend_ann, "ability_ann": sel_ann,
                "ability_share": ability_share, "dividend_share": dividend_share,
                "selection_4style_ann": sel4_ann,
                "sel_t_hac": sel_tstat, "sel_p_hac": sel_p, "sel_t_plain": sel_plain,
                "tim_t_hac": tim_tstat, "tim_p_hac": tim_p,
                "sty_t_hac": sty_tstat, "sty_p_hac": sty_p,
                "sel_minus_cost": sel_ann - cost,
                "cond_positive": cond["选股为正"],
                "cond_significant": cond["HAC显著(p<0.05)"],
                "cond_size_robust": cond["剥离size后仍正"],
                "cond_net_positive": cond["净额能力为正"],
                "verdict": verdict,
                "n_buckets": int(len(sel_t)),
            })
            for d, label, src in [(sel_t, "selection", s3), (tim_t, "timing", s3),
                                  (sty_t, "style", s3), (sel4_t, "selection_4style", s4v)]:
                buckets = sorted(src.entry_date.unique())
                for dt, val in zip(buckets, d):
                    detail.append({"layer": layer, "factor": factor,
                                   "entry_date": str(pd.Timestamp(dt).date()),
                                   "component": label, "bucket_contrib": float(val)})

    res = pd.DataFrame(rows)
    det = pd.DataFrame(detail)
    res.to_csv(OUT / "ability_vs_style_split.csv", index=False, encoding="utf-8-sig")
    det.to_csv(OUT / "ability_vs_style_bucket_detail.csv", index=False, encoding="utf-8-sig")

    print("=== 能力 vs 市场风格红利（L1） ===")
    x = res[res.layer == "L1_baseline"]
    print(x[["factor", "gross_ann", "dividend_ann", "ability_ann", "ability_share",
             "sel_p_hac", "sel_minus_cost", "verdict"]].to_string(index=False))
    print("\n=== 能力 vs 市场风格红利（L2） ===")
    y = res[res.layer == "L2_constrained"]
    print(y[["factor", "gross_ann", "dividend_ann", "ability_ann", "ability_share",
             "sel_p_hac", "sel_minus_cost", "verdict"]].to_string(index=False))
    print(f"\n模型: 3style R2={meta3['r2_overall']:.4f}, 4style R2={meta4['r2_overall']:.4f}; "
          f"恒等式误差 3s={meta3['identity_error']:.2e}, 4s={meta4['identity_error']:.2e}")
    res.to_csv(OUT / "ability_vs_style_split.csv", index=False, encoding="utf-8-sig")
    det.to_csv(OUT / "ability_vs_style_bucket_detail.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
