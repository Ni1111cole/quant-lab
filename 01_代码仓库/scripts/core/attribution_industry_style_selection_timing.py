#!/usr/bin/env python3
"""行业/风格/选股VS择时归因（已发生OOS数据）。

模型：fwd_ret_i,t = alpha + sum_k beta_k * style_ik,t + gamma_entry_date,t + epsilon_i,t
- gamma_entry_date：入场桶共同收益，作为内部「择时/共同暴露」项；不是外部基准。
- sum_k beta_k * style_ik,t：风格项；风格变量均为T-1及以前信息。
- epsilon_i,t：选股残差；行业映射缺失，因此残差仍包含行业效应。
- 组合贡献按实际 signed_weight=sign×final_weight 加权，严格加总到 gross_contrib；净收益=毛收益-成本。

输入：
  reports/cost_model/event_panel.csv
  data/export/后复权日线_229只_合并.csv
  reports/full_backtest/trades_full.csv
  reports/full_backtest/performance.csv
输出：
  reports/attribution/portfolio_attribution.csv
  reports/attribution/model_coefficients.csv
  reports/attribution/stock_contributions.csv
  reports/attribution/style_timing_model.json
  reports/attribution/attribution_stacked.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

FACTORS = [
    "direction", "strength", "Surprise_Score", "Purity_Score",
    "Tail_Risk_Flag", "mom20", "rev5", "vol20",
]
LAYERS = ["L1_baseline", "L2_constrained"]
STYLES = ["mom20", "rev5", "vol20"]
SIZE_PROXY_LABEL = "Size/liquidity proxy (T-1 log close*volume)"
STYLE_LABELS = {
    "mom20": "Momentum (T-1 20d)",
    "rev5": "Reversal (T-1 5d)",
    "vol20": "Volatility (T-1 20d)",
}
COMPONENTS = ["timing", "mom20", "rev5", "vol20", "selection"]


def read_csv(path: Path, dtype=None):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=dtype)


def build_event_data(base: Path) -> pd.DataFrame:
    event = read_csv(base / "reports/cost_model/event_panel.csv", {"code": str})
    prices = read_csv(
        base / "data/export/后复权日线_229只_合并.csv", {"code6": str}
    )
    event["entry_date"] = pd.to_datetime(event["entry_date"])
    event["exit_date"] = pd.to_datetime(event["exit_date"])
    prices["date"] = pd.to_datetime(prices["date"])
    event = event[event["entry_date"] >= pd.Timestamp("2024-01-01")].copy()
    event = event.sort_values(["entry_date", "code"]).reset_index(drop=True)

    # T-1 size/liquidity proxy: strictly earlier than entry_date.
    px = prices[["code6", "date", "close", "volume"]].sort_values("date")
    event = pd.merge_asof(
        event,
        px,
        left_on="entry_date",
        right_on="date",
        left_by="code",
        right_by="code6",
        direction="backward",
        allow_exact_matches=False,
    )
    if event["date"].isna().any():
        missing = event.loc[event["date"].isna(), ["code", "entry_date"]]
        raise ValueError(f"DATA_GAP: T-1 price missing for {len(missing)} events")
    if not (event["date"] < event["entry_date"]).all():
        raise ValueError("DATA_GAP: size proxy uses entry-day or future price")
    event["size_proxy"] = np.log(event["close"] * event["volume"])

    # Cross-sectional standardization across OOS events. No future information.
    for col in STYLES:
        if event[col].isna().any():
            raise ValueError(f"DATA_GAP: {col} missing")
        sd = event[col].std(ddof=0)
        if sd <= 0:
            raise ValueError(f"DATA_GAP: {col} has zero variance")
        event[f"{col}_z"] = (event[col] - event[col].mean()) / sd
    return event


def cluster_robust_cov(x: np.ndarray, resid: np.ndarray, clusters: np.ndarray):
    n, k = x.shape
    xtx_inv = np.linalg.pinv(x.T @ x)
    meat = np.zeros((k, k))
    for g in pd.unique(clusters):
        idx = clusters == g
        score = x[idx].T @ resid[idx]
        meat += np.outer(score, score)
    n_clusters = len(pd.unique(clusters))
    correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k))
    return xtx_inv @ meat @ xtx_inv * correction


def fit_model(event: pd.DataFrame):
    y = event["fwd_ret"].to_numpy(dtype=float)
    style_cols = [f"{c}_z" for c in STYLES]
    buckets = sorted(pd.unique(event["entry_date"]))
    x_parts = [np.ones((len(event), 1)), event[style_cols].to_numpy(dtype=float)]
    for bucket in buckets[1:]:
        x_parts.append((event["entry_date"] == bucket).to_numpy(dtype=float).reshape(-1, 1))
    x = np.column_stack(x_parts)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    cov = cluster_robust_cov(x, resid, event["entry_date"].to_numpy())
    se = np.sqrt(np.diag(cov))
    n, k = x.shape
    n_clusters = len(buckets)
    df_resid = n_clusters - 1
    t_stats = beta / se
    p_values = 2 * student_t.sf(np.abs(t_stats), df_resid)

    sst = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum(resid ** 2))
    r2_overall = 1 - sse / sst

    # Timing-only model: bucket means.
    bucket_mean = event.groupby("entry_date")["fwd_ret"].transform("mean").to_numpy()
    sse_timing = float(np.sum((y - bucket_mean) ** 2))
    r2_timing = 1 - sse_timing / sst

    # Within-bucket style R2.
    y_w = y - bucket_mean
    style_x = event[style_cols].to_numpy(dtype=float)
    style_x_w = style_x - event.groupby("entry_date")[style_cols].transform("mean").to_numpy()
    beta_w = np.linalg.lstsq(style_x_w, y_w, rcond=None)[0]
    resid_w = y_w - style_x_w @ beta_w
    r2_within = 1 - float(np.sum(resid_w ** 2)) / float(np.sum(y_w ** 2))

    terms = ["alpha"] + style_cols + [f"bucket:{pd.Timestamp(b).date()}" for b in buckets[1:]]
    coef_df = pd.DataFrame({
        "term": terms,
        "coef": beta,
        "se_cluster_entry_date": se,
        "t_stat": t_stats,
        "p_value": p_values,
    })

    # Exact additive decomposition at event level.
    event = event.copy()
    event["timing_component"] = beta[0] + x[:, 1 + len(STYLES):] @ beta[1 + len(STYLES):]
    for j, col in enumerate(STYLES):
        event[f"{col}_component"] = beta[1 + j] * event[f"{col}_z"]
    event["style_component"] = event[[f"{c}_component" for c in STYLES]].sum(axis=1)
    event["selection_component"] = resid
    check = event[["timing_component", "style_component", "selection_component"]].sum(axis=1)
    max_err = float(np.max(np.abs(check - event["fwd_ret"])))
    if max_err > 1e-10:
        raise AssertionError(f"Attribution identity failed: {max_err}")

    meta = {
        "n_events": int(len(event)),
        "n_buckets": int(n_clusters),
        "n_parameters": int(k),
        "r2_overall": float(r2_overall),
        "r2_timing_only": float(r2_timing),
        "r2_within_bucket_style": float(r2_within),
        "incremental_r2_style_given_timing": float(r2_overall - r2_timing),
        "max_identity_error": max_err,
        "cluster": "entry_date",
        "n_clusters": int(n_clusters),
        "df_resid": int(df_resid),
        "annualization_factor": None,  # filled by caller from performance.csv
    }
    return event, coef_df, meta


def portfolio_attribution(base: Path, event: pd.DataFrame, meta: dict):
    trades = read_csv(base / "reports/full_backtest/trades_full.csv", {"code": str})
    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    perf = read_csv(base / "reports/full_backtest/performance.csv")
    af = float(perf["af"].iloc[0])
    meta["annualization_factor"] = af
    n_buckets = int(trades["entry_date"].nunique())

    component_cols = ["timing_component"] + [f"{c}_component" for c in STYLES] + ["selection_component"]
    merged = trades.merge(
        event[["code", "entry_date"] + component_cols],
        on=["code", "entry_date"],
        how="left",
        validate="many_to_one",
    )
    if merged[component_cols].isna().any().any():
        raise ValueError("DATA_GAP: trades not fully matched to event attribution")

    rows = []
    for layer in LAYERS:
        for factor in FACTORS:
            sub = merged[(merged["layer"] == layer) & (merged["factor"] == factor)].copy()
            sub["signed_weight"] = sub["sign"] * sub["final_weight"]
            w = sub["signed_weight"].to_numpy(dtype=float)
            row = {
                "factor": factor,
                "layer": layer,
                "n_trades": int(len(sub)),
                "n_buckets": int(sub["entry_date"].nunique()),
                "mean_abs_weight": float(np.abs(w).mean()),
                "mean_signed_weight": float(w.mean()),
            }
            for comp in COMPONENTS:
                col = f"{comp}_component"
                bucket_contrib = (sub["signed_weight"] * sub[col]).groupby(sub["entry_date"]).sum()
                row[f"{comp}_ann"] = float(bucket_contrib.mean() * af)
            row["selection_long_ann"] = float(
                (sub["signed_weight"].clip(lower=0) * sub["selection_component"])
                .groupby(sub["entry_date"]).sum().mean() * af
            )
            row["selection_short_ann"] = float(
                (sub["signed_weight"].clip(upper=0) * sub["selection_component"])
                .groupby(sub["entry_date"]).sum().mean() * af
            )
            bucket_exposure = sub.groupby("entry_date")["signed_weight"].agg(
                net="sum", gross=lambda x: x.abs().sum()
            )
            row["mean_gross_exposure"] = float(bucket_exposure["gross"].mean())
            row["mean_abs_net_exposure"] = float(bucket_exposure["net"].abs().mean())
            row["max_abs_net_exposure"] = float(bucket_exposure["net"].abs().max())
            row["pct_buckets_net_exposure_gt_10pct"] = float((bucket_exposure["net"].abs() > 0.10).mean())
            gross_ann = float(sub.groupby("entry_date")["gross_contrib"].sum().mean() * af)
            row["gross_ann_recomputed"] = gross_ann
            row["gross_attribution_sum"] = float(sum(row[f"{c}_ann"] for c in COMPONENTS))
            row["attribution_error"] = float(row["gross_attribution_sum"] - gross_ann)

            p = perf[(perf["factor"] == factor) & (perf["layer"] == layer)].iloc[0]
            row["gross_ann_report"] = float(p["gross_ann"])
            row["cost_drag_ann"] = float(p["cost_drag_ann"])
            row["net_ann_report"] = float(p["net_ann"])
            row["net_ann_recomputed"] = float(row["gross_ann_recomputed"] - row["cost_drag_ann"])
            row["net_reconcile_error"] = float(row["net_ann_recomputed"] - row["net_ann_report"])
            rows.append(row)
    return pd.DataFrame(rows), merged, af


def stock_contributions(merged: pd.DataFrame, af: float, n_buckets: int):
    rows = []
    for (layer, factor), sub in merged.groupby(["layer", "factor"]):
        g = sub.groupby("code").agg(
            n_trades=("trade_id" if "trade_id" in sub.columns else "code", "size"),
            net_contrib_sum=("net_contrib", "sum"),
            gross_contrib_sum=("gross_contrib", "sum"),
            cost_sum=("total_cost", "sum"),
        ).reset_index()
        g["net_ann_contribution"] = g["net_contrib_sum"] / n_buckets * af
        g["gross_ann_contribution"] = g["gross_contrib_sum"] / n_buckets * af
        g["layer"] = layer
        g["factor"] = factor
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def make_chart(attr: pd.DataFrame, out_path: Path):
    labels = []
    values = []
    colors = {
        "timing": "#6C7A89",
        "mom20": "#4C78A8",
        "rev5": "#F58518",
        "vol20": "#54A24B",
        "size_proxy": "#B279A2",
        "selection": "#E45756",
    }
    for layer in LAYERS:
        for factor in FACTORS:
            r = attr[(attr["layer"] == layer) & (attr["factor"] == factor)].iloc[0]
            labels.append(f"{factor}\n{layer.split('_')[0]}")
            values.append([r[f"{c}_ann"] * 100 for c in COMPONENTS])
    values = np.array(values)
    fig, ax = plt.subplots(figsize=(15, 6))
    pos = np.zeros(len(labels))
    neg = np.zeros(len(labels))
    for j, comp in enumerate(COMPONENTS):
        v = values[:, j]
        bottoms = np.where(v >= 0, pos, neg)
        ax.bar(np.arange(len(labels)), v, bottom=bottoms, label=comp, color=colors[comp])
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Annualized gross attribution (pp)")
    ax.set_title("Gross return attribution: timing / style / selection\nOOS 2024-2025, bucket-FE + style model, costs excluded")
    ax.legend(ncol=6, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    base = args.base.resolve()
    out = args.out or base / "reports/attribution"
    out.mkdir(parents=True, exist_ok=True)

    event = build_event_data(base)
    event, coef_df, meta = fit_model(event)
    attr, merged, af = portfolio_attribution(base, event, meta)
    stocks = stock_contributions(merged, af, int(event["entry_date"].nunique()))

    attr.to_csv(out / "portfolio_attribution.csv", index=False, encoding="utf-8-sig")
    coef_df.to_csv(out / "model_coefficients.csv", index=False, encoding="utf-8-sig")
    stocks.to_csv(out / "stock_contributions.csv", index=False, encoding="utf-8-sig")
    meta["industry_attribution"] = "DATA_GAP: no sector/industry mapping; selection residual retains industry effects"
    meta["benchmark"] = "internal equal-weight event-universe bucket fixed effect; no external benchmark"
    meta["style_variables"] = STYLE_LABELS
    meta["size_proxy"] = {
        "definition": SIZE_PROXY_LABEL,
        "missing_events": int(event["size_proxy"].isna().sum()),
        "status": "DATA_GAP: excluded from style model; no imputation",
    }
    meta["max_attribution_error"] = float(attr["attribution_error"].abs().max())
    meta["max_net_reconcile_error"] = float(attr["net_reconcile_error"].abs().max())
    with open(out / "style_timing_model.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    make_chart(attr, out / "attribution_stacked.png")

    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("\nPortfolio attribution (annualized, decimal):")
    print(attr[["factor", "layer", "timing_ann", "mom20_ann", "rev5_ann", "vol20_ann", "selection_ann", "gross_ann_report", "cost_drag_ann", "net_ann_report"]].to_string(index=False))


if __name__ == "__main__":
    main()
