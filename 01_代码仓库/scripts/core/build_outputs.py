#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聚合历史研究产物到 outputs/：report.json + metrics.csv + figures/ 软链接。

只读 reports/ 与 configs/，不重算、不改原报告。生成物是「聚合视图」，
权威明细仍在 reports/ 下；口径冲突时以 reports/ 与 configs/base.yaml 为准。

可由 scripts/05_attribution.py --step build_outputs 触发。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "base.yaml"
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"


def rd(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    # 沙箱 mkdir shim 对已存在目录会抛 EEXIST，即使 exist_ok=True；显式判断
    if not OUT.exists():
        OUT.mkdir()
    if not (OUT / "figures").exists():
        (OUT / "figures").mkdir()

    perf = rd(REPORTS / "full_backtest" / "performance.csv")
    split = rd(REPORTS / "review" / "ability_vs_style_split.csv")
    key = ["factor", "layer"]

    perf_cols = key + ["label", "direction", "gross_ann", "net_ann", "gross_sharpe",
                       "net_sharpe", "gross_mdd", "net_mdd", "net_win",
                       "n_trades", "cost_drag_ann", "cost_total_yuan", "n_buckets"]
    split_cols = key + ["timing_ann", "style_ann", "dividend_ann", "ability_ann",
                        "ability_share", "sel_t_hac", "sel_p_hac", "verdict"]
    m = perf[perf_cols].merge(split[split_cols], on=key, how="left", validate="one_to_one")
    m.insert(0, "config_version", cfg["version"])
    m["oos_status"] = "【待验证】"
    m["risk_verdict"] = "REJECT"
    m = m.sort_values(key).reset_index(drop=True)
    m.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")

    # 归因元信息
    ameta = json.loads((REPORTS / "attribution" / "three_axes" / "meta.json").read_text(encoding="utf-8"))
    c, o, r = cfg["cost_model"], cfg["oos"], cfg["risk"]
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M (GMT+8)")

    report = {
        "meta": {
            "generated_at": now,
            "config_version": cfg["version"],
            "baseline_id": cfg["baseline_id"],
            "baseline_status": cfg["baseline_status"],
            "calibration": {
                "sample": {
                    "oos_split": o["primary_split"],
                    "periods": o["periods"],
                    "walk_forward_first_oos": o["walk_forward_first_oos"],
                    "n_events": o["n_events"], "n_buckets": o["n_buckets"],
                    "required_segments": o["required_min_segments"],
                    "actual_segments": o["actual_segments"],
                },
                "cost": {k: c[k] for k in ("commission_rate", "commission_min_cny",
                                          "stamp_tax_rate", "transfer_fee_rate",
                                          "slippage_rate", "transfer_fee_mode",
                                          "alternate_mode")},
                "annualization": cfg["annualization"],
                "random_seed": cfg["random_seed"],
                "risk": r,
                "advice_policy": cfg["output"]["advice_policy"],
            },
            "sources": [
                "reports/full_backtest/performance.csv",
                "reports/review/ability_vs_style_split.csv",
                "reports/attribution/three_axes/meta.json",
                "configs/base.yaml",
            ],
            "note": "聚合视图，不重算；权威明细见 reports/。跨报告 walk_forward_first_oos 与主切分不同，已显式列出。",
        },
        "summary": {
            "n_factors": len(cfg["factors"]["names"]),
            "n_combinations": int(len(m)),
            "risk_verdict": r["current_verdict"],
            "ability_verdict": cfg["factors"]["ability_significance"],
            "significant_ability_count": int((m["sel_p_hac"] < 0.05).sum()),
            "min_ability_p": float(m["sel_p_hac"].min()),
            "identity_error_3style": ameta["identity_error_3style"],
            "identity_error_4style": ameta["identity_error_4style"],
        },
        "performance_and_ability": json.loads(m.to_json(orient="records", force_ascii=False)),
        "attribution": {
            "model_3style": ameta["model_3style"],
            "model_4style": ameta["model_4style"],
            "industry_map": ameta["industry_map"],
            "brinson": ameta["brinson"],
            "timing": ameta["timing"],
            "size_proxy": ameta["size_proxy"],
        },
        "data_gaps": cfg["data"]["known_gaps"] + [
            o["segment_status"], cfg["random_seed"]["status"],
        ],
        "artifacts": {
            "metrics_csv": "outputs/metrics.csv",
            "figures_dir": "outputs/figures",
            "figures_count": 0,
            "authoritative_reports_dir": "reports",
        },
    }

    # 图表软链接：平铺命名，避免同名覆盖
    pngs = sorted(REPORTS.rglob("*.png"))
    used: set[str] = set()
    n_link = 0
    for src in pngs:
        parent = src.parent.name
        name = f"{parent}__{src.name}"
        if name in used:
            name = f"{parent}__{src.parent.parent.name}__{src.name}"
        used.add(name)
        dst = OUT / "figures" / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(os.path.relpath(src, dst.parent), dst)
        n_link += 1
    report["artifacts"]["figures_count"] = n_link

    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[outputs] metrics.csv: {len(m)} 行 / {len(m.columns)} 列")
    print(f"[outputs] report.json: {len(json.dumps(report))} bytes")
    print(f"[outputs] figures/: {n_link} 个软链接")
    print(f"[outputs] 显著能力={report['summary']['significant_ability_count']}, "
          f"min p={report['summary']['min_ability_p']:.4f}, "
          f"裁决={report['summary']['risk_verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
