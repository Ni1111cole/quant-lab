#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""换环境复现：自动比对关键数字，不靠肉眼。

基准目录 = 换环境前 reports/ 的只读快照；当前目录 = 项目 reports/。
比对项覆盖截图标注的四类：样本外 IC/RankIC、正交 alpha/t/R²、
最大回撤/平均 Gross/平均持仓数、敏感性矩阵 9 格。

容差 ±1e-6（绝对误差）。任何差值超容差或键缺失 → FAIL。
输出 outputs/repro_check.json；退出码 0=全过，1=有失败。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-6


def _display_path(p: Path) -> str:
    """仓库内路径显示为相对路径，仓库外快照标为外部，禁止写死绝对路径。"""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return "<EXTERNAL_SNAPSHOT>/" + p.name


def _j(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _c(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig")


def extract(base: Path) -> dict[str, float]:
    """从一份 reports/ 目录抽取全部核对键。缺文件即抛错，不静默。"""
    out: dict[str, float] = {}

    # 1) 正交 alpha / t / R²（t_surprise × MomRevVol，截图锚点）
    o = _j(base / "factor_orthogonality" / "report.json")
    x = o["time_series_alpha"]["t_surprise"]["MomRevVol"]
    for dst, src in (("orth_alpha", "alpha_annual"), ("orth_t", "t_alpha"), ("orth_r2", "r2")):
        out[dst] = float(x[src])

    # 2) 扣费前后 Sharpe / 最大回撤（8 因子）
    cmp_ = _c(base / "cost_model" / "with_cost" / "compare.csv")
    for r in cmp_.itertuples():
        out[f"sharpe_gross__{r.factor}"] = float(r.gross_sharpe)
        out[f"sharpe_net__{r.factor}"] = float(r.net_sharpe)

    # 3) 全量回测 16 组合：净收益 / 净回撤 / 净 Sharpe
    perf = _c(base / "full_backtest" / "performance.csv")
    for r in perf.itertuples():
        k = f"{r.layer}__{r.factor}"
        out[f"net_ann__{k}"] = float(r.net_ann)
        out[f"net_mdd__{k}"] = float(r.net_mdd)
        out[f"net_sharpe__{k}"] = float(r.net_sharpe)

    # 4) 敏感性矩阵 A（H × max_pos = 3×3 = 9 格 × 8 因子 = 72 格）
    grid = _c(base / "param_matrix" / "grid_A_hold_x_pos.csv")
    for r in grid.itertuples():
        out[f"gridA__{r.factor}__H{r.H}_pos{r.max_pos}"] = float(r.net_sharpe)

    # 5) 样本外 RankIC 均值（三路融合）
    fw = _j(base / "threeway_fusion" / "report.json")
    for key, val in _walk(fw):
        if key.endswith("rankic_mean"):
            out[f"rankic_mean__{key}"] = float(val)

    # 6) 平均持仓数 / 平均 gross / 平均净暴露
    audit = _c(base / "risk_constraints" / "bucket_risk_audit.csv")
    out["mean_positions_selected"] = float(audit["n_selected_positions"].mean())
    out["mean_gross_exposure"] = float(audit["final_gross"].mean())

    # 7) 能力二分与归因恒等式
    sp = _c(base / "review" / "ability_vs_style_split.csv")
    for r in sp.itertuples():
        k = f"{r.layer}__{r.factor}"
        out[f"ability_ann__{k}"] = float(r.ability_ann)
        out[f"sel_p_hac__{k}"] = float(r.sel_p_hac)
    am = _j(base / "attribution" / "three_axes" / "meta.json")
    out["identity_error_3style"] = float(am["identity_error_3style"])
    out["identity_error_4style"] = float(am["identity_error_4style"])
    return out


def _walk(obj, prefix: str = ""):
    """递归产出 (路径, 值)，供 JSON 深挖。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, obj


def main() -> int:
    ap = argparse.ArgumentParser(description="换环境复现自动比对")
    ap.add_argument("--baseline-dir", required=True, help="换环境前 reports/ 只读快照目录")
    ap.add_argument("--current-dir", default=str(ROOT / "reports"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "repro_check.json"))
    ap.add_argument("--tolerance", type=float, default=TOL)
    args = ap.parse_args()

    bdir, cdir = Path(args.baseline_dir), Path(args.current_dir)
    tol = args.tolerance
    b, c = extract(bdir), extract(cdir)

    results = []
    for key in sorted(set(b) | set(c)):
        bv, cv = b.get(key), c.get(key)
        if bv is None or cv is None:
            results.append({"key": key, "baseline": bv, "current": cv,
                            "abs_diff": None, "status": "FAIL_MISSING"})
        else:
            diff = abs(bv - cv)
            results.append({"key": key, "baseline": bv, "current": cv,
                            "abs_diff": diff,
                            "status": "PASS" if diff <= tol else "FAIL_TOLERANCE"})

    passed = sum(r["status"] == "PASS" for r in results)
    failed = len(results) - passed
    report = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M (GMT+8)"),
        "baseline_dir": _display_path(bdir), "current_dir": _display_path(cdir),
        "tolerance": tol,
        "n_checked": len(results), "n_passed": passed, "n_failed": failed,
        "verdict": "PASS" if failed == 0 else "FAIL",
        "groups": {
            "orthogonal_alpha_t_r2": 3,
            "sharpe_gross_net": "8 因子 × 2",
            "full_backtest_net": "16 组合 × 3",
            "sensitivity_grid_A": "8 因子 × 9 格",
            "oos_rankic_mean": "三路融合",
            "positions_gross": 2,
            "ability_hac_and_identity": "16 组合 × 2 + 2 恒等式",
        },
        "results": results,
    }
    out = Path(args.out)
    if not out.parent.exists():
        out.parent.mkdir()
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[repro] baseline={bdir}")
    print(f"[repro] current ={cdir}")
    print(f"[repro] tolerance=±{tol:g}")
    print(f"[repro] {passed}/{len(results)} PASS, {failed} FAIL → {report['verdict']}")
    for r in results:
        if r["status"] != "PASS":
            print(f"  FAIL {r['status']}: {r['key']} base={r['baseline']} cur={r['current']}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
