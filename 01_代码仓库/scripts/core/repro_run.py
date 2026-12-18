#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""换环境复现驱动：一条命令从 01 走到 05，断网只读快照，自动比对关键数字。

用法（在干净 venv 里）：
  /path/to/venv/bin/python3 scripts/core/repro_run.py --baseline-dir /path/to/baseline

01 在离线模式下全是联网拉取步骤 → 只列并标 SKIP_SNAPSHOT，直接复用已有数据快照。
02–05 只跑能由本地快照重建的计算步骤，按依赖顺序执行。
最后调用 repro_check.py 做 ±1e-6 自动比对，结果落 outputs/repro_check.json。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "scripts" / "core"

# (入口, 步骤子串, 说明)；01 只列不跑（全部联网步骤）
STEPS = [
    ("01_data_pipeline.py", None, "离线快照：列出联网步骤并跳过"),
    ("04_cost_risk.py", "cost_model_apply", "由本地行情重建 event_panel（T-1 口径）"),
    ("04_cost_risk.py", "risk_constraints", "F13 约束与 bucket_risk_audit"),
    ("03_backtest.py", "backtest_with_cost", "扣费前后 Sharpe 对照"),
    ("03_backtest.py", "full_backtest", "8 因子 × 2 层全量回测"),
    ("02_text_factor.py", "threeway_fusion", "样本外 RankIC / Attention 门控"),
    ("02_text_factor.py", "param_matrix", "3×3 敏感性矩阵"),
    ("05_attribution.py", "orthogonal_attribution", "t_surprise 正交 alpha/t/R²"),
    ("05_attribution.py", "three_axes_attribution", "三板斧归因恒等式"),
    ("05_attribution.py", "review_ability_vs_style", "能力二分与 HAC"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="换环境复现（断网只读快照）")
    ap.add_argument("--baseline-dir", required=True, help="换环境前的 reports/ 只读快照")
    ap.add_argument("--python", default=sys.executable, help="用哪个解释器跑（默认当前 venv）")
    ap.add_argument("--skip-rerun", action="store_true",
                    help="只做比对，不重跑计算步骤")
    args = ap.parse_args()

    py = args.python
    log = []
    t_start = time.time()
    print(f"[repro] python={py}")
    print(f"[repro] baseline={args.baseline_dir}")
    print(f"[repro] 开始 {datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M (GMT+8)')}")

    for entry, step, desc in STEPS:
        cmd = [py, str(ROOT / "scripts" / entry), "--offline"]
        if step is None:
            cmd.append("--list")
        else:
            cmd += ["--step", step, "--run"]
        if args.skip_rerun:
            print(f"[SKIP] {entry} :: {desc}")
            continue
        print(f"\n$ {entry} --step {step or 'ALL'} --offline  # {desc}")
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        sec = time.time() - t0
        log.append({"entry": entry, "step": step, "desc": desc,
                    "returncode": rc, "seconds": round(sec, 2)})
        print(f"[exit={rc}] {entry}/{step} 耗时 {sec:.1f}s")
        if rc != 0:
            print("[FAIL] 步骤失败，停止后续（避免污染更多产物）")
            break

    chk = [py, str(CORE / "repro_check.py"), "--baseline-dir", args.baseline_dir]
    print(f"\n$ repro_check.py --tolerance 1e-6")
    rc_chk = subprocess.run(chk, cwd=str(ROOT)).returncode

    summary = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M (GMT+8)"),
        "python": py,
        "baseline_dir": args.baseline_dir,
        "total_seconds": round(time.time() - t_start, 2),
        "steps": log,
        "repro_check_exit": rc_chk,
        "verdict": "PASS" if rc_chk == 0 and all(s["returncode"] == 0 for s in log) else "FAIL",
    }
    (ROOT / "outputs" / "repro_run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[repro] 总耗时 {summary['total_seconds']}s → {summary['verdict']}")
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
