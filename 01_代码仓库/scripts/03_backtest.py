#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""03 回测与绩效：信号 → 扣费净值 → 图表。

未计成本的净值一律视为无效输出（门禁 G4）。OOS 仅 2 段 < F9.1 要求的 3 段。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from _pipeline_common import run_stage  # noqa: E402

STEPS = [
    {"file": "backtest_factors.py", "status": "active", "desc": "单因子/融合 L/S 与 top20% 回测（walk-forward）"},
    {"file": "backtest_with_cost.py", "status": "active", "desc": "训练期定方向 + 2024/2025 OOS 扣费回测"},
    {"file": "full_backtest.py", "status": "active", "desc": "8 因子 × L1/L2 全量回测，产出 performance.csv"},
    {"file": "full_backtest_charts.py", "status": "active", "desc": "全量回测图表"},
    {"file": "plot_factor_backtest.py", "status": "active", "desc": "因子回测图"},
    {"file": "plot_threeway_fusion.py", "status": "active", "desc": "三路融合图"},
    {"file": "plot_regime_factor.py", "status": "active", "desc": "分状态因子图"},
]

if __name__ == "__main__":
    sys.exit(run_stage(
        "03 回测与绩效",
        "方向由 OOS 前训练期 IC 决定；成本 F8 双口径并列；OOS 2 段 → 全部【待验证】。",
        STEPS))
