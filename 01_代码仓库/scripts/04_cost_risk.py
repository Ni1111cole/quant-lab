#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""04 成本与风控：F8 成本模型应用 + F13 风控约束。

风控官持唯一 VETO 权；参数放宽只能走 RPA 独立审批。本入口绝不生成仓位建议。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from _pipeline_common import run_stage  # noqa: E402

STEPS = [
    {"file": "cost_model.py", "status": "dep", "desc": "F8 费率函数模块（被回测/归因 import；含 self_check）"},
    {"file": "cost_model_apply.py", "status": "active", "desc": "应用 F8 成本，生成 event_panel.csv（T-1 口径）"},
    {"file": "risk_constraints.py", "status": "active", "desc": "F13 约束：前10只/单票20%/gross≤1/目标波动15%"},
]

if __name__ == "__main__":
    sys.exit(run_stage(
        "04 成本与风控",
        "过户费 F8_EXAMPLE / F8_STRICT 双口径并存；风控 VETO 优先于任何收益结论。",
        STEPS))
