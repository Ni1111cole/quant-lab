#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02 文本因子与因子检验：标注 → 单因子/融合检验 → 参数敏感性。

本文件只编排，不实现。所有结论沿用原脚本口径，未过反过拟合门禁一律【待验证】。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from _pipeline_common import run_stage  # noqa: E402

STEPS = [
    {"file": "factor_rev.py", "status": "active", "desc": "单因子反转/IC/安慰剂检验（seed=42）"},
    {"file": "threeway_fusion.py", "status": "active", "desc": "三路融合 walk-forward（seed=20261130）"},
    {"file": "fusion_factor_event_study.py", "status": "active", "desc": "融合因子事件研究"},
    {"file": "multiyear_forecast_validation.py", "status": "active", "desc": "跨年度预告有效性验证"},
    {"file": "regime_factor_test.py", "status": "active", "desc": "分市场状态因子检验"},
    {"file": "broad_factor_test.py", "status": "active", "desc": "宽基面板因子检验（raw / size_neutral）"},
    {"file": "param_matrix.py", "status": "active", "desc": "参数敏感性矩阵"},
]

if __name__ == "__main__":
    sys.exit(run_stage(
        "02 文本因子与因子检验",
        "因子研究只负责统计显著性与稳健性；未过 |IC|≥0.03 / |ICIR|≥0.5 / 单调性≥0.6 只能进观察池。",
        STEPS))
