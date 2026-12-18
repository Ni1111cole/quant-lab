#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""05 归因与复盘：已发生事实的行业/风格/选股/择时分解 + 能力判定。

只归因已发生事实，不生成信号、不改风控阈值、不给调仓建议。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from _pipeline_common import run_stage  # noqa: E402

STEPS = [
    {"file": "attribution_industry_style_selection_timing.py", "status": "active", "desc": "v1 桶固定效应 + 3风格归因"},
    {"file": "three_axes_attribution.py", "status": "active", "desc": "v2 三板斧：行业集中度/风格/选股VS择时（申万PIT）"},
    {"file": "orthogonal_attribution.py", "status": "active", "desc": "正交分解：技术面与文本面贡献"},
    {"file": "review_ability_vs_style.py", "status": "active", "desc": "能力 vs 市场风格红利二分 + HAC 显著性"},
    {"file": "text_incremental_report.py", "status": "active", "desc": "文本因子增量报告"},
    {"file": "build_outputs.py", "status": "active", "desc": "聚合 report.json / metrics.csv / figures 软链接"},
]

if __name__ == "__main__":
    sys.exit(run_stage(
        "05 归因与复盘",
        "申万2021 PIT 行业映射覆盖 464/464 事件；16 个因子组合选股残差 HAC 全不显著（min p=0.106）。",
        STEPS))
