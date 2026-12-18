#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01 数据接入：原始快照 → 时间对齐面板 → 事件面板。

本文件只编排，不实现。原研究脚本位于 scripts/core/，路径硬编码绝对根，逻辑一行未改。
默认 --list 只列不跑；真实执行用 --run，单步用 --step fetch_cninfo_text。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from _pipeline_common import run_stage  # noqa: E402

STEPS = [
    {"file": "fetch_broad_panel_sina.py", "status": "active", "desc": "新浪后复权宽基面板（断点续传）"},
    {"file": "fetch_csi500_panel.py", "status": "active", "desc": "中证500成分后复权面板"},
    {"file": "fetch_cninfo_text.py", "status": "active", "desc": "巨潮业绩预告文本抓取"},
    {"file": "fetch_missing_text.py", "status": "active", "desc": "补齐缺失文本"},
    {"file": "download_forecast_prices.py", "status": "active", "desc": "预告相关行情下载"},
    {"file": "download_prices_baostock.py", "status": "active", "desc": "baostock 行情（备选源）"},
    {"file": "export_forecast_data.py", "status": "active", "desc": "导出预告数据至 data/export"},
    {"file": "yjyg_parse.py", "status": "active", "desc": "业绩预告结构解析"},
    {"file": "label_all_yjyg.py", "status": "active", "desc": "全样本预告标注"},
    {"file": "annotation_rules.py", "status": "dep", "desc": "标注规则模块（被 label_all_yjyg 调用）"},
    {"file": "fetch_broad_panel.py", "status": "blocked", "desc": "东财源：push2his 被沙箱拦截，仅留档"},
]

if __name__ == "__main__":
    sys.exit(run_stage(
        "01 数据接入",
        "入口→ scripts/core/ 原脚本；数据落 data/raw、data/processed（软链接指向原目录）。",
        STEPS))
