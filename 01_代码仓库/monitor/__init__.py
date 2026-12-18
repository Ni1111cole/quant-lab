# -*- coding: utf-8 -*-
"""A股自动化盯盘调度器（quant-monitor）

每个交易日 6 个时点执行盯盘任务，输出 Markdown + HTML 双份报告到 reports/。
公式口径：继承 quant-research-dispatch-hub/references/formulas.md（F1/F3/F4），
新增口径见本包 references/formulas-monitor.md（F12 炸板率 / F13 盯盘方向分 / F14 市场温度）。
"""

__version__ = "1.0.0"
