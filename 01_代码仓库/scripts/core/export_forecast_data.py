#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出三年业绩预告 + 对应后复权日线为两份合并 CSV（原始文件不改动）。

输出：
  data/export/业绩预告_2022-2024_合并.csv
    原 11 列 + 报告期 + 五因子文本标注：
      direction / strength / Surprise_Score / Purity_Score / Tail_Risk_Flag
  data/export/后复权日线_229只_合并.csv
    code6,date,open,close,volume + 三传统因子：
      mom20(20日动量) / rev5(5日反转) / vol20(过去20日收益标准差)

口径：
- 预告 = akshare stock_yjyg_em；行情 = akshare stock_zh_a_daily 新浪源后复权
  （date,open,close,volume；无 high/low/amount/adj_factor）。
- 文本标注逐行调用 annotation_rules.label_announcement（第四周两份规则 v1.1），
  逐行标注（归母/扣非各自一行），不做事件级去重。下游如需按 (code, ann_date)
  取扣非行为准，须自行聚合，见 threeway_fusion.build_panel。
- Surprise 是文本 proxy（无分析师一致预期，SUE_DATA_GAP=YES），禁止用后验价格反推。
- 三传统因子用截至 date=t 收盘的后复权 close 计算，t 日收盘后可得；
  仅可用于 t+1 及以后收益预测，直接配 t 日收益违反 F10 未来函数红线。
  mom20 = close_t/close_{t-20}-1；rev5 = -(close_t/close_{t-5}-1)；
  vol20 = std(过去20日日收益, ddof=0)，未年化、不取负（低波=低值）。
- 历史不足 20 日的行因子留空，不填充（DATA_GAP 精神）。
"""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[2])
SRC = os.path.join(ROOT, "data", "forecast_ext")
OUT = os.path.join(ROOT, "data", "export")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from annotation_rules import label_announcement

os.makedirs(OUT, exist_ok=True)
YEARS = ["20221231", "20231231", "20241231"]

# ---------- 1) 预告合并 + 五因子逐行标注 ----------
parts = []
for y in YEARS:
    fp = os.path.join(SRC, "yjyg_%s.csv" % y)
    d = pd.read_csv(fp, dtype={"股票代码": str})
    d.insert(0, "报告期", y[:4])
    parts.append(d)
    print("预告 %s: %d 行" % (y, len(d)), flush=True)
forecast = pd.concat(parts, ignore_index=True)

labels = []
for _, r in forecast.iterrows():
    lb = label_announcement(r.get("预告类型"), r.get("业绩变动幅度"),
                            r.get("业绩变动原因"), r.get("预测数值"),
                            r.get("上年同期值"))
    labels.append([lb["direction"], lb["strength"], lb["Surprise_Score"],
                   lb["Purity_Score"], lb["Tail_Risk_Flag"]])
lab = pd.DataFrame(labels, columns=["direction", "strength", "Surprise_Score",
                                    "Purity_Score", "Tail_Risk_Flag"])
forecast = pd.concat([forecast, lab], axis=1)
fout = os.path.join(OUT, "业绩预告_2022-2024_合并.csv")
forecast.to_csv(fout, index=False, encoding="utf-8-sig")
print("预告合并 -> %s (%d 行, %d 列)" % (fout, len(forecast), forecast.shape[1]), flush=True)
print("  标注分布 direction=%s" % forecast.direction.value_counts().to_dict(), flush=True)
print("  标注分布 strength=%s" % forecast.strength.value_counts().to_dict(), flush=True)
print("  标注分布 Surprise=%s" % forecast.Surprise_Score.value_counts().to_dict(), flush=True)

# ---------- 2) 行情合并 + 三传统因子 ----------
pdir = os.path.join(SRC, "prices")
files = sorted(f for f in os.listdir(pdir) if f.endswith(".csv"))
parts = []
for f in files:
    code6 = f[:-4]
    d = pd.read_csv(os.path.join(pdir, f), dtype={"date": str})
    d.insert(0, "code6", code6)
    parts.append(d)
prices = pd.concat(parts, ignore_index=True)
prices = prices.sort_values(["code6", "date"]).reset_index(drop=True)

# 按股票分组算因子；close 为后复权价。NaN 不填充。
g = prices.groupby("code6", sort=False)["close"]
close_prev20 = g.shift(20)
close_prev5 = g.shift(5)
prices["mom20"] = prices["close"] / close_prev20 - 1.0
prices["rev5"] = -(prices["close"] / close_prev5 - 1.0)
ret = g.pct_change()
prices["vol20"] = ret.groupby(prices["code6"], sort=False).transform(
    lambda s: s.rolling(20, min_periods=20).std(ddof=0))

pout = os.path.join(OUT, "后复权日线_229只_合并.csv")
prices.to_csv(pout, index=False, encoding="utf-8-sig")
print("行情合并 -> %s (%d 行, %d 列, %d 只)" %
      (pout, len(prices), prices.shape[1], prices.code6.nunique()), flush=True)
print("行情区间: %s ~ %s" % (prices.date.min(), prices.date.max()), flush=True)
print("三因子 NaN 行数: mom20=%d rev5=%d vol20=%d" %
      (prices.mom20.isna().sum(), prices.rev5.isna().sum(),
       prices.vol20.isna().sum()), flush=True)
