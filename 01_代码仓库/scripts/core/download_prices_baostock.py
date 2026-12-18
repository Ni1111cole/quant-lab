#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 baostock 批量下载三年交集股票后复权日线（比新浪源快，且协议稳定）。"""
from pathlib import Path
import os, time, baostock as bs

ROOT = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(ROOT, "data", "forecast_ext", "prices")
os.makedirs(OUT, exist_ok=True)

import pandas as pd
sets = {}
for y in ["20221231", "20231231", "20241231"]:
    d = pd.read_csv(os.path.join(ROOT, "data", "forecast_ext", "yjyg_%s.csv" % y),
                    dtype={"股票代码": str})
    sets[y] = set(d.股票代码.str.zfill(6))
codes = sorted(set.intersection(*sets.values()))
print("待下载:", len(codes), flush=True)

lg = bs.login()
print("baostock login:", lg.error_code, flush=True)

done = 0
for code in codes:
    fp = os.path.join(OUT, code + ".csv")
    if os.path.exists(fp):
        try:
            if len(pd.read_csv(fp)) > 100:
                done += 1
                continue
        except Exception:
            pass
    prefix = "sh." if code.startswith(("60", "68", "90")) else ("bj." if code.startswith(("8", "4", "92")) else "sz.")
    rs = bs.query_history_k_data_plus(
        prefix + code, "date,open,close,volume",
        start_date="2022-01-01", end_date="2025-05-31",
        frequency="d", adjustflag="2")   # 2=后复权
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if len(rows) > 100:
        df = pd.DataFrame(rows, columns=["date", "open", "close", "volume"])
        for c in ["open", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df.to_csv(fp, index=False)
        done += 1
    if done % 200 == 0:
        print("进度 %d/%d" % (done, len(codes)), flush=True)

bs.logout()
files = [f for f in os.listdir(OUT) if f.endswith(".csv")]
print("完成 %d/%d" % (len(files), len(codes)), flush=True)
