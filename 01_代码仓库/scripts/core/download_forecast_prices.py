#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量下载三年交集股票的后复权日线（新浪源 stock_zh_a_daily，东财被沙箱拦截）。"""
from pathlib import Path
import os, sys, time, pandas as pd, akshare as ak
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(ROOT, "data", "forecast_ext", "prices")
os.makedirs(OUT, exist_ok=True)

sets = {}
for y in ["20221231", "20231231", "20241231"]:
    d = pd.read_csv(os.path.join(ROOT, "data", "forecast_ext", "yjyg_%s.csv" % y),
                    dtype={"股票代码": str})
    sets[y] = set(d.股票代码.str.zfill(6))
codes = sorted(set.intersection(*sets.values()))
print("待下载股票:", len(codes), flush=True)

def sym(code):
    if code.startswith(("60", "68", "90")):
        return "sh" + code
    if code.startswith(("8", "4", "92")):
        return "bj" + code
    return "sz" + code

def fetch(code):
    fp = os.path.join(OUT, code + ".csv")
    if os.path.exists(fp):
        try:
            d = pd.read_csv(fp, dtype={"date": str})
            if len(d) > 100:
                return code, "cache", len(d)
        except Exception:
            pass
    for attempt in range(3):
        try:
            d = ak.stock_zh_a_daily(symbol=sym(code), start_date="20220101",
                                    end_date="20250531", adjust="hfq")
            if d is None or len(d) < 100:
                return code, "short", len(d) if d is not None else 0
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
            d = d[["date", "open", "close", "volume"]]
            d.to_csv(fp, index=False)
            return code, "ok", len(d)
        except Exception as e:
            if attempt == 2:
                return code, "fail:" + str(e)[:60], 0
            time.sleep(1 + attempt)
    return code, "fail", 0

# 串行下载：akshare 新浪接口在多线程下会崩溃（tqdm/requests 非线程安全）
done, ok = 0, 0
for code in codes:
    try:
        _, status, n = fetch(code)
    except Exception as e:
        status, n = "EXC:" + str(e)[:60], 0
    done += 1
    if status in ("ok", "cache"):
        ok += 1
    elif done <= 20 or status.startswith("fail") or status.startswith("EXC"):
        print("  %s %s %s" % (code, status, n), flush=True)
    if done % 200 == 0:
        print("进度 %d/%d (成功%d)" % (done, len(codes), ok), flush=True)

files = [f for f in os.listdir(OUT) if f.endswith(".csv")]
print("完成: %d/%d 个文件" % (len(files), len(codes)), flush=True)
