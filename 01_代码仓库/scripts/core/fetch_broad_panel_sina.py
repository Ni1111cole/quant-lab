#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
拉取三大指数成分股日频后复权行情（新浪源直连，绕开 akshare pandas3 兼容问题）。

========== 口径与术语表（用户 2026-12-02 强制要求） ==========
【数据源】新浪财经 finance.sina.com.cn：
  - 历史K线：zh_sina_a_stock_hist_url（加密串，用 akshare 内置 hk_js_decode 解密）
  - 后复权因子：zh_sina_a_stock_hfq_url，open/high/low/close × hfq_factor
  - **已验证**：后复权忠实（2026-10-23 项目核实），单只 3-4 秒，数据到 2026-12-01。
  - 不用 baostock：长区间（10年）单只 query 87 秒，1800 只要 40 小时，不可行。
【股票池】Broad1800 = 沪深300 + 中证500 + 中证1000 当期成分股并集（2026-12-01 快照）。
  **幸存者偏差**：当期名单回测历史，未做时点成分股还原，结论仅在池内有效。
【区间】1990 起全量拉取，分析时截断到 2015-01-01 ~ 2025-12-31（保留更早数据备用）。
【字段】date, open, high, low, close, volume, amount（均后复权价格）。
【输出】data/broad_hfq/{code6}.csv（单只一份，断点续传）+ fetch_log.csv。
【限速】每只之间 sleep 0.3 秒；连续失败 20 只暂停 30 秒；每只最多 3 次重试。
  避免新浪封 IP（akshare 文档明确警告"大量抓取容易封 IP"）。
【字段局限】新浪源无 turn（换手率）、无 isST 标志；LIQ20 用 amount，TURN20 无法计算→DATA_GAP。
"""
from pathlib import Path
import os
import sys
import time
import argparse
import logging

import pandas as pd
import requests
import py_mini_racer
from akshare.stock.stock_zh_a_sina import (
    zh_sina_a_stock_hist_url, zh_sina_a_stock_hfq_url, hk_js_decode,
)

ROOT = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(ROOT, "data", "broad_hfq")
LOG = os.path.join(OUT, "fetch_log.csv")
os.makedirs(OUT, exist_ok=True)

INDEX = {"hs300": "000300", "zz500": "000905", "zz1000": "000852"}
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("fetch-sina")


def sina_symbol(code6):
    if code6.startswith(("6", "9")):
        return "sh" + code6
    if code6.startswith(("0", "2", "3")):
        return "sz" + code6
    if code6.startswith(("4", "8")):
        return "bj" + code6
    return None


def fetch_one(code6, retries=3):
    path = os.path.join(OUT, code6 + ".csv")
    if os.path.exists(path) and os.path.getsize(path) > 100:
        try:
            d0 = pd.read_csv(path)
            if len(d0) > 100:
                return "cache", len(d0), 0.0
        except Exception:
            pass

    sym = sina_symbol(code6)
    if sym is None:
        return "fail:unsupported", 0, 0.0
    t0 = time.time()
    last = ""
    for i in range(retries):
        try:
            r = requests.get(zh_sina_a_stock_hist_url.format(sym), timeout=12)
            enc = r.text.split("=")[1].split(";")[0].replace('"', "")
            js = py_mini_racer.MiniRacer()
            js.eval(hk_js_decode)
            d = pd.DataFrame(js.call("d", enc))
            if d.empty or "date" not in d.columns:
                last = "empty_kline"
                time.sleep(2 ** i)
                continue
            d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_localize(None).dt.normalize()

            rf = requests.get(zh_sina_a_stock_hfq_url.format(sym), timeout=12)
            fac = pd.DataFrame(eval(rf.text.split("=")[1].split("\n")[0])["data"])
            fac.columns = ["date", "hfq_factor"]
            fac["date"] = pd.to_datetime(fac["date"]).dt.normalize()
            fac["hfq_factor"] = pd.to_numeric(fac["hfq_factor"], errors="coerce")
            d = d.merge(fac, on="date", how="left")
            d["hfq_factor"] = d["hfq_factor"].ffill().fillna(1.0)
            for c in ["open", "high", "low", "close", "volume", "amount"]:
                d[c] = pd.to_numeric(d[c], errors="coerce") * d["hfq_factor"]
            d = d[["date", "open", "high", "low", "close", "volume", "amount"]].dropna()
            if d.empty:
                last = "empty_after_adjust"
                time.sleep(2 ** i)
                continue
            d.insert(0, "code6", code6)
            d.to_csv(path, index=False)
            return "ok", len(d), time.time() - t0
        except Exception as e:
            last = "%s:%s" % (type(e).__name__, str(e)[:60])
            time.sleep(2 ** i)
    return "fail:" + last, 0, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="all", choices=["all", "hs300", "zz500", "zz1000"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.force:
        for f in os.listdir(OUT):
            if f.endswith(".csv") and f != "fetch_log.csv":
                os.remove(os.path.join(OUT, f))

    # 优先读缓存：成分股接口偶发卡死（无超时），续传时不必重复请求
    cache = os.path.join(ROOT, "data", "broad_universe.csv")
    if os.path.exists(cache) and os.path.getsize(cache) > 1000:
        u = pd.read_csv(cache, dtype={"code6": str})
        log.info("成分股缓存命中: %d 只（跳过接口）", len(u))
    else:
        import akshare as ak
        frames = []
        keys = list(INDEX.keys()) if args.universe == "all" else [args.universe]
        for k in keys:
            d = ak.index_stock_cons_csindex(symbol=INDEX[k])
            d = d[["成分券代码", "成分券名称"]].copy()
            d.columns = ["code6", "name"]
            d["index"] = k
            frames.append(d)
            log.info("成分股 %s: %d 只", k, len(d))
        u = pd.concat(frames, ignore_index=True)
        u["code6"] = u["code6"].astype(str).str.zfill(6)
        u = u.drop_duplicates("code6").reset_index(drop=True)
        u.to_csv(cache, index=False)
    u["code6"] = u["code6"].astype(str).str.zfill(6)

    codes = u["code6"].tolist()
    if args.limit:
        codes = codes[:args.limit]
    log.info("开始拉取 %d 只（新浪源，断点续传）", len(codes))

    recs = []
    consec_fail = 0
    try:
        for i, code in enumerate(codes, 1):
            status, n, sec = fetch_one(code)
            recs.append({"code6": code, "status": status, "rows": n, "sec": round(sec, 2)})
            consec_fail = consec_fail + 1 if status.startswith("fail") else 0
            if i % 25 == 0 or status.startswith("fail"):
                log.info("[%d/%d] %s %s rows=%d sec=%.1f", i, len(codes), code, status, n, sec)
                pd.DataFrame(recs).to_csv(LOG, index=False)
            if consec_fail >= 20:
                log.warning("连续失败 20 只，暂停 30 秒（疑似封 IP）")
                time.sleep(30)
                consec_fail = 0
            time.sleep(args.sleep)
    finally:
        # 续传时合并历史日志，不能用本轮部分记录覆盖
        cur = pd.DataFrame(recs)
        if os.path.exists(LOG) and os.path.getsize(LOG) > 10:
            try:
                old = pd.read_csv(LOG, dtype={"code6": str})
                merged = pd.concat([old, cur], ignore_index=True)
                # 后写的优先（本轮结果覆盖历史同代码）
                merged = merged.drop_duplicates("code6", keep="last")
            except Exception:
                merged = cur
        else:
            merged = cur
        merged["code6"] = merged["code6"].astype(str).str.zfill(6)
        merged.to_csv(LOG, index=False)

    df = pd.DataFrame(recs)
    log.info("完成: ok=%d cache=%d fail=%d",
             (df.status == "ok").sum(), df.status.str.startswith("cache").sum(),
             df.status.str.startswith("fail").sum())


if __name__ == "__main__":
    main()
