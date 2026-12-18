#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
拉取三大指数（沪深300 + 中证500 + 中证1000）成分股日频后复权行情。

口径（用户 2026-12-02 强制要求，结论前必须有术语表；本脚本为数据层，口径在此写全）：
- 股票池：中证指数官网当期成分股（2026-12-01 快照），约 1800 只，去重。
  **幸存者偏差**：用当期名单回测历史，混入"后来被纳入"的股票，未做时点成分股还原。
- 数据源：baostock query_history_k_data_plus(frequency='d', adjustflag='2' 后复权)。
  单线程串行（多线程会破坏 baostock 全局 socket 状态，已验证崩溃）。
- 区间：2015-01-01 ~ 2025-12-31（若扩样本检验需要更早，可改 START）。
- 字段：date, code, open, high, low, close, volume, amount, adjustflag, turnover, pctChg, isST。
- 输出：data/broad_hfq/{code6}.csv（单只一份，便于断点续传）+ fetch_log.csv。
- 断点续传：已存在且行数正常的文件跳过；--force 重拉。
- 失败重试：每只最多 3 次，指数退避；连续失败 20 只则暂停 30 秒。
- 磁盘：约 1800 × 2700 行 × 12 列 ≈ 400MB，可用空间 256GB，充足。

用法：
  python scripts/fetch_broad_panel.py --universe all
  python scripts/fetch_broad_panel.py --universe hs300 --start 2015-01-01
"""
from pathlib import Path
import os
import sys
import time
import argparse
import logging
import pandas as pd

import baostock as bs
import akshare as ak

ROOT = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(ROOT, "data", "broad_hfq")
LOG = os.path.join(OUT, "fetch_log.csv")
os.makedirs(OUT, exist_ok=True)

FIELDS = "date,code,open,high,low,close,volume,amount,adjustflag,turn,pctChg,isST"
INDEX = {"hs300": "000300", "zz500": "000905", "zz1000": "000852"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("fetch")


def fetch_universe(which):
    frames = []
    keys = list(INDEX.keys()) if which == "all" else [which]
    for k in keys:
        d = ak.index_stock_cons_csindex(symbol=INDEX[k])
        d = d[["成分券代码", "成分券名称", "交易所"]].copy()
        d.columns = ["code6", "name", "exchange"]
        d["index"] = k
        frames.append(d)
        log.info("成分股 %s: %d 只", k, len(d))
    u = pd.concat(frames, ignore_index=True)
    u["code6"] = u["code6"].astype(str).str.zfill(6)
    # 去重：一只股票可能同时在多个指数（理论上不会，但保险）
    u = u.drop_duplicates("code6").reset_index(drop=True)
    u["bs_code"] = u.apply(
        lambda r: ("sh." if str(r["exchange"]).startswith("上海") else "sz.") + r["code6"], axis=1)
    return u


def bs_code_for(code6):
    if code6.startswith(("6", "9")):
        return "sh." + code6
    if code6.startswith(("0", "2", "3")):
        return "sz." + code6
    if code6.startswith(("4", "8")):
        return "bj." + code6
    return None


def fetch_one(code6, start, end, retries=3):
    path = os.path.join(OUT, code6 + ".csv")
    if os.path.exists(path) and os.path.getsize(path) > 100:
        try:
            d0 = pd.read_csv(path)
            if len(d0) > 100:
                return "cache", len(d0), 0.0
        except Exception:
            pass
    bcode = bs_code_for(code6)
    if bcode is None:
        return "fail:unsupported_code", 0, 0.0
    t0 = time.time()
    last = ""
    for i in range(retries):
        try:
            rs = bs.query_history_k_data_plus(
                bcode, FIELDS, start_date=start, end_date=end,
                frequency="d", adjustflag="2")
            if rs.error_code != "0":
                last = "bs:%s:%s" % (rs.error_code, rs.error_msg[:40])
                time.sleep(2 ** i)
                continue
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                return "fail:empty", 0, time.time() - t0
            d = pd.DataFrame(rows, columns=FIELDS.split(","))
            d["date"] = pd.to_datetime(d["date"])
            for c in ["open", "high", "low", "close", "volume", "amount", "turn", "pctChg"]:
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.sort_values("date").reset_index(drop=True)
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
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--limit", type=int, default=0, help="调试用：只拉前 N 只")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.force:
        for f in os.listdir(OUT):
            if f.endswith(".csv") and f != "fetch_log.csv":
                os.remove(os.path.join(OUT, f))

    u = fetch_universe(args.universe)
    u.to_csv(os.path.join(ROOT, "data", "broad_universe.csv"), index=False)
    codes = u["code6"].tolist()
    if args.limit:
        codes = codes[:args.limit]
    log.info("开始拉取 %d 只，区间 %s ~ %s", len(codes), args.start, args.end)

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError("baostock login failed: %s" % lg.error_msg)

    recs = []
    consec_fail = 0
    try:
        for i, code in enumerate(codes, 1):
            status, n, sec = fetch_one(code, args.start, args.end)
            recs.append({"code6": code, "status": status, "rows": n, "sec": round(sec, 2)})
            if status.startswith("fail"):
                consec_fail += 1
            else:
                consec_fail = 0
            if i % 20 == 0 or status.startswith("fail"):
                log.info("[%d/%d] %s %s rows=%d sec=%.1f", i, len(codes), code, status, n, sec)
                pd.DataFrame(recs).to_csv(LOG, index=False)
            if consec_fail >= 20:
                log.warning("连续失败 20 只，暂停 30 秒（疑似限流）")
                time.sleep(30)
                consec_fail = 0
    finally:
        bs.logout()
        pd.DataFrame(recs).to_csv(LOG, index=False)

    df = pd.DataFrame(recs)
    log.info("完成：ok=%d cache=%d fail=%d",
             (df.status == "ok").sum(), df.status.str.startswith("cache").sum(),
             df.status.str.startswith("fail").sum())


if __name__ == "__main__":
    main()
