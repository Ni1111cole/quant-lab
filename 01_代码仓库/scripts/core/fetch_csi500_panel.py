#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fetch_csi500_panel.py — 中证500(000905)成分股后复权日频面板（因子研究模块B数据层）

口径（与 quant-research-dispatch-hub 对齐）：
  市场: A股 | 频率: 日频 | 复权: 后复权(hfq) | 前瞻期信号口径: T日收盘后可得
  数据源: akshare stock_zh_a_daily（**新浪** finance.sina.com.cn, adjust=hfq；该函数实为新浪源）
          + index_stock_cons_csindex（中证官网）。东财 push2his 被沙箱代理拦截，不可用。
  股票池: 中证500最新成分股快照（存在幸存者偏差，报告中显式披露）
  停牌: 接口天然跳过停牌日；本脚本按交易日历 reindex 打标签，收益率用可得bar计算

用法:
  python fetch_csi500_panel.py --start 2022-01-01 --end 2026-10-22 \
      --out-dir data/csi500_hfq --workers 5
输出:
  csi500_hfq.parquet   面板（trade_date, ts_code, name, open/high/low/close, volume, amount,
                        ret_adj, is_suspended, data_missing, pull_time, source_used）
  DATA_REPORT.md       口径声明 + 质量摘要 + DATA_GAP
  dataset_meta.json    元数据
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import pandas as pd

TZ_CN = timezone(timedelta(hours=8))
PULL_TIME = datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M (GMT+8)")
# akshare 1.19.1 的 stock_zh_a_daily 实为新浪源（finance.sina.com.cn hist + hfq.js 因子），
# 非腾讯；东财 push2his.eastmoney.com 被沙箱代理拦截，stock_zh_a_hist 不可用。
SOURCE_USED = "akshare: stock_zh_a_daily(新浪 finance.sina.com.cn, adjust=hfq) + index_stock_cons_csindex"
DATA_SOURCE_NOTE = "akshare stock_zh_a_daily=新浪源；东财 stock_zh_a_hist 因代理拦截不可用（ProxyError）"


def log(msg):
    print("[%s] %s" % (datetime.now(TZ_CN).strftime("%H:%M:%S"), msg), flush=True)


def ts_code_of(code6):
    if code6.startswith(("60", "68", "90", "73")):
        return code6 + ".SH"
    if code6.startswith(("43", "83", "87", "88", "92")):
        return code6 + ".BJ"
    return code6 + ".SZ"


def tx_symbol(code6):
    """6位代码 → 腾讯代码（sh/sz/bj 前缀）。"""
    if code6.startswith(("60", "68", "90", "73")):
        return "sh" + code6
    if code6.startswith(("43", "83", "87", "88", "92")):
        return "bj" + code6
    return "sz" + code6


def with_retry(fn, tries=5, base_delay=3.0, what=""):
    import random
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            if i == tries - 1:
                break
            delay = base_delay * (2 ** i) + random.uniform(0, 1.5)
            log("重试 %s (%d/%d)，%.1fs 后: %s" % (what, i + 2, tries, delay, str(e)[:120]))
            time.sleep(delay)
    raise RuntimeError("%s 失败: %s" % (what, last))


def patch_requests_timeout(default_timeout=60):
    import requests
    orig = requests.Session.request

    def _patched(self, *args, **kwargs):
        kwargs.setdefault("timeout", default_timeout)
        return orig(self, *args, **kwargs)

    requests.Session.request = _patched


def get_trading_calendar(ak, start, end):
    """交易日历：优先东财指数K线直连（与主数据同源、无需 mini_racer），回退新浪。"""
    cal, src = None, None
    try:
        import requests
        url = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
               "?secid=1.000905&fields1=f1,f2,f3&fields2=f51,f53&klt=101&fqt=0"
               "&beg=%s&end=%s" % (start.replace("-", ""), end.replace("-", "")))
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                 "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                   "Accept": "*/*", "Referer": "https://quote.eastmoney.com/"}
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        klines = r.json().get("data", {}).get("klines", []) or []
        dates = sorted({k.split(",")[0] for k in klines})
        cal = [d for d in dates if start <= d <= end]
        src = "东方财富指数K线(000905 中证500)直连"
    except Exception as e:  # noqa: BLE001
        log("东财指数日历失败: %s" % e)
    if not cal:
        df = with_retry(lambda: ak.tool_trade_date_hist_sina(), what="tool_trade_date_hist_sina")
        dates = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d").tolist()
        cal = sorted(d for d in dates if start <= d <= end)
        src = "akshare tool_trade_date_hist_sina（新浪财经）"
    log("交易日历来源: %s，%s ~ %s，共 %d 个交易日" % (src, cal[0], cal[-1], len(cal)))
    return cal, src


def get_universe(ak, index_code="000905"):
    """中证500成分股：中证官网 → 新浪。列名必须精确取「成分券代码/品种代码」，
    不可用包含「代码」的模糊匹配（会误取「指数代码」列）。"""
    candidates = [
        ("index_stock_cons_csindex", lambda: ak.index_stock_cons_csindex(symbol=index_code)),
        ("index_stock_cons", lambda: ak.index_stock_cons(symbol=index_code)),
        ("index_stock_cons_weight_csindex", lambda: ak.index_stock_cons_weight_csindex(symbol=index_code)),
    ]
    for name, fn in candidates:
        try:
            df = with_retry(fn, what=name)
            if df is None or len(df) == 0:
                continue
            code_col = next((c for c in ("成分券代码", "品种代码") if c in df.columns), None)
            if code_col is None:
                continue
            name_col = next((c for c in ("成分券名称", "品种名称") if c in df.columns), None)
            tmp = df.copy()
            tmp["code6"] = tmp[code_col].astype(str).str.extract(r"(\d{6})")[0]
            tmp = tmp.dropna(subset=["code6"]).drop_duplicates(subset="code6")
            tmp["name"] = tmp[name_col].astype(str) if name_col else ""
            log("股票池来源: %s，成分股 %d 只" % (name, len(tmp)))
            return tmp[["code6", "name"]].reset_index(drop=True)
        except Exception as e:  # noqa: BLE001
            log("成分股接口 %s 失败: %s" % (name, e))
    raise RuntimeError("无法获取指数成分股（DATA_GAP: universe_source）")


def fetch_one(ak, code6, start, end, cache_path):
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, dtype={"code": str}), "cache"
    df = with_retry(
        lambda: ak.stock_zh_a_daily(symbol=tx_symbol(code6), start_date=start.replace("-", ""),
                                    end_date=end.replace("-", ""), adjust="hfq"),
        what="stock_zh_a_daily %s" % code6)
    rename = {"date": "date", "open": "open", "close": "close", "high": "high",
              "low": "low", "volume": "volume", "amount": "amount"}
    missing_cols = [c for c in rename if c not in df.columns]
    if missing_cols:
        raise RuntimeError("接口返回缺少字段 %s（%s）" % (missing_cols, code6))
    df = df.rename(columns=rename)[list(rename.values())].copy()
    df["date"] = df["date"].astype(str)
    df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df, "live"


def main():
    ap = argparse.ArgumentParser(description="中证500后复权日频面板")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-10-22")
    ap.add_argument("--out-dir", default=os.path.join(os.getcwd(), "data", "csi500_hfq"))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    raw_dir = os.path.join(os.path.dirname(out_dir), "raw_hfq")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    import akshare as ak
    patch_requests_timeout(60)

    cal, cal_src = get_trading_calendar(ak, args.start, args.end)
    cal_index = pd.DatetimeIndex(pd.to_datetime(cal))

    # 中证500指数自身（基准，供报告口径与市场环境参考）
    try:
        idx = with_retry(lambda: ak.stock_zh_index_daily(symbol="sh000905"),
                         what="index sh000905")
        idx["date"] = pd.to_datetime(idx["date"]).dt.strftime("%Y-%m-%d")
        idx = idx[(idx["date"] >= args.start) & (idx["date"] <= args.end)]
        idx.to_csv(os.path.join(raw_dir, "index_000905.csv"), index=False)
        log("基准指数 sh000905 已保存: %d 行" % len(idx))
    except Exception as e:  # noqa: BLE001
        log("DATA_GAP: 基准指数拉取失败: %s" % e)

    uni = get_universe(ak)
    universe_n = len(uni)
    log("开始拉取 %d 只成分股后复权日线（workers=%d）" % (universe_n, args.workers))

    t0 = time.time()
    results = {}

    def task(row):
        code6, nm = row["code6"], row["name"]
        cache = os.path.join(raw_dir, "%s_hfq.csv" % code6)
        try:
            df, how = fetch_one(ak, code6, args.start, args.end, cache)
            return code6, nm, df, how, None
        except Exception as e:  # noqa: BLE001
            return code6, nm, None, None, str(e)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(task, row) for _, row in uni.iterrows()]
        done = 0
        for fut in as_completed(futs):
            code6, nm, df, how, err = fut.result()
            results[code6] = (nm, df, how, err)
            done += 1
            if done % 50 == 0:
                log("进度 %d/%d，耗时 %.0fs" % (done, universe_n, time.time() - t0))

    frames, fetch_log = [], []
    expected_rows = fetched_rows = 0
    for _, row in uni.iterrows():
        code6 = row["code6"]
        nm, df, how, err = results.get(code6, (row["name"], None, None, "not-run"))
        if df is None or len(df) == 0:
            log("DATA_GAP: %s %s 拉取失败: %s" % (code6, nm, err))
            fetch_log.append({"code6": code6, "name": nm, "rows": 0,
                              "first": "", "last": "", "status": "fail: %s" % err})
            continue
        df = df.copy()
        df["ts_code"] = ts_code_of(code6)
        df["name"] = nm
        # 交易日历对齐：[本票首笔, 末笔] 内缺失日保留 NaN 并打标签
        idx = pd.to_datetime(df["date"])
        first, last = idx.iloc[0], idx.iloc[-1]
        sub_cal = cal_index[(cal_index >= first) & (cal_index <= last)]
        df = df.set_index(idx).reindex(sub_cal)
        df["trade_date"] = df.index.strftime("%Y-%m-%d")
        df = df.reset_index(drop=True)
        df["row_missing"] = df["close"].isna()
        vol0 = df["volume"].fillna(-1) == 0
        amt0 = df["amount"].fillna(-1) == 0
        df["is_suspended"] = df["row_missing"] | vol0 | amt0
        df["data_missing"] = df["row_missing"] | df[["open", "high", "low", "close",
                                                     "volume", "amount"]].isna().any(axis=1)
        df["ret_adj"] = df["close"].pct_change()  # 后复权口径；停牌缺口自然形成多日收益
        df["pull_time"] = PULL_TIME
        df["source_used"] = SOURCE_USED
        frames.append(df)
        expected_rows += len(sub_cal)
        fetched_rows += int((~df["row_missing"]).sum())
        fetch_log.append({"code6": code6, "name": nm, "rows": int((~df["row_missing"]).sum()),
                          "first": df["trade_date"].iloc[0], "last": df["trade_date"].iloc[-1],
                          "status": "ok(%s)" % how})

    if not frames:
        log("错误：无任何股票数据，终止")
        sys.exit(1)

    panel = pd.concat(frames, ignore_index=True)
    cols = ["trade_date", "ts_code", "name", "open", "high", "low", "close",
            "volume", "amount", "ret_adj", "is_suspended", "row_missing",
            "data_missing", "pull_time", "source_used"]
    panel = panel[cols].sort_values(["ts_code", "trade_date"]).reset_index(drop=True)

    flog = pd.DataFrame(fetch_log)
    q = {
        "universe_n": universe_n,
        "fetch_fail_n": int((flog["status"].str.startswith("fail")).sum()),
        "start_date": panel["trade_date"].min(),
        "end_date": panel["trade_date"].max(),
        "calendar_days": len(cal),
        "panel_rows": len(panel),
        "expected_rows": expected_rows,
        "fetched_rows": fetched_rows,
        "missing_rows": int(panel["data_missing"].sum()),
        "suspended_rows": int(panel["is_suspended"].sum()),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    pq = os.path.join(out_dir, "csi500_hfq.parquet")
    panel.to_parquet(pq, index=False, engine="pyarrow")
    flog.to_csv(os.path.join(out_dir, "fetch_log.csv"), index=False)
    meta = {
        "dataset": "csi500_hfq", "market": "A股", "freq": "daily", "adjust": "hfq(后复权)",
        "universe": "中证500(000905)最新成分股快照（幸存者偏差已披露）",
        "start": args.start, "end": args.end, "calendar_source": cal_src,
        "source_used": SOURCE_USED, "pull_time": PULL_TIME,
        "rows": len(panel), "quality": q,
        "files": {os.path.basename(pq): hashlib.sha256(open(pq, "rb").read()).hexdigest()[:16]},
    }
    with open(os.path.join(out_dir, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    L = ["# 中证500后复权日频面板 — 数据质量报告", "",
         "## 口径声明", "",
         "- 市场/频率/复权: A股 / 日频 / 后复权(hfq)（F0口径；qfq与hfq收益率等价，尺度因子恒定）",
         "- 数据区间: %s ~ %s（请求），实际 %s ~ %s，交易日历 %d 天" % (
             args.start, args.end, q["start_date"], q["end_date"], q["calendar_days"]),
         "- 股票池: 中证500(000905)最新成分股快照 %d 只（拉取失败 %d 只）。**回溯区间含已调出成分股历史数据，存在幸存者偏差**" % (
             q["universe_n"], q["fetch_fail_n"]),
         "- 数据源: %s" % SOURCE_USED,
         "- 数据源说明: %s" % DATA_SOURCE_NOTE,
         "- 拉取时间: %s" % PULL_TIME,
         "- 交易日历来源: %s" % cal_src,
         "- 样本数量: %d 行 / %d 只 / %d 交易日" % (q["panel_rows"], q["universe_n"], q["calendar_days"]),
         "- 停牌口径: 东财接口跳过停牌日；按日历 reindex 后缺失行打 is_suspended/data_missing 标签；"
         "收益率按可得bar计算（跨停牌缺口为多日复合收益）",
         "- 信号口径: T日收盘后形成信号，预测T+1日收益，无未来函数（F10）", "",
         "## 质量摘要", "",
         "| 指标 | 数值 |", "|---|---|",
         "| 成分股数量 | %d（失败 %d） |" % (q["universe_n"], q["fetch_fail_n"]),
         "| 面板行数 | %d |" % q["panel_rows"],
         "| 日历对齐期望行数 | %d |" % q["expected_rows"],
         "| 实际有数据行数 | %d |" % q["fetched_rows"],
         "| 样本损失比例 | %.4f%% |" % ((expected_rows - fetched_rows) / max(expected_rows, 1) * 100),
         "| 停牌/缺失行 | %d |" % q["suspended_rows"],
         "| 拉取耗时 | %.0fs |" % q["elapsed_sec"], "",
         "## DATA_GAP", ""]
    fails = flog[flog["status"].str.startswith("fail")]
    if len(fails) == 0:
        L.append("无。全部成分股拉取成功。")
    else:
        L.append("| ts_code | 名称 | 状态 |")
        L.append("|---|---|---|")
        for _, r in fails.iterrows():
            L.append("| %s | %s | %s |" % (ts_code_of(r["code6"]), r["name"], r["status"]))
    L.append("")
    with open(os.path.join(out_dir, "DATA_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    log("完成：%d 行 / %d 只（失败 %d），耗时 %.0fs → %s"
        % (len(panel), q["universe_n"], q["fetch_fail_n"], time.time() - t0, out_dir))
    print(json.dumps(q, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
