# -*- coding: utf-8 -*-
"""数据接入层：所有行情/池数据的唯一出口。

每个接口返回 DataResult（value + source + pull_time + error），失败时 error 携带
DATA_GAP 信息，由上层决定是否阻断下游指标（P1 规则），禁止静默填充前值。
多通道降级链（沙箱代理只放行部分东方财富 host）：
- 日 K 线:  akshare stock_zh_a_daily(Sina) → akshare stock_zh_a_hist(push2his) → push2 直连
- 全市场快照: push2.eastmoney.com clist 直连 → akshare stock_zh_a_spot_em(82.push2)
- 涨跌停/炸板池: akshare(push2ex) 带重试
"""
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

import pandas as pd

TZ = timezone(timedelta(hours=8))


def now_str() -> str:
    """当前时间 YYYY-MM-DD HH:MM:SS (GMT+8)。"""
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S (GMT+8)")


def now_hhmm() -> str:
    return datetime.now(TZ).strftime("%H:%M")


@dataclass
class DataResult:
    """带溯源的数据结果。error 非空时 value 无效，按 DATA_GAP 处理。"""

    value: object = None
    source: str = ""
    pull_time: str = ""
    error: Optional[str] = None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None

    def gap(self) -> str:
        return self.error or ""


def _retry(fn, tries: int, desc: str, sleep: float = 0.8):
    """通用重试；全部失败抛出最后一次异常。"""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            if i < tries - 1:
                time.sleep(sleep * (i + 1))
    raise RuntimeError(f"{desc} 失败({tries}次尝试): {type(last).__name__}: {last}")


def _empty_kline() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])


# ---------------- 交易日历 ----------------
_calendar_cache: Optional[set] = None


def fetch_calendar(force: bool = False) -> DataResult:
    """A股交易日历（Sina）。"""
    global _calendar_cache
    import akshare as ak

    if _calendar_cache is not None and not force:
        return DataResult(_calendar_cache, "akshare:tool_trade_date_hist_sina", now_str())

    def _go():
        df = ak.tool_trade_date_hist_sina()
        dates = set(pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d"))
        if not dates:
            raise ValueError("交易日历为空")
        return dates

    try:
        dates = _retry(_go, 3, "交易日历")
        _calendar_cache = dates
        return DataResult(dates, "akshare:tool_trade_date_hist_sina", now_str())
    except Exception as e:  # noqa: BLE001
        return DataResult(error=f"DATA_GAP: [交易日历] | 影响范围: 全部任务的交易日判定 | 已尝试: akshare tool_trade_date_hist_sina×3 | 建议补充: 检查网络/代理后重试 ({e})")


def is_trading_day(d: str) -> Optional[bool]:
    """d: YYYY-MM-DD；日历不可得时返回 None。"""
    r = fetch_calendar()
    if not r.ok:
        return None
    return d in r.value


def prev_trading_day(d: str, calendar: Optional[set] = None) -> Optional[str]:
    """d 的前一个交易日（不含 d）。"""
    cal = calendar if calendar is not None else fetch_calendar().value
    if not cal:
        return None
    ds = sorted(x for x in cal if x < d)
    return ds[-1] if ds else None


def next_trading_day(d: str, calendar: Optional[set] = None) -> Optional[str]:
    cal = calendar if calendar is not None else fetch_calendar().value
    if not cal:
        return None
    ds = sorted(x for x in cal if x > d)
    return ds[0] if ds else None


# ---------------- 涨跌停/炸板池 ----------------
# akshare 池接口日期参数格式为 YYYYMMDD（无横线），内部统一转换。
def _ymd(date: str) -> str:
    return str(date).replace("-", "")


def _pool(fn_name: str, date: str, label: str) -> DataResult:
    import akshare as ak

    fn = getattr(ak, fn_name, None)
    if fn is None:
        return DataResult(error=f"DATA_GAP: [{label}池] | 影响范围: {label}家数 | 已尝试: akshare {fn_name} 不存在 | 建议补充: 升级 akshare")
    try:
        df = _retry(lambda: fn(date=_ymd(date)), 4, f"{label}池({date})")
        if df is None or len(df) == 0:
            return DataResult(pd.DataFrame(), f"akshare:{fn_name}", now_str(), note="池为空")
        return DataResult(df, f"akshare:{fn_name}", now_str())
    except Exception as e:  # noqa: BLE001
        return DataResult(error=f"DATA_GAP: [{label}池 {date}] | 影响范围: {label}家数/梯队 | 已尝试: akshare {fn_name}×4 | 建议补充: 检查网络/代理后重试 ({e})")


def fetch_zt_pool(date: str) -> DataResult:
    return _pool("stock_zt_pool_em", date, "涨停")


def fetch_zb_pool(date: str) -> DataResult:
    return _pool("stock_zt_pool_zbgc_em", date, "炸板")


def fetch_dt_pool(date: str) -> DataResult:
    return _pool("stock_zt_pool_dtgc_em", date, "跌停")


def fetch_strong_pool(date: str) -> DataResult:
    return _pool("stock_zt_pool_strong_em", date, "强势股")


def fetch_prev_perf(date: str) -> DataResult:
    """昨日涨停股今日表现。"""
    return _pool("stock_zt_pool_previous_em", date, "昨日涨停表现")


# ---------------- 日 K 线（连板复核主数据，P0 规则 1） ----------------
_kline_fail: dict = {}


def fetch_kline(code: str, end_date: str, lookback_days: int = 150) -> DataResult:
    """不复权日 K（F1/F3 口径：不复权价）。code 为 6 位代码。

    通道：Sina(money.finance.sina) → push2his → push2 直连。
    """
    from datetime import timedelta

    end = datetime.strptime(end_date, "%Y-%m-%d")
    start = (end - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    c = str(code).zfill(6)
    prefix = "sh" if c[0] == "6" else ("bj" if c[0] in ("4", "8", "9") else "sz")

    # 通道 1：Sina
    def _sina():
        import akshare as ak

        df = ak.stock_zh_a_daily(symbol=f"{prefix}{c}", start_date=start, end_date=end_date, adjust="")
        if df is None or len(df) == 0:
            raise ValueError("Sina 无数据")
        df = df.rename(columns=str.strip)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("date").reset_index(drop=True)
        return df[["date", "open", "high", "low", "close", "volume", "amount"]].astype(
            {"open": float, "high": float, "low": float, "close": float}
        )

    # 通道 2：akshare push2his
    def _his():
        import akshare as ak

        df = ak.stock_zh_a_hist(symbol=c, period="daily", start_date=start.replace("-", ""),
                                end_date=end_date.replace("-", ""), adjust="")
        if df is None or len(df) == 0:
            raise ValueError("push2his 无数据")
        df = df.rename(columns={"日期": "date", "开盘": "open", "最高": "high", "最低": "low",
                                "收盘": "close", "成交量": "volume", "成交额": "amount"})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("date").reset_index(drop=True)
        return df[["date", "open", "high", "low", "close", "volume", "amount"]].astype(
            {"open": float, "high": float, "low": float, "close": float}
        )

    # 通道 3：push2 直连
    def _push2():
        import requests

        secid = ("1." if c[0] == "6" else "0.") + c
        params = {
            "secid": secid, "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101", "fqt": "0", "beg": start.replace("-", ""), "end": end_date.replace("-", ""),
            "ut": "fa5fd1943c7b386f172d6893dbfba10b",
        }
        r = requests.get("https://push2.eastmoney.com/api/qt/stock/kline/get", params=params, timeout=15)
        d = r.json()
        klines = (d.get("data") or {}).get("klines") or []
        if not klines:
            raise ValueError("push2 无数据")
        rows = []
        for k in klines:
            p = k.split(",")
            rows.append({"date": p[0], "open": float(p[1]), "close": float(p[2]),
                         "high": float(p[3]), "low": float(p[4]), "volume": float(p[5]), "amount": float(p[6])})
        return pd.DataFrame(rows)

    for name, fn, src in (("Sina", _sina, "akshare:stock_zh_a_daily(Sina,不复权)"),
                          ("push2his", _his, "akshare:stock_zh_a_hist(push2his,不复权)"),
                          ("push2直连", _push2, "push2.eastmoney.com kline直连(不复权)")):
        try:
            df = _retry(fn, 2, f"K线 {c} via {name}")
            time.sleep(0.05)
            return DataResult(df, src, now_str())
        except Exception:  # noqa: BLE001
            continue
    _kline_fail[c] = _kline_fail.get(c, 0) + 1
    return DataResult(error=f"DATA_GAP: [K线 {c}] | 影响范围: 连板数复核(P0规则1) | 已尝试: Sina/push2his/push2直连 | 建议补充: 检查网络/代理后重试")


# ---------------- 全市场快照（方法B：独立口径交叉验证，仅当日有效） ----------------
# 注意：spot 为实时快照，仅能反映「当日」状态；历史日（T-1）的快照无法通过本接口获取，
# 故交叉验证只在当日任务（10:25/11:30/15:05/15:30）执行，T-1 收盘口径以池+K 线为准。
_SPOT_FS = "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048"
_SPOT_FIELDS = "f2,f3,f4,f5,f6,f8,f12,f14,f15,f16,f17,f18"
_SPOT_UT = "bd1d9ddb04089700cf9c27f6f7426281"


def fetch_spot(max_pages: int = 80) -> DataResult:
    """全市场实时快照（收盘后=收盘数据；盘中=当前快照）。

    通道：push2.eastmoney.com clist 直连（分页 pz=100；沙箱代理对连续请求不稳定，
    每页独立重试，必须拉满 total 才算完整，分页不完整按失败处理）→ akshare
    stock_zh_a_spot_em（同为 clist 分页，作回退）。
    字段：代码/名称/最新价/涨跌幅/最高/最低/今开/昨收/成交额/换手率。
    """
    import requests

    def _page(pn: int):
        params = {"pn": pn, "pz": 100, "po": 1, "np": 1, "ut": _SPOT_UT,
                  "fltt": 2, "invt": 2, "fid": "f12", "fs": _SPOT_FS, "fields": _SPOT_FIELDS}
        r = requests.get("https://push2.eastmoney.com/api/qt/clist/get", params=params, timeout=20)
        d = r.json()
        data = d.get("data") or {}
        return data.get("diff") or [], data.get("total")

    def _rows_from(diff):
        rows = []
        for it in diff:
            rows.append({
                "代码": it.get("f12", ""), "名称": it.get("f14", ""),
                "最新价": _f(it.get("f2")), "涨跌幅": _f(it.get("f3")),
                "最高": _f(it.get("f15")), "最低": _f(it.get("f16")),
                "今开": _f(it.get("f17")), "昨收": _f(it.get("f18")),
                "成交额": _f(it.get("f6")), "换手率": _f(it.get("f8")),
            })
        return rows

    def _push2_full():
        rows, pn, total = [], 1, None
        while pn <= max_pages:
            diff, total = _page(pn)
            if not diff:
                break
            rows += _rows_from(diff)
            if (total is not None and len(rows) >= total) or len(diff) < 100:
                break
            pn += 1
            time.sleep(0.08)
        if not rows:
            raise ValueError("push2 clist 无数据")
        if total is not None and len(rows) < total:
            raise ValueError(f"push2 clist 分页不完整 {len(rows)}/{total}")
        return pd.DataFrame(rows)

    def _ak_full():
        import akshare as ak

        df = ak.stock_zh_a_spot_em()  # 内部同样分页；失败即整体失败
        if df is None or len(df) == 0:
            raise ValueError("spot 无数据")
        return df[["代码", "名称", "最新价", "涨跌幅", "最高", "最低", "今开", "昨收", "成交额", "换手率"]]

    try:
        df = _retry(_push2_full, 2, "全市场快照(push2直连)")
        return DataResult(df, "push2.eastmoney.com clist直连", now_str())
    except Exception as e1:  # noqa: BLE001
        try:
            df = _retry(_ak_full, 2, "全市场快照(akshare)")
            return DataResult(df, "akshare:stock_zh_a_spot_em", now_str(), note=f"数据源回退: push2直连失败({e1})")
        except Exception as e2:  # noqa: BLE001
            return DataResult(error=f"DATA_GAP: [全市场快照] | 影响范围: 方法B交叉验证(非核心指标) | 已尝试: push2直连×2整轮 + akshare spot×2 | 建议补充: 检查网络/代理后重试 ({e2})")


# ---------------- 市场涨跌家数（legu，单请求；F14 温度 breadth 来源） ----------------
def fetch_legu() -> DataResult:
    """乐咕市场情绪：上涨/下跌/平盘/停牌/涨停/跌停/活跃度 + 统计日期(as-of)。

    单请求、无分页，代理友好。统计日期用于校验 as-of（盘中=当前，收盘后=收盘，
    盘前=上一交易日收盘结转——以统计日期为准，不符按 DATA_GAP 处理，不用来路不明数据）。
    """
    import akshare as ak

    def _go():
        df = ak.stock_market_activity_legu()
        items = {str(r["item"]).strip(): r["value"] for _, r in df.iterrows()}
        if not items:
            raise ValueError("legu 无数据")
        return items

    try:
        items = _retry(_go, 3, "市场涨跌家数(legu)")
        return DataResult(items, "akshare:stock_market_activity_legu", now_str())
    except Exception as e:  # noqa: BLE001
        return DataResult(error=f"DATA_GAP: [市场涨跌家数] | 影响范围: 情绪温度F14/市场广度 | 已尝试: legu×3 | 建议补充: 检查网络后重试 ({e})")


# ---------------- 指数实时行情（Sina hq，轻量单请求；风控熔断参考） ----------------
def fetch_index_sina() -> DataResult:
    """上证/深证成指/创业板指实时行情（Sina hq.sinajs.cn）。

    返回 {secid: {name, open, prev_close, latest, high, low, pct}}，pct = latest/prev_close-1。
    """
    import re
    import requests

    def _go():
        r = requests.get("https://hq.sinajs.cn/list=sh000001,sz399001,sz399006",
                         headers={"Referer": "https://finance.sina.com.cn"}, timeout=10)
        r.encoding = "gbk"
        out = {}
        for m in re.finditer(r'var hq_str_(\w+)="([^"]*)";', r.text):
            key, payload = m.group(1), m.group(2)
            if not payload:
                continue
            p = payload.split(",")
            if len(p) < 6:
                continue

            def f(x):
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return float("nan")

            cur, prev = f(p[3]), f(p[2])
            out[key] = {"name": p[0], "open": f(p[1]), "prev_close": prev, "latest": cur,
                        "high": f(p[4]), "low": f(p[5]),
                        "pct": (cur / prev - 1.0) if prev > 0 and cur == cur else float("nan")}
        if not out:
            raise ValueError("Sina 指数无数据")
        return out

    try:
        return DataResult(_retry(_go, 3, "指数行情(Sina)"), "hq.sinajs.cn(实时指数)", now_str())
    except Exception as e:  # noqa: BLE001
        return DataResult(error=f"DATA_GAP: [指数行情] | 影响范围: 风控熔断参考/尾盘指令 | 已尝试: Sina hq×3 | 建议补充: 检查网络后重试 ({e})")


def _f(v):
    try:
        if v in (None, "", "-"):
            return float("nan")
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ---------------- 个股实时报价（Sina hq，按需批量；持仓盯控/弱转强确认） ----------------
def fetch_quotes_sina(codes: list, batch: int = 40) -> DataResult:
    """Sina hq 批量个股实时报价。

    codes: 6 位代码列表。返回 {code: {name, open, prev_close, last, high, low,
    amount, qdate, qtime, pct}}。停牌个股 Sina 返回空串 → 记 suspended=True。
    pct = last/prev_close - 1（不复权，盘中=实时口径，收盘后=收盘口径）。
    """
    import re
    import requests

    codes = [str(c).zfill(6) for c in codes]
    out: dict = {}

    def _prefix(c: str) -> str:
        return "sh" if c[0] == "6" else ("bj" if c[0] in ("4", "8", "9") else "sz")

    def _one_batch(batch_codes: list):
        syms = ",".join(f"{_prefix(c)}{c}" for c in batch_codes)
        r = requests.get(f"https://hq.sinajs.cn/list={syms}",
                         headers={"Referer": "https://finance.sina.com.cn"}, timeout=10)
        r.encoding = "gbk"
        got = {}
        for m in re.finditer(r'var hq_str_(\w+)="([^"]*)";', r.text):
            key, payload = m.group(1), m.group(2)
            code = key[2:]
            if not payload:
                got[code] = {"suspended": True}
                continue
            p = payload.split(",")
            if len(p) < 32:
                got[code] = {"suspended": True}
                continue

            def f(x):
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return float("nan")

            prev, last = f(p[2]), f(p[3])
            got[code] = {"name": p[0], "open": f(p[1]), "prev_close": prev, "last": last,
                         "high": f(p[4]), "low": f(p[5]), "amount": f(p[9]),
                         "qdate": p[30], "qtime": p[31],
                         "pct": (last / prev - 1.0) if prev > 0 and last == last else float("nan"),
                         "suspended": False}
        return got

    try:
        for i in range(0, len(codes), batch):
            out.update(_retry(lambda b=codes[i:i + batch]: _one_batch(b), 3,
                              f"个股报价(Sina, {len(codes[i:i + batch])} 只)"))
        if not out:
            raise ValueError("Sina 无报价数据")
        return DataResult(out, "hq.sinajs.cn(个股实时报价)", now_str())
    except Exception as e:  # noqa: BLE001
        return DataResult(error=f"DATA_GAP: [个股报价] | 影响范围: 持仓盯控/弱转强确认 | 已尝试: Sina hq×3 | 建议补充: 检查网络后重试 ({e})")
