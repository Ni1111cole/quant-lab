# -*- coding: utf-8 -*-
"""巨潮(cninfo)业绩预告公告正文抓取器

用途：为 data_full.parquet 中 full_text 为空的行补齐公告正文。
数据源：巨潮资讯网 分类 category_yjygjxz_szsh（业绩预告/业绩快报）
流程：按月窗口查询公告列表 -> 按 (secCode, 日期±N天) 匹配 -> 下载 PDF -> 提取文本 -> 缓存
输出：data/cninfo_text_cache.csv  (stock_code, ann_date, title, url, text_len, full_text)

硬约束：
- 只补正文，不做任何标签推断
- 匹配不上的行不写缓存（下游按 DATA_GAP 处理，禁止静默填充）
"""
import os
import re
import time
import argparse
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

CNINFO_QUERY = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STATIC = "http://static.cninfo.com.cn/"
CATEGORY = "category_yjygjxz_szsh"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")
HDR = {
    "User-Agent": UA,
    "Content-Type": "application/x-www-form-urlencoded",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
}
HDR_FILE = {"User-Agent": UA, "Referer": "http://www.cninfo.com.cn/"}

HERE = os.path.dirname(os.path.abspath(__file__))
# 2026-12-16 仓库重组：脚本移入 scripts/core/，项目根上溯两级
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(ROOT, "data", "cninfo_text_cache.csv")


def _months(span):
    """把 (start,end) 拆成 ('2023-07-01','2023-08-31') 这样的月窗口"""
    out = []
    y, m = int(span[0][:4]), int(span[0][5:7])
    ey, em = int(span[1][:4]), int(span[1][5:7])
    while (y, m) <= (ey, em):
        nm_y, nm_m = (y + 1, 1) if m == 12 else (y, m + 1)
        last = pd.Timestamp(nm_y, nm_m, 1) - pd.Timedelta(days=1)
        out.append((f"{y:04d}-{m:02d}-01", str(last.date())))
        y, m = nm_y, nm_m
    return out


def fetch_list(se_date, column="szse", page_size=50, max_page=200, sleep=0.15):
    """查询一个日期窗口的公告列表，返回 list[dict]"""
    sess = requests.Session()
    out = []
    for pn in range(1, max_page + 1):
        payload = {
            "pageNum": pn, "pageSize": page_size, "column": column,
            "tabName": "fulltext", "plate": "", "stock": "", "searchkey": "",
            "secid": "", "category": CATEGORY, "trade": "",
            "seDate": f"{se_date[0]}~{se_date[1]}", "sortName": "",
            "sortType": "", "isHLtitle": "true",
        }
        for attempt in range(3):
            try:
                r = sess.post(CNINFO_QUERY, data=payload, headers=HDR, timeout=30)
                j = r.json()
                break
            except Exception:
                time.sleep(1.2 * (attempt + 1))
        else:
            break
        anns = j.get("announcements") or []
        if not anns:
            break
        out.extend(anns)
        total = j.get("totalAnnouncement") or 0
        if len(out) >= total or pn >= max_page:
            break
        time.sleep(sleep)
    return out


def build_index(span, columns=("szse",)):
    """扫全区间，建立 code -> [(date, title, url)] 索引

    实测 column=szse 的 category 查询已返回沪深两市全部业绩预告公告
    （2024-01-25~02-23 单窗口 2581 条），故默认只扫一次，避免重复请求。
    """
    idx = {}
    seen = set()
    for win in _months(span):
        for col in columns:
            anns = fetch_list(win, column=col)
            for a in anns:
                aid = a.get("announcementId")
                if not aid or aid in seen:
                    continue
                seen.add(aid)
                code = (a.get("secCode") or "").strip()
                if not code:
                    continue
                ts = a.get("announcementTime")
                if not ts:
                    continue
                d = pd.Timestamp(ts, unit="ms", tz="Asia/Shanghai").strftime("%Y-%m-%d")
                title = re.sub(r"<[^>]+>", "", a.get("announcementTitle") or "")
                idx.setdefault(code, []).append(
                    {"date": d, "title": title, "url": a.get("adjunctUrl") or ""})
            print(f"  [{col}] {win[0]}~{win[1]} 累计 {len(seen)} 条", flush=True)
    return idx


def pick(cands, ann_date, day_win=4):
    """在候选里挑最匹配的一条：优先业绩预告(非快报)，其次日期最近"""
    def score(c):
        t = c["title"]
        yjyg = 1 if ("业绩预告" in t and "快报" not in t) else 0
        kuaibao = 1 if "快报" in t else 0
        d = abs((pd.Timestamp(c["date"]) - pd.Timestamp(ann_date)).days)
        return (-yjyg, kuaibao, d)
    ok = [c for c in cands
          if abs((pd.Timestamp(c["date"]) - pd.Timestamp(ann_date)).days) <= day_win]
    if not ok:
        return None
    return sorted(ok, key=score)[0]


def download_text(url, timeout=40):
    if not url:
        return ""
    try:
        r = requests.get(CNINFO_STATIC + url, headers=HDR_FILE, timeout=timeout)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            return ""
        import fitz
        doc = fitz.open(stream=r.content, filetype="pdf")
        parts = [pg.get_text("text") for pg in doc]
        doc.close()
        return "\n".join(parts)
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "data", "raw", "data_full.parquet"))  # DATA_GAP: 原始周快照未入仓
    ap.add_argument("--out", default=CACHE)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个待补行，用于小样本验证")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_parquet(args.src)
    df["_len"] = df["full_text"].astype("object").str.len().fillna(0)
    need = df[df["_len"] == 0].copy()
    print(f"待补正文行: {len(need)}", flush=True)
    if args.limit:
        need = need.head(args.limit)

    span = (df["ann_date"].min(), df["ann_date"].max())
    print(f"ann_date 区间: {span}", flush=True)
    print("扫描巨潮公告列表 ...", flush=True)
    idx = build_index(span)
    print(f"索引覆盖代码数: {len(idx)}", flush=True)

    # 匹配
    tasks = []
    for i, (_, r) in enumerate(need.iterrows()):
        code = str(r["stock_code"]).strip()
        cands = idx.get(code, [])
        c = pick(cands, r["ann_date"])
        if c is None:
            continue
        tasks.append((i, code, r["ann_date"], c["title"], c["url"]))
    print(f"匹配成功: {len(tasks)}/{len(need)}", flush=True)

    results = {}

    def work(t):
        i, code, ad, title, url = t
        txt = download_text(url)
        return (i, code, ad, title, url, len(txt), txt)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, (i, code, ad, title, url, ln, txt) in enumerate(
                ex.map(work, tasks), 1):
            results[i] = dict(stock_code=code, ann_date=ad, title=title,
                              url=url, text_len=ln, full_text=txt)
            if n % 100 == 0:
                print(f"  下载 {n}/{len(tasks)}  {time.time()-t0:.0f}s", flush=True)

    recs = [results[k] for k in sorted(results)]
    out = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if out.empty:
        out = pd.DataFrame(columns=["stock_code", "ann_date", "title", "url",
                                    "text_len", "full_text"])
    out.to_csv(args.out, index=False, encoding="utf-8")
    ok = int((out["text_len"] > 200).sum())
    print(f"\n完成: 写入 {args.out}  行数 {len(out)}  正文>200字 {ok}  "
          f"耗时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
