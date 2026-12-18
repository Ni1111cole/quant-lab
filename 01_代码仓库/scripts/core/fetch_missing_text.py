# -*- coding: utf-8 -*-
"""补抓业绩预告公告正文（东方财富公告接口）

parquet 中 1499 行只有 stock_code / ann_date，没有正文，无法做文本标注。
本脚本按 (stock_code, ann_date) 回补 full_text，命中标题需含业绩预告类关键词。

用法：python fetch_missing_text.py <parquet路径> <输出csv>
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

S = requests.Session()
S.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/122.0 Safari/537.36",
    "Referer": "https://data.eastmoney.com/",
})

LIST_API = "https://np-anotice-stock.eastmoney.com/api/security/ann"
BODY_API = "https://np-cnotice-stock.eastmoney.com/api/content/ann"

TITLE_KEYS = ("业绩预告", "业绩快报", "业绩预亏", "业绩预增", "业绩预减", "业绩预盈")


def list_ann(code, session):
    p = {"page_size": 50, "page_index": 1, "ann_type": "A",
         "client_source": "web", "stock_list": code, "f_node": 0, "s_node": 0}
    for _ in range(2):
        try:
            r = session.get(LIST_API, params=p, timeout=20)
            return r.json().get("data", {}).get("list", []) or []
        except Exception:
            time.sleep(0.6)
    return []


def get_body(art_code, session):
    p = {"art_code": art_code, "client_source": "web", "page_index": 1}
    try:
        r = session.get(BODY_API, params=p, timeout=25)
        d = (r.json() or {}).get("data", {}) or {}
        body = d.get("notice_content", "") or ""
        txt = re.sub(r"<[^>]+>", " ", body)
        txt = re.sub(r"&#160;|&nbsp;", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt, d.get("notice_title", "") or ""
    except Exception:
        return "", ""


def fetch_one(args):
    code, ann_date, rowid = args
    s = requests.Session()
    s.headers.update(S.headers)
    try:
        anns = list_ann(code, s)
        cands = []
        for a in anns:
            nd = str(a.get("notice_date", ""))[:10]
            title = a.get("title", "") or ""
            if not any(k in title for k in TITLE_KEYS):
                continue
            cands.append((nd, a.get("art_code", "")))
        # 同日优先，其次 ±3 天
        for tol in (0, 1, 2, 3):
            for nd, art in cands:
                if not art:
                    continue
                try:
                    d0 = pd.Timestamp(ann_date)
                    d1 = pd.Timestamp(nd)
                    if abs((d1 - d0).days) > tol:
                        continue
                except Exception:
                    if nd != ann_date:
                        continue
                txt, title = get_body(art, s)
                if len(txt) > 300:
                    return {"row_id": rowid, "stock_code": code, "ann_date": ann_date,
                            "title": title, "notice_date": nd, "text": txt,
                            "status": "ok", "len": len(txt)}
        return {"row_id": rowid, "stock_code": code, "ann_date": ann_date,
                "status": "not_found", "len": 0, "text": ""}
    except Exception as e:
        return {"row_id": rowid, "stock_code": code, "ann_date": ann_date,
                "status": "error:%s" % type(e).__name__, "len": 0, "text": ""}
    finally:
        s.close()


def main():
    src, out = sys.argv[1], sys.argv[2]
    df = pd.read_parquet(src)
    miss = df[df["full_text"].astype(str).str.len() < 50]
    print("待抓取行数:", len(miss), flush=True)
    tasks = [(r["stock_code"], r["ann_date"], i) for i, (_, r) in enumerate(miss.iterrows())]
    out_rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(fetch_one, tasks):
            out_rows.append(res)
            done += 1
            if done % 100 == 0:
                ok = sum(1 for x in out_rows if x["status"] == "ok")
                print("  %d/%d  成功 %d" % (done, len(tasks), ok), flush=True)
    res_df = pd.DataFrame([{k: v for k, v in r.items() if k != "text"} for r in out_rows])
    res_df.to_csv(out, index=False, encoding="utf-8-sig")
    with open(out.replace(".csv", "_text.json"), "w", encoding="utf-8") as f:
        json.dump({str(r["row_id"]): r["text"] for r in out_rows if r["status"] == "ok"}, f, ensure_ascii=False)
    ok = sum(1 for r in out_rows if r["status"] == "ok")
    print("完成：成功 %d / %d = %.1f%%" % (ok, len(tasks), ok / max(len(tasks), 1) * 100))


if __name__ == "__main__":
    main()
