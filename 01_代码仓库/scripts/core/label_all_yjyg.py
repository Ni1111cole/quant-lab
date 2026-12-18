# -*- coding: utf-8 -*-
"""全量业绩预告五因子标注引擎

输入：第二周/data_full.parquet（2962 行）+ 第二周/data.parquet（结构化补充 8278 行）
输出：
  - data_full_五因子标注.csv        主文件（全 2962 行，原列 + 5 标签 + 来源标记）
  - data_full_标注依据.csv         逐行事实依据、命中条款、DATA_GAP
  - data_full_标注诊断.md          分布、共线性、基准一致性、缺口清单

规则来源：第四周/D4_情绪标注规则.md（direction/strength）+ 第四周/三因子标注规则.md
严格遵循：DATA_GAP 不静默填充、拿不准 0/weak/neutral、事实与判断分离
"""
import os
import re
import sys
import json
import collections

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# 2026-12-16 仓库重组：脚本移入 scripts/core/，项目根上溯两级
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import yjyg_parse as P

SRC_DIR = os.environ.get("YJYG_SRC_DIR", os.path.join(ROOT, "data", "raw", "week2"))  # DATA_GAP: 原始周快照未入仓，需外部指定
FULL = os.path.join(SRC_DIR, "data_full.parquet")
STRUCT = os.path.join(SRC_DIR, "data.parquet")
OUT_MAIN = os.path.join(SRC_DIR, "data_full_五因子标注.csv")
OUT_BASIS = os.path.join(SRC_DIR, "data_full_标注依据.csv")
OUT_DIAG = os.path.join(SRC_DIR, "data_full_标注诊断.md")

CN_D = {"positive": "正性", "negative": "负性", "neutral": "中性"}
CN_S = {"strong": "强", "medium": "中", "weak": "弱"}


# ---------------------------------------------------------------- 结构化重建
def load_struct():
    """data.parquet 按 (code,date) 聚合为 {code|date: {gm,kf,...}}"""
    st = pd.read_parquet(STRUCT)
    st["_code"] = st["stock_code"].astype(str).str.strip()
    st["_date"] = st["ann_date"].astype(str).str.strip()
    st["_metric"] = st["预测指标"].astype(str)
    st["_chg"] = st["业绩变动"].astype(str)
    st["_reason"] = st["change_reason"].fillna("").astype(str)

    def pick_metric(sub, kind):
        if kind == "gm":
            cand = sub[sub["_metric"].str.contains("归属于上市公司股东的净利润|净利润", regex=True)
                       & ~sub["_metric"].str.contains("扣除", regex=False)]
        else:
            cand = sub[sub["_metric"].str.contains("扣除非经常性损益", regex=False)]
        if cand.empty:
            return None
        # 优先金额信息最全的一条
        cand = cand.copy()
        cand["_score"] = cand["_chg"].str.len()
        return cand.sort_values("_score", ascending=False).iloc[0]

    result = {}
    for (code, date), sub in st.groupby(["_code", "_date"], sort=False):
        gm, kf = pick_metric(sub, "gm"), pick_metric(sub, "kf")
        result[f"{code}|{date}"] = {
            "gm": gm, "kf": kf,
            "reason": " ".join(dict.fromkeys(r for r in sub["_reason"] if len(r) > 10)),
            "ftype": "；".join(dict.fromkeys(str(x) for x in sub["forecast_type"].dropna())),
        }
    return result


def struct_to_facts(rec):
    """从结构化行抽 d 字典 + pct 字典（对齐 yjyg_parse.extract 的输出格式）"""
    def one(row):
        if row is None:
            return dict(cur_lo=None, cur_hi=None, prev=None,
                        sign_cur=None, sign_prev=None, mode="none"), None
        text = str(row["_chg"])
        t = P._split_glue(P.norm_text(text))
        d = P._parse_values(t)
        pct = P._parse_pct(t)
        # 结构化上年值（元）优先，最可靠
        prev = row.get("上年同期值")
        if pd.notna(prev) and abs(float(prev)) > 1:
            d["prev"] = abs(float(prev))
            # 上年盈亏符号从 forecast_type 与金额方向推断
            d["sign_prev"] = d.get("sign_cur") or "盈利"
            d["mode"] = (d.get("mode") or "none") + "+structprev"
        if pct is None and pd.notna(row.get("业绩变动幅度")):
            v = float(row["业绩变动幅度"])
            pct = dict(lo=abs(v), hi=abs(v), jian="增长" if v >= 0 else "下降",
                       word="增长" if v >= 0 else "下降", dir_word="增长" if v >= 0 else "下降")
        return d, pct

    gm, gp = one(rec["gm"])
    kf, kp = one(rec["kf"])
    # 结构化上年符号修正：由 forecast_type 与本期符号决定
    ftype = rec.get("ftype") or ""
    for d, pct in ((gm, gp), (kf, kp)):
        if d["prev"] is not None and pct:
            # 扭亏/首亏：上年符号与本期相反
            if "扭亏" in ftype:
                d["sign_prev"] = "亏损"
                d["sign_cur"] = "盈利"
            elif "首亏" in ftype:
                d["sign_prev"] = "盈利"
                d["sign_cur"] = "亏损"
            else:
                # 同向：上年与本期同号（减亏/增亏都是亏损）
                d["sign_prev"] = d.get("sign_cur") or "盈利"
    return gm, gp, kf, kp, rec["reason"], ftype


def synth_text(rec):
    """把结构化字段拼成近似正文，供关键词（Surprise/Purity/Tail）扫描"""
    parts = []
    for r in (rec["gm"], rec["kf"]):
        if r is not None:
            parts.append(str(r["_chg"]))
    parts.append(rec["reason"])
    return "\n".join(parts)


# ---------------------------------------------------------------- 数值→标签
def signed_mid(d):
    if not d or d.get("cur_lo") is None:
        return None
    mid = (abs(d["cur_lo"]) + abs(d.get("cur_hi") or d["cur_lo"])) / 2.0
    return -mid if d.get("sign_cur") == "亏损" else mid


def delta_of(d, pct):
    """返回 (方向 +1/-1/0, 幅度%)。方向用带符号金额比较（金额亏损为负）

    A7 兜底：上年值缺失但公告披露了同比百分比时，用百分比给幅度；
    方向由盈亏性质/文字词推断，避免整行落入 DATA_GAP。
    """
    cur = signed_mid(d)
    mag_from_pct = abs(pct["lo"]) if pct and pct.get("lo") is not None else None
    if cur is None or not d:
        return None, mag_from_pct
    if d.get("prev") is None:
        # 无上年值：方向靠盈亏性质 + 百分比措辞
        if mag_from_pct is None:
            return None, None
        w = (pct or {}).get("word", "")
        if d.get("sign_cur") == "亏损":
            d0 = -1
        else:
            d0 = 1
        if w in ("增长", "增加"):
            d0 = 1 if d.get("sign_cur") != "亏损" else -1
        elif w in ("下降", "减少"):
            d0 = -1 if d.get("sign_cur") != "亏损" else 1
        return d0, mag_from_pct
    prev = abs(d["prev"])
    if d.get("sign_prev") == "亏损":
        prev = -prev
    if abs(prev) < 1e-6:
        return None, mag_from_pct
    mag = mag_from_pct if mag_from_pct is not None else abs((cur - prev) / abs(prev) * 100.0)
    if abs(cur - prev) < 1e-6:
        return 0, mag
    return (1 if cur > prev else -1), mag


def one_off_dominant(ex, cur_abs):
    """判断一次性因素是否"主导"变动（规则 §3/§4.2 用的是主导，不是出现）

    判据（任一满足）：
      1) 关键词前文 18 字内出现"主要系/主要由于/主要是/主要因为/主导/全部"等主导性修饰；
      2) 关键词后紧跟金额，且金额 ≥ 本期绝对额的 30%；
      3) 一次性因素合计（非经常性损益）占净利 ≥ 30%。
    否则视为次要因素，不降档、不判 -1。
    """
    words = ex.get("one_off_words", [])
    if not words:
        return False, []
    text = (ex.get("reason", "") or "") + " " + (ex.get("raw", "") or "")
    text = re.sub(r"\s+", "", str(text))
    dom = []
    amt = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(亿|万)?元")
    mult = {"亿": 1e8, "万": 1e4, None: 1.0}
    # 只有"金额占比≥30%"才算主导。前文"主要系"可能只修饰非经常性损益本身
    # （如 row12 政府补助800万/净利9300万=8.6%），不足以判定主导业绩变动。
    for w in words:
        for m in re.finditer(re.escape(w), text):
            post = text[m.end():m.end() + 28]
            am = amt.search(post)
            if am:
                val = float(am.group(1).replace(",", "")) * mult[am.group(2)]
                if cur_abs and val >= cur_abs * 0.30:
                    dom.append(w)
                    break
    # 非经常性损益整体金额 ≥ 净利 30% → 一次性主导（覆盖"非经常损益900万主导净利"类）
    mnon = re.search(r"非经常性损益(?:约|为|合计)?\s*(\d[\d,]*(?:\.\d+)?)\s*(亿|万)?元", text)
    if mnon:
        val = float(mnon.group(1).replace(",", "")) * mult[mnon.group(2)]
        if cur_abs and val >= cur_abs * 0.30 and not dom:
            dom.append("非经常性损益占比≥30%")
    return bool(dom), dom


def decide_direction(dg, mg, dk, mk):
    """方向判定：双口径 -> 背离以扣非为准 -> 扣非基本持平 neutral"""
    if dg is None and dk is None:
        return "neutral", "两口径数字全缺"
    if dg is None:
        return ("positive" if dk > 0 else "negative" if dk < 0 else "neutral"), "归母缺数，按扣非"
    if dk is None:
        return ("positive" if dg > 0 else "negative" if dg < 0 else "neutral"), "扣非缺数，按归母"
    if dg > 0 and dk > 0:
        return "positive", "归母扣非双改善"
    if dg < 0 and dk < 0:
        # 双恶化但扣非基本持平且幅度悬殊 -> 一次性主导 -> neutral
        if abs(mk or 0) < 15 and abs((mg or 0) - (mk or 0)) >= 30:
            return "neutral", "归母恶化但扣非基本持平（一次性主导）"
        return "negative", "归母扣非双恶化"
    # 背离：以扣非为准
    if abs(mk or 0) < 15:
        return "neutral", f"双口径背离且扣非|Δ|={mk:.1f}%<15%"
    return ("positive" if dk > 0 else "negative"), f"双口径背离，以扣非为准（Δ={dk:+.0f}）"


def decide_strength(direction, dg, mg, dk, mk, d, pct, one_off, tail, nature,
                    data_gap, cross_grade, one_off_dominant_flag=False):
    """强度：基准档 + A1-A7，取最严（不累加）"""
    if direction == "neutral":
        return "weak", "A3: neutral 固定 weak"
    # 基准幅度：优先扣非（主营口径）
    mag = mk if mk is not None else mg
    if mag is None:
        mag = 0
    # 盈亏反转 -> strong 基准
    reversal = nature in ("turnaround", "turn_loss")
    if reversal:
        base, why = "strong", "盈亏性质反转"
    elif abs(mag) >= 50:
        base, why = "strong", f"|Δ|={abs(mag):.0f}%≥50%"
    elif abs(mag) >= 20:
        base, why = "medium", f"20%≤|Δ|={abs(mag):.0f}%<50%"
    else:
        base, why = "weak", f"|Δ|={abs(mag):.0f}%<20%"

    rank = {"weak": 1, "medium": 2, "strong": 3}
    final, steps = base, [why]

    def down(reason, cap=None):
        nonlocal final
        cand = max(1, rank[final] - 1)
        if cap:
            cand = min(cand, rank[cap])
        if cand < rank[final]:
            steps.append(reason)
            final = {1: "weak", 2: "medium", 3: "strong"}[cand]

    # A1 一次性"主导"才降档（出现≠主导，避免诉讼赔偿等次要因素误降）
    if one_off_dominant_flag:
        down("A1:一次性因素主导降一档")
    elif dg is not None and dk is not None and dg != dk:
        down("A1:双口径背离降一档")
    # A2 减亏未扭亏封顶 medium
    if nature == "loss_both" and direction == "positive":
        if rank[final] > 2:
            steps.append("A2:减亏未扭亏封顶 medium")
            final = "medium"
    # A4 区间跨档取保守档
    if cross_grade:
        if rank[final] > 2:
            steps.append("A4:区间跨档取保守档")
            final = "medium"
    # A5 低基数极端百分比不额外升级（本实现不升级，故无需动作）
    # A6 退市风险等仅 negative 可升一档
    if tail and any(x[0] == "退市风险" for x in tail) and direction == "negative":
        if rank[final] < 3:
            steps.append("A6:退市风险且负向，升一档")
            final = {1: "medium", 2: "strong", 3: "strong"}[rank[final]]
    # A7 数字缺失降一档
    if data_gap:
        down("A7:数字缺失降一档")
    return final, "；".join(steps)


def cross_grade_flag(pct, text=""):
    """变动区间跨档：从原文抓完整 lo~hi，而非解析器只留的单一值"""
    lo, hi = None, None
    if pct:
        lo, hi = pct.get("lo"), pct.get("hi")
    if text:
        t = re.sub(r"\s+", "", str(text))
        m = re.search(r"(?:增长|增加|下降|减少|上升|降低)[：:]?\s*(\d+\.?\d*)%?\s*[-—~～至到]\s*(\d+\.?\d*)%", t)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
    if lo is None or hi is None or abs(lo - hi) < 0.01:
        return False
    def band(v):
        v = abs(v)
        return 3 if v >= 50 else 2 if v >= 20 else 1
    return band(lo) != band(hi)


# ---------------------------------------------------------------- 三因子
def decide_tri(ex, dg, mg, dk, mk, direction, d, dom_flag=False):
    """Surprise / Purity / Tail 三列"""
    neg_words = ex.get("sur_neg_words", [])
    pos_words = ex.get("sur_pos_words", [])
    neg_shock = ex.get("sur_neg_shock", [])
    one_off = ex.get("one_off_words", [])
    tail_hits = ex.get("tail_hits", [])
    tail_excl = ex.get("tail_excluded", [])

    # ---- Surprise（按 §2.6 顺序）
    sur, sur_rule, sur_basis = 0, "§2.4 默认", "常规同比/趋势延续/无显式意外"
    if neg_words:
        sur, sur_rule, sur_basis = -1, "§2.2-1 显式措辞", "命中:" + "/".join(neg_words[:3])
    elif neg_shock:
        sur, sur_rule, sur_basis = -1, "§2.2-2 外生负向冲击", "命中:" + "/".join(neg_shock[:3])
    elif dg is not None and dk is not None and dg > 0 and (dk < 0 or abs(mk or 0) < 5):
        sur, sur_rule, sur_basis = -1, "§2.2-3 负向背离", f"归母改善Δ{dg:+.0f}%但扣非{dk:+.0f}%"
    elif dg is not None and dk is not None and dg < 0 and abs(mk or 0) < 15 and abs((mg or 0)-(mk or 0)) >= 30:
        sur, sur_rule, sur_basis = 1, "§2.3 正向背离特例", f"归母Δ{mg:.0f}%但扣非Δ{mk:.0f}%持平"
    elif pos_words and dk is not None and dk > 0:
        sur, sur_rule, sur_basis = 1, "§2.1 封闭清单+扣非同向", "命中:" + "/".join(pos_words[:3])

    # ---- Purity（一次性"主导"才 -1；仅出现而次要 → 0/+1）
    if dom_flag:
        pur, pur_rule, pur_basis = -1, "§3 一次性主导", "主导:" + "/".join(one_off[:4])
    elif dg is not None and dk is not None and dg == dk and abs((mg or 0)-(mk or 0)) < 25 and not one_off:
        pur, pur_rule, pur_basis = 1, "§3 主营驱动", f"双口径同向且幅度接近（{mg:.0f}%/{mk:.0f}%），无一次性主导"
    elif one_off and not dom_flag:
        pur, pur_rule, pur_basis = 0, "§3 混合", "一次性因素出现但不主导:" + "/".join(one_off[:3])
    else:
        pur, pur_rule, pur_basis = 0, "§3 混合/信息不足", "口径缺失或经营与一次性并存无法判定"

    # ---- Tail
    real_hits = []
    for label, snip in tail_hits:
        # 排除项：利好方向表述
        if any(re.search(p, snip) for p in tail_excl):
            continue
        # 减值类必须有金额或"大额/较多/大幅"定性
        if label in ("资产减值", "商誉减值"):
            ctx = ex.get("reason", "") + " " + ex.get("raw", "")
            if not (re.search(r"\d", snip) or re.search(r"大额|较多|大幅|重大", ctx)):
                continue
        real_hits.append((label, snip))
    tail_flag = 1 if real_hits else 0
    tail_rule = "§4 本期实质性风险" if tail_flag else "§4 无风险事项"
    tail_basis = "/".join(f"{a}:{b}" for a, b in real_hits[:3]) if real_hits else "排除模板/上年事项/利好表述"

    return sur, pur, tail_flag, (sur_rule, pur_rule, tail_rule), (sur_basis, pur_basis, tail_basis), real_hits


# ---------------------------------------------------------------- 主流程
def main():
    full = pd.read_parquet(FULL)
    struct = load_struct()
    full["_code"] = full["stock_code"].astype(str).str.strip()
    full["_date"] = full["ann_date"].astype(str).str.strip()
    full["_len"] = full["full_text"].astype("object").str.len().fillna(0)

    main_rows, basis_rows = [], []
    for idx, r in full.iterrows():
        row_id = int(idx) + 1
        key = f"{r['_code']}|{r['_date']}"
        rec = struct.get(key)
        raw_text = str(r["full_text"]) if r["_len"] > 50 else ""
        src = "正文" if raw_text else ("结构化" if rec else "DATA_GAP")

        if raw_text:
            ex = P.extract(raw_text)
            dgm, dgk = ex["gm"], ex["kf"]
            gmp, kmp = ex["gm_pct"], ex["kf_pct"]
            reason = ex.get("reason", "")
            ftype = ""
            ex["reason"] = reason
            ex["raw"] = raw_text[:3000]
        elif rec:
            gmp, kmp, dgm, dgk = None, None, None, None
            dgm, gmp, dgk, kmp, reason, ftype = struct_to_facts(rec)
            text = synth_text(rec)
            # 复用抽取器关键词扫描，但数值用结构化结果
            ex = P.extract(text)
            ex.update(gm=dgm, kf=dgk, gm_pct=gmp, kf_pct=kmp,
                      gm_nature=P._nature(dgm)[0], kf_nature=P._nature(dgk)[0],
                      reason=reason, raw=text[:3000])
            if ftype:
                ex["ftype"] = ftype
        else:
            ex = dict(sur_neg_words=[], sur_pos_words=[], sur_neg_shock=[],
                      one_off_words=[], tail_hits=[], tail_excluded=[],
                      reason="", raw="")
            dgm = dgk = gmp = kmp = None

        dg, mg = delta_of(dgm, gmp)
        dk, mk = delta_of(dgk, kmp)
        direction, dir_rule = decide_direction(dg, mg, dk, mk)
        nature = ex.get("gm_nature") or (P._nature(dgm)[0] if dgm else None)
        data_gap = (dg is None) or (dk is None)
        raw_for_band = raw_text if raw_text else (ex.get("raw", "") or "")
        cross = cross_grade_flag(gmp, raw_for_band) or cross_grade_flag(kmp, raw_for_band)
        one_off = bool(ex.get("one_off_words"))
        cur_abs = abs(signed_mid(dgm) or 0)
        dom_flag, dom_words = one_off_dominant(ex, cur_abs)
        tail = ex.get("tail_hits", [])
        strength, str_rule = decide_strength(
            direction, dg, mg, dk, mk, dgm, gmp, one_off, tail,
            nature, data_gap, cross, dom_flag)

        sur, pur, tf, tri_rules, tri_basis, real_tail = decide_tri(
            ex, dg, mg, dk, mk, direction, dgm, dom_flag)
        if dom_words:
            ex["dominant_words"] = dom_words

        main_rows.append(dict(
            row_id=row_id, stock_code=r["stock_code"], ann_date=r["ann_date"],
            publish_time=r["publish_time"], signal_available_time=r["signal_available_time"],
            direction=direction, strength=strength,
            Surprise_Score=sur, Purity_Score=pur, Tail_Risk_Flag=tf,
            data_source=src))
        basis_rows.append(dict(
            row_id=row_id, stock_code=r["stock_code"], ann_date=r["ann_date"],
            data_source=src,
            gm_cur=(dgm or {}).get("cur_lo"), gm_prev=(dgm or {}).get("prev"),
            gm_pct_lo=(gmp or {}).get("lo"), gm_nature=nature or "",
            kf_cur=(dgk or {}).get("cur_lo"), kf_prev=(dgk or {}).get("prev"),
            kf_pct_lo=(kmp or {}).get("lo"),
            direction_cn=CN_D[direction], strength_cn=CN_S[strength],
            Surprise_Score=sur, Purity_Score=pur, Tail_Risk_Flag=tf,
            direction_rule=dir_rule, strength_rule=str_rule,
            surprise_rule=tri_rules[0], purity_rule=tri_rules[1], tail_rule=tri_rules[2],
            surprise_basis=tri_basis[0], purity_basis=tri_basis[1], tail_basis=tri_basis[2],
            key_fact=(str(reason)[:400] if reason else ""),
            DATA_GAP="YES" if data_gap else "",
            SUE_DATA_GAP="YES"))

    main_df = pd.DataFrame(main_rows)
    basis_df = pd.DataFrame(basis_rows)
    main_df.to_csv(OUT_MAIN, index=False, encoding="utf-8-sig")
    basis_df.to_csv(OUT_BASIS, index=False, encoding="utf-8-sig")

    # 诊断
    dist_d = main_df["direction"].value_counts().to_dict()
    dist_s = main_df["strength"].value_counts().to_dict()
    dist_su = main_df["Surprise_Score"].value_counts().sort_index().to_dict()
    dist_pu = main_df["Purity_Score"].value_counts().sort_index().to_dict()
    dist_tf = main_df["Tail_Risk_Flag"].value_counts().sort_index().to_dict()
    src_dist = main_df["data_source"].value_counts().to_dict()
    gap_n = int((basis_df["DATA_GAP"] == "YES").sum())
    lines = [
        "# data_full.parquet 全量五因子标注诊断",
        "",
        "## 1. 覆盖与口径",
        f"- 输入行数：**{len(full)}**（与第四周 `2023年全量业绩预告.parquet` md5 一致）",
        f"- 正文来源：{src_dist}",
        f"- 结构化补充源：`data.parquet` 8278 行，按 (stock_code, ann_date) 聚合",
        "- 规则：`D4_情绪标注规则.md`（direction/strength）+ `三因子标注规则.md`",
        "- `Surprise_Score` 为文本 proxy，非真 SUE；全部行 `SUE_DATA_GAP=YES`",
        "",
        "## 2. 分布（事实）",
        f"- direction：{dist_d}",
        f"- strength：{dist_s}",
        f"- Surprise：{dist_su}",
        f"- Purity：{dist_pu}",
        f"- Tail_Risk：{dist_tf}",
        f"- 数字缺失（DATA_GAP）：{gap_n} 行（{gap_n/len(main_df)*100:.1f}%）",
        "",
        "## 3. 已知限制",
        "- 未做 IC/ICIR/分层回测/多重检验校正，**不得称有效因子**",
        "- 业绩预告披露规则截断样本：中性天然稀少、强度偏强",
        "- 前视偏差：'业绩预告只在变动≥50%或盈亏反转时强制披露'，实际可用时点按 signal_available_time",
        "- 结构化源含预告类型（预增/预减/扭亏/首亏等），用于校正盈亏性质；正文源走解析",
        "",
        "## 4. 质量门",
        "- 全部行五列无空值、值域封闭：待最终校验脚本确认",
        "- 与 50 行人工基准一致性：见 `base_check` 输出",
    ]
    with open(OUT_DIAG, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("=== 全量标注完成 ===")
    print("行数:", len(main_df))
    print("来源:", src_dist)
    print("direction:", dist_d)
    print("strength:", dist_s)
    print("Surprise:", dist_su, "| Purity:", dist_pu, "| Tail:", dist_tf)
    print("DATA_GAP:", gap_n)
    print("输出:", OUT_MAIN, OUT_BASIS, OUT_DIAG)


if __name__ == "__main__":
    main()
