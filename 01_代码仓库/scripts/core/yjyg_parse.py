# -*- coding: utf-8 -*-
"""业绩预告正文结构化抽取器 v3.0

两遍解析：
  第一遍 定位「上年同期业绩情况」段 -> 上年归母/扣非
  第二遍 定位「本期业绩预告」段（跳过「前次业绩预告」）-> 本期归母/扣非
  兜底   差额反推 -> 百分比反推

支持格式：
  表格式   归属于上市公司股东的净利润  盈利：34,000万元—40,000万元  盈利：243,993.93万元
  叙述式   归属于母公司所有者的净利润为649.89万元到974.84万元，同比减少75.91%到83.94%
  负号式   归属于上市公司股东的净利润-4,685.00万元左右
  粘连式   归属于上市公司股东的净利润1,612.655,258.69-69.33%   (PDF 表格抽取粘连)
  上年段   二、上年同期业绩情况  上年同期归属于母公司所有者的净利润：4,111.78万元
"""
import re

UNITS = {"元": 1.0, "万元": 1e4, "亿元": 1e8}
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_UNIT = r"(?:亿元|万元|元)"
SEP = r"[-—–~～至到]"
SIGN = r"[-－]?"

GM_RE = re.compile(r"归属于[^，。；、]{0,25}?净利润")
KF_RE = re.compile(r"(?:归属于[^，。；、]{0,25}?)?扣除非经常性损益(?:后)?的?净利润")

GM_END = ["扣除非经常性损益", "基本每股收益", "扣除后营业收入", "营业收入",
          "所有者权益", "注：", "项目", "本报告期", "本会计年度", "业绩预告期间"]
KF_END = ["基本每股收益", "扣除后营业收入", "营业收入", "所有者权益",
          "注：", "项目", "三、", "二、", "本报告期", "本会计年度"]

_T_RANGE = re.compile(
    r"(盈利|亏损)[：:]?\s*(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?\s*"
    r"(?:" + SEP + r")\s*(?:(盈利|亏损)[：:]?\s*)?(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?")
_T_SINGLE = re.compile(r"(盈利|亏损)[：:]?\s*(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?")
_NARR = re.compile(
    r"为?(约)?(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?\s*(?:" + SEP + r")\s*"
    r"(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?")
_DIFF = re.compile(
    r"(?:将|同比)?(减少|下降|增加|增长|减亏|亏损减少|减亏幅度)\s*(约)?(" + _NUM + r")\s*(" + _UNIT + r")?\s*(?:" + SEP + r")\s*"
    r"(" + _NUM + r")\s*(" + _UNIT + r")?")
# 本报告期预计为X，上年同期为Y
_THIS_LAST = re.compile(
    r"本报告期预计为(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?[^。]{0,20}?上年同期为(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?")
# 粘连数字：1,612.655,258.69  -> 1,612.65 + 5,258.69
_GLUE = re.compile(r"(\d{1,3}(?:,\d{3})*\.\d{2})(\d{1,3}(?:,\d{3})*\.\d{2})")

_PCT_TABLE = re.compile(
    r"比上年同期(增长|下降|减少|增加|持平)(（减亏）|\(减亏\)|（减亏）|减亏)?[：:]?\s*(约)?(" + _NUM + r")\s*%"
    r"(?:\s*(?:" + SEP + r")\s*(约)?(" + _NUM + r")\s*%?)?")
_PCT_NARR = re.compile(
    r"同比(增长|下降|减少|增加|持平|减亏)\s*(约)?(" + _NUM + r")\s*%"
    r"(?:\s*(?:" + SEP + r")\s*(约)?(" + _NUM + r")\s*%?)?")
_PCT_ANY = re.compile(r"(?:增长|减少|下降|增加)比例(?:为|约)?\s*(约)?(" + _NUM + r")\s*%")

_REASON_RE = re.compile(r"业绩变动原因(?:说明)?[：:]?(.*?)(?:四、|其他相关说明|特此公告|五、|$)", re.S)
_PREV_SEC = re.compile(r"上年同期业绩(?:情况|数据)")

TAIL_PATTERNS = [
    ("商誉减值", r"商誉减值"),
    ("资产减值", r"计提.{0,8}减值准备|资产减值|存货跌价准备|信用减值损失.{0,8}增加|减值准备"),
    ("诉讼仲裁", r"诉讼|仲裁|纠纷|赔偿|保函索付|预计负债|和解"),
    ("退市风险", r"退市风险警示|\*ST|终止上市|净资产为负|无法表示意见|否定意见|保留意见|资不抵债|融资受限"),
]
TAIL_EXCLUDE = [
    r"存货跌价损失减少", r"减值损失较上年减少", r"预期信用损失减少",
    r"未(?:预计)?计提(?:商誉)?减值", r"不(?:存在|涉及)重大(?:诉讼|仲裁)",
]
SURPRISE_NEG_WORDS = [
    "不及预期", "未达预计目标", "未达预期", "不达预期", "远不及", "不理想",
    "未能如期确认收入", "结算回款未达预计", "营业收入不理想",
]
SURPRISE_POS_WORDS = [
    "需求旺盛", "订单充足", "订单较大增加", "需求大幅增加", "中标及在手订单取得较大增加",
    "快速放量", "营收突破", "新产品获批", "新产品量产", "新业务成为业绩增长点",
    "新机组投产", "正常商运", "发电量大幅增加", "债务豁免", "坏账准备转回",
    "净资产由负转正", "原材料价格下降", "基建快速复苏",
]
SURPRISE_NEG_SHOCK = [
    "新规", "诉讼和解", "赔偿损失", "计提商誉减值", "计提.{0,8}减值准备",
    "延期交付", "延期验收", "产能扩张", "价格持续下跌",
]
ONE_OFF_WORDS = [
    "资产处置", "处置收益", "征迁补偿", "拆迁补偿", "政府补助", "财政补贴",
    "债务豁免", "债务重组", "利息豁免", "停止计息", "坏账转回", "坏账准备转回",
    "公允价值变动", "股权处置", "转让股权", "合并范围变化", "剥离",
    "商誉减值", "资产减值", "信用减值", "股份支付", "预计负债", "诉讼赔偿",
]


def norm_text(s):
    return re.sub(r"\s+", "", str(s).replace("　", " "))


def _num(v):
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "").replace("－", "-"))
    except ValueError:
        return None


def _to_yuan(val, unit):
    v = _num(val)
    return None if v is None else v * UNITS.get(unit or "元", 1.0)


def _seg(t, start, ends):
    ei = len(t)
    for e in ends:
        j = t.find(e, start)
        if j >= 0:
            ei = min(ei, j)
    return t[start:ei]


def _parse_pct(seg):
    if not seg:
        return None
    for rx, kind in ((_PCT_TABLE, "t"), (_PCT_NARR, "n")):
        m = rx.search(seg)
        if not m:
            continue
        g = m.groups()
        if kind == "t":
            word, jian, lo_s, hi_s = g[0], bool(g[1]), g[3], g[4]
        else:
            word, jian, lo_s, hi_s = g[0], g[0] == "减亏", g[2], g[3]
        lo = _num(lo_s)
        hi = _num(hi_s)
        if lo is None:
            continue
        hi = lo if hi is None else hi
        if lo > hi:
            lo, hi = hi, lo
        if jian or "减亏" in seg or "亏损减少" in seg:
            jian = True
        return {"lo": abs(lo), "hi": abs(hi), "word": word, "jian": jian}
    m = _PCT_ANY.search(seg)
    if m:
        v = _num(m.group(1))
        if v is not None:
            return {"lo": abs(v), "hi": abs(v), "word": "增长", "jian": "减亏" in seg}
    return None


def _parse_values(seg):
    """本期数值解析 -> dict(cur_lo, cur_hi, prev, sign_cur, sign_prev, mode)"""
    out = {"cur_lo": None, "cur_hi": None, "prev": None,
           "sign_cur": None, "sign_prev": None, "mode": "none"}
    if not seg:
        return out

    m = _T_RANGE.search(seg)
    if m:
        g = m.groups()
        lo = _to_yuan(g[1], g[2])
        hi = _to_yuan(g[4], g[5])
        if lo is not None:
            hi = lo if hi is None else hi
            out["cur_lo"], out["cur_hi"] = min(lo, hi), max(lo, hi)
            out["sign_cur"] = g[0]
            out["mode"] = "table"
            span = (m.start(), m.end())
            for sm in _T_SINGLE.finditer(seg):
                if span[0] <= sm.start() < span[1]:
                    continue
                out["prev"] = _to_yuan(sm.group(2), sm.group(3))
                out["sign_prev"] = sm.group(1)
                break
            return out

    m = _NARR.search(seg)
    if m:
        g = m.groups()
        lo = _to_yuan(g[1], g[2])
        hi = _to_yuan(g[3], g[4])
        if lo is not None:
            hi = lo if hi is None else hi
            out["cur_lo"], out["cur_hi"] = min(lo, hi), max(lo, hi)
            out["sign_cur"] = "亏损" if (lo < 0 or hi < 0) else "盈利"
            out["mode"] = "narr"
            md = _DIFF.search(seg)
            if md:
                g2 = md.groups()
                d1 = _to_yuan(g2[2], g2[3])
                d2 = _to_yuan(g2[4], g2[5])
                if d1 is not None:
                    d2 = d1 if d2 is None else max(d1, d2)
                    if g2[0] in ("减少", "下降", "减亏", "亏损减少", "减亏幅度"):
                        out["prev"] = out["cur_lo"] + d2
                    else:
                        out["prev"] = out["cur_lo"] - d2
                    out["sign_prev"] = "亏损" if (out["prev"] is not None and out["prev"] < 0) else "盈利"
            if out["prev"] is None:
                for sm in _T_SINGLE.finditer(seg):
                    if sm.start() < (m.start() if m else 0):
                        continue
                    out["prev"] = _to_yuan(sm.group(2), sm.group(3))
                    out["sign_prev"] = sm.group(1)
                    break
            return out

    m = _THIS_LAST.search(seg)
    if m:
        cur = _to_yuan(m.group(1), m.group(2))
        prev = _to_yuan(m.group(3), m.group(4))
        if cur is not None:
            out["cur_lo"] = out["cur_hi"] = cur
            out["sign_cur"] = "亏损" if cur < 0 else "盈利"
            out["prev"] = prev
            out["sign_prev"] = ("亏损" if prev < 0 else "盈利") if prev is not None else None
            out["mode"] = "this_last"
            return out

    singles = list(_T_SINGLE.finditer(seg))
    if len(singles) >= 2:
        a, b = singles[0], singles[1]
        out["cur_lo"] = out["cur_hi"] = _to_yuan(a.group(2), a.group(3))
        out["sign_cur"] = a.group(1)
        out["prev"] = _to_yuan(b.group(2), b.group(3))
        out["sign_prev"] = b.group(1)
        out["mode"] = "table_adj"
        return out

    m = _NARR.search(seg)
    if not m:
        m2 = re.search(r"(" + SIGN + _NUM + r")\s*(" + _UNIT + r")?(?![%年月日号])", seg)
        if m2:
            v = _to_yuan(m2.group(1), m2.group(2))
            if v is not None:
                out["cur_lo"] = out["cur_hi"] = v
                out["sign_cur"] = "亏损" if v < 0 else "盈利"
                out["mode"] = "narr_single"
    return out


def _split_glue(seg):
    """PDF 表格数字粘连：1,612.655,258.69 -> '1,612.65' '5,258.69'"""
    if not seg:
        return seg
    out, pos = [], 0
    for m in _GLUE.finditer(seg):
        a, b = m.group(1), m.group(2)
        # a 必须带小数位且 b 以逗号千分位开头才判为粘连
        if "." in a and len(b) >= 4:
            out.append(seg[pos:m.start()])
            out.append(a + " " + b)
            pos = m.end()
    out.append(seg[pos:])
    return "".join(out)


def _find_blocks(t, start_at=0, stop_at=None, exclude=None):
    """定位 GM / KF 段：遍历所有匹配，选「信息最全」的那个
    信息量 = 能否解析出本期值 + 有无上年值 + 有无百分比"""
    stop_at = stop_at if stop_at is not None else len(t)
    region = t[start_at:stop_at]
    exclude = exclude or []

    def ok_pos(p):
        return not any(a <= p < b for a, b in exclude)

    best = {"gm": None, "kf": None}
    score = {"gm": -1, "kf": -1}
    for m in GM_RE.finditer(region):
        if "扣除非经常性损益" in m.group(0):
            continue
        p = start_at + m.start()
        if not ok_pos(p):
            continue
        seg = _split_glue(_seg(t, p, GM_END))
        d = _parse_values(seg)
        pc = _parse_pct(seg)
        s = (2 if d.get("cur_lo") is not None else 0) + (1 if d.get("prev") is not None else 0) + (1 if pc else 0)
        if s > score["gm"]:
            score["gm"] = s
            best["gm"] = p
    for m in KF_RE.finditer(region):
        p = start_at + m.start()
        if not ok_pos(p):
            continue
        seg = _split_glue(_seg(t, p, KF_END))
        d = _parse_values(seg)
        pc = _parse_pct(seg)
        s = (2 if d.get("cur_lo") is not None else 0) + (1 if d.get("prev") is not None else 0) + (1 if pc else 0)
        if s > score["kf"]:
            score["kf"] = s
            best["kf"] = p
    return best["gm"], best["kf"]


def _nature(d):
    cur, prev = d.get("cur_lo"), d.get("prev")
    if cur is None or prev is None:
        return None, None
    cur_neg = d.get("sign_cur") == "亏损"
    prev_neg = d.get("sign_prev") == "亏损"
    if prev_neg and not cur_neg:
        return "turnaround", "扭亏为盈"
    if not prev_neg and cur_neg:
        return "turn_loss", "由盈转亏"
    if cur_neg and prev_neg:
        return "loss_both", "亏损"
    return "profit_both", "盈利"


def extract(full_text):
    t = norm_text(full_text)
    res = {"has_text": len(t) > 50, "text_len": len(t)}
    t2 = _split_glue(t)

    # ---------- 第一遍：上年同期业绩情况段 ----------
    pm = _PREV_SEC.search(t2)
    prev_gm = prev_kf = None
    prev_sign_gm = prev_sign_kf = None
    if pm:
        p0 = pm.end()
        p1 = len(t2)
        for marker in ["三、", "本期业绩预告", "重大变化", "其他相关说明"]:
            j = t2.find(marker, p0)
            if j > 0:
                p1 = min(p1, j)
        g, k = _find_blocks(t2, p0, p1)
        if g is not None:
            d = _parse_values(_split_glue(_seg(t2, g, GM_END)))
            prev_gm = d.get("cur_lo")
            prev_sign_gm = d.get("sign_cur")
        if k is not None:
            d = _parse_values(_split_glue(_seg(t2, k, KF_END)))
            prev_kf = d.get("cur_lo")
            prev_sign_kf = d.get("sign_cur")

    # ---------- 第二遍：本期段 ----------
    start = 0
    pre = t2.find("前次业绩预告")
    if pre > 0:
        start = pre
    excl = []
    if pm:
        p0 = pm.end()
        p1 = len(t2)
        for marker in ["三、", "本期业绩预告", "重大变化", "其他相关说明"]:
            j = t2.find(marker, p0)
            if j > 0:
                p1 = min(p1, j)
        excl.append((pm.start(), p1))
    gm_pos, kf_pos = _find_blocks(t2, start, exclude=excl)
    gm_seg = _split_glue(_seg(t2, gm_pos, GM_END)) if gm_pos is not None else None
    kf_seg = _split_glue(_seg(t2, kf_pos, KF_END)) if kf_pos is not None else None

    gm = _parse_values(gm_seg)
    kf = _parse_values(kf_seg)
    gm_pct = _parse_pct(gm_seg)
    kf_pct = _parse_pct(kf_seg)

    # 上年值优先级：上年同期段 > 段内/差额反推 > 百分比反推
    for d, p, pv, ps in ((gm, gm_pct, prev_gm, prev_sign_gm),
                         (kf, kf_pct, prev_kf, prev_sign_kf)):
        if pv is not None:
            d["prev"] = pv
            d["sign_prev"] = ps
            d["mode"] = (d["mode"] or "none") + "+prevsec"
        elif d["prev"] is None and d["cur_lo"] is not None and p and p["lo"]:
            sgn = 1.0 if p["word"] in ("增长", "增加") else -1.0
            if d["sign_cur"] == "亏损":
                sgn = -sgn
            den = 1.0 + sgn * p["lo"] / 100.0
            if abs(den) > 1e-6:
                d["prev"] = d["cur_lo"] / den
                d["sign_prev"] = "亏损" if d["prev"] < 0 else "盈利"
                d["mode"] = (d["mode"] or "none") + "+pctback"

    res["gm"], res["kf"] = gm, kf
    res["gm_pct"], res["kf_pct"] = gm_pct, kf_pct
    res["gm_nature"], res["gm_nature_cn"] = _nature(gm)
    res["kf_nature"], res["kf_nature_cn"] = _nature(kf)
    res["prev_sec_found"] = pm is not None

    m = _REASON_RE.search(t2)
    res["reason"] = m.group(1) if m else ""
    body = res["reason"] if res["reason"] else t2

    res["sur_neg_words"] = [w for w in SURPRISE_NEG_WORDS if w in body or w in t2]
    res["sur_pos_words"] = [w for w in SURPRISE_POS_WORDS if w in body]
    res["sur_neg_shock"] = [w for w in SURPRISE_NEG_SHOCK if w in body]
    res["one_off_words"] = [w for w in ONE_OFF_WORDS if w in body]

    hits = []
    for label, pat in TAIL_PATTERNS:
        mm = re.search(pat, body)
        if mm:
            hits.append((label, mm.group(0)))
    res["tail_hits"] = hits
    res["tail_excluded"] = [p for p in TAIL_EXCLUDE if re.search(p, body)]
    return res
