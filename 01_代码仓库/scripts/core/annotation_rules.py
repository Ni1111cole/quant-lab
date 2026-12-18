"""
五因子标注规则（严格照抄两份规则文件，v1.1）
- direction / strength : D4_情绪标注规则.md 第3-5节
- Surprise / Purity / Tail : 三因子标注规则.md 第2-4节（= D4 主SOP 第10节）

输入是 akshare stock_yjyg_em 的结构化字段（预告类型/业绩变动幅度/业绩变动原因/预测数值/上年同期值）。
无分析师一致预期 -> Surprise 只能是文本 proxy（SUE_DATA_GAP=YES），规则明确禁止反推后验价格。
"""
import re
import numpy as np

# ---------- 关键词表（逐字来自规则文件） ----------
SURprise_POS_PAT = [
    "需求旺盛", "订单充足", "订单较大增加", "需求大幅增加", "中标及在手订单取得较大增加",
    "快速放量", "大单品营收突破", "新产品获批", "新产品量产", "新业务成为业绩增长点",
    "新机组投产", "正常商运", "发电量大幅增加",
    "债务豁免", "坏账准备转回", "净资产由负转正", "主要原材料价格下降致扭亏",
    "基建快速复苏带动需求量增加",
]
SURprise_NEG_EXPLICIT = [
    "不及预期", "未达预计目标", "结算回款未达预计", "不达预期", "远不及", "不理想",
    "营业收入不理想", "未能如期确认收入",
]
SURprise_NEG_SHOCK = [
    "政策变化", "新规", "诉讼和解", "和解赔偿", "商誉减值", "大额减值", "突发大额减值",
    "订单延期交付", "验收延期", "产能扩张速度超过需求",
]
FORWARD_TALK = ["有望改善", "为未来奠定基础", "积极应对挑战", "稳步增长", "产品结构升级", "降本增效"]

PURITY_ONEOFF = [
    "资产处置", "征迁补偿", "政府补助", "债务豁免", "坏账转回", "坏账准备转回",
    "公允价值变动", "股权处置", "合并范围变化", "大额减值", "商誉减值", "信用减值",
    "诉讼赔偿", "股份支付", "预计负债",
]
TAIL_IMPAIR = ["大额减值", "商誉减值", "信用减值计提", "减值准备", "计提减值"]
TAIL_LEGAL = ["诉讼", "仲裁", "纠纷", "赔偿", "保函索付", "预计负债", "合同诉讼和解"]
TAIL_GOING = ["退市风险", "*ST", "终止上市", "净资产为负", "无法表示意见", "否定意见",
              "保留意见", "资不抵债", "银行融资受限", "持续经营重大不确定性"]
TAIL_EXCLUDE = ["未经审计", "以年报为准", "注意投资风险", "减值损失较上年减少",
                "存货跌价损失减少", "预期信用损失减少", "上年计提", "上年商誉减值"]

POS_TYPES = {"预增", "略增", "扭亏", "减亏", "续盈"}
NEG_TYPES = {"预减", "略减", "首亏", "增亏", "续亏"}
REVERSAL_POS = {"扭亏"}
REVERSAL_NEG = {"首亏"}


def _has(text, pats):
    return [p for p in pats if p in text]


def _num(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except Exception:
        return None


def _pct_band(delta):
    """D4 §4.1 基准档：返回 strong/medium/weak，delta 为 abs 同比百分比。"""
    if delta is None:
        return "weak"
    a = abs(delta)
    if a >= 50:
        return "strong"
    if a >= 20:
        return "medium"
    return "weak"


def label_announcement(fore_type, delta_pct, reason, profit_value=None, prior_value=None):
    """
    对单条（归母或扣非）公告行打 direction/strength/Surprise/Purity/Tail。
    delta_pct: 业绩变动幅度（百分数，可为负）；reason: 业绩变动原因原文。
    返回 dict，含 rule_trace 便于逐行追溯。
    """
    fore_type = str(fore_type).strip() if fore_type is not None else ""
    reason = str(reason) if reason is not None and not (isinstance(reason, float) and np.isnan(reason)) else ""
    d = _num(delta_pct)
    trace = {"预告类型": fore_type, "幅度": d, "命中关键词": {}}

    # ---------- direction (D4 §3) ----------
    # akshare 类型已编码盈亏性质与方向；归母/扣非背离时以扣非为准由外层聚合处理（此处单行）
    if fore_type in POS_TYPES:
        direction = "positive"
    elif fore_type in NEG_TYPES:
        direction = "negative"
    else:
        direction = "neutral" if d is None or abs(d) < 15 else ("positive" if d > 0 else "negative")

    # ---------- strength (D4 §4) ----------
    st = _pct_band(d)
    # A1 一次性主导 -> 降一档（最多一档）
    oneoff_hit = _has(reason, PURITY_ONEOFF)
    if oneoff_hit:
        st = {"strong": "medium", "medium": "weak", "weak": "weak"}[st]
        trace["命中关键词"]["A1_一次性"] = oneoff_hit
    # A2 减亏未扭亏 -> 封顶 medium
    if fore_type == "减亏":
        if st == "strong":
            st = "medium"
        trace["A2_减亏封顶"] = True
    # A3 neutral -> weak
    if direction == "neutral":
        st = "weak"
    # A6 负向且含退市风险 -> 升一档
    going_hit = _has(reason, TAIL_GOING)
    if direction == "negative" and going_hit:
        st = {"weak": "medium", "medium": "strong", "strong": "strong"}[st]
        trace["命中关键词"]["A6_退市"] = going_hit
    # A5 低基数极端百分比：只定方向不升级（本函数已按档位封顶 strong，不再额外升级）

    # ---------- Purity (§3) ----------
    if oneoff_hit:
        purity = -1
        trace["命中关键词"]["purity_一次性"] = oneoff_hit
    else:
        purity = 0  # 信息不足一律 0（规则：占比无法从文本算出 -> 0，不估算）

    # ---------- Tail (§4) ----------
    tail_hit = _has(reason, TAIL_IMPAIR) + _has(reason, TAIL_LEGAL) + _has(reason, TAIL_GOING)
    excl_hit = _has(reason, TAIL_EXCLUDE)
    tail = 1 if tail_hit and not excl_hit else 0
    trace["命中关键词"]["tail"] = tail_hit
    trace["命中关键词"]["tail_exclude"] = excl_hit

    # ---------- Surprise (§2，按 §2.6 判定顺序) ----------
    neg_exp = _has(reason, SURprise_NEG_EXPLICIT)
    neg_shock = _has(reason, SURprise_NEG_SHOCK)
    if neg_exp or neg_shock:
        surprise = -1
        trace["命中关键词"]["surprise_neg"] = neg_exp + neg_shock
    elif purity == -1 and any(k in reason for k in ["资产处置", "债务豁免", "坏账转回", "坏账准备转回", "净资产由负转正"]):
        # §2.1 外生正向清单 + 一次性主导：归母/扣非背离特例交由外层判断，此处按文本给 +1
        surprise = 1
        trace["命中关键词"]["surprise_pos_外生"] = True
    else:
        pos_hit = _has(reason, SURprise_POS_PAT)
        forward_only = _has(reason, FORWARD_TALK)
        if pos_hit and not forward_only:
            surprise = 1
            trace["命中关键词"]["surprise_pos"] = pos_hit
        else:
            surprise = 0

    return {
        "direction": direction, "strength": st,
        "Surprise_Score": surprise, "Purity_Score": purity, "Tail_Risk_Flag": tail,
        "rule_trace": trace,
    }


# ---------- 五因子 -> 数值（固定映射，与用户既有 backtest_result 口径一致） ----------
DIR_NUM = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
STR_NUM = {"strong": 1.0, "medium": 0.6, "weak": 0.3}


def factor_vector(row):
    """五因子数值向量（方向×强度 + 三因子），顺序固定。"""
    core = DIR_NUM[row["direction"]] * STR_NUM[row["strength"]]
    return np.array([core, row["Surprise_Score"], row["Purity_Score"], -row["Tail_Risk_Flag"]], dtype=float)


FACTOR_NAMES = ["dir_x_str", "Surprise_Score", "Purity_Score", "neg_Tail_Risk"]
