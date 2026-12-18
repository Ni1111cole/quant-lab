# -*- coding: utf-8 -*-
"""指标计算层：F12 炸板率 / F13 盯盘方向分 / F14 市场温度 / F4 晋级率 / 梯队统计 / 口径漂移。

口径来源（钉死，代码不得变更定义）：
- F1 涨跌幅/涨停阈值、F3 连板数、F4 晋级率：
  quant-research-dispatch-hub/references/formulas.md
- F12 炸板率、F13 盯盘方向分、F14 市场温度：
  同上（已增补）+ a-share-monitor-scheduler/references/formulas-monitor.md

P0 硬化规则：
- 规则1：连板数以 K 线逐只复核为准（monitor.kline_verify），池字段仅作交叉验证。
- 规则2：炸板 = 盘中触及涨停价且收盘未封住；炸板率 = 炸板家数/(涨停+炸板)。
- 规则3：方向分公式输出前必须通过示例自检（verify_examples），不一致禁止输出。
- 规则4：晋级率分母锁定为 T-1 收盘静态连板名单，禁止用 T 日连板数重算。
"""
from typing import Optional

from . import config as C


# ---------------- F12 炸板率 ----------------
def f12_zb_rate(zt_count: Optional[int], zb_count: Optional[int]) -> Optional[float]:
    """炸板率 = 炸板家数 / (涨停家数 + 炸板家数)。

    数字示例：涨停 60 家、炸板 20 家 → 20/80 = 0.2500（25.00%）。
    任一分母缺失/为 0 → None（调用方按 DATA_GAP 处理，禁止填 0）。
    """
    if zt_count is None or zb_count is None:
        return None
    denom = zt_count + zb_count
    if denom <= 0:
        return None
    return zb_count / denom


# ---------------- F13 盯盘方向分 ----------------
def f13_direction(L: float, P: float, H: float, Z: float) -> float:
    """D = 100 × (0.40×L + 0.30×P + 0.20×H − 0.10×Z)

    L = min(涨停家数/80, 1)        涨停广度
    P = 总晋级率（T-1 静态名单 → 当日仍涨停家数/名单家数，F4 口径，分母锁定）
    H = min(最高连板天数/7, 1)     梯队高度
    Z = 炸板率（F12）
    数字示例：涨停 64 → L=0.8000；T-1 名单 50 只、当日仍涨停 25 只 → P=0.5000；
              最高连板 5 → H=0.714286；炸板率 0.2500
              → D = 100×(0.32 + 0.15 + 0.1428572 − 0.025) = 58.7857
    """
    L = min(max(L, 0.0), 1.0)
    P = min(max(P, 0.0), 1.0)
    H = min(max(H, 0.0), 1.0)
    Z = min(max(Z, 0.0), 1.0)
    return 100.0 * (C.DIR_W_LU * L + C.DIR_W_PROMO * P + C.DIR_W_HEIGHT * H - C.DIR_W_ZB * Z)


# ---------------- F14 市场温度 ----------------
def f14_temperature(B: float, L: float, Z: float) -> float:
    """Temp = 100 × (0.50×B + 0.30×L + 0.20×(1−Z))

    B = 上涨家数/(上涨+下跌家数)   市场宽度（平盘不计入分母）
    L = min(涨停家数/80, 1)        涨停广度
    Z = 炸板率（F12）
    数字示例：上涨 2800、下跌 1800 → B=0.608696；涨停 64 → L=0.8000；炸板率 0.2500
              → Temp = 100×(0.3043478 + 0.24 + 0.15) = 69.4348
    """
    B = min(max(B, 0.0), 1.0)
    L = min(max(L, 0.0), 1.0)
    Z = min(max(Z, 0.0), 1.0)
    return 100.0 * (C.TMP_W_BREADTH * B + C.TMP_W_LU * L + C.TMP_W_NOTZB * (1.0 - Z))


def verify_examples() -> list:
    """P0 规则 3：公式示例自检。返回 [(名称, 是否通过, 明细)]。

    任一示例不一致 → 该公式禁止在报告中输出（调用方必须阻断）。
    """
    results = []
    # F12
    got = f12_zb_rate(60, 20)
    results.append(("F12 炸板率", abs(got - 0.25) < 1e-9,
                    f"涨停60/炸板20 → {got:.4f}（期望 0.2500）"))
    # F13
    e = C.DIR_EXAMPLE
    L = min(e["lu_count"] / C.DIR_LU_FULL, 1.0)
    P = e["still_zt"] / e["prev_list"]
    H = min(e["max_height"] / C.DIR_HEIGHT_FULL, 1.0)
    Z = e["zb_rate"]
    got = f13_direction(L, P, H, Z)
    results.append(("F13 盯盘方向分", abs(got - C.DIR_EXAMPLE_EXPECTED) < 1e-4,
                    f"L={L:.4f}, P={P:.4f}, H={H:.6f}, Z={Z:.4f} → D={got:.4f}（期望 {C.DIR_EXAMPLE_EXPECTED}）"))
    # F14
    e = C.TMP_EXAMPLE
    B = e["up"] / (e["up"] + e["down"])
    L = min(e["lu_count"] / C.DIR_LU_FULL, 1.0)
    got = f14_temperature(B, L, e["zb_rate"])
    results.append(("F14 市场温度", abs(got - C.TMP_EXAMPLE_EXPECTED) < 1e-4,
                    f"B={B:.6f}, L={L:.4f}, Z={e['zb_rate']:.4f} → Temp={got:.4f}（期望 {C.TMP_EXAMPLE_EXPECTED}）"))
    return results


# ---------------- 梯队统计 ----------------
def ladder_stats(streaks: dict) -> dict:
    """streaks: {code: 连板数(int)}（已 K 线复核或显式标注口径）。

    返回 {max_height, count_ge2, by_level: {n: [codes]}, total}。
    """
    by_level: dict = {}
    for code, s in streaks.items():
        if s >= 1:
            by_level.setdefault(s, []).append(code)
    return {
        "max_height": max(streaks.values()) if streaks else 0,
        "total": sum(1 for s in streaks.values() if s >= 1),
        "count_ge2": sum(1 for s in streaks.values() if s >= 2),
        "by_level": {k: sorted(v) for k, v in sorted(by_level.items())},
    }


# ---------------- F4 晋级率（分母锁定 T-1 静态名单，P0 规则 4） ----------------
def promotion_rates(prev_static: dict, today_streaks: dict) -> dict:
    """prev_static: {code: T-1 连板数}（T-1 收盘静态名单，K 线复核口径，含 streak>=1）。
    today_streaks: {code: T 连板数}（K 线复核口径）。

    返回 {
      total: {denom, numer, rate|None},           # 总晋级率（名单 → 当日仍涨停）
      by_level: {n: {denom, numer, rate|None}},   # 晋级率(n→n+1)
      insufficient: [n, ...],                     # 分母 < 20 的层级（样本不足，禁给百分比）
    }

    数字示例（total）：T-1 名单 50 只、T 日仍涨停 25 只 → 0.5000。
    数字示例（by_level）：T-1 连板数=2 的股票 35 只，其中 T 连板数>=3 的 12 只
                          → 12/35 = 0.3429；若分母 12 只 < 20 → insufficient=[2]，不给百分比。
    """
    total_denom = len(prev_static)
    total_numer = sum(1 for c in prev_static if today_streaks.get(c, 0) >= 1)
    total = {"denom": total_denom, "numer": total_numer,
             "rate": (total_numer / total_denom) if total_denom > 0 else None}

    levels = sorted({s for s in prev_static.values() if s >= 1})
    by_level, insufficient = {}, []
    for n in levels:
        denom_codes = [c for c, s in prev_static.items() if s == n]
        numer = sum(1 for c in denom_codes if today_streaks.get(c, 0) >= n + 1)
        if len(denom_codes) < C.PROMO_MIN_DENOM:
            by_level[n] = {"denom": len(denom_codes), "numer": numer, "rate": None}
            insufficient.append(n)
        else:
            by_level[n] = {"denom": len(denom_codes), "numer": numer,
                           "rate": numer / len(denom_codes)}
    return {"total": total, "by_level": by_level, "insufficient": insufficient}


# ---------------- 口径漂移检测（模型执行精度告警） ----------------
class DriftMachine:
    """同一指标连续两个交易日口径漂移 → 触发「模型执行精度告警」并标记【可信度降级】。

    漂移定义（口径钉死）：
    - 「连板数口径」：单只股票 |K线复核连板数 − 池连板数字段| 的最大偏差 ≥ DRIFT_THRESHOLD(2) 天。
      辅助信号：偏差股票数（|diff|≥1 的只数）一并记录。
    - 「涨停家数口径」：|涨停池家数 − legu 涨停家数| ≥ DRIFT_THRESHOLD(2) 只。

    状态机：consec_drift ≥ 2 → degraded=True 且触发告警；
            degraded 后连续 DRIFT_RECOVER(2) 日无漂移 → 解除降级。
    """

    def __init__(self, state: Optional[dict] = None):
        self.state = state or {}

    def _slot(self, indicator: str) -> dict:
        return self.state.setdefault(indicator, {
            "consec_drift": 0, "clean_consec": 0, "degraded": False,
            "last_date": None, "history": [],
        })

    def update(self, date: str, indicator: str, drifted: bool, detail: str = "") -> dict:
        slot = self._slot(indicator)
        slot["history"].append({"date": date, "drifted": bool(drifted), "detail": detail})
        slot["history"] = slot["history"][-60:]  # 只保留近 60 条
        alert = False
        if drifted:
            slot["consec_drift"] += 1
            slot["clean_consec"] = 0
            if slot["consec_drift"] >= C.DRIFT_CONSEC and not slot["degraded"]:
                slot["degraded"] = True
                alert = True
        else:
            slot["consec_drift"] = 0
            if slot["degraded"]:
                slot["clean_consec"] += 1
                if slot["clean_consec"] >= C.DRIFT_RECOVER:
                    slot["degraded"] = False
                    slot["clean_consec"] = 0
        slot["last_date"] = date
        return {"indicator": indicator, "drifted": bool(drifted), "alert": alert,
                "degraded": slot["degraded"], "consec_drift": slot["consec_drift"],
                "detail": detail}

    def degraded_indicators(self) -> list:
        return [k for k, v in self.state.items() if v.get("degraded")]
