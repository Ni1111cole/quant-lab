#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交易成本模型（A股现货，F8 口径）——独立、可复用、可审计模块。

职责边界：只对「单笔费用计算 / 组合日换手 / 成本归因汇总」负责。
不生成交易信号、不判定因子有效性、不给仓位建议。

口径来源：quant-research-dispatch-hub/references/formulas.md F8（钉死）：
  佣金      max(成交额 × 0.00025, 5.00 元)   双边
  印花税    成交额 × 0.0005                  仅卖出
  过户费    成交额 × 0.00001                 表格写「沪深双边」
  滑点      成交额 × 0.001                   双边（买 ×1.001 / 卖 ×0.999）

【已知口径内部矛盾 · 必须显式暴露，禁止静默选边】
  F8 表格写「过户费双边」，但同文档数字示例买入侧漏算过户费：
    买入 100 万 → 示例 250+1000 = 1250 元（未含过户费 10 元）
    卖出 100 万 → 示例 250+500+10+1000 = 1760 元（含过户费）
    往返        → 示例 3010 元 ≈ 3.01‰
  若严格按表格「双边」执行，买入应为 1260 元、往返 3020 元 ≈ 3.02‰。
  本模块提供两种口径：
    - F8_EXAMPLE（默认）：买入侧不计过户费，复现 F8 数字示例与立项验收锚点 3.01‰
    - F8_STRICT         ：严格双边过户费，往返 3.02‰
  默认选 F8_EXAMPLE 的理由：F8 数字示例 + reports/cost_model/建模提示词
  双重钉死 3.01‰ 为验收锚点；但表格口径优先的解读亦成立，故两套都算、差额显式披露。
  最终采用哪套由用户裁决，裁决前所有结论须同时标注两套数字。

仅依赖 pandas / numpy（可选，纯函数部分不依赖第三方库）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

try:
    import numpy as np
    import pandas as pd
except ImportError:  # 纯费率函数不依赖第三方
    np = None
    pd = None


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CostConfig:
    """F8 费率配置。字段即口径，改动必须写进口径声明。"""
    commission_rate: float = 0.00025     # 万分之2.5
    commission_min: float = 5.0          # 元/笔
    stamp_tax_rate: float = 0.0005       # 卖出千分之0.5
    transfer_fee_rate: float = 0.00001   # 过户费万分之0.1
    slippage_rate: float = 0.001         # 滑点 0.1% 双边
    transfer_fee_mode: str = "F8_EXAMPLE"  # F8_EXAMPLE | F8_STRICT

    def __post_init__(self):
        if self.transfer_fee_mode not in ("F8_EXAMPLE", "F8_STRICT"):
            raise ValueError("transfer_fee_mode 只能是 F8_EXAMPLE 或 F8_STRICT")
        for k in ("commission_rate", "commission_min", "stamp_tax_rate",
                  "transfer_fee_rate", "slippage_rate"):
            if getattr(self, k) < 0:
                raise ValueError("%s 不得为负" % k)


DEFAULT = CostConfig()
STRICT = CostConfig(transfer_fee_mode="F8_STRICT")


# --------------------------------------------------------------------------- #
# 1) 单笔费率函数
# --------------------------------------------------------------------------- #
def commission_rate(notional: float, side: str, cfg: CostConfig = DEFAULT) -> float:
    """F8 单笔有效费率（比率，含最低 5 元佣金按名义金额分摊）。

    输入: notional 成交名义金额(正数,按未滑点成交价×数量); side ∈ {buy, sell}
    输出: 比率 = 佣金率 + 过户费率(按口径) + 滑点率 + [卖出]印花税率
    局限: 不含冲击成本、借券费、涨跌停无法成交；最低佣金对小单摊薄显著。
    """
    if notional is None or notional <= 0:
        return 0.0
    if np is not None and not np.isfinite(notional):
        return 0.0
    comm = max(notional * cfg.commission_rate, cfg.commission_min) / notional
    rate = comm + cfg.slippage_rate
    # 过户费：F8_STRICT 双边；F8_EXAMPLE 仅卖出（买入侧漏算，复现示例锚点）
    if side == "sell" or cfg.transfer_fee_mode == "F8_STRICT":
        rate += cfg.transfer_fee_rate
    if side == "sell":
        rate += cfg.stamp_tax_rate
    return float(rate)


def apply_cost_to_trade(notional: float, side: str, cfg: CostConfig = DEFAULT,
                        price: Optional[float] = None, shares: Optional[float] = None) -> Dict[str, float]:
    """对单笔成交应用 F8 成本，返回逐项明细（可逐笔审计）。

    输入: notional 名义金额; side buy/sell; cfg; price/shares 可选(用于算执行价与绝对滑点额)
    输出: dict{fee_commission, fee_stamp_tax, fee_transfer, cost_slippage,
               total_cost, total_rate, exec_price, notional}
    公式: 佣金=max(notional×rate, 5); 印花税=卖出 notional×0.0005;
          过户费=按口径 notional×0.00001; 滑点=notional×0.001;
          执行价 买=price×(1+0.001) / 卖=price×(1-0.001)
    局限: 未建模涨跌停/停牌导致的未成交、冲击成本的非线性、融券费率。
    """
    if notional is None or notional <= 0:
        return {k: 0.0 for k in ("fee_commission", "fee_stamp_tax", "fee_transfer",
                                 "cost_slippage", "total_cost", "total_rate",
                                 "exec_price", "notional")}
    if side not in ("buy", "sell"):
        raise ValueError("side 只能 buy/sell")

    fee_comm = max(notional * cfg.commission_rate, cfg.commission_min)
    fee_stamp = notional * cfg.stamp_tax_rate if side == "sell" else 0.0
    fee_transfer = (notional * cfg.transfer_fee_rate
                    if (side == "sell" or cfg.transfer_fee_mode == "F8_STRICT") else 0.0)
    slip = notional * cfg.slippage_rate
    total = fee_comm + fee_stamp + fee_transfer + slip

    exec_price = None
    if price is not None:
        exec_price = price * (1 + cfg.slippage_rate) if side == "buy" else price * (1 - cfg.slippage_rate)

    return {
        "notional": float(notional),
        "side": side,  # type: ignore[dict-item]
        "fee_commission": float(fee_comm),
        "fee_stamp_tax": float(fee_stamp),
        "fee_transfer": float(fee_transfer),
        "cost_slippage": float(slip),
        "total_cost": float(total),
        "total_rate": float(total / notional),
        "exec_price": float(exec_price) if exec_price is not None else None,  # type: ignore[arg-type]
    }


# --------------------------------------------------------------------------- #
# 2) 组合日换手（F11）
# --------------------------------------------------------------------------- #
def daily_turnover(w_t, w_t_prev, r_i_t, r_p_t):
    """F11 组合日换手率 = 0.5 × Σ_i |w_i,t − w_i,t-1 × (1+r_i,t)/(1+r_p,t)|

    输入:
      w_t      : 本期目标权重 Series/ndarray（换手后）
      w_t_prev : 上期权重 Series/ndarray（换手前）
      r_i_t    : 个股 t 日收益 Series/ndarray（用于权重漂移）
      r_p_t    : 组合 t 日收益(float)
    输出: float 换手率(0~1)，0 表示完全不换仓，1 表示全额换仓。
    局限: 漂移项用个股收益近似，与份额制会计存在微小差异；不含现金端。
    """
    if pd is not None and isinstance(w_t, pd.Series):
        idx = w_t.index
        wp = w_t_prev.reindex(idx).fillna(0.0) if isinstance(w_t_prev, pd.Series) else w_t_prev
        ri = r_i_t.reindex(idx).fillna(0.0) if hasattr(r_i_t, "reindex") else r_i_t
        drift = wp * (1.0 + ri) / (1.0 + r_p_t) if (1.0 + r_p_t) != 0 else wp
        return float(0.5 * (w_t - drift).abs().sum())
    w = np.asarray(w_t, dtype=float)
    wp = np.asarray(w_t_prev, dtype=float)
    ri = np.asarray(r_i_t, dtype=float)
    drift = wp * (1.0 + ri) / (1.0 + r_p_t) if (1.0 + r_p_t) != 0 else wp
    return float(0.5 * np.nansum(np.abs(w - drift)))


# --------------------------------------------------------------------------- #
# 3) 成本归因汇总
# --------------------------------------------------------------------------- #
def cost_attribution(trade_log: "pd.DataFrame") -> Dict[str, float]:
    """按费用类别汇总逐笔流水，并计算 cost_drag 所需总成本。

    输入: trade_log DataFrame，需含列
          notional, side, fee_commission, fee_stamp_tax, fee_transfer,
          cost_slippage, total_cost；可选 date。
    输出: dict 各类费用合计、笔数、买卖名义、总成本、加权平均总费率、买入/卖出分组成本
    局限: 仅统计录入流水的成交；未成交委托、停牌跳过不入账（应由回测引擎另行告警）。
    """
    if pd is None:
        raise RuntimeError("cost_attribution 需要 pandas")
    need = {"notional", "side", "fee_commission", "fee_stamp_tax",
            "fee_transfer", "cost_slippage", "total_cost"}
    miss = need - set(trade_log.columns)
    if miss:
        raise ValueError("trade_log 缺列: %s" % sorted(miss))
    if trade_log.empty:
        return {k: 0.0 for k in ("n_trades", "notional_buy", "notional_sell",
                                 "fee_commission", "fee_stamp_tax", "fee_transfer",
                                 "cost_slippage", "total_cost", "avg_rate")}
    buy = trade_log[trade_log.side == "buy"]
    sell = trade_log[trade_log.side == "sell"]
    tot_notional = float(trade_log.notional.sum())
    total_cost = float(trade_log.total_cost.sum())
    return {
        "n_trades": int(len(trade_log)),
        "n_buy": int(len(buy)),
        "n_sell": int(len(sell)),
        "notional_buy": float(buy.notional.sum()),
        "notional_sell": float(sell.notional.sum()),
        "fee_commission": float(trade_log.fee_commission.sum()),
        "fee_stamp_tax": float(trade_log.fee_stamp_tax.sum()),
        "fee_transfer": float(trade_log.fee_transfer.sum()),
        "cost_slippage": float(trade_log.cost_slippage.sum()),
        "total_cost": total_cost,
        "avg_rate": total_cost / tot_notional if tot_notional > 0 else 0.0,
        "cost_buy": float(buy.total_cost.sum()),
        "cost_sell": float(sell.total_cost.sum()),
    }


# --------------------------------------------------------------------------- #
# 4) 敏感性：费率缩放
# --------------------------------------------------------------------------- #
def scaled_config(cfg: CostConfig, comm_mult: float = 1.0, slip_mult: float = 1.0) -> CostConfig:
    """在基准 cfg 上缩放佣金率与滑点率，用于敏感性表（不改最低收费）。"""
    return CostConfig(
        commission_rate=cfg.commission_rate * comm_mult,
        commission_min=cfg.commission_min,
        stamp_tax_rate=cfg.stamp_tax_rate,
        transfer_fee_rate=cfg.transfer_fee_rate,
        slippage_rate=cfg.slippage_rate * slip_mult,
        transfer_fee_mode=cfg.transfer_fee_mode,
    )


# --------------------------------------------------------------------------- #
# 5) F8 数字锚点自检
# --------------------------------------------------------------------------- #
def self_check(verbose: bool = True) -> Dict[str, Dict[str, float]]:
    """复现 F8 数字示例，并显式暴露「过户费双边 vs 买入示例漏算」矛盾。

    返回两套口径的买入/卖出/往返成本与费率，供报告并列披露。
    """
    out: Dict[str, Dict[str, float]] = {}
    for name, cfg in (("F8_EXAMPLE", DEFAULT), ("F8_STRICT", STRICT)):
        b = apply_cost_to_trade(1_000_000.0, "buy", cfg)
        s = apply_cost_to_trade(1_000_000.0, "sell", cfg)
        rt = b["total_cost"] + s["total_cost"]
        out[name] = {
            "buy_cost": b["total_cost"], "buy_rate": b["total_rate"],
            "sell_cost": s["total_cost"], "sell_rate": s["total_rate"],
            "roundtrip_cost": rt, "roundtrip_rate": rt / 1_000_000.0,
        }
    # 断言：F8_EXAMPLE 必须复现钉死的 1250 / 1760 / 3010 锚点
    ex = out["F8_EXAMPLE"]
    assert abs(ex["buy_cost"] - 1250.0) < 1e-6, "F8 买入锚点 1250 不符: %r" % ex["buy_cost"]
    assert abs(ex["sell_cost"] - 1760.0) < 1e-6, "F8 卖出锚点 1760 不符: %r" % ex["sell_cost"]
    assert abs(ex["roundtrip_cost"] - 3010.0) < 1e-6, "F8 往返锚点 3010 不符: %r" % ex["roundtrip_cost"]
    # 断言：F8_STRICT 应为 1260 / 1760 / 3020
    st = out["F8_STRICT"]
    assert abs(st["buy_cost"] - 1260.0) < 1e-6, "严格双边买入应为 1260: %r" % st["buy_cost"]
    assert abs(st["roundtrip_cost"] - 3020.0) < 1e-6, "严格双边往返应为 3020: %r" % st["roundtrip_cost"]

    if verbose:
        print("[cost_model] F8 锚点自检通过。两套口径对照（名义本金 100 万元）：")
        for name, d in out.items():
            print("  %-11s 买入 %8.2f (%.4f‰) | 卖出 %8.2f (%.4f‰) | 往返 %8.2f (%.4f‰)" %
                  (name, d["buy_cost"], d["buy_rate"] * 1000,
                   d["sell_cost"], d["sell_rate"] * 1000,
                   d["roundtrip_cost"], d["roundtrip_rate"] * 1000))
        print("  【口径矛盾】F8 表格写过户费双边，数字示例买入侧漏算 10 元；"
              "默认 F8_EXAMPLE 复现 3.01‰ 锚点，F8_STRICT 为 3.02‰。需用户裁决。")
    return out


if __name__ == "__main__":
    self_check(verbose=True)
