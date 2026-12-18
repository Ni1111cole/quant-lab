#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""full_backtest_charts.py — 从 full_backtest/param_matrix 的 CSV 生成图表。

只画图，不改数据、不改口径。颜色遵循中国习惯：正收益红、负收益绿。
每张图把关键口径注记写进图内（样本/成本/年化/状态），不依赖读者回查报告。

输出: reports/full_backtest/charts/
  01_净值曲线_基线与约束.png
  02_绩效对比_L1与L2.png
  03_成本归因.png
  04_分年绩效.png
  05_参数矩阵热力图.png
  06_单桶依赖诊断.png
"""
from __future__ import annotations
from pathlib import Path

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

BASE = str(Path(__file__).resolve().parents[2])
FB = os.path.join(BASE, "reports", "full_backtest")
PM = os.path.join(BASE, "reports", "param_matrix")
OUT = os.path.join(FB, "charts")
os.makedirs(OUT, exist_ok=True)

# 中文字体 + 负号显示
plt.rcParams["font.family"] = "PingFang SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.dpi"] = 130
plt.rcParams["font.size"] = 9

UP = "#C62828"      # 红 = 正/涨（中国习惯）
DOWN = "#2E7D32"    # 绿 = 负/跌
L1C = "#1565C0"     # 蓝 = 基线层
L2C = "#EF6C00"     # 橙 = 约束层
GRID = "#E0E0E0"

perf = pd.read_csv(os.path.join(FB, "performance.csv"))
by = pd.read_csv(os.path.join(FB, "performance_by_year.csv"))
attr = pd.read_csv(os.path.join(FB, "cost_attribution.csv"))
nav1 = pd.read_csv(os.path.join(FB, "nav_baseline.csv"), index_col=0, parse_dates=True)
nav2 = pd.read_csv(os.path.join(FB, "nav_constrained.csv"), index_col=0, parse_dates=True)

FACTORS = ["direction", "strength", "Surprise_Score", "Purity_Score",
           "Tail_Risk_Flag", "mom20", "rev5", "vol20"]


def footnote(fig, text):
    fig.text(0.01, 0.012, text, fontsize=7.5, color="#555555", va="bottom")


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[chart]", name)


# --------------------------------------------------------------------------- #
# 01 净值曲线（L1/L2 各一面板，8 因子）
# --------------------------------------------------------------------------- #
def chart_nav():
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.2), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 8))
    for ax, nav, title in zip(axes, [nav1, nav2],
                              ["L1 基线层：多空各半等权 gross=1（无风控）",
                               "L2 约束层：前10 / 单票20% / 事前波动15%"]):
        for f, c in zip(FACTORS, colors):
            if f in nav.columns:
                ax.plot(nav.index, nav[f], label=f, color=c, lw=1.5)
        ax.axhline(1.0, color="#999999", lw=0.8, ls="--")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("净值（起点=1，含成本）")
        ax.grid(color=GRID, lw=0.6, alpha=0.7)
    axes[1].legend(ncol=4, loc="upper left", fontsize=8)
    axes[1].set_xlabel("入场桶日期（OOS 2024–2025，共41桶）")
    axes[0].tick_params(labelbottom=False)
    fig.suptitle("含成本完整回测 · 逐桶净值曲线", fontsize=13, fontweight="bold")
    footnote(fig, "口径：F8_EXAMPLE成本（佣金+印花税+过户费+滑点）｜训练2023定方向｜传统因子T-1｜"
                  "年化因子≈31.33｜净值按桶累乘非日频｜全部【待验证】实盘REJECT")
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    save(fig, "01_净值曲线_基线与约束.png")


# --------------------------------------------------------------------------- #
# 02 绩效对比柱状（L1/L2 净Sharpe + 成本拖累）
# --------------------------------------------------------------------------- #
def chart_perf():
    l1 = perf[perf.layer == "L1_baseline"].set_index("factor").loc[FACTORS]
    l2 = perf[perf.layer == "L2_constrained"].set_index("factor").loc[FACTORS]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    x = np.arange(len(FACTORS))
    w = 0.36
    ax = axes[0]
    b1 = ax.bar(x - w/2, l1.net_sharpe, w, label="L1 基线", color=L1C)
    b2 = ax.bar(x + w/2, l2.net_sharpe, w, label="L2 约束", color=L2C)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x()+b.get_width()/2, v + (0.03 if v >= 0 else -0.06),
                    f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(FACTORS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("净 Sharpe")
    ax.set_title("净 Sharpe：基线 vs 约束", fontsize=11, fontweight="bold")
    ax.legend(); ax.grid(axis="y", color=GRID, lw=0.6)

    ax = axes[1]
    drag = l1.cost_drag_ann.values
    bars = ax.bar(x, drag, color=UP, alpha=0.85)
    off = max(drag) * 0.025  # 相对偏移，避免标注飞出坐标系
    for b, v in zip(bars, drag):
        ax.text(b.get_x()+b.get_width()/2, v+off, f"{v*100:.2f}pp",
                ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(FACTORS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("成本拖累（年化百分点）")
    ax.set_title("成本吃掉的年化收益", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(0, max(drag)*1.2)

    fig.suptitle("含成本完整回测 · 绩效对比（全部【待验证】）", fontsize=13, fontweight="bold")
    footnote(fig, "口径：净Sharpe=桶收益年化/波动，年化因子≈31.33｜成本拖累=毛年化−净年化｜"
                  "OOS仅2段｜红=成本侵蚀，非正收益色标")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    save(fig, "02_绩效对比_L1与L2.png")


# --------------------------------------------------------------------------- #
# 03 成本归因（堆叠 + 占比）
# --------------------------------------------------------------------------- #
def chart_cost():
    a = attr[attr.layer == "L1_baseline"].set_index("factor").loc[FACTORS]
    parts = ["fee_commission", "fee_stamp_tax", "fee_transfer", "cost_slippage"]
    labels = ["佣金", "印花税", "过户费", "滑点"]
    cols = ["#5C6BC0", "#26A69A", "#BDBDBD", UP]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    bottom = np.zeros(len(FACTORS))
    for p, lab, c in zip(parts, labels, cols):
        ax.bar(FACTORS, a[p].values/1e4, bottom=bottom, label=lab, color=c)
        bottom += a[p].values/1e4
    ax.set_ylabel("成本（万元）")
    ax.set_title("L1 基线层 OOS 3,712笔 · 成本构成", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    for t in ax.get_xticklabels(): t.set_ha("right")
    ax.legend(); ax.grid(axis="y", color=GRID, lw=0.6)

    ax = axes[1]
    tot = a[parts].sum().sum()
    shares = [a[p].sum()/tot for p in parts]
    wedges, _, autotexts = ax.pie(
        shares, labels=labels, colors=cols, autopct="%1.1f%%",
        startangle=90, textprops={"fontsize": 9},
        wedgeprops={"edgecolor": "white", "linewidth": 1.2})
    ax.set_title(f"成本占比合计 {tot/1e4:.0f} 万元", fontsize=11, fontweight="bold")
    fig.suptitle("成本归因 · 滑点是主导项（66.4%）", fontsize=13, fontweight="bold")
    footnote(fig, "口径：F8_EXAMPLE｜本图为OOS 3,712笔成本（674万元）；全样本11,200笔为1,109万元，两套口径不同不可直接比较｜"
                  "过户费买入侧不计（复现3.01‰锚点）")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    save(fig, "03_成本归因.png")


# --------------------------------------------------------------------------- #
# 04 分年绩效（2024 vs 2025 净Sharpe）
# --------------------------------------------------------------------------- #
def chart_byyear():
    l1 = by[by.layer == "L1_baseline"]
    piv = l1.pivot(index="factor", columns="year", values="net_sharpe").loc[FACTORS]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(FACTORS)); w = 0.36
    for i, (y, c) in enumerate([(2024, "#42A5F5"), (2025, "#EF6C00")]):
        vals = piv[y].values
        bars = ax.bar(x + (i-0.5)*w, vals, w, label=str(y), color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+(0.04 if v>=0 else -0.08),
                    f"{v:.2f}", ha="center", va="bottom" if v>=0 else "top", fontsize=7)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(FACTORS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("净 Sharpe（单年桶数/1年）")
    ax.set_title("L1 基线层 · 分年净 Sharpe（OOS 2024 vs 2025）", fontsize=11, fontweight="bold")
    ax.legend(title="年份"); ax.grid(axis="y", color=GRID, lw=0.6)
    fig.suptitle("分年稳定性诊断 · 符号翻转=不稳定", fontsize=13, fontweight="bold")
    footnote(fig, "口径：每段按当年桶数年化（2024=20桶, 2025=21桶）｜Tail_Risk_Flag与mom20符号翻转｜"
                  "两段不足F9.1要求的3段，全部【待验证】")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    save(fig, "04_分年绩效.png")


# --------------------------------------------------------------------------- #
# 05 参数矩阵热力图（A/B/C，各因子一张 3×3，拼成 3 组 × 8 因子）
# --------------------------------------------------------------------------- #
def chart_heatmaps():
    groups = [
        ("A_hold_x_pos", "矩阵A：持有期H × 持仓数N"),
        ("B_weight_x_vol", "矩阵B：单票上限 × 目标波动"),
        ("C_comm_x_slip", "矩阵C：佣金倍数 × 滑点倍数（成本专用判读）"),
    ]
    for gname, gtitle in groups:
        fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.5))
        vmax = 3.0
        for ax, f in zip(axes.flat, FACTORS):
            path = os.path.join(PM, f"sharpe_{gname}_{f}.csv")
            m = pd.read_csv(path, index_col=0)
            m.columns = [str(c) for c in m.columns]
            data = m.values.astype(float)
            # RdYlGn_r: 反转后 高值(正)=红、低值(负)=绿，符合中国习惯
            im = ax.imshow(data, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(m.columns))); ax.set_xticklabels(m.columns, fontsize=7)
            ax.set_yticks(range(len(m.index))); ax.set_yticklabels(m.index, fontsize=7)
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    v = data[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="black" if abs(v) < vmax*0.8 else "white")
            ax.set_title(f, fontsize=9, fontweight="bold")
        fig.suptitle(gtitle + " · 净 Sharpe（红=正 / 绿=负）", fontsize=13, fontweight="bold")
        footnote(fig, "口径：训练2023定方向（H变化会重定方向）｜OOS2024-25｜F8_EXAMPLE成本（C矩阵单独变倍数）｜"
                      "中心格=L2约束层｜边角尖峰/无连续正区=过拟合风险高｜全部【待验证】")
        fig.tight_layout(rect=[0, 0.045, 1, 0.95])
        save(fig, f"05_参数矩阵_{gname[0]}_{gname.split('_')[1]}.png")


# --------------------------------------------------------------------------- #
# 06 单桶依赖诊断（去最大桶前后 Sharpe）
# --------------------------------------------------------------------------- #
def chart_single_bucket():
    grid = pd.read_csv(os.path.join(PM, "grid_A_hold_x_pos.csv"))
    sel = grid[(grid.H == 20) & (grid.max_pos == 10)].set_index("factor").loc[FACTORS]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(FACTORS)); w = 0.36
    v1 = sel.net_sharpe.values; v2 = sel.sharpe_ex_max_bucket.values
    b1 = ax.bar(x-w/2, v1, w, label="全部41桶", color=L1C)
    b2 = ax.bar(x+w/2, v2, w, label="去掉贡献最大桶", color="#8D6E63")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x()+b.get_width()/2, v+(0.04 if v>=0 else -0.09),
                    f"{v:.2f}", ha="center", va="bottom" if v>=0 else "top", fontsize=7)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(FACTORS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("净 Sharpe（H20/N10）")
    ax.set_title("去掉贡献最大的单个入场桶后 · 绩效还剩多少", fontsize=11, fontweight="bold")
    ax.legend(); ax.grid(axis="y", color=GRID, lw=0.6)
    fig.suptitle("单桶依赖诊断 · 多数因子靠个别事件撑起", fontsize=13, fontweight="bold")
    footnote(fig, "口径：L2约束层 H=20/N=10/单票20%/波动15%｜去掉桶收益最大的1个入场桶后按剩余桶重新年化｜"
                  "6/8因子转负或更负｜参数矩阵无法修复单桶依赖")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    save(fig, "06_单桶依赖诊断.png")


# --------------------------------------------------------------------------- #
# 07 哑铃图：毛夏普 vs 净夏普（成本毒打）
# --------------------------------------------------------------------------- #
def chart_dumbbell():
    """每个因子一根哑铃：空心=毛Sharpe，实心=净Sharpe，连线长度=成本侵蚀。"""
    l1 = perf[perf.layer == "L1_baseline"].set_index("factor").loc[FACTORS]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    y = np.arange(len(FACTORS))
    for i, f in enumerate(FACTORS):
        g = l1.loc[f, "gross_sharpe"]
        n = l1.loc[f, "net_sharpe"]
        drag = l1.loc[f, "cost_drag_ann"] * 100
        # 净值为正用红、为负用绿（中国习惯）
        c = UP if n >= 0 else DOWN
        ax.plot([g, n], [i, i], color="#BDBDBD", lw=2.2, zorder=1)
        ax.scatter(g, i, s=95, facecolors="white", edgecolors="#78909C",
                   linewidths=1.8, zorder=2, label="毛Sharpe" if i == 0 else "")
        ax.scatter(n, i, s=105, color=c, edgecolors="white",
                   linewidths=0.8, zorder=3, label="净Sharpe" if i == 0 else "")
        ax.text(max(g, n) + 0.07, i, f"−{drag:.2f}pp", fontsize=8, va="center", color="#555555")
    ax.axvline(0, color="#333333", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels(FACTORS, fontsize=9)
    ax.set_xlabel("夏普比率（Sharpe Ratio，越高越好；0=不赚不亏）")
    ax.set_title("成本毒打：毛夏普 vs 净夏普", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlim(min(l1.gross_sharpe)-0.25, max(l1.gross_sharpe)+0.45)
    footnote(fig, "口径：L1基线层多空各半等权｜F8_EXAMPLE成本（佣金万2.5双边+卖出印花税千0.5+"
                  "过户费万0.1+滑点千1双边，往返约3.01‰）｜空心圆=毛、实心圆=净｜"
                  "连线=成本侵蚀｜全部因子【待验证】实盘REJECT")
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    save(fig, "07_成本毒打_毛净夏普哑铃图.png")


def main():
    chart_nav()
    chart_perf()
    chart_cost()
    chart_byyear()
    chart_heatmaps()
    chart_single_bucket()
    chart_dumbbell()
    print("[charts] 输出目录:", OUT)
    print("[charts] 文件:", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
