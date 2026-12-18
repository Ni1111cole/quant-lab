"""因子回测可视化：净值 / 回撤 / 换手 / 成本拖累 / 分段OOS"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(BASE, "reports/factor_backtest")
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

nav = pd.read_csv(os.path.join(OUT, "nav_curves.csv"), index_col=0, parse_dates=True)
rep = json.load(open(os.path.join(OUT, "report.json"), encoding="utf-8"))

LABELS = {
    "Representation": "表征拼接", "Summation": "预测相加", "Attentive": "注意力",
    "TextOnly": "仅文本", "TechOnly": "仅传统", "t_surprise": "Surprise(方向调整)",
    "t_dir_x_str": "文本方向×强度", "t_purity": "Purity", "t_negtail": "尾部风险",
    "k_mom20": "20日动量", "k_rev5": "5日反转", "k_vol20": "20日波动",
}
COLORS = {
    "Representation": "#C0392B", "Summation": "#2980B9", "Attentive": "#8E44AD",
    "TextOnly": "#999999", "TechOnly": "#666666", "t_surprise": "#E67E22",
}
MAIN = ["Representation", "Summation", "Attentive", "TextOnly", "TechOnly", "t_surprise"]

# ---------- 图1：L/S 扣费净值 ----------
fig, ax = plt.subplots(figsize=(10, 5.4))
for s in MAIN:
    ax.plot(nav.index, nav["%s_ls" % s], lw=1.9, label=LABELS[s], color=COLORS[s])
ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
ax.set_title("多空组合扣费后净值（OOS 466事件，gross=1）")
ax.set_ylabel("净值")
ax.grid(alpha=0.3)
ax.legend(ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_多空净值曲线.png"), dpi=140)
plt.close(fig)

# ---------- 图2：L/S 回撤曲线 ----------
fig, ax = plt.subplots(figsize=(10, 5.4))
for s in MAIN:
    curve = nav["%s_ls" % s]
    dd = curve / curve.cummax() - 1.0
    ax.plot(nav.index, dd * 100, lw=1.6, label=LABELS[s], color=COLORS[s])
ax.axhline(0, color="black", lw=0.8)
ax.set_title("多空组合扣费后回撤曲线")
ax.set_ylabel("回撤（%）")
ax.grid(alpha=0.3)
ax.legend(ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "02_多空回撤曲线.png"), dpi=140)
plt.close(fig)

# ---------- 图3：全策略 MDD 与年化换手 ----------
sids = list(rep["results"].keys())
mdd = [rep["results"][s]["ls"]["max_drawdown"] * 100 for s in sids]
turn = [rep["results"][s]["ls"]["turnover_annual_x"] for s in sids]
x = np.arange(len(sids))
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
axes[0].bar(x, mdd, color=["#C0392B" if v < -15 else "#95A5A6" for v in mdd])
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_ylabel("最大回撤（%）")
axes[0].set_title("多空组合：最大回撤与年化换手（扣费）")
axes[0].grid(axis="y", alpha=0.3)
axes[1].bar(x, turn, color="#2980B9")
axes[1].set_ylabel("年化换手（×）")
axes[1].grid(axis="y", alpha=0.3)
axes[1].set_xticks(x)
axes[1].set_xticklabels([LABELS.get(s, s) for s in sids], rotation=35, ha="right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "03_回撤与换手对比.png"), dpi=140)
plt.close(fig)

# ---------- 图4：成本拖累 ----------
drag = [rep["results"][s]["ls"]["cost_drag"] * 100 for s in sids]
fig, ax = plt.subplots(figsize=(10, 4.8))
bars = ax.bar(x, drag, color="#E67E22")
for b, v in zip(bars, drag):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "%.2f" % v,
            ha="center", va="bottom", fontsize=8)
ax.set_ylabel("成本拖累（百分点）")
ax.set_title("F8 成本拖累：毛年化 − 净年化")
ax.set_xticks(x)
ax.set_xticklabels([LABELS.get(s, s) for s in sids], rotation=35, ha="right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "04_成本拖累.png"), dpi=140)
plt.close(fig)

# ---------- 图5：只做多净值 ----------
fig, ax = plt.subplots(figsize=(10, 5.2))
for s in MAIN:
    ax.plot(nav.index, nav["%s_lo" % s], lw=1.8, label=LABELS[s], color=COLORS[s])
ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
ax.set_title("只做多前20%组合扣费后净值（信号单日横截面非单调）")
ax.set_ylabel("净值")
ax.grid(alpha=0.3)
ax.legend(ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "05_只做多净值曲线.png"), dpi=140)
plt.close(fig)

# ---------- 图6：可用的两个 OOS 分段收益 ----------
fig, ax = plt.subplots(figsize=(8, 4.8))
seg_names = ["S1", "S3"]
seg_x = np.arange(len(seg_names))
w = 0.25
for i, s in enumerate(["Representation", "Summation", "Attentive"]):
    vals = []
    for sg in seg_names:
        q = rep["results"][s]["ls"]["oos_summary"][sg]
        vals.append(q["ann_return"] * 100 if q["ann_return"] is not None else 0.0)
    b = ax.bar(seg_x + (i - 1) * w, vals, w, label=LABELS[s], color=COLORS[s])
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + (0.3 if v >= 0 else -0.6),
                "%.1f%%" % v, ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(seg_x)
ax.set_xticklabels(["S1 2023-02~2024-01", "S3 2024-02~2025-01"])
ax.set_ylabel("区间年化收益（%）")
ax.set_title("OOS 分段收益：S2/S4 仅1–2个交易日，不可计算")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "06_分段OOS收益.png"), dpi=140)
plt.close(fig)

print("可视化完成: 01~06 共6张图 ->", OUT)
