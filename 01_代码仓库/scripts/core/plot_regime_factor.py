#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分市场状态因子 IC 热力图：一眼看清什么环境有效/失效。

口径见 reports/regime_factor_test/结果说明.md 的「口径与术语表」。
颜色：A股习惯，正 IC 红（因子有效方向）、负 IC 绿；|t|<2 的失效格打叉。
"""
from pathlib import Path
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = str(Path(__file__).resolve().parents[2])
SRC = os.path.join(ROOT, "reports", "regime_factor_test", "report.json")
OUT = os.path.join(ROOT, "reports", "regime_factor_test")

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

r = json.load(open(SRC, encoding="utf-8"))
res = r["results"]
factors = ["REV20", "MOM20", "MOM60", "REV5", "VOL20", "LIQ20", "SIZE"]
dims = ["TREND", "VOL", "BREADTH"]
levels = ["低", "中", "高"]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
for ax, d in zip(axes, dims):
    M = np.zeros((len(factors), 3))
    T = np.zeros_like(M)
    for i, k in enumerate(factors):
        for j, lv in enumerate(levels):
            b = res[k]["by_regime"][d][lv]
            M[i, j] = b.get("ic_mean", np.nan)
            T[i, j] = b.get("t", np.nan)
    im = ax.imshow(M, cmap="RdYlGn_r", vmin=-0.05, vmax=0.05, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["低档", "中档", "高档"])
    ax.set_yticks(range(len(factors)))
    ax.set_yticklabels(factors)
    ax.set_title("%s（市场状态）" % d, fontsize=12, fontweight="bold")
    ax.set_xlabel("状态分档（全样本分位数 30%/70%）")
    # 数值 + 失效标记
    for i in range(len(factors)):
        for j in range(3):
            txt = "%+.3f" % M[i, j] if np.isfinite(M[i, j]) else "NA"
            mark = "×" if (np.isfinite(T[i, j]) and abs(T[i, j]) < 2) else ""
            ax.text(j, i, txt + mark, ha="center", va="center", fontsize=8.5,
                    color="black" if abs(M[i, j]) < 0.035 else "white")
    ax.grid(False)

cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.12)
cbar.set_label("IC 均值（红=因子有效方向为正，绿=负；× 表示 |t|<2 失效）")
fig.suptitle("分市场状态因子 IC 热力图（1799 只 / 666 万观测 / 1990-2026，普跌日大面积失效）",
             fontsize=14, fontweight="bold", y=1.02)
out = os.path.join(OUT, "01_因子状态IC热力图.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)

# 第二张：BREADTH 低档交叉稳健性（REV5 例外）
fig2, ax2 = plt.subplots(figsize=(8, 4.6))
w = 0.25
x = np.arange(len(factors))
for j, lv in enumerate(["低", "中", "高"]):
    vals = []
    for k in factors:
        b = r["robustness"]["breadth_low_x_vol"][k][lv]
        vals.append(b.get("ic_mean", 0) if "ic_mean" in b else 0)
    ax2.bar(x + (j - 1) * w, vals, width=w, label="VOL %s档" % lv)
ax2.axhline(0, color="black", lw=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels(factors, rotation=30, ha="right")
ax2.set_ylabel("IC 均值（BREADTH 低档内）")
ax2.set_title("普跌日（BREADTH 低档）内再分波动：REV5 在低/中波动仍有效")
ax2.legend()
ax2.grid(axis="y", alpha=0.3)
out2 = os.path.join(OUT, "02_普跌日交叉稳健性.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
print("saved", out2)
