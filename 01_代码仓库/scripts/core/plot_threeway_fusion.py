"""三种融合方式对比可视化（纯 matplotlib，中文字体已验证）"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(BASE, "reports/threeway_fusion")
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

r = json.load(open(os.path.join(OUT, "report.json"), encoding="utf-8"))
names = ["TextOnly", "TechOnly", "Representation", "Summation", "Attentive"]
labels = {"TextOnly": "仅文本", "TechOnly": "仅传统", "Representation": "表征拼接",
          "Summation": "预测相加", "Attentive": "注意力"}
colors = {"TextOnly": "#999999", "TechOnly": "#888888", "Representation": "#C0392B",
          "Summation": "#2980B9", "Attentive": "#8E44AD"}

# ---------- 图1：样本内 vs 样本外 IC 衰减 ----------
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(names))
w = 0.35
ins = [r["fusion"][n]["in_sample"]["metrics"]["ic"] for n in names]
oos = [r["fusion"][n]["pooled"]["pooled_all_oos"]["ic"] for n in names]
b1 = ax.bar(x - w/2, ins, w, label="样本内 IC", color="#BDC3C7")
b2 = ax.bar(x + w/2, oos, w, label="样本外合并 IC", color=[colors[n] for n in names])
for bars in (b1, b2):
    for b in bars:
        h = b.get_height()
        off = 0.004 if h >= 0 else -0.008
        ax.text(b.get_x() + b.get_width()/2, h + off, "%+.3f" % h,
                ha="center", va="bottom" if h >= 0 else "top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=0.5))
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([labels[n] for n in names])
ax.set_ylabel("IC（Pearson）")
ax.set_title("三种融合方式：样本内 → 样本外 IC 衰减\n（2022–2024 业绩预告，700事件，walk-forward）")
ax.legend(loc="upper left", ncol=2, fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_样本内外IC衰减.png"), dpi=130)
plt.close(fig)

# ---------- 图2：逐段 OOS IC 稳定性 ----------
fig, ax = plt.subplots(figsize=(10, 5))
for n in ["Representation", "Summation", "Attentive", "TextOnly", "TechOnly"]:
    seg = [p["metrics"]["ic"] for p in r["fusion"][n]["periods"]]
    xs = np.arange(1, len(seg) + 1) + (["TextOnly", "TechOnly", "Representation", "Summation", "Attentive"].index(n) - 2) * 0.12
    ax.plot(xs, seg, "o-", label=labels[n], color=colors[n], lw=1.8, ms=6)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("walk-forward 段（按时间递增，每段约100事件）")
ax.set_ylabel("该段 OOS IC")
ax.set_title("逐段样本外 IC 稳定性（符号翻转=不稳定）")
ax.legend(ncol=2, fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "02_逐段OOS_IC稳定性.png"), dpi=130)
plt.close(fig)

# ---------- 图3：分组收益（样本外合并预测，5组） ----------
fig, ax = plt.subplots(figsize=(9, 5))
# 用 OOS 预测文件重算分组
for n in ["Representation", "Summation", "Attentive", "TextOnly"]:
    p = pd.read_csv(os.path.join(OUT, "oos_pred_%s.csv" % n))
    if len(p) < 20:
        continue
    order = np.argsort(p.pred.values)
    groups = np.array_split(order, 5)
    means = [np.mean(p.ret.values[g]) * 1e4 for g in groups]
    ax.plot(range(1, 6), means, "o-", label=labels[n], color=colors[n], lw=2, ms=7)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("分组（1=预测最低 → 5=预测最高）")
ax.set_ylabel("T+21 平均收益（bp）")
ax.set_title("样本外分组收益单调性（合并 466 个样本外预测）")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "03_样本外分组收益.png"), dpi=130)
plt.close(fig)

# ---------- 图4：安慰剂 null 分布 vs 真实 IC ----------
fig, ax = plt.subplots(figsize=(9, 5.2))
pl = r["placebo"]
pnames = ["Representation", "Summation", "Attentive"]
for i, n in enumerate(pnames, start=1):
    nulls = pl[n].get("null_ics", [])
    ax.scatter(np.full(len(nulls), i - 0.18), nulls, s=28, alpha=0.55,
               color="#95A5A6", edgecolors="none", zorder=2)
    ax.hlines(pl[n]["null_ic_mean"], i - 0.30, i - 0.06, color="#7F8C8D", lw=2, zorder=3)
    true = pl[n]["true_ic"]
    ax.scatter([i + 0.20], [true], s=170, marker="D", color=colors[n], zorder=4,
               label="真实 OOS IC" if i == 1 else None)
    ax.text(i + 0.20, true + (0.018 if true >= 0 else -0.03), "%+.3f" % true,
            ha="center", color=colors[n], fontsize=10)
    ax.text(i - 0.18, pl[n]["null_ic_mean"] + 0.008, "null均值 %.3f" % pl[n]["null_ic_mean"],
            ha="center", color="#7F8C8D", fontsize=8)
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_xticks(range(1, 4))
ax.set_xticklabels([labels[n] for n in pnames])
ax.set_ylabel("合并 OOS IC")
ax.set_title("安慰剂检验：20次随机打乱标签的 null 分布 vs 真实 OOS IC\n灰色点=null；菱形=真实值；落在分布内=不显著")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "04_安慰剂分布.png"), dpi=130)
plt.close(fig)

print("可视化完成: 01_样本内外IC衰减.png / 02_逐段OOS_IC稳定性.png / 03_样本外分组收益.png / 04_安慰剂分布.png")
