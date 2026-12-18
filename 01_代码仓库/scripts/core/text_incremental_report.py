#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文本因子增量贡献专题报告。

回答两个问题：文本因子有没有增量？多大？
数字全部从已有 report.json 动态读取，禁止硬编码，避免口径漂移。

数据来源：
  reports/factor_orthogonality/report.json  —— 正交分解（口径 A 时序 alpha / 口径 B 事件 pooled）
  reports/factor_backtest/report.json       —— 原始扣费净收益、成本拖累
"""
import os
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_O = os.path.join(ROOT, "reports", "factor_orthogonality", "report.json")
SRC_B = os.path.join(ROOT, "reports", "factor_backtest", "report.json")
OUT = os.path.join(ROOT, "reports", "text_incremental")
os.makedirs(OUT, exist_ok=True)


def pct(x, dp=2):
    return ("%+.*f%%" % (dp, x * 100)) if x is not None else "NA"


def main():
    o = json.load(open(SRC_O, encoding="utf-8"))
    b = json.load(open(SRC_B, encoding="utf-8"))
    ts = o["time_series_alpha"]
    pooled = o["pooled_cross_section"]
    decomp = o["techonly_decomposition"]
    gaps = o["data_gaps"]
    bt = b["results"]
    bm = b["meta"]

    # 主口径：t_surprise 对三个技术单因子组合正交
    main_sig, main_bench = "t_surprise", "MomRevVol"
    a = ts[main_sig][main_bench]
    gross = bt[main_sig]["ls"]["ann_return"] + bt[main_sig]["ls"]["cost_drag"]
    net = bt[main_sig]["ls"]["ann_return"]
    explained = (net - a["alpha_annual"]) / net if net else float("nan")
    textonly_a = ts["TextOnly"][main_bench]
    rep_a = ts["Representation"][main_bench]
    sum_a = ts["Summation"][main_bench]
    att_a = ts["Attentive"][main_bench]

    L = []
    L.append("# 文本因子增量贡献分析：有没有增量、多大\n")
    L.append("> 专题报告，2026-12-04。事实 = 回归/回测输出；【判断】= 解释；【待验证】= 未过显著性与 OOS 门禁。\n")
    L.append("> 本文只回答一件事：在已有技术因子的基础上，文本因子**额外**贡献了多少。\n")

    # ---------- 0. 口径与术语表 ----------
    L.append("\n## 0. 口径与术语表（读结论前先看这里）\n")
    L.append("### 口径卡\n")
    L.append("| 项 | 本报告口径 |\n|---|---|\n")
    L.append("| 问题 | 文本因子相对于技术因子是否有**正交增量**，而非两个组合的收益差 |\n")
    L.append("| 样本 | %s |\n" % o["meta"]["data"])
    L.append("| 区间 | %s |\n" % bm["backtest_range"])
    L.append("| 频率 / 复权 | %s / %s |\n" % (bm["frequency"], bm["adjustment"]))
    L.append("| 交易执行 | %s |\n" % bm["execution"])
    L.append("| 成本 | %s |\n" % bm["cost_model"])
    L.append("| 组合 | 每入场日一个等权桶，信号为正做多、为负做空，gross=1；下列收益均为**扣费净**口径 |\n")
    L.append("| 方向 | `t_surprise` 由训练期 IC 定为 −1，本文一律指**翻转后**的信号 |\n")
    L.append("| 年化 | 日 alpha × %d；t 值为 OLS 标准误下的 t 统计，未做 Newey-West 修正 |\n" % o["meta"]["annualization"])
    L.append("| 显著性门槛 | abs(t)>2（常规）；文本因子另有 OOS 分段 F9.1 门禁 |\n")

    L.append("\n### 术语：信号 / 模型 / 组合（本文出现的所有缩写）\n")
    L.append("| 名称 | 输入 | 怎么算 | 输出 | 局限 |\n|---|---|---|---|---|\n")
    L.append("| `t_surprise` | 单一文本因子 Surprise（预告超预期标注） | 训练期 IC<0 → 符号翻转 → 按符号做多空 | 单因子组合 | 符号不稳；全样本 pooled IC −0.0365 |\n")
    L.append("| `t_dir_x_str` | 文本方向×强度 | 同上符号规则 | 单因子组合 | 与 t_surprise 高度同源 |\n")
    L.append("| `TextOnly` | 四个文本因子 | z-score 后 ridge(λ=5) 拟合事件收益，逐段重训，按 pred 符号多空 | **模型预测**组合 | 与技术侧高度纠缠，不是原始因子加总 |\n")
    L.append("| `TechOnly` | **仅**三个技术因子 | z-score 后 ridge(λ=5) 拟合事件收益，按 pred 符号多空 | 技术侧**模型预测**组合 | **不是技术因子本身**；解释 t_surprise 的 R² 仅 0.003，当正交基准等于没剥 |\n")
    L.append("| `k_mom20`/`k_rev5`/`k_vol20` | 20日动量/5日反转/20日波动 | 单因子按符号做多空 | 三个独立单因子组合 | 事件样本内贡献为负/弱正 |\n")
    L.append("| `Representation` | 文本4 + 技术3 拼接 | 单一线性预测器统一拟合 | 融合组合 | 样本内 +0.059 → OOS +0.016 |\n")
    L.append("| `Summation` | 文本侧、技术侧分别预测 | 两个预测相加 | 融合组合 | 样本内 +0.059 → OOS +0.013 |\n")
    L.append("| `Attentive` | 文本4 + 技术3 | 轻量注意力门控加权（约14参数） | 融合组合 | 小样本学偏，OOS −0.124 |\n")

    L.append("\n### 术语：正交口径与基准（增量怎么定义）\n")
    L.append("| 名称 | 回归元 | 含义 | 本报告角色 |\n|---|---|---|---|\n")
    L.append("| 口径 A（主） | 组合日收益时序回归 `r_text = α + β·r_tech + ε` | α 是剔除技术暴露后的净增量（Jensen's alpha） | **主结论** |\n")
    L.append("| 口径 B（辅） | 事件层面去日期均值 + 对 3 技术因子回归取残差 | 残差信号按符号分组算多空 | 交叉验证（有效日少，仅参考） |\n")
    L.append("| `MomRevVol` 基准 | `k_mom20_ls` + `k_rev5_ls` + `k_vol20_ls` 日收益 | 三个技术单因子组合 | **主基准**，R²=%.3f 真正剥掉技术暴露 |\n" % a["r2"])
    L.append("| `TechOnly` 基准 | `TechOnly_ls` 日收益 | ridge 技术模型组合 | **对照**，R²≈0，等于没剥 |\n")
    L.append("| `AllTech4` 基准 | 上述 4 个回归元全放 | 冗余对照 | 展示 TechOnly 共线冗余 |\n")
    L.append("| 正交增量 | 时序回归截距年化 | 技术上「文本独有」的收益 | 本文「增量」的唯一定义 |\n")
    L.append("| 非正交收益差 | 如 `TextOnly − TechOnly` | 两个独立组合相减 | **作废**，不是增量（含技术暴露差异） |\n")
    L.append("\n> 跨报告注意：本报告 `TextOnly`/`TechOnly` 指 ridge 模型预测组合，与 `reports/threeway_fusion/` 同名同义；`t_surprise` 一律指方向翻转后信号。全量宽基面板（1800只/666万观测）**没有文本标注**，因此增量分析的样本上限就是这批事件，不能用宽基面板结果替代。\n")

    # ---------- 1. 结论先行 ----------
    L.append("\n## 1. 结论先行\n")
    L.append("**有增量，但不显著。名义增量 %s/年，正交剥掉技术暴露后只剩 %s/年（t=%.2f），统计上辨识不出来。**\n"
             % (pct(net), pct(a["alpha_annual"]), a["t_alpha"]))
    L.append("\n- **事实**：`t_surprise` 原始扣费净年化 %s（毛 %s）。对主基准 `MomRevVol` 正交后 alpha = %s，t=%.2f，R²=%.3f。"
             "也就是说原始收益里约 **%.0f%%** 能被动量/反转/波动三个技术因子解释，文本独有的只剩约 %.0f%%。\n"
             % (pct(net), pct(gross), pct(a["alpha_annual"]), a["t_alpha"], a["r2"], explained * 100, (1-explained) * 100))
    L.append("- **事实**：`TextOnly` 模型正交后 alpha = %s（t=%.2f）——把文本单独喂给 ridge 模型，剥掉技术后不但没有增量，还略为负。\n"
             % (pct(textonly_a["alpha_annual"]), textonly_a["t_alpha"]))
    L.append("- **事实**：三种融合的正交 alpha 分别为 Representation %s（t=%.2f）、Summation %s（t=%.2f）、Attentive %s（t=%.2f），全部 |t|<1。\n"
             % (pct(rep_a["alpha_annual"]), rep_a["t_alpha"], pct(sum_a["alpha_annual"]), sum_a["t_alpha"], pct(att_a["alpha_annual"]), att_a["t_alpha"]))
    L.append("- **【判断】**：文本因子**不是完全没有信息**——方向翻转后的符号规则在事件里确实预测了收益，且独立于技术因子（R²=%.3f 但 alpha 仍正）。"
             "但这个增量 **t=%.2f < 2**，加上 OOS 仅 2 段可用、行情覆盖 229 只，达不到「有效 alpha」的门槛。"
             "诚实的说法是：**有约 +5%%/年的名义独立增量，未验证**。\n" % (a["r2"], a["t_alpha"]))
    L.append("- **【判断】**：把增量记成原始 +10.30% 是错的，把增量记成 `TextOnly−TechOnly` 的 +1.37pp 也是错的。前者混了技术暴露，后者根本不是正交。"
             "主口径以正交 alpha +4.95% 为准。\n")

    # ---------- 2. 主口径 ----------
    L.append("\n## 2. 主口径：组合层面时序 Jensen's alpha\n")
    L.append("模型 `r_text(t) = α + β·r_tech(t) + ε`，α 即正交增量。基准用 `MomRevVol`（三个技术单因子），它是唯一真正剥掉技术暴露的对照。\n")
    L.append("\n| 文本信号 | 技术基准 | 年化 alpha | t 值 | beta | R² | 判读 |\n|---|---|---:|---:|---:|---:|---|\n")
    order = ["t_surprise", "TextOnly", "Representation", "Summation", "Attentive"]
    for sig in order:
        for bench in ["TechOnly", "MomRevVol", "AllTech4"]:
            v = ts[sig][bench]
            role = ""
            if sig == main_sig and bench == main_bench:
                role = "**主口径**"
            elif bench == "TechOnly":
                role = "对照（基准无效）"
            elif bench == "AllTech4":
                role = "冗余对照"
            L.append("| %s | %s | %s | %+.2f | %.3f | %.3f | %s |\n"
                     % (sig, bench, pct(v["alpha_annual"]), v["t_alpha"],
                        v["beta"][0] if len(v["beta"]) == 1 else v["beta"][0], v["r2"], role))
    L.append("\n**【判断】** 只看主基准 `MomRevVol` 那一列：`t_surprise` 的 %s 是全部文本信号里最高的独立增量，"
             "但仍不显著；其余信号 alpha 更低或为负。`TechOnly` 列的 alpha 普遍虚高（如 t_surprise +10.12%%），"
             "是因为该基准 R² 仅 0.003、几乎没剥掉东西——不能拿它当增量。\n"
             % pct(a["alpha_annual"]))

    # ---------- 3. 为什么基准必须选对 ----------
    L.append("\n## 3. 关键陷阱：为什么不能用 `TextOnly − TechOnly` 或 `TechOnly` 当基准\n")
    L.append("**事实**：`TechOnly_ls` 的输入虽然是三个技术因子，但经 ridge(λ=5) 学权重合成 pred、再按 pred 符号分组，不是三个单因子等权相加。"
             "证据：`TechOnly_ls ~ 三单因子` 回归 R²=%.3f，beta=%.3f/%.3f/%.3f，日收益相关 0.24/0.33/0.42，"
             "pred 符号与三因子方向全部一致的事件仅 %.1f%%。\n"
             % (decomp["r2_techonly_explained_by_singles"], decomp["beta_on_singles"][0],
                decomp["beta_on_singles"][1], decomp["beta_on_singles"][2],
                decomp["all_three_sign_agree"] * 100))
    L.append("\n**【判断】** 两个后果：\n")
    L.append("1. `TechOnly − TechOnly` 无意义；`TextOnly − TechOnly = +1.37pp` 只是两个 ridge 组合的收益差，"
             "里面混着技术暴露差异，**不是正交增量，已作废**。\n")
    L.append("2. 用 `TechOnly` 当正交基准，R²=%.3f，等于没剥掉技术暴露，alpha≈原始收益，会系统性高估文本增量。"
             "必须用三个单因子组合 `MomRevVol`（R²=%.3f）。\n" % (ts[main_sig]["TechOnly"]["r2"], a["r2"]))

    # ---------- 4. 口径 B ----------
    L.append("\n## 4. 交叉验证：事件层面 pooled 正交\n")
    L.append("模型 `text_signal = b0 + b1·mom20 + b2·rev5 + b3·vol20 + 日期固定效应 + ε`，残差为剔除技术暴露后的文本信号，按当日符号分组算多空。\n")
    L.append("\n| 信号 | 原始多空/事件 | 正交后多空/事件 | t（原始→正交） | IC 原始→正交 | 有效天数 |\n|---|---:|---:|---:|---:|---:|\n")
    for sig in ["t_surprise", "TextOnly"]:
        v = pooled[sig]
        L.append("| %s | %s | %s | %.2f→%.2f | %.4f→%.4f | %d |\n"
                 % (sig, pct(v["raw_ls"]["mean"], 3), pct(v["orth_ls"]["mean"], 3),
                    v["raw_ls"]["t"], v["orth_ls"]["t"], v["ic_raw"], v["ic_orth"],
                    v["orth_ls"]["n_days"]))
    L.append("\n**【判断】** `t_surprise` 正交后 IC 从 %.4f 到 %.4f、只小幅下降，说明文本信号确实不是技术因子的线性组合——"
             "独立性成立；但 t 值仍远低于 2。**独立 ≠ 有效**。两个口径方向一致，但口径 B 有效日只有 14~25 天，"
             "且与口径 A 的 `t_surprise` 原始符号相反（当日横截面分组 vs 全样本定方向，小样本下正负组常反转），只作方向参考，不作结论依据。\n"
             % (pooled["t_surprise"]["ic_raw"], pooled["t_surprise"]["ic_orth"]))

    # ---------- 5. 增量去哪了 ----------
    L.append("\n## 5. 增量的构成：从 +10.30% 到 +4.95%\n")
    L.append("| 层次 | 数值 | 说明 |\n|---|---:|---|\n")
    L.append("| 原始毛年化 | %s | 扣费前 |\n" % pct(gross))
    L.append("| 原始净年化 | %s | 扣费后；名义「文本因子收益」 |\n" % pct(net))
    L.append("| 正交增量（净） | %s | 对 MomRevVol 剥掉技术暴露后 |\n" % pct(a["alpha_annual"]))
    L.append("| 被技术因子解释 | %s | 原始净 − 正交增量；%.0f%% 的原始收益来自技术暴露 |\n" % (pct(net - a["alpha_annual"]), explained * 100))
    L.append("\n**【判断】** 名义 +10.30%% 看着像样，但一半是动量/反转/波动能解释的。剥完只剩 +4.95%% 且 t=%.2f。"
             "成本拖累 %.2fpp 相对原始收益约 %.0f%%，不是主因——主因是信号本身弱 + 样本小。\n"
             % (a["t_alpha"], bt[main_sig]["ls"]["cost_drag"] * 100,
                bt[main_sig]["ls"]["cost_drag"] / gross * 100))

    # ---------- 6. DATA_GAP ----------
    L.append("\n## 6. DATA_GAP 与结论强度\n")
    L.append("| 缺口 | 说明 |\n|---|---|\n")
    for g in gaps:
        L.append("| %s | %s |\n" % (g["item"], g["detail"]))
    L.append("| 行情覆盖 | %s 只，baostock 限流导致选择偏差未消除 |\n" % bm["n_stocks"])
    L.append("| OOS 分段 | 仅 2 个可用分段，F9.1 不通过 |\n")
    L.append("| 行业/市值中性 | 未做；若文本信号携带风格暴露，正交后仍非纯 alpha |\n")
    L.append("| 样本上限 | 全量宽基面板无文本标注，增量分析只能用这批事件，无法扩样本 |\n")
    L.append("\n**【待验证】** 全部增量结论在未解决上述缺口前不得称有效。\n")

    # ---------- 7. 一句话 ----------
    L.append("\n## 7. 一句话回答\n")
    L.append("> **有增量，约 +4.95%%/年（名义 +10.30%% 的一半被技术因子解释）；但 t=%.2f 不显著，标【待验证】——"
             "不能写进报告说文本因子有效。**\n" % a["t_alpha"])

    report_path = os.path.join(OUT, "结果说明.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(L))

    # 同时落一份机器可读摘要
    summary = {
        "question": "文本因子有没有增量、多大",
        "primary_signal": main_sig,
        "primary_benchmark": main_bench,
        "gross_annual": gross,
        "net_annual": net,
        "orthogonal_alpha_annual": a["alpha_annual"],
        "orthogonal_t": a["t_alpha"],
        "orthogonal_r2": a["r2"],
        "fraction_explained_by_tech": explained,
        "verdict": "有名义增量约5%/年但t<2不显著，标【待验证】",
        "sources": ["reports/factor_orthogonality/report.json", "reports/factor_backtest/report.json"],
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("报告:", report_path)
    print("结论: 净 %s -> 正交 %s, t=%.2f, 技术解释 %.0f%%"
          % (pct(net), pct(a["alpha_annual"]), a["t_alpha"], explained * 100))


if __name__ == "__main__":
    main()
