# 量化投资研究仓库

整理/重写：2026-12-16。**口径唯一来源** `configs/base.yaml`，**依赖唯一来源** `requirements.txt`。

> **结论先行**：8 因子 × 2 层 = 16 个组合，选股残差 HAC 检验全部不显著（min p=0.1059）。没有已证明的能力，账面正收益来自入场时点与已知风格暴露。全部因子维持 `REJECT`。本报告不含加仓/减仓建议；仓位调整走模块 D 风控流程。

---

## 0. 口径卡（读任何数字前先读）

| 项 | 值 |
|---|---|
| 样本 | OOS 主切分 `2024-01-01`；464 事件 / 41 桶 / 2 段（2024、2025） |
| 段数门禁 | F9.1 要求 ≥3 段，实际 2 段 → `DATA_GAP`，全部结果【待验证】 |
| 另一套切分 | `backtest_factors.py` 用 walk-forward 首 OOS `2023-02-13`，与主切分不同；跨报告引用必须写明是哪套 |
| 训练期 | 2023；方向由 OOS 前训练期 IC 决定，无未来函数 |
| 复权 | 后复权；`akshare stock_zh_a_daily(adjust="hfq")`，实为新浪源；东财被沙箱拦截，腾讯复权有缺陷禁用 |
| 成本 F8 | 佣金万 2.5 双边、最低 ¥5/笔；印花税卖出万 5；过户费万 0.1；滑点 0.1% 双边 |
| 过户费双口径 | `F8_EXAMPLE` 往返 3.01‰（默认）/ `F8_STRICT` 3.02‰；裁决前不得静默选边 |
| 年化 | `af = 31.328975 = n_buckets / span_years`，`rf=0`，年化交易日 252 |
| 权重 | L1 研究组合；L2 风控约束（前 10 只 / 单票 20% / gross≤1 / 目标波动 15%） |
| 裁决优先级 | P0 风控否决 > P1 数据缺口 > P2 收益结论 |

---

## 1. 术语表（每个缩写就地定义，不用追问）

| 名词 | 定义：输入 → 算法 → 输出；局限 |
|---|---|
| **OOS** | Out-of-Sample 样本外。输入 = 未参与定方向的事件；输出 = 评估用真实事件收益。局限：仅 2 段，不满足 ≥3 段门禁。 |
| **F8 / F9.1 / F10 / F13** | `quant-research-dispatch-hub/references/formulas.md` 公式编号。F8 交易成本；F9.1 样本外 ≥3 段且 OOS MDD ≤ 训练 MDD×1.5；F10 信号取 T-1 收盘；F13 事前波动缩放与持仓约束。F8 自身表格双边/示例单边矛盾，故双口径并存。 |
| **L1_baseline / L2_constrained** | L1 = 无约束研究组合（平均 gross 仅 0.63–0.71，未逐桶达标）；L2 = F13 约束后组合（平均绝对净暴露仍 0.19–0.24，**不是市场中性**）。 |
| **HAC** | Newey-West 稳健标准误。输入 = 桶级贡献序列；输出 = 调整后 t/p。局限：41 桶，检验功效低。 |
| **PIT** | Point-In-Time。取 `start_date ≤ entry_date` 的最后一条申万行业码。局限：149/464 条 `update_time` 晚于入场日（事后修订）。 |
| **Brinson** | 行业配置 + 行业内选股 + 交互的会计式分解。本项目每桶每行业常仅 1 只票 → 行业内选股数学上恒为 0 → **不可识别**，改报集中度。 |
| **Timing / Selection / Style** | `fwd_ret ~ 入场桶固定效应 + T-1 风格变量`。timing = 桶共同收益（押对时点）；style = 动量/反转/波动/规模代理；selection = 残差（同桶内选对个股）。按 `signed_weight` 加总到毛收益。 |
| **Ability / Dividend** | ability = selection 残差；dividend = timing + style。恒等式 ability + dividend = 毛收益，毛收益 − 成本 = 净收益，误差 5.55e-17。ability 必须 HAC 显著才可称能力。 |
| **3风格 / 4风格** | 3风格 = mom20+rev5+vol20；4风格 = 再加 `size_proxy=log(T-1 close×volume)`。R² 28.90%→30.03%，增量 2.01pp，系数全不显著。 |
| **BP / DATA_GAP** | BP = 市净率倒数，无历史 PB/PE → `DATA_GAP`；新浪当前 pb 有前视偏差禁用。DATA_GAP = 缺失标记，禁止估算填充。 |
| **Smart Beta** | 用公开规则把因子敞口打包成可复制组合，赚系统性风险溢价而非 alpha。"披着马甲" = 扣掉已知风格后残差不显著却自称 alpha。 |
| **IC / RankIC / ICIR** | IC = 因子值与未来收益相关；RankIC = 秩相关；ICIR = IC 均值/标准差。门槛 \|IC\|≥0.03、\|ICIR\|≥0.5。过门槛也不等于可交易。 |
| **Representation / Summation / Attentive** | 三种文本×量价融合方式。Representation = 7 维拼接后单一岭回归（7 参数）；Summation = 两侧独立岭回归各乘 0.5（7 参数）；Attentive = softmax 自适应权重 + sigmoid 门控（10 参数）。 |
| **t_surprise / TextOnly / TechOnly** | `t_surprise` = 业绩预告超预期文本信号（方向翻转口径）；TextOnly = 仅 4 维文本岭回归；TechOnly = 仅 3 维量价岭回归。 |
| **VETO / RPA** | VETO = 风控官一票否决，主理人不得覆盖；RPA = 风控参数放宽的唯一独立审批路径。 |
| **MDD / Sharpe / af** | MDD = 最大回撤；Sharpe = 年化收益/年化波动；af = 年化因子（见口径卡）。 |

---

# 二、README 必须写清的 7 项

## 1. 环境与版本

| 项 | 值 / 状态 |
|---|---|
| Python | **3.13.12**（受管 venv `~/.workbuddy/binaries/python/envs/default`；复现用干净 venv 同为 3.13.12） |
| 核心包版本 | pandas **3.1.0**、numpy **2.5.4**、scipy **1.18.1**、matplotlib **3.11.2**、akshare **1.19.1**、requests **2.34.2**、openpyxl **3.1.5**、PyYAML **6.0.3**、pyarrow **26.0.0**、baostock **0.9.4**。完整锁死见 `requirements.txt`（全部 `==`，无 `>=`） |
| LLM 模型 / Prompt 版本 | **DATA_GAP**：原五因子标注的 prompt 不可得。`data_full.parquet` 里 `forecast_type` 仅 5 条非空，无法反推；结果说明明确写"原标注不是纯规则产物（很可能用了 LLM 读文本）"。当前用 `scripts/core/annotation_rules.py` 透明规则重建，不再是原 LLM 口径 |
| 词向量版本 | **无**。文本输入为结构化字段（业绩变动原因）+ 关键词规则，未使用 word2vec / BERT / embedding 模型，无词向量版本可报 |
| 融合模型版本 | Representation / Summation / Attentive 三方式，岭回归，参数量 7 / 7 / 10；walk-forward seed **20261130**；单因子检验 seed **42** |
| 标注规则复现率 | 规则对原标注一对一匹配 2962 条：direction **76.7%**、strength **53.0%**、Surprise **62.6%**、Purity **38.7%**、Tail **67.9%** → 规则口径 ≠ 原标注口径 |

## 2. 数据来源与快照

| 项 | 说明 |
|---|---|
| 行情接口 | `akshare.stock_zh_a_daily(adjust="hfq")`，实际新浪源 `finance.sina.com.cn`。TUSHARE_TOKEN 未配置，不走 tushare；东财 `push2his` 被沙箱拦截；腾讯 `newfqkline` 复权有缺陷（日收益≈2×真实值）禁用 |
| 文本接口 | `akshare` 巨潮公告（`fetch_cninfo_text.py`）→ 缓存 `data/cninfo_text_cache.csv`；输入为"业绩变动原因"字段，非完整公告正文 |
| 拉取日期 | 宽基面板日志：`2026-12-02 11:23:52`、`11:33:22`、`20:07:58`（三次断点续传，1800 只，2015-01-01~2025-12-31）；报告生成 `2026-12-01 09:50 (GMT+8)`；申万行业映射 `2026-12-14` |
| 事件文本字段 | `direction`（预告方向）、`strength`（预告强度）、`Surprise_Score`（超预期）、`Purity_Score`（一次性项目纯度）、`Tail_Risk_Flag`（尾部风险） |
| 披露日对齐 | `ann_date` = 公告日，0:00 统一映射为**次一交易日开盘** `entry_open` 入场；`exit_open` = T+20 交易日开盘卖出；所有因子取 **T-1 收盘及以前**（F10 修正 2026-12-09，T-1 匹配率 100%）。禁止用 T 日收盘定信号 |
| 行业映射 | `akshare.stock_industry_clf_hist_sw()`（无参）申万官方历史分类，PIT 口径覆盖 229/229 票、464/464 事件；新浪 49 板块快照（221/229，有前视偏差）降级为备选 |
| 覆盖 | 宽基面板 1800 只、原始后复权 500 只、事件池 229 只 / 464 事件 |

## 3. 执行顺序

**一条命令（干净环境 + 断网只读快照）**：

```bash
/tmp/repro_venv/bin/python3 scripts/core/repro_run.py --baseline-dir /path/to/reports_snapshot
```

该命令依次处理 01→05：01 在离线模式下全部联网步骤标 `SKIP_SNAPSHOT`，02–05 只跑能由本地快照重建的计算步骤，最后自动比对。

**五条脚本顺序（日常，联网）**：

```bash
PY=python3
$PY scripts/01_data_pipeline.py --run   # 原始快照 → 时间对齐面板 → 事件面板
$PY scripts/02_text_factor.py  --run   # 文本因子/单因子/融合/参数矩阵
$PY scripts/03_backtest.py     --run   # 扣费回测与绩效
$PY scripts/04_cost_risk.py    --run   # F8 成本应用 + F13 风控约束
$PY scripts/05_attribution.py  --run   # 归因/复盘 + outputs 聚合
```

**默认只列不跑**：`--list`（默认）/`--dry-run`（打印命令）/`--step <子串>`（限定单步）/`--offline`（跳过联网拉取）。5 个编号文件是**薄编排入口**，调用 `scripts/core/` 下的 33 个原研究脚本，不重写实现。

## 4. 核心参数

| 参数 | 值 | 来源 |
|---|---|---|
| 佣金 | 万 2.5 双边，最低 ¥5/笔 | F8 |
| 印花税 | 卖出万 5 | F8 |
| 过户费 | 万 0.1；`F8_EXAMPLE` 买入侧漏算（往返 3.01‰）/ `F8_STRICT` 双边（3.02‰） | F8，双口径并存 |
| 滑点 | 0.1% 双边（买 ×1.001 / 卖 ×0.999） | F8 |
| 单票上限 | 20% | F13 可调，RPA 审批才可放宽 |
| 单行业上限 | 30% | F13 可调（回测中尚未实施行业中性化） |
| 单日回撤阈值 | 3% 熔断，触发当日禁新开仓 | 结构性硬约束，不可调整 |
| 单笔风险 | ≤ 总资产 1% | 结构性硬约束，不可调整 |
| 持仓数 | 最多 10 只；实测平均 **3.6341** 只 | F13 / `bucket_risk_audit.csv` |
| gross / 杠杆 | gross≤1.0，默认禁融资 | F13 |
| 目标波动 | 年化 15% | F13 |
| 随机种子 | 编排默认 42；`factor_rev.py`=42、`threeway_fusion.py`=20261130 | 全局未统一 → `DATA_GAP`，已披露 |
| 训练 / OOS 切分 | 训练 2023；OOS 2024-01-01~2025-12-31（主切分）；walk-forward 另一套首 OOS 2023-02-13 | `configs/base.yaml` |
| 年化 | af=31.328975，rf=0，252 交易日 | `performance.csv` |

## 5. 输出物说明

| 输出物 | 内容 / 对应结论 |
|---|---|
| `outputs/report.json` | 聚合报告：口径卡 + 16 组合汇总 + 归因元信息 + DATA_GAP 清单。对应"能力 vs 红利"总裁决 |
| `outputs/metrics.csv` | 16 行 × 26 列，键 `factor`+`layer`；`sel_p_hac` 为能力显著性，`verdict` 为二分裁决，`risk_verdict` 固定 REJECT |
| `reports/cost_model/event_panel.csv` | 464 条事件面板：`ann_date / entry_date / exit_date / direction / strength / Surprise_Score / Purity_Score / Tail_Risk_Flag / mom20 / rev5 / vol20 / fwd_ret / entry_open / exit_open`。由 `cost_model_apply.py` 生成，是回测/归因的共同输入 |
| `reports/threeway_fusion/oos_pred_*.csv` | 5 个模型的 walk-forward 样本外预测：`TextOnly / TechOnly / Representation / Summation / Attentive`，466 条 OOS 预测。对应"三路融合是否优于单侧"结论 |
| `reports/factor_orthogonality/report.json` | 正交 alpha/t/R²、pooled 横截面、TechOnly 分解。对应"文本因子是否有增量贡献"结论 |
| `reports/full_backtest/performance.csv` | 8 因子 × L1/L2 的毛/净年化、Sharpe、MDD、胜率、成本拖累。对应"扣费后还能剩多少"结论 |
| `reports/param_matrix/grid_{A,B,C}_*.csv` | 三组 3×3=9 格敏感性矩阵：A 持有期×持仓数、B 单票权重×目标波动、C 佣金×滑点。对应"绩效是否依赖特定参数"结论 |
| `outputs/figures/`（32 张软链接） | `01_样本内外IC衰减.png` / `02_逐段OOS_IC稳定性.png` / `04_安慰剂分布.png` → 三路融合 IC 稳健性；`03_成本归因.png` / `04_成本拖累.png` / `07_成本毒打_毛净夏普哑铃图.png` → F8 成本结论；`01_净值曲线_基线与约束.png` / `02_绩效对比_L1与L2.png` / `06_单桶依赖诊断.png` → 风控约束效果；`05_参数矩阵_{A_hold,B_weight,C_comm}.png` → 敏感性矩阵；`attribution_stacked.png` → 归因分解 |

## 6. 预期结果对照表（本项目真实锚点，非示例）

| 指标 | 值 | 来源 |
|---|---|---|
| `t_surprise` 正交后 alpha（`MomRevVol`） | **+4.95%**（0.04954689），t=**1.28**（1.28404），R²=**0.650**（0.64953） | `factor_orthogonality/report.json` → `time_series_alpha` |
| 同口径 `t_surprise` 对 `TechOnly` | alpha +10.12%、t=1.56、R²=0.0032 | 同上 |
| 扣费前后 Sharpe（`direction`） | 毛 **0.6185** → 净 **0.4467** | `cost_model/with_cost/compare.csv` |
| 扣费前后 Sharpe（`strength` / `vol20`） | 0.8315→0.6181 / 1.2902→1.0796 | 同上 |
| 样本外 RankIC 均值 | TextOnly **−0.0222**、TechOnly **+0.0188**、Representation **+0.0172**、Summation **+0.0131**、Attentive **−0.0124** | `threeway_fusion/report.json` → `fusion.*.pooled.rankic_mean` |
| 敏感性矩阵 A（H×max_pos，9 格） | `direction` H=10/pos=5 → net Sharpe **−0.1027**；`strength` H=10/pos=5 → **+0.6095**；`mom20` H=10/pos=5 → **+1.4439** | `param_matrix/grid_A_hold_x_pos.csv` |
| 最大回撤（`direction` L1） | 毛 **−25.21%** / 净 **−27.14%** | `full_backtest/performance.csv` |
| 平均 Gross / 平均持仓数 | **0.2931** / **3.6341** 只 | `risk_constraints/bucket_risk_audit.csv` |
| 归因恒等式误差 | 3风格 / 4风格均 **5.55e-17** | `three_axes/meta.json` |
| 能力 HAC 显著性 | 16 组合全部不显著，min p=**0.1059** | `review/ability_vs_style_split.csv` |

> 上表是**基准值**。换环境复现时用 `repro_check.py` 自动比对这几类数字，容差 ±1e-6；差一点点不允许拍脑袋解释。

## 7. 已知坑 / 限制

| 坑 | 状态与证据 |
|---|---|
| OOS 仅 2 段 | F9.1 要求 ≥3 段，实际 2024/2025 两段 → `DATA_GAP`，全部【待验证】 |
| 229 只覆盖 / 幸存者偏差 | 事件池 229 只；宽基面板为当期成分快照，非历史点成分 |
| Attention 过拟合 | 门控 10 个可学参数，4 段 walk-forward 每段训练仅 217~579 条，`attn_mean` 在 **0.47~0.69** 间乱跳，学不到稳定权重（`threeway_fusion/结果说明.md` §3）。Attentive 的 pooled RankIC 为负（−0.0124） |
| 平均持仓 3.6341 只 | 前 10 只上限远未用满；单桶样本极小，组合分散度不足 |
| 原标注 prompt 不可得 | 规则重建复现率 Purity 仅 38.7%，跨年结论不等于原标注口径 |
| 无历史 PB/PE | BP 估值风格不可测；新浪当前 pb 有前视偏差，禁用 |
| L1 仓位序列缺失 | `bucket_risk_audit.csv` 仅含 L2 → L1 仓位择时不可算 |
| 申万 149/464 事后修订 | 无法还原"当日可知"行业分类版本 |
| 无流通股本 / 账户 P&L / 止损 | 换手率只能用代理；实盘基线 `BL-DEFAULT-001` 仍 `PENDING_USER_CONFIRM`，全部因子 REJECT |

---

# 三、换环境复现：怎么测才算"真复现"

## 方法（四步，不可跳过）

1. **新建干净虚拟环境**（venv 或 conda），**只装 `requirements.txt`**，不继承系统 site-packages：
   ```bash
   python3 -m venv /tmp/repro_venv
   /tmp/repro_venv/bin/pip install -r requirements.txt
   ```
2. **断网或只读数据快照**，从 01 跑到 05。用 `--offline` 跳过 `fetch_* / download_*`，直接复用已有快照；不要重新拉数（拉数会引入时点差异，测的不是同一件事）。
3. **自动比对关键数字，不是肉眼**：
   - 样本外 IC / RankIC（`threeway_fusion/report.json`）
   - 正交 alpha、t 值、R²（`factor_orthogonality/report.json`）
   - 最大回撤、平均 Gross、平均持仓数（`performance.csv`、`bucket_risk_audit.csv`）
   - 敏感性矩阵 9 格结果（`grid_A_hold_x_pos.csv`）
   - 全量回测 16 组合净收益/回撤/Sharpe、能力二分与 HAC、归因恒等式
4. **容差 ±1e-6**。超出即 FAIL；不允许"差一点点"拍脑袋解释。

一条命令完成第 2–4 步：

```bash
/tmp/repro_venv/bin/python3 scripts/core/repro_run.py \
  --baseline-dir /path/to/reports_snapshot
```

产物：`outputs/repro_check.json`（逐项 baseline / current / abs_diff / status）、`outputs/repro_run.json`（各步耗时与退出码）。退出码 0 = 全过，1 = 有失败。

## 实测结果

**2026-12-16 实测（已执行，非示例）**

```bash
# 1) 干净环境：只装 requirements，确认与受管 venv 相同版本
python3 -m venv /tmp/repro_venv_20261216
/tmp/repro_venv_20261216/bin/pip install -r requirements.txt
#    → PIP_EXIT=0；Python 3.13.12 / pandas 3.1.0 / numpy 2.5.4

# 2) 换环境前把 reports/ 只读快照存好（注意 --baseline-dir 要指向 reports 目录本身）
cp -R reports /tmp/repro_baseline_20261216/

# 3) 一条命令：断网只读快照，01→05，自动比对
/tmp/repro_venv_20261216/bin/python3 scripts/core/repro_run.py \
  --baseline-dir /tmp/repro_baseline_20261216/reports
```

| 实测项 | 结果 |
|---|---|
| 执行步骤 | 10 步（01 离线列示 + 02–05 共 9 个计算步骤），**全部 exit=0** |
| 总耗时 | **35.25 秒** |
| 自动比对 | **180 / 180 PASS，0 FAIL**，容差 ±1e-6 |
| 最大绝对误差 | **0.0**（逐项精确一致，不是"差一点点"） |
| 正交锚点 | alpha `0.04954689045810623`、t `1.2840351601297626`、R² `0.6495322374353654` — diff 全 0 |
| Sharpe 锚点 | `direction` 毛 `0.6184811091639654` — diff 0 |
| 持仓锚点 | 平均持仓 `3.6341463414634148` 只 — diff 0 |
| 9 格矩阵锚点 | `mom20` H=10/pos=5 → `1.443933289393271` — diff 0 |
| RankIC 锚点 | TechOnly pooled `0.01877413570900415` — diff 0 |
| 覆盖类别 | 正交 alpha/t/R²、扣费前后 Sharpe、16 组合净收益/回撤/Sharpe、8×9 敏感性矩阵、三路融合 RankIC、平均持仓/Gross、能力 HAC 与归因恒等式 |

**判定**：换环境成立，真复现。证据是逐项机器比对结果 `outputs/repro_check.json`（180 条 key，baseline/current/abs_diff/status）与 `outputs/repro_run.json`（各步耗时与退出码），不是肉眼扫一遍。

**注意**：`--baseline-dir` 必须指向快照里的 `reports/` 目录本身（`<BASELINE_SNAPSHOT>/reports`），不是它的父目录。首次试跑因传成父目录报 `FileNotFoundError`，修正路径后重跑通过——这是路径输入错误，不是环境问题，如实留痕。

## 便携版：解压即可执行（2026-12-16）

构建脚本 `scripts/build_portable.py <输出目录>`。产物 zip 内嵌全部运行时，双击 `一键运行.command` 或 `./run.sh` 即可跑，**不用装 Python、不用 pip install、不用改路径**。

| 项 | 值 |
|---|---|
| 内嵌解释器 | CPython 3.13.12 本体（147MB），用 `PYTHONHOME` 按自身位置解析 `sys.prefix`，可重定位 |
| 内嵌依赖 | 按 `requirements.txt` 递归解析 `Requires-Dist` 后复制 44 包 / 49 顶层目录 / 6 顶层文件（544MB）；剔除 pymupdf、onnxruntime、imageio_ffmpeg 等无关包 |
| 基准快照 | `baseline/reports`（12MB，175 文件），与当前 `reports/` 独立，比对不自证 |
| 入口 | `run.sh`（离线一键复现，推荐）/ `run_all.sh`（联网完整 01–05）/ `一键运行.command`（macOS 双击） |
| 实测 | 打包后解压到全新目录重跑：10 步全 exit=0，**180/180 PASS**，最大误差 0.0 |
| 边界 | 运行时绑定 macOS arm64；换架构需在目标机用构建脚本重建。`run_all.sh` 仍受下节 DATA_GAP 限制，不补原始数据 |

**口径修正**：下节"不要指望解压即可执行"指**联网重建原始快照的步骤**（第二周/第五周数据未入仓），不是指本便携版。便携版解决运行时、依赖、路径三件事，不改变任何 DATA_GAP 事实。

---

# 四、目录结构与模块映射

```text
project/
├── README.md / requirements.txt
├── configs/base.yaml
├── data/raw/ · data/processed/         # processed 为软链接视图，物理目录仍在 data/ 根
├── scripts/01–05_*.py                  # 薄编排入口，默认 --list 只列不跑
├── scripts/core/                        # 33 个原研究脚本 + 编排/复现/聚合辅助
├── outputs/report.json · metrics.csv · figures/
├── notebooks/demo_outputs.ipynb         # 演示，不承担生产
├── reports/                             # 权威研究明细（175 文件）
├── monitor/                             # 模块 E 盯盘（独立，不在 01–05 内）
└── notes/                               # 6 份研究方法经验笔记
```

| 模块 | 角色 | 入口 | 核心原脚本 |
|---|---|---|---|
| A 数据接入 | 数据员 | 01 | `fetch_broad_panel_sina.py`、`fetch_cninfo_text.py`、`yjyg_parse.py`、`label_all_yjyg.py` |
| B 因子研究 | 因子研究员 | 02 | `factor_rev.py`、`threeway_fusion.py`、`broad_factor_test.py`、`param_matrix.py` |
| C 策略回测 | 回测工程师 | 03 | `backtest_factors.py`、`backtest_with_cost.py`、`full_backtest.py` |
| D 风控与仓位 | 风控官（VETO） | 04 | `cost_model.py`、`cost_model_apply.py`、`risk_constraints.py` |
| E 盯盘 | 盯盘员 | `monitor/` | `data_feed.py`、`indicators.py`、`tasks.py` |
| F 复盘归因 | 复盘员 | 05 | `three_axes_attribution.py`、`orthogonal_attribution.py`、`review_ability_vs_style.py` |
| G 多智能体 | 协同调度 | 用户级 skill | `quant-research-dispatch-hub`（只路由/分派/裁决） |

**偏离说明**：目标结构里 `scripts/` 只有 5 个文件，实际多了 `core/`。33 个原脚本之间 6 处同目录 import；压成 5 个文件等于毁掉可复现性。5 个编号文件是编排入口，不是重写实现。`data/processed/` 是软链接视图，不改原文件。

**路径策略（2026-12-16 修订）**：仓库内不再写死绝对路径。所有 Python 脚本用 `Path(__file__).resolve().parents[2]`（脚本在 `scripts/core/`）或 `parents[1]`（`monitor/`）推导项目根；`configs/base.yaml` 的 `project_root` 为 `"."`，Python 用 `python3`。历史报告与 JSON 中的路径元数据同步改为仓库相对路径或 `<REPO_ROOT>` 占位符。**换环境不需要改路径**：已在一个全新目录用干净 venv 复跑 01–05，180/180 项 PASS，最大误差 0.0。

**DATA_GAP（原始数据未入仓）**：第二周 / 第五周原始快照不在仓库里。相关脚本已改为可配置入口——`label_all_yjyg.py` 读环境变量 `YJYG_SRC_DIR`（默认 `data/raw/week2`），`fetch_cninfo_text.py` 用 `--src`（默认 `data/raw/data_full.parquet`），`fusion_factor_event_study.py` 用 `--label-dir`（默认 `data/raw/week5`）。要跑这几步，先按自己的数据位置传参；**便携版的离线复现不依赖这几步，但 `run_all.sh` 遇到它们仍会按脚本逻辑报错或跳过，不静默填充**。

# 五、硬规则

1. 事实与【判断】分离；数字可追溯到字段或计算式。
2. `DATA_GAP` 禁止静默填充；禁止用"市场情绪不好"等不可证伪表述解释亏损。
3. 反过拟合未过只标【待验证】，不得称有效。
4. 交易成本必须计入；未计成本的净值视为无效输出。
5. 信号只用 T-1 及以前信息；未来函数结果不得进入候选池。
6. 报告禁止直接给加仓/减仓建议；仓位调整走模块 D 风控流程。
7. 任何报告在结论前必须有口径与术语表——本 README 第 0、1 节即范例。
