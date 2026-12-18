# -*- coding: utf-8 -*-
"""盯盘调度器全局配置。

口径来源：
- F1 涨跌幅/涨停阈值、F3 连板数、F4 晋级率：quant-research-dispatch-hub/references/formulas.md
- F12 炸板率、F13 盯盘方向分、F14 市场温度：本系统新增口径（已增补至平台 formulas.md，
  定义与数字示例见 ~/.workbuddy/skills/a-share-monitor-scheduler/references/formulas-monitor.md）
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

# ---------------- 路径 ----------------
WORKSPACE = Path(__file__).resolve().parents[1]
REPORTS_DIR = WORKSPACE / "reports"
STATE_DIR = WORKSPACE / "state"
CACHE_DIR = STATE_DIR / "cache"
POSITIONS_FILE = STATE_DIR / "positions.json"
HISTORY_FILE = STATE_DIR / "indicators_history.jsonl"
DRIFT_FILE = STATE_DIR / "drift_state.json"
SKIP_LOG = STATE_DIR / "skip_log.jsonl"

# ---------------- F1 涨跌停阈值（按板块） ----------------
LIMIT_MAIN = 0.10   # 沪深主板
LIMIT_STAR = 0.20   # 创业板(300/301)/科创板(688)
LIMIT_BSE = 0.30    # 北交所(43/83/87/92 开头)
LIMIT_ST = 0.05     # 沪深主板 ST 股（双创/北交所 ST 不降档）

# F1 应用细则（ rounding 一致性 ）：
# 交易所涨停价 = round(前收盘 × (1+L), 2)（四舍五入，ROUND_HALF_UP）。
# 例：前收 8.42 → 涨停价 9.26，收盘 9.26 即涨停，但 pct_chg = 9.26/8.42-1 = 9.9762% < 10%。
# 故判定采用「价格法优先、pct 法等价校验」：close == 涨停价 OR pct_chg >= L。
F1_PCT_EPS = 1e-9


def is_st(name: str) -> bool:
    """ST/*ST 判定（名称含 ST）。"""
    n = str(name or "").upper()
    return "ST" in n


def board_label(code: str, name: str = "") -> str:
    """返回板块标签（用于报告展示）。"""
    c = str(code).zfill(6)
    if c[:2] in ("43", "83", "87", "92") or c[0] in ("4", "8"):
        return "北交所"
    if c.startswith("688"):
        return "科创板"
    if c.startswith(("300", "301")):
        return "创业板"
    if c.startswith(("600", "601", "603", "605")):
        return "沪市主板"
    if c.startswith(("000", "001", "002", "003")):
        return "深市主板"
    return "其他"


def limit_pct(code: str, name: str = "") -> float:
    """F1 阈值 L：主板 10% / 双创 20% / 北交所 30% / 主板 ST 5%。"""
    c = str(code).zfill(6)
    if c[:2] in ("43", "83", "87", "92") or c[0] in ("4", "8"):
        return LIMIT_BSE
    if c.startswith(("300", "301", "688")):
        return LIMIT_STAR
    if is_st(name):
        return LIMIT_ST
    return LIMIT_MAIN


def limit_price(prev_close, pct: float) -> Decimal:
    """交易所涨/跌停价（四舍五入到分）。"""
    d = (Decimal(str(prev_close)) * (Decimal("1") + Decimal(str(pct)))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return d


# ---------------- F13 盯盘方向分（新增口径） ----------------
# 方向分 D = 100 × (0.40×L + 0.30×P + 0.20×H − 0.10×Z)
#   L = min(涨停家数/80, 1)        涨停广度
#   P = 总晋级率（T-1 静态名单 → T 收盘仍涨停家数 / 名单家数，F4 口径）
#   H = min(最高连板天数/7, 1)     梯队高度
#   Z = 炸板率（F12）
# 数字示例：涨停家数=64 → L=0.8；T-1 名单 50 只、T 日仍涨停 25 只 → P=0.5；
#           最高连板=5 → H=5/7；炸板率=0.25
#   D = 100×(0.4×0.8 + 0.3×0.5 + 0.2×0.714286 − 0.1×0.25) = 58.7857
DIR_W_LU = 0.40
DIR_W_PROMO = 0.30
DIR_W_HEIGHT = 0.20
DIR_W_ZB = 0.10
DIR_LU_FULL = 80        # 涨停广度归一基准
DIR_HEIGHT_FULL = 7     # 梯队高度归一基准
DIR_EXAMPLE = {
    "lu_count": 64, "prev_list": 50, "still_zt": 25, "max_height": 5, "zb_rate": 0.25,
}
DIR_EXAMPLE_EXPECTED = 58.7857  # 与公式一致才允许输出（P0 规则 3 自检）

# ---------------- F14 市场温度（新增口径） ----------------
# 温度 Temp = 100 × (0.50×B + 0.30×L + 0.20×(1−Z))
#   B = 上涨家数/(上涨+下跌家数)   市场宽度
#   L = min(涨停家数/80, 1)        涨停广度
#   Z = 炸板率（F12）
# 数字示例：上涨 2800、下跌 1800 → B=0.608696；涨停 64 → L=0.8；炸板率 0.25
#   Temp = 100×(0.5×0.608696 + 0.3×0.8 + 0.2×0.75) = 69.4348
TMP_W_BREADTH = 0.50
TMP_W_LU = 0.30
TMP_W_NOTZB = 0.20
TMP_EXAMPLE = {"up": 2800, "down": 1800, "lu_count": 64, "zb_rate": 0.25}
TMP_EXAMPLE_EXPECTED = 69.4348

# ---------------- F4 晋级率样本门禁 ----------------
PROMO_MIN_DENOM = 20  # 分母 < 20 只 → 输出「样本不足(n=)」，不得给百分比

# ---------------- 模型执行精度（口径漂移） ----------------
DRIFT_THRESHOLD = 2    # 连板家数口径偏差阈值（只）
DRIFT_CONSEC = 2       # 连续漂移日数 → 触发【可信度降级】
DRIFT_RECOVER = 2      # 连续无漂移日数 → 解除降级

# ---------------- 风控默认参数（模块 D，可在 positions.json 覆盖） ----------------
RISK_STOP_LOSS = 0.08      # 止损幅度（相对成本价）
RISK_SINGLE_MAX = 0.20     # 单票仓位上限（占总资产）
RISK_TOTAL_MAX = 0.80      # 总仓位上限
RISK_HIGH_BOARD = 4        # 连板 >= 5（即 > RISK_HIGH_BOARD）仅观察、禁止开仓
RISK_ZB_HIGH = 0.35        # 炸板率 >= 35% → 禁止新开仓
RISK_ZB_WARN = 0.25        # 炸板率 >= 25% → 降档提示
RISK_DIR_LOW = -10.0       # 方向分 <= -10 → 禁止新开仓
RISK_TEMP_LOW = 20.0       # 温度 <= 20 → 防守档

# ---------------- 尾盘指令条件阈值（条件判定，非下单信号） ----------------
OPEN_DIR_MIN = 20.0        # 开仓条件：方向分 >= 20
OPEN_ZB_MAX = 0.25         # 开仓条件：炸板率 <= 25%
OPEN_MIN_HEIGHT = 3        # 开仓条件：最高连板 >= 3
REDUCE_ZB_MIN = 0.35       # 减仓条件：炸板率 >= 35%
REDUCE_DIR_MAX = -10.0     # 减仓条件：方向分 <= -10
REDUCE_HEIGHT_MAX = 2      # 减仓条件：最高连板 <= 2（高度坍塌）

# ---------------- 选股/弱转强参数 ----------------
CAND_MAX_BOARD = 4             # 候选池连板上限
CAND_FIRST_SEAL_CUTOFF = "100000"  # 首板池：首次封板时间 <= 10:00
CAND_MIN_SEAL_FUND = 5e7       # 首板池：封板资金 >= 5000 万
CAND_TOP_N = 10                # 各池取前 N
WEAK_MIN_PCT = 8.0             # 弱转强观察：T-1 炸板 且 收盘涨幅 >= 8%
WEAK_MIN_AMOUNT = 5e8          # 弱转强观察：T-1 成交额 >= 5 亿
WEAK_CONFIRM_PCT = 3.0         # 盘中确认：10:25 时涨幅 >= +3% 记为弱转强迹象

# ---------------- 数据拉取参数 ----------------
KLINE_LOOKBACK_DAYS = 150      # K 线回溯自然日（覆盖连板判定）
HTTP_TIMEOUT = 15
HTTP_RETRY = 3
KLINE_SLEEP = 0.12             # 逐只 K 线拉取间隔（秒）

# A 股交易时段（GMT+8）
TRADE_OPEN = "09:30"
TRADE_CLOSE = "15:00"
