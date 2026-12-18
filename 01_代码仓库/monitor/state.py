# -*- coding: utf-8 -*-
"""状态层：持仓配置 / 指标历史 / 时点快照缓存 / 漂移状态 / 跳过日志。

设计原则：
- 所有状态文件带 as-of 时间戳，跨任务结转必须显式标注来源与生成时间，
  禁止用前一日数值静默填充当日失败接口（P1 规则）。
- 历史记录只追加，不修改。
"""
import json
from pathlib import Path
from typing import Optional

from . import config as C


def _ensure_dirs():
    C.STATE_DIR.mkdir(parents=True, exist_ok=True)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- 持仓 ----------------
POSITIONS_TEMPLATE = {
    "_readme": ("持仓配置文件。holdings 为空 = 当前无持仓。字段：code(6位字符串) / name / "
                "shares(股数) / cost(成本价) / stop_loss(止损价，缺失将在风控检查中标记"
                "「无止损」违规) / open_date。cash=可用资金；total_assets=总资产(留 null 按 "
                "cash+持仓市值 自动计算)。修改后重启任务即可生效。"),
    "as_of": "",
    "cash": 0,
    "total_assets": None,
    "holdings": [],
}


def ensure_positions_file() -> None:
    _ensure_dirs()
    if not C.POSITIONS_FILE.exists():
        C.POSITIONS_FILE.write_text(json.dumps(POSITIONS_TEMPLATE, ensure_ascii=False, indent=2),
                                    encoding="utf-8")


def load_positions() -> tuple:
    """返回 (positions: dict|None, error: str|None)。

    文件缺失或 JSON 损坏 → (None, error)（调用方按 DATA_GAP 处理）；
    holdings 为空列表 → (dict, None)（有效空配置，非数据缺口）。
    """
    _ensure_dirs()
    if not C.POSITIONS_FILE.exists():
        return None, (f"DATA_GAP: [持仓文件 {C.POSITIONS_FILE.name}] | 影响范围: 持仓风险提示/"
                      f"尾盘指令个股层 | 已尝试: 读取 state/positions.json | "
                      f"建议补充: 按模板创建持仓配置")
    try:
        data = json.loads(C.POSITIONS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "holdings" not in data:
            raise ValueError("缺少 holdings 字段")
        return data, None
    except Exception as e:  # noqa: BLE001
        return None, (f"DATA_GAP: [持仓文件解析失败] | 影响范围: 持仓风险提示/尾盘指令个股层 | "
                      f"已尝试: json.loads | 建议补充: 修复 JSON 格式 ({e})")


# ---------------- 指标历史（只追加） ----------------
def append_history(record: dict) -> None:
    _ensure_dirs()
    with open(C.HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_history(limit: int = 60) -> list:
    if not C.HISTORY_FILE.exists():
        return []
    rows = []
    with open(C.HISTORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:]


def get_record(date: str) -> Optional[dict]:
    """取某日期最后一条历史记录（通常来自 15:30 盘后复盘）。"""
    rec = None
    for r in read_history(limit=400):
        if r.get("date") == date:
            rec = r
    return rec


# ---------------- 时点快照缓存（如 10:25 → 11:30 锚点结转） ----------------
def save_snapshot(date: str, key: str, payload: dict) -> None:
    _ensure_dirs()
    d = C.CACHE_DIR / date
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_snapshot(date: str, key: str) -> Optional[dict]:
    p = C.CACHE_DIR / date / f"{key}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def save_pools(date: str, pools: dict) -> None:
    """缓存某日池数据 + 复核结果，供次日 07:00/08:30 任务结转（as-of 标注由调用方写）。"""
    save_snapshot(date, "pools", pools)


def load_pools(date: str) -> Optional[dict]:
    return load_snapshot(date, "pools")


# ---------------- 漂移状态 ----------------
def load_drift() -> dict:
    if not C.DRIFT_FILE.exists():
        return {}
    try:
        return json.loads(C.DRIFT_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def save_drift(state: dict) -> None:
    _ensure_dirs()
    C.DRIFT_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------- 跳过日志（非交易日等） ----------------
def append_skip_log(entry: dict) -> None:
    _ensure_dirs()
    with open(C.SKIP_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
