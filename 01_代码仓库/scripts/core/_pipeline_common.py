#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""编排层公共逻辑（2026-12-16 新增，非原研究脚本）。

职责：读 configs/base.yaml → 打印口径卡 → 列出/干跑/执行 scripts/core/ 下的原研究脚本。
不重算任何指标、不改研究逻辑、不生成交易信号。

用法：每个 0N_*.py 入口定义 STEPS 后调用 run_stage()。
默认行为是 --list（只列不跑），避免误触发昂贵的数据拉取或覆盖已有报告。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT / "scripts" / "core"
CONFIG = PROJECT / "configs" / "base.yaml"
OUTPUTS = PROJECT / "outputs"


def load_config() -> dict:
    if not CONFIG.exists():
        raise FileNotFoundError(f"缺配置: {CONFIG}")
    with CONFIG.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def calibration_lines(cfg: dict) -> list[str]:
    """口径卡：每次运行都前置打印，禁止让用户逐个追问。"""
    c = cfg["cost_model"]
    o = cfg["oos"]
    r = cfg["risk"]
    a = cfg["annualization"]
    s = cfg["random_seed"]
    lines = [
        "── 口径卡（来源 configs/base.yaml）" + "─" * 46,
        f"样本: OOS {o['primary_split']} 起，{len(o['periods'])} 段 / {o['n_events']} 事件 / {o['n_buckets']} 桶"
        f" | 需要≥{o['required_min_segments']} 段，实际 {o['actual_segments']} 段 → {o['segment_status']}",
        f"成本: 佣金 {c['commission_rate']:.6f}（最低 ¥{c['commission_min_cny']:.2f}）"
        f" + 印花税(卖) {c['stamp_tax_rate']:.6f} + 过户费 {c['transfer_fee_rate']:.6f}"
        f" + 滑点 {c['slippage_rate']:.4f} 双边",
        f"过户费口径: 主 {c['transfer_fee_mode']}（往返 {c['round_trip_bps_example']:.2f}‰）"
        f" / 对照 {c['alternate_mode']}（{c['round_trip_bps_strict']:.2f}‰）— 裁决前不得静默选边",
        f"年化: factor={a['factor_from_research']:.6f}（{a['factor_definition']}），rf={a['risk_free_rate']}",
        f"随机种子: 编排默认 {s['orchestration_default']}；{s['status']}",
        f"风控: 单笔≤{r['structural']['per_trade_risk_max']:.0%}，单日回撤≤{r['structural']['daily_drawdown_limit']:.0%}，"
        f"最多 {r['adjustable']['max_positions']} 只，单票≤{r['adjustable']['max_single_weight']:.0%}，"
        f"行业≤{r['adjustable']['max_sector_exposure']:.0%}，gross≤{r['adjustable']['gross_cap']:.1f}，"
        f"目标波动 {r['adjustable']['target_annual_vol']:.0%}",
        f"裁决: {r['current_verdict']} | {cfg['output']['advice_policy']}",
        "─" * 66,
    ]
    return lines


def _resolve(step: dict) -> Path:
    path = CORE / step["file"]
    if not path.exists():
        raise FileNotFoundError(f"脚本缺失: {path}")
    return path


def run_stage(title: str, subtitle: str, steps: list[dict]) -> int:
    """steps: [{'file','desc','status'}]，status ∈ active|blocked|dep。"""
    cfg = load_config()
    print(f"\n=== {title} ===")
    print(subtitle)
    for line in calibration_lines(cfg):
        print(line)

    parser = argparse.ArgumentParser(description=title)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="只列步骤（默认行为）")
    mode.add_argument("--run", action="store_true", help="真正执行（默认只列不跑）")
    mode.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    parser.add_argument("--step", help="只处理文件名包含该子串的步骤")
    parser.add_argument("--include-blocked", action="store_true", help="连已阻断步骤一起尝试")
    parser.add_argument("--offline", action="store_true",
                        help="只读快照模式：跳过 fetch_*/download_* 步骤，用已有数据快照跑纯计算步骤")
    args = parser.parse_args()

    selected = [s for s in steps if not args.step or args.step in s["file"]]
    if not selected:
        print(f"[WARN] 没有匹配 --step={args.step!r} 的步骤")
        return 2

    active = [s for s in selected if s["status"] == "active"]
    blocked = [s for s in selected if s["status"] == "blocked"]
    deps = [s for s in selected if s["status"] == "dep"]
    skipped = []
    if args.offline:
        keep = []
        for s in active:
            if s["file"].startswith(("fetch_", "download_")):
                skipped.append(s)
            else:
                keep.append(s)
        active = keep

    print(f"\n可执行步骤 {len(active)} / 阻断 {len(blocked)} / 依赖模块 {len(deps)}"
          f" / 离线跳过 {len(skipped)}")
    for s in active:
        print(f"  [RUN ] {s['file']:<44} {s['desc']}")
    for s in skipped:
        print(f"  [SKIP_SNAPSHOT] {s['file']:<32} 离线模式跳过联网拉取")
    for s in blocked:
        print(f"  [BLOCKED] {s['file']:<40} {s['desc']}")
    for s in deps:
        print(f"  [DEP ] {s['file']:<44} {s['desc']}（被其他脚本 import，不单独执行）")

    if not args.run and not args.dry_run:
        print("\n[INFO] 默认只列不跑。加 --run 执行，--dry-run 打印命令，--step 限定单步。")
        return 0

    todo = list(active) + (list(blocked) if args.include_blocked else [])
    failed = []
    for s in todo:
        path = _resolve(s)
        cmd = [sys.executable, str(path)]
        print(f"\n$ {' '.join(cmd)}")
        if args.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(PROJECT)).returncode
        print(f"[exit={rc}] {s['file']} 耗时 {time.time() - t0:.1f}s")
        if rc != 0:
            failed.append(s["file"])

    if failed:
        print(f"\n[FAIL] {len(failed)} 步失败: {', '.join(failed)}")
        return 1
    print(f"\n[OK] {len(todo)} 步完成（{'干跑' if args.dry_run else '实跑'}）")
    return 0
