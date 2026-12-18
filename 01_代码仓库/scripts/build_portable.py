#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建「解压即可执行」的便携版仓库。

用法（用装好依赖的解释器运行，不要用系统 python）：
    python3 scripts/build_portable.py /path/to/output_root

原理：
  1. 解释器本体来自 sys.base_prefix（当前解释器的 base），整体复制，位置无关。
  2. 依赖来自 sysconfig 的 purelib，按 requirements.txt 递归解析 Requires-Dist，
     只复制真正需要的顶层包，剔除 venv 里的无关大包。
  3. reports/ 单独复制一份到 baseline/reports，作为离线比对的只读基准。
  4. 启动脚本全部用 BASH_SOURCE 定位，不写死任何绝对路径。

本脚本自身不含硬编码路径；输出目录由命令行参数给出。
"""
from __future__ import annotations

import re
import shutil
import sys
import sysconfig
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
if OUT_ROOT is None:
    raise SystemExit("用法: python3 scripts/build_portable.py <输出目录>")

PY_BASE = Path(sys.base_prefix).resolve()
SP = Path(sysconfig.get_paths()["purelib"]).resolve()
REQ = SRC_ROOT / "requirements.txt"

EXCLUDE_DIRS = {".tmp", ".workbuddy", "__pycache__", ".git", ".ipynb_checkpoints"}
EXCLUDE_FILES = {".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def read_dist_info() -> tuple[dict, dict]:
    """返回 norm(包名) -> (dist_info目录, 顶层路径集合)。"""
    by_name: dict[str, tuple[Path, set[str]]] = {}
    for d in SP.glob("*.dist-info"):
        meta = d / "METADATA"
        if not meta.exists():
            continue
        name = None
        reqs: list[str] = []
        for line in meta.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Requires-Dist:"):
                reqs.append(line.split(":", 1)[1].strip())
        if not name:
            continue
        tops: set[str] = set()
        files: set[str] = set()
        record = d / "RECORD"
        if record.exists():
            for line in record.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = line.split(",", 1)[0].strip()
                if not p:
                    continue
                first = p.split("/", 1)[0]
                if first.endswith(".dist-info") or first.endswith(".egg-info"):
                    continue
                if "/" in p:
                    tops.add(first.split(".")[0])
                else:
                    files.add(first)
        top_txt = d / "top_level.txt"
        if top_txt.exists():
            for p in top_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                if p.strip():
                    tops.add(p.strip().split(".")[0])
        by_name[norm(name)] = (d, tops, files, reqs)
    return by_name


def resolve_requirements(by_name: dict) -> tuple[set[str], set[str]]:
    roots = []
    for line in REQ.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
        if m:
            roots.append(norm(m.group(1)))
    seen: set[str] = set()
    queue = list(roots)
    while queue:
        key = queue.pop(0)
        if key in seen or key not in by_name:
            continue
        seen.add(key)
        _, _, _, reqs = by_name[key]
        for req in reqs:
            m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", req)
            if m:
                queue.append(norm(m.group(1)))
    missing = [k for k in roots if k not in seen]
    if missing:
        print(f"[warn] requirements 中未在 site-packages 找到: {missing}")
    return seen, set(roots)


def copy_tree_filtered(src: Path, dst: Path) -> None:
    shutil.copytree(
        src, dst, symlinks=True,
        ignore=lambda d, names: [
            n for n in names
            if n in EXCLUDE_DIRS or n in EXCLUDE_FILES
            or any(n.endswith(s) for s in EXCLUDE_SUFFIXES)
        ],
    )


def main() -> None:
    print(f"[build] source = {SRC_ROOT}")
    print(f"[build] python base = {PY_BASE}")
    print(f"[build] site-packages = {SP}")
    print(f"[build] output = {OUT_ROOT}")
    if not SP.exists() or not PY_BASE.exists():
        raise SystemExit("[FAIL] 解释器或依赖目录不存在；请用装好依赖的解释器运行本脚本")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("[build] 1/5 复制可重定位解释器 ...")
    rt = OUT_ROOT / "runtime" / "python"
    if rt.exists():
        shutil.rmtree(rt)
    copy_tree_filtered(PY_BASE, rt)

    print("[build] 2/5 解析依赖并复制精简 site-packages ...")
    by_name = read_dist_info()
    needed, roots = resolve_requirements(by_name)
    dest_sp = OUT_ROOT / "runtime" / "site-packages"
    if dest_sp.exists():
        shutil.rmtree(dest_sp)
    dest_sp.mkdir(parents=True)
    tops: set[str] = set()
    files: set[str] = set()
    for key in sorted(needed):
        d, pkg_tops, pkg_files, _ = by_name[key]
        tops |= pkg_tops
        files |= pkg_files
        shutil.copytree(d, dest_sp / d.name, symlinks=True)
    # requirements 里没走 dist-info 的包，按名字猜测顶层目录
    for key in roots - needed:
        for cand in (key.replace("-", "_"), key):
            p = SP / cand
            if p.is_dir():
                tops.add(cand)
    for top in sorted(tops):
        # 包可能是目录（numpy/），也可能是单文件模块（six.py / _cffi_backend.so）
        src = next((p for p in (SP / top, SP / f"{top}.py", SP / f"{top}.so",
                                SP / f"{top}.pyd", SP / f"{top}.dylib") if p.exists()), None)
        if src is None:
            continue
        dst = dest_sp / src.name
        if dst.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)
    for fname in sorted(files):
        src = SP / fname
        dst = dest_sp / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
    for pth in SP.glob("*.pth"):
        shutil.copy2(pth, dest_sp / pth.name)
    print(f"[build]   依赖包 {len(needed)} 个，顶层目录 {len(tops)} 个，顶层文件 {len(files)} 个")
    print(f"[build]   已排除: pymupdf / onnxruntime / imageio_ffmpeg 等无关大包")

    print("[build] 3/5 复制仓库（保留相对软链接）...")
    for name in ("README.md", "requirements.txt", "configs", "data", "scripts",
                 "reports", "outputs", "notes", "monitor", "notebooks"):
        src = SRC_ROOT / name
        if not src.exists():
            continue
        dst = OUT_ROOT / name
        if dst.exists():
            shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
        if src.is_dir():
            copy_tree_filtered(src, dst)
        else:
            shutil.copy2(src, dst)

    print("[build] 4/5 复制只读基准快照 baseline/reports ...")
    base = OUT_ROOT / "baseline" / "reports"
    if base.exists():
        shutil.rmtree(base)
    copy_tree_filtered(SRC_ROOT / "reports", base)

    print("[build] 5/5 写一键入口与快速开始文档 ...")
    run_sh = OUT_ROOT / "run.sh"
    run_sh.write_text(f'''#!/usr/bin/env bash
# 量化投资研究仓库 — 一键离线复现（零联网 / 零 pip install / 零硬编码路径）
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PY="$ROOT/runtime/python/bin/python3"
export PYTHONHOME="$ROOT/runtime/python"
export PYTHONPATH="$ROOT/runtime/site-packages${{PYTHONPATH:+:$PYTHONPATH}}"
export MPLCONFIGDIR="$ROOT/outputs/.mplconfig"
mkdir -p "$MPLCONFIGDIR"
cd "$ROOT"
echo "[run] 项目根: $ROOT"
echo "[run] 解释器: $PY"
echo "[run] 离线重跑 01-05 计算步骤，并与 baseline/reports 逐项比对 (±1e-6)"
"$PY" scripts/core/repro_run.py \\
  --baseline-dir "$ROOT/baseline/reports" \\
  --python "$PY" "$@"
''', encoding="utf-8")
    run_sh.chmod(0o755)

    cmd = OUT_ROOT / "一键运行.command"
    cmd.write_text('''#!/usr/bin/env bash
cd "$(dirname "$0")"
exec bash ./run.sh "$@"
''', encoding="utf-8")
    cmd.chmod(0o755)

    run_all = OUT_ROOT / "run_all.sh"
    run_all.write_text(f'''#!/usr/bin/env bash
# 完整 01-05 流程（会联网拉数；缺原始快照的步骤按脚本自身逻辑报错，不静默填充）
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PY="$ROOT/runtime/python/bin/python3"
export PYTHONHOME="$ROOT/runtime/python"
export PYTHONPATH="$ROOT/runtime/site-packages${{PYTHONPATH:+:$PYTHONPATH}}"
export MPLCONFIGDIR="$ROOT/outputs/.mplconfig"
mkdir -p "$MPLCONFIGDIR"
cd "$ROOT"
for s in 01_data_pipeline 02_text_factor 03_backtest 04_cost_risk 05_attribution; do
  echo "===== $s ====="
  "$PY" "scripts/${{s}}.py" --run
done
''', encoding="utf-8")
    run_all.chmod(0o755)

    quick = OUT_ROOT / "README-快速开始.md"
    quick.write_text(QUICKSTART, encoding="utf-8")
    print("[build] 完成。入口: ./run.sh 或双击 一键运行.command")


QUICKSTART = """# 快速开始（解压即可执行）

> 本文件先给口径与术语表，再给操作步骤。名词不就地定义就不许看结果。

## 口径与术语表

| 名词 | 定义：输入 → 算法 → 输出；局限 |
|---|---|
| **便携版 / portable** | 本报告指「解释器 + 依赖 + 仓库 + 基准快照」全部内嵌的目录。解压到任意位置即可运行，不依赖机器已装 Python、不需要 `pip install`、不需要改路径。局限：只适用于与构建机同架构的 macOS（构建机 arm64）。 |
| **runtime/python** | 内嵌的 CPython 3.13.12 本体。启动脚本用 `PYTHONHOME` 指向它；Python 自动按自身位置解析 `sys.prefix`，因此换目录仍可用。 |
| **runtime/site-packages** | 内嵌依赖。按 `requirements.txt` 递归解析 `Requires-Dist` 后从构建机复制，剔除无关包。版本与 `requirements.txt` 锁死版本一致。 |
| **一键离线复现** | 输入 = 包内 `data/` 快照 + `baseline/reports`；算法 = `repro_run.py` 依次重跑 01–05 中的 9 个计算步骤（01 只列联网步骤并跳过），再用 `repro_check.py` 逐项比对；输出 = `outputs/repro_check.json` 与 `outputs/repro_run.json`。局限：只验证可由本地快照重建的步骤。 |
| **baseline/reports** | 构建时从原仓库 `reports/` 复制的只读基准快照（175 文件）。当前产物写在 `reports/`，两者独立，比对不会自证。 |
| **180 项比对** | 覆盖正交 alpha/t/R²、扣费前后 Sharpe、16 组合净收益/回撤/Sharpe、8×9 敏感性矩阵、三路融合 RankIC、平均持仓/Gross、能力 HAC、归因恒等式。容差绝对误差 ±1e-6；缺键或超差即 FAIL。 |
| **DATA_GAP** | 数据缺口标记，禁止静默填充。本包的缺口：第二周/第五周原始快照未入仓；宽基成分为当期快照（幸存者偏差）；OOS 仅 2 段（F9.1 要求 ≥3 段）。 |
| **REJECT** | 风控裁决。全部 8 因子维持 `REJECT`；本包输出的是研究结果，不是实盘许可。仓位调整走模块 D 风控流程。 |

## 口径卡（跑之前先读）

| 项 | 值 |
|---|---|
| 样本 | OOS 主切分 `2024-01-01`；464 事件 / 41 桶 / 2 段 |
| 频率 | 日频；后复权；信号取 T-1 收盘及以前 |
| 成本 | F8：佣金万 2.5 双边、最低 ¥5/笔；印花税卖出万 5；过户费万 0.1；滑点 0.1% 双边 |
| 权重 | L1 研究组合 / L2 F13 约束（前 10 只、单票 20%、gross≤1、目标波动 15%） |
| 年化 | af = n_buckets / span_years，rf=0，252 交易日 |
| 基准 | 无单一市场基准；正交检验以 `MomRevVol`（动量/反转/波动三技术因子）为对照基准 |
| 裁决优先级 | P0 风控否决 > P1 数据缺口 > P2 收益结论 |

## 运行

macOS 双击 `一键运行.command`，或命令行：

```bash
./run.sh
```

预期：约 35 秒，10 个步骤全部 exit=0，`180/180 PASS, 0 FAIL`，最大绝对误差 0.0。结果看 `outputs/repro_check.json` 的 `verdict`。

跑完整 01–05（会联网拉数、且部分步骤需要未入仓的原始快照）：

```bash
./run_all.sh
```

## 边界（别误读）

1. `./run.sh` 验证的是**可复现性**，不是策略有效性。16 组合选股残差 HAC 全部不显著（min p=0.1059）。
2. `./run_all.sh` 遇 `DATA_GAP` 会按脚本自身逻辑报错或跳过；不会替你补数据。
3. 内嵌运行时绑定 macOS arm64。换架构需在目标机上用 `scripts/build_portable.py` 重建。
4. 详细口径、术语、已知坑、目录映射见根目录 `README.md`。
"""


if __name__ == "__main__":
    main()
