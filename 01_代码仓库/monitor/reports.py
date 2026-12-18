# -*- coding: utf-8 -*-
"""报告层：Markdown + HTML 双份报告渲染与落盘。

块模型（blocks）同时驱动两种渲染器，保证 MD 与 HTML 内容一致：
- ("h1"|"h2"|"h3", text)
- ("p", text)                  支持 **加粗** 与 `代码`
- ("table", headers, rows)     rows 为二维字符串列表
- ("list", [items])
- ("gap", text)                DATA_GAP 标注块
- ("judge", text)              【判断】标注块
- ("alert", text)              告警标注块（可信度降级/精度告警）
- ("hr",)
"""
import html as _html
import re
from pathlib import Path

from . import config as C

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
background:#f7f8fa;color:#1f2329;margin:0;padding:24px;line-height:1.65;font-size:14px;}
.wrap{max-width:1020px;margin:0 auto;background:#fff;border:1px solid #e5e7eb;border-radius:10px;
padding:28px 36px;box-shadow:0 1px 3px rgba(16,24,40,.06);}
h1{font-size:20px;margin:0 0 4px;color:#111827;}
h2{font-size:16px;margin:26px 0 10px;padding-bottom:6px;border-bottom:2px solid #eef0f3;color:#111827;}
h3{font-size:14px;margin:18px 0 8px;color:#374151;}
p{margin:8px 0;}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:13px;}
th{background:#f5f7fa;color:#374151;font-weight:600;}
th,td{border:1px solid #e5e7eb;padding:6px 10px;text-align:left;vertical-align:top;}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;}
ul{margin:8px 0;padding-left:22px;}
li{margin:3px 0;}
code{background:#f3f4f6;border:1px solid #e5e7eb;border-radius:4px;padding:0 4px;font-size:12px;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
.gap,.judge,.alert{border-left:4px solid;border-radius:4px;padding:8px 12px;margin:10px 0;font-size:13px;}
.gap{background:#fef2f2;border-color:#dc2626;color:#7f1d1d;}
.judge{background:#fffbeb;border-color:#d97706;color:#78350f;}
.alert{background:#fff1f2;border-color:#e11d48;color:#881337;font-weight:600;}
.meta td:first-child{color:#6b7280;width:150px;}
.footer{margin-top:28px;padding-top:12px;border-top:1px dashed #e5e7eb;color:#9ca3af;font-size:12px;}
"""


def _md_inline(text: str) -> str:
    """Markdown 行内：**bold** → <strong>，`code` → <code>（先转义 HTML）。"""
    t = _html.escape(str(text))
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def render_markdown(doc_title: str, meta: list, blocks: list) -> str:
    lines = [f"# {doc_title}", ""]
    if meta:
        lines.append("| 项 | 值 |")
        lines.append("| --- | --- |")
        for k, v in meta:
            lines.append(f"| {k} | {v} |")
        lines.append("")
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            lines += [f"# {b[1]}", ""]
        elif kind == "h2":
            lines += [f"## {b[1]}", ""]
        elif kind == "h3":
            lines += [f"### {b[1]}", ""]
        elif kind == "p":
            lines += [b[1], ""]
        elif kind == "table":
            headers, rows = b[1], b[2]
            lines.append("| " + " | ".join(str(h) for h in headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
            for r in rows:
                lines.append("| " + " | ".join(str(c) for c in r) + " |")
            lines.append("")
        elif kind == "list":
            lines += [f"- {it}" for it in b[1]] + [""]
        elif kind == "gap":
            lines += [f"> **[DATA_GAP]** {b[1]}", ""]
        elif kind == "judge":
            lines += [f"> **[判断]** {b[1]}", ""]
        elif kind == "alert":
            lines += [f"> **[告警]** {b[1]}", ""]
        elif kind == "hr":
            lines += ["---", ""]
    return "\n".join(lines).rstrip() + "\n"


def render_html(doc_title: str, meta: list, blocks: list, footer: str = "") -> str:
    parts = ['<div class="wrap">', f"<h1>{_md_inline(doc_title)}</h1>"]
    if meta:
        parts.append('<table class="meta">')
        for k, v in meta:
            parts.append(f"<tr><td>{_md_inline(k)}</td><td>{_md_inline(v)}</td></tr>")
        parts.append("</table>")
    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            parts.append(f"<{kind}>{_md_inline(b[1])}</{kind}>")
        elif kind == "p":
            parts.append(f"<p>{_md_inline(b[1])}</p>")
        elif kind == "table":
            headers, rows = b[1], b[2]
            parts.append("<table><thead><tr>")
            parts += [f"<th>{_md_inline(h)}</th>" for h in headers]
            parts.append("</tr></thead><tbody>")
            for r in rows:
                parts.append("<tr>" + "".join(f"<td>{_md_inline(c)}</td>" for c in r) + "</tr>")
            parts.append("</tbody></table>")
        elif kind == "list":
            parts.append("<ul>" + "".join(f"<li>{_md_inline(it)}</li>" for it in b[1]) + "</ul>")
        elif kind in ("gap", "judge", "alert"):
            parts.append(f'<div class="{kind}">{_md_inline(b[1])}</div>')
        elif kind == "hr":
            parts.append("<hr>")
    if footer:
        parts.append(f'<div class="footer">{_md_inline(footer)}</div>')
    parts.append("</div>")
    body = "\n".join(parts)
    return ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{_md_inline(doc_title)}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
            f"{body}\n</body>\n</html>\n")


def save_dual(task_id: str, date: str, hhmm: str, doc_title: str, meta: list, blocks: list,
              footer: str = "") -> tuple:
    """落盘 MD + HTML 双份报告，返回 (md_path, html_path)。"""
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = C.REPORTS_DIR / f"{date}_{hhmm}_{task_id}.md"
    html_path = C.REPORTS_DIR / f"{date}_{hhmm}_{task_id}.html"
    md_path.write_text(render_markdown(doc_title, meta, blocks), encoding="utf-8")
    html_path.write_text(render_html(doc_title, meta, blocks, footer), encoding="utf-8")
    return md_path, html_path
