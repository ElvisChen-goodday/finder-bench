"""EDGAR 10-K HTML → 保留表格结构的页级 markdown（A15 口径）。

与 A15 一致的三个约定：
  1. 表格渲染成 GFM pipe 表（表头 + 分隔行 + 数据行），**不句化、不拍平**
  2. 单元格内文本直接相连（`1,445` + `.1` → `1,445.1`），单元格间用 `|` 分隔
  3. 页 = 约 3,600 字符（A15 页中位 3,823），**不切断表格**

用法：
  python html2pages.py --zip 10-k.zip          # 官方发布就是 zip，直接跑
  python html2pages.py 10-k                    # 已解压：给 HTML 目录
  python html2pages.py 10-k --limit 5          # 冒烟：只处理前 5 份
输出：pages.jsonl  {doc_id, ticker, year, page, nchars, n_tables, text}（--out 可改）
"""
import argparse
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import lxml.html as LH

TARGET = 3600
SKIP = {"script", "style", "head", "meta", "link"}
BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"}


def cell_text(el):
    """单元格内：文本直接相连（不插空格），保留小数/千分位。"""
    parts = []
    for t in el.itertext():
        if t:
            parts.append(t)
    s = "".join(parts)
    s = s.replace("\xa0", " ").replace("\u200b", "").replace("|", "\\|")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    return s.strip()


def table_md(tbl):
    rows = tbl.findall(".//tr")
    if not rows:
        return ""
    grid = []
    for tr in rows:
        cells = [c for c in tr if isinstance(c.tag, str) and c.tag.lower() in ("td", "th")]
        vals = [cell_text(c) for c in cells]
        if not any(vals):
            continue
        # 用 colspan 占位
        out = []
        for c, v in zip(cells, vals):
            span = 1
            try:
                span = int(c.get("colspan") or 1)
            except ValueError:
                span = 1
            out.append(v)
            out.extend([""] * (min(span, 6) - 1))
        grid.append(out)
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    # 删掉全空列（EDGAR 用空 <td> 做布局留白）
    keep = [c for c in range(width) if any(r[c].strip() for r in grid)]
    if not keep:
        return ""
    grid = [[r[c] for c in keep] for r in grid]
    width = len(keep)
    head = grid[0]
    if all(h == "" for h in head) and len(grid) > 1:
        head = grid[1]
        body = grid[2:]
    else:
        body = grid[1:]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "---|" * width]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _hidden(el):
    """XBRL 头/隐藏块：display:none、visibility:hidden、ix:header。"""
    if not isinstance(el.tag, str):
        return False
    if "header" in el.tag.lower():
        return True
    st = (el.get("style") or "").replace(" ", "").lower()
    if "display:none" in st or "visibility:hidden" in st:
        return True
    if (el.get("hidden") is not None) or (el.get("aria-hidden") or "") == "true":
        return True
    return False


def blocks_of(path):
    try:
        doc = LH.fromstring(path.read_bytes())
    except Exception:
        return []
    body = doc.body if doc.body is not None else doc
    out = []

    for el in body.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.lower()
        if tag in SKIP or _hidden(el) or any(_hidden(a) for a in el.iterancestors()):
            continue
        if tag == "table":
            md = table_md(el)
            if md and len(md) >= 40:
                out.append(("table", md))
        elif tag in BLOCK:
            # 跳过 table 内部与纯容器（含子块的 div 由子元素处理）
            if any(isinstance(a.tag, str) and a.tag.lower() == "table"
                   for a in el.iterancestors()):
                continue
            kids = [k for k in el if isinstance(k.tag, str) and k.tag.lower() in BLOCK | {"table"}]
            if kids and tag == "div":
                continue
            txt = cell_text(el)
            if len(txt) >= 30:
                out.append(("text", txt))
    return out


def split_table(md, target=TARGET):
    """超大表按行拆开，每块重复表头。"""
    lines = md.split("\n")
    if len(lines) < 3:
        return [md]
    head, body = lines[:2], lines[2:]
    out, cur, curlen = [], [], len(head[0]) + len(head[1])
    for ln in body:
        if cur and curlen + len(ln) > target:
            out.append("\n".join(head + cur))
            cur, curlen = [], len(head[0]) + len(head[1])
        cur.append(ln)
        curlen += len(ln)
    if cur:
        out.append("\n".join(head + cur))
    return out


def paginate(blocks, target=TARGET):
    pages, cur, curlen, ntbl = [], [], 0, 0
    for kind, txt in blocks:
        if kind == "table" and len(txt) > 2 * target:
            for piece in split_table(txt, target):
                if cur:
                    pages.append(("\n\n".join(cur), ntbl))
                    cur, curlen, ntbl = [], 0, 0
                pages.append((piece, 1))
            continue
        L = len(txt) + 2
        if cur and curlen + L > target and not (kind == "table" and curlen < target * 0.6):
            pages.append(("\n\n".join(cur), ntbl))
            cur, curlen, ntbl = [], 0, 0
        cur.append(txt)
        curlen += L
        ntbl += kind == "table"
    if cur:
        pages.append(("\n\n".join(cur), ntbl))
    return pages


def main():
    ap = argparse.ArgumentParser(
        description="Split EDGAR 10-K HTML into page-level records (one JSON line per page).")
    ap.add_argument("dir", nargs="?", default=None,
                    help="directory of .html filings (positional; default '.')")
    ap.add_argument("--zip", dest="zip_path", default=None,
                    help="a .zip of the filings, as the FinDER release ships it; "
                         "extracted to a temporary directory")
    ap.add_argument("--out", default="pages.jsonl", help="output file (default pages.jsonl)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N filings — use for a smoke test")
    a = ap.parse_args()

    if a.zip_path:
        if not os.path.exists(a.zip_path):
            ap.error(f"--zip {a.zip_path} does not exist")
        root = Path(tempfile.mkdtemp(prefix="finder_10k_"))
        with zipfile.ZipFile(a.zip_path) as z:
            z.extractall(root)
        print(f"解压 {a.zip_path} → {root}")
    else:
        root = Path(a.dir or ".")
    if not root.exists():
        ap.error(f"HTML directory not found: {root}")

    limit = a.limit
    htmls = sorted(list(root.rglob("*.html")) + list(root.rglob("*.htm")))
    if limit:
        htmls = htmls[:limit]
    print(f"HTML {len(htmls)}｜root {root}")
    st = {"files": 0, "pages": 0, "chars": 0, "tbl_pages": 0}
    with Path(a.out).open("w", encoding="utf-8") as f:
        for i, p in enumerate(htmls, 1):
            stem = p.stem
            parts = stem.split("_")
            ticker = parts[0] if parts else stem
            year = parts[1] if len(parts) > 1 else ""
            bl = blocks_of(p)
            pgs = paginate(bl)
            for j, (txt, nt) in enumerate(pgs):
                f.write(json.dumps({"doc_id": f"{stem}#p{j}", "ticker": ticker, "year": year,
                                    "page": j, "nchars": len(txt), "n_tables": nt,
                                    "text": txt}, ensure_ascii=False) + "\n")
                st["pages"] += 1
                st["chars"] += len(txt)
                st["tbl_pages"] += nt > 0
            st["files"] += 1
            if i % 50 == 0:
                print(f"  {i}/{len(htmls)}｜页 {st['pages']:,}", flush=True)
    print(f"完成：文件 {st['files']}｜页 {st['pages']:,}｜字符 {st['chars']/1e6:.1f}M"
          f"｜含表页 {st['tbl_pages']:,}（{100*st['tbl_pages']/max(st['pages'],1):.1f}%）")


if __name__ == "__main__":
    main()
