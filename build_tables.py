"""把 pages.jsonl 的 GFM 表规范化成结构化表（移植 A15 build_finlongdoc_corpus 的 6 条规则）。

  1. 多级表头：数据行之前的"无数字行"（≤3 行）按列拼接成列名
  2. 合并单元格：首列为空 → 继承上一行标签，标 inherited
  3. 单位识别：(in thousands)/(in millions) → unit_scale
  4. 脏数值：$ / 千分位 / (1,234) / % / — / – / nm / N/A / 377.0(a) / 1,425-1,500
  5. 分隔行识别；单表块要求 ≥2 行
  6. 存结构化 rows[{label, inherited, cells[{col, raw, num}]}]

输出：tables_structured.jsonl  {doc_id, page, ticker, tables:[...]}
      rowlabels.jsonl          {doc_id, page, labels:[...]}    （检索用）
"""
import json
import re
from pathlib import Path

SEP = re.compile(r"^\|[\s\-|:]+\|?$")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FOOT = re.compile(r"\((?:[0-9]{1,2}|[a-z])\)\s*$")
DATE_PAT = re.compile(
    r"^\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\s*$", re.I)
FORM_PAT = re.compile(r"^\d{1,2}-[KQA]$", re.I)
SCALE_PAT = [(re.compile(r"in\s+thousands", re.I), 1_000),
             (re.compile(r"in\s+millions", re.I), 1_000_000),
             (re.compile(r"in\s+billions", re.I), 1_000_000_000),
             (re.compile(r"\$\s*in\s+thou", re.I), 1_000)]


def to_num(s):
    if not s:
        return None
    t = s.strip().replace("\u00a0", " ")
    if t in {"—", "–", "-", "nm", "N/A", "n/a", "", "%"}:
        return None
    t = FOOT.sub("", t).strip()
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    t = t.replace("$", "").replace("%", "").replace(" ", "")
    m = re.fullmatch(r"(-?\d[\d,]*(?:\.\d+)?)\s*[-–]\s*(-?\d[\d,]*(?:\.\d+)?)", t)
    if m:
        a = float(m.group(1).replace(",", ""))
        b = float(m.group(2).replace(",", ""))
        v = (a + b) / 2
    else:
        t2 = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t2):
            return None
        v = float(t2)
    return -v if neg else v


def has_num(cell):
    return bool(NUM.search(cell.replace(",", "")))


def split_cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.replace("\\|", "|").strip() for c in s.split("|")]


def unit_scale_of(texts):
    for t in texts:
        for pat, sc in SCALE_PAT:
            if pat.search(t):
                return sc
    return 1


def parse_block(block):
    rows = [split_cells(l) for l in block if not SEP.match(l.strip())]
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    hdr = []
    while rows and len(hdr) < 3 and not any(has_num(c) for c in (rows[0][1:] or rows[0])):
        hdr.append(rows.pop(0))
    if not hdr:
        hdr = [rows.pop(0)]
    ncol = max(len(r) for r in hdr + rows)
    header = []
    for j in range(ncol):
        parts = []
        for hr in hdr:
            if j < len(hr) and hr[j].strip() and hr[j].strip() not in parts:
                parts.append(hr[j].strip())
        header.append(" ".join(parts))
    scale = unit_scale_of(header + [c for hr in hdr for c in hr])
    out, prev, skipped, failed = [], "", 0, 0
    for r in rows:
        if r and r[0].strip():
            label, inherited = r[0].strip(), False
            prev = label
        else:
            label, inherited = prev, True
        cells = []
        for j in range(1, min(len(r), ncol)):
            raw = r[j].strip()
            if not raw:
                continue
            num = to_num(raw)
            if num is None:
                rs = raw
                if (re.search(r"\d", rs) and len(rs) <= 24
                        and not DATE_PAT.match(rs) and not FORM_PAT.match(rs)):
                    failed += 1
                else:
                    skipped += 1
                continue
            cells.append({"col": header[j] if j < len(header) else f"col{j}", "raw": raw, "num": num})
        if cells:
            out.append({"label": label, "inherited": inherited, "cells": cells})
    if not out:
        return None
    return {"header": header, "unit_scale": scale, "rows": out}


def parse_page(text):
    tables, i = [], 0
    lines = text.split("\n")
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            blk = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                blk.append(lines[i])
                i += 1
            if len(blk) >= 2:
                t = parse_block(blk)
                if t:
                    tables.append(t)
        else:
            i += 1
    return tables


def main():
    fout = Path("tables_structured.jsonl").open("w", encoding="utf-8")
    lout = Path("rowlabels.jsonl").open("w", encoding="utf-8")
    st = {"pages": 0, "tables": 0, "rows": 0, "inherited": 0, "labels": 0}
    for line in open("pages.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if not p["n_tables"]:
            continue
        ts = parse_page(p["text"])
        if not ts:
            continue
        st["pages"] += 1
        st["tables"] += len(ts)
        labels = set()
        for t in ts:
            st["rows"] += len(t["rows"])
            st["inherited"] += sum(1 for r in t["rows"] if r["inherited"])
            labels |= {r["label"] for r in t["rows"] if r["label"]}
        st["labels"] += len(labels)
        rec = {"doc_id": p["doc_id"], "page": p["page"], "ticker": p["ticker"], "tables": ts}
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        lout.write(json.dumps({"doc_id": p["doc_id"], "page": p["page"],
                               "labels": sorted(labels)}, ensure_ascii=False) + "\n")
    fout.close()
    lout.close()
    print(json.dumps(st, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
