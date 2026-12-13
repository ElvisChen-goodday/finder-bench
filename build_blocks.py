"""复原 FinDER 的"段落"语料：EDGAR 10-K HTML → 块级单元。

反推依据（论文只写"去标签→切段落"，未给实现）：
  1. references 长度 5–32,767 字符、分布极不规律 → 不是固定长度切分
  2. 42.3% 含财报表标题词、72.5% 含 ≥5 个数字 → 大量是整张表
  3. 对齐 CBOE HTML：一条 reference = "公司名/报表名/期间/单位" 4 个 <p> + 紧随的 <table>
     → 单元 = 表标题段落 + 整张表（HTML 块级元素），而非句子/固定窗口

规则（本实现）：
  - 每个 <table> 成一块：向前吸收**连续**的 <p>（每段 <600 字符，最多 6 段）作为表标题
  - 不在任何 <table> 内的 <p>/<li>/<h1-6> 各自成块；已被吸收为表标题的跳过
  - 单块截断 32,000 字符；丢弃 <20 字符与纯页码块
  - 去重按 xpath（**不能** 用 id(el)：lxml 代理会被回收，id 复用会误判）

输出：corpus.jsonl {doc_id, ticker, year, block, text, nchars, has_table, n_numbers}
"""
import json
import re
import sys
from pathlib import Path

import lxml.html as LH

MAXC = 32000
NUM = re.compile(r"\d[\d,]*\.?\d*")
WS = re.compile(r"[ \t\u00a0]+")
SKIP = {"script", "style", "head", "meta", "link"}


def clean(t):
    t = t.replace("\xa0", " ").replace("\u200b", "")
    t = WS.sub(" ", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def inside_table(el):
    for a in el.iterancestors():
        if isinstance(a.tag, str) and a.tag.lower() == "table":
            return True
    return False


def blocks_of(path):
    try:
        doc = LH.fromstring(path.read_bytes())
    except Exception:
        return []
    body = doc.body if doc.body is not None else doc
    tree = doc.getroottree()
    captured, out = set(), []

    for el in body.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.lower()
        if tag in SKIP:
            continue
        if tag == "table":
            caps = []
            sib, n = el.getprevious(), 0
            while sib is not None and n < 6:
                if isinstance(sib.tag, str) and sib.tag.lower() == "p":
                    txt = clean(sib.text_content())
                    if txt and len(txt) < 600:
                        caps.insert(0, txt)
                        captured.add(tree.getpath(sib))
                        sib, n = sib.getprevious(), n + 1
                        continue
                    break
                if isinstance(sib.tag, str) and sib.tag.lower() in ("a", "b", "span", "i", "font"):
                    sib = sib.getprevious()
                    continue
                break
            tt = clean(el.text_content())
            txt = "\n".join(caps + ([tt] if tt else []))
            if len(txt) >= 20:
                out.append({"text": txt[:MAXC], "has_table": True})
        elif tag in ("p", "li", "h1", "h2", "h3", "h4", "h5", "h6"):
            if inside_table(el) or tree.getpath(el) in captured:
                continue
            txt = clean(el.text_content())
            if len(txt) < 20 or re.fullmatch(r"[\d\s\-–—.]+", txt):
                continue
            out.append({"text": txt[:MAXC], "has_table": False})
    return out


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    htmls = sorted(list(root.rglob("*.html")) + list(root.rglob("*.htm")))
    if limit:
        htmls = htmls[:limit]
    print(f"HTML 文件 {len(htmls)}", flush=True)

    stat = {"files": 0, "blocks": 0, "chars": 0, "tables": 0, "trunc": 0, "empty": 0}
    with Path("corpus.jsonl").open("w", encoding="utf-8") as f:
        for i, p in enumerate(htmls, 1):
            stem = p.stem
            parts = stem.split("_")
            ticker = parts[0] if parts else stem
            year = parts[1] if len(parts) > 1 else ""
            bs = blocks_of(p)
            if not bs:
                stat["empty"] += 1
            for j, b in enumerate(bs):
                f.write(json.dumps({"doc_id": f"{stem}#b{j}", "ticker": ticker, "year": year,
                                    "block": j, "text": b["text"], "nchars": len(b["text"]),
                                    "has_table": b["has_table"],
                                    "n_numbers": len(NUM.findall(b["text"]))},
                                   ensure_ascii=False) + "\n")
                stat["blocks"] += 1
                stat["chars"] += len(b["text"])
                stat["tables"] += b["has_table"]
                stat["trunc"] += len(b["text"]) >= MAXC
            stat["files"] += 1
            if i % 100 == 0:
                print(f"  {i}/{len(htmls)}｜块 {stat['blocks']:,}", flush=True)

    print(f"\n完成：文件 {stat['files']}（空 {stat['empty']}）｜块 {stat['blocks']:,}"
          f"｜字符 {stat['chars']/1e6:.1f}M｜含表块 {stat['tables']:,}｜截断块 {stat['trunc']}",
          flush=True)


if __name__ == "__main__":
    main()
