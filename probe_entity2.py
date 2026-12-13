"""实体识别可行性测量（改进版）：
  1) 注册名从 XBRL dei:EntityRegistrantName 取（不依赖封面页排版）
  2) 匹配忽略大小写（"Cboe's" 也要命中）
  3) ticker 匹配排除单/双字母与常用词，避免 "A / IT / ON / ALL / CAT" 之类误命中
"""
import html
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

PAT = re.compile(rb'EntityRegistrantName"[^>]*>([^<]{2,160})<', re.I)
COMMON = {"A", "ALL", "ON", "IT", "SO", "KEY", "CAT", "T", "V", "C", "D", "K", "M", "F", "J",
          "BA", "GE", "PG", "HD", "LOW", "FAST", "NOW", "WELL", "SEE", "ARE", "AM", "AN", "BE",
          "DO", "GO", "HE", "IF", "IN", "IS", "ME", "MY", "NO", "OF", "OR", "TO", "UP", "US", "WE"}
SUFFIX = re.compile(r",?\s*(Inc\.?|Incorporated|Corp\.?|Corporation|Company|Co\.?|L\.?P\.?|plc|"
                    r"PLC|Group|Holdings?|The|N\.?V\.?|S\.?A\.?|Ltd\.?|Limited|Technologies|"
                    r"International|Industries|Enterprises|Systems|Brands|Resources|Solutions)\b", re.I)


def load_names():
    out = {}
    for f in sorted(Path("D:/RAG/data/finder/10k").glob("*.html")):
        raw = f.read_bytes()
        m = PAT.search(raw)
        if m:
            out[f.stem] = html.unescape(m.group(1).decode("utf-8", "ignore")).replace("\xa0", " ").strip()
    return out


def main():
    names = load_names()
    json.dump(names, open("names.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"注册名 {len(names)}/497")

    tickers = sorted(names)
    amb = {t for t in tickers if t in COMMON or len(t) <= 2}
    safe = [t for t in tickers if t not in amb]
    alias = {}
    for t, n in names.items():
        core = SUFFIX.sub("", n).strip(" ,.")
        a = {n.lower()}
        if len(core) >= 4:
            a.add(core.lower())
        first = core.split()[0] if core.split() else ""
        # 首个词（Cboe / Apple / Abbott）——常识别名的主力，需 ≥5 字符避免 "United/General"
        if len(first) >= 5 and first.lower() not in {"united", "general", "american", "national",
                                                    "international", "first", "pacific", "atlantic",
                                                    "global", "standard", "advanced", "applied",
                                                    "central", "eastern", "western", "northern"}:
            a.add(first.lower())
        alias[t] = a

    name_res = {t: [re.compile(r"(?<![A-Za-z])" + re.escape(x) + r"(?![A-Za-z])", re.I) for x in a]
                for t, a in alias.items()}

    tk = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, safe), key=len, reverse=True)) + r")(?![A-Za-z])")
    rows = pq.ParquetFile("finder.parquet").read().to_pylist()

    st = Counter()
    multi = []
    for r in rows:
        q = r["text"]
        t_hit = set(tk.findall(q))
        n_hit = {t for t, rs in name_res.items() if any(rx.search(q) for rx in rs)}
        both = t_hit & n_hit
        allhit = t_hit | n_hit
        if not allhit:
            st["none"] += 1
        elif len(allhit) == 1:
            st["one"] += 1
            if t_hit and n_hit:
                st["agree"] += 1
            elif t_hit:
                st["ticker_only"] += 1
            else:
                st["name_only"] += 1
        else:
            st["multi"] += 1
            multi.append((sorted(allhit), q))

    n = len(rows)
    print(f"\n5,703 题实体定位：")
    print(f"  唯一命中     {st['one']:5d}  {100*st['one']/n:5.1f}%   （ticker+名一致 {st['agree']}｜仅ticker {st['ticker_only']}｜仅名 {st['name_only']}）")
    print(f"  命中多个      {st['multi']:5d}  {100*st['multi']/n:5.1f}%   ← 需歧义消解，不能硬过滤")
    print(f"  完全无命中    {st['none']:5d}  {100*st['none']/n:5.1f}%")
    print(f"  歧义 ticker   {len(amb)} 个（单/双字母或常用词）：{sorted(amb)[:20]}")
    print("\n多命中样例：")
    for ts, q in multi[:5]:
        print(f"  {ts} ← {q[:75]}")


if __name__ == "__main__":
    main()
