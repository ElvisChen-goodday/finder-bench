"""量一下：5,703 题里有多少能定位到具体报告（ticker / 公司名），以及别名歧义有多大。"""
import json
import re
from collections import Counter
from pathlib import Path

P = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
by_doc = {}
for p in P:
    by_doc.setdefault(p["ticker"], []).append(p)

SUFFIX = re.compile(r",?\s*(Inc\.?|Incorporated|Corp\.?|Corporation|Company|Co\.?|L\.?P\.?|"
                    r"plc|PLC|Group|Holdings|Holding|The|N\.?V\.?|S\.?A\.?|Ltd\.?|Limited|"
                    r"Technologies|International|Industries|Enterprises|Systems)\b", re.I)


def company_name(ticker):
    """从封面页找 '(Exact Name of Registrant...)' 后面那行。"""
    pages = sorted(by_doc.get(ticker, []), key=lambda x: x["page"])[:2]
    for p in pages:
        t = p["text"]
        m = re.search(r"Exact Name of Registrant[^\n]*\n+(.+)", t)
        if m:
            name = m.group(1).strip()
            name = re.sub(r"\s*\|\s*", " ", name).strip()
            if 3 < len(name) < 90:
                return name
    return None


def main():
    rows = json.loads(json.dumps(__import__("pyarrow.parquet", fromlist=["x"])
                                 .ParquetFile("finder.parquet").read().to_pylist()))
    tickers = sorted(by_doc)
    names = {t: company_name(t) for t in tickers}
    got = {t: n for t, n in names.items() if n}
    print(f"报告 {len(tickers)}｜取到公司名 {len(got)}")

    # 别名：全名 + 去掉后缀后的主体
    alias = {}
    for t, n in got.items():
        core = SUFFIX.sub("", n).strip(" ,.")
        alias[t] = {n.lower(), core.lower()} if len(core) >= 4 else {n.lower()}

    # 歧义检查：ticker 本身是英文常用词 / 单字母
    COMMON = {"A", "ALL", "ON", "IT", "SO", "KEY", "CAT", "T", "V", "C", "D", "K", "M", "F",
              "BA", "GE", "PG", "HD", "LOW", "FAST", "NOW", "WELL", "SEE", "ARE", "AM", "AN"}
    amb = [t for t in tickers if t in COMMON or len(t) == 1]
    print(f"疑似歧义 ticker（常用词/单字母）: {len(amb)} 个 → {amb[:15]}")

    tk = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, tickers), key=len, reverse=True)) + r")(?![A-Za-z])")
    stat = Counter()
    cat = Counter()
    no_entity = []
    for r in rows:
        q = r["text"]
        low = q.lower()
        hit_t = bool(tk.search(q))
        hit_n = any(a in low for s in alias.values() for a in s)
        if hit_t and hit_n:
            stat["both"] += 1
        elif hit_t:
            stat["ticker_only"] += 1
        elif hit_n:
            stat["name_only"] += 1
        else:
            stat["none"] += 1
            no_entity.append((r["category"], q))
        cat[r["category"]] += 1

    n = len(rows)
    print(f"\n5,703 题定位能力：")
    for k in ("both", "ticker_only", "name_only", "none"):
        print(f"  {k:12s} {stat[k]:5d}  {100*stat[k]/n:5.1f}%")
    print(f"  可定位合计   {stat['both']+stat['ticker_only']+stat['name_only']:5d}"
          f"  {100*(stat['both']+stat['ticker_only']+stat['name_only'])/n:5.1f}%")

    print(f"\n未定位题的类别分布（前 6）：")
    for c, v in Counter(c for c, _ in no_entity).most_common(6):
        print(f"  {c:22s} {v:5d}  {100*v/n:5.1f}%")
    print("\n未定位样例：")
    for c, q in no_entity[:6]:
        print(f"  [{c}] {q[:80]}")


if __name__ == "__main__":
    main()
