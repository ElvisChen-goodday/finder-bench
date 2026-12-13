"""实体识别：ticker（排除歧义）+ 注册名（XBRL dei:EntityRegistrantName），词边界匹配。

只做"软过滤"用，判错也不致命：最坏退化成全局检索。
"""
import html
import json
import os
import re
from pathlib import Path

PAT = re.compile(rb'EntityRegistrantName"[^>]*>(?:<[^>]+>)*([^<]{2,160})', re.I)
COMMON = {"A", "ALL", "ON", "IT", "SO", "KEY", "CAT", "T", "V", "C", "D", "K", "M", "F", "J",
          "BA", "GE", "PG", "HD", "LOW", "FAST", "NOW", "WELL", "SEE", "ARE", "AM", "AN", "BE",
          "DO", "GO", "HE", "IF", "IN", "IS", "ME", "MY", "NO", "OF", "OR", "TO", "UP", "US", "WE"}
SUFFIX = re.compile(r",?\s*(Inc\.?|Incorporated|Corp\.?|Corporation|Company|Co\.?|L\.?P\.?|plc|"
                    r"PLC|Group|Holdings?|The|N\.?V\.?|S\.?A\.?|Ltd\.?|Limited|Technologies|"
                    r"International|Industries|Enterprises|Systems|Brands|Resources|Solutions)\b", re.I)


def load_names(root=None):
    """Company registrant names, cached in names.json.

    Raises instead of returning an empty table: an empty entity table makes retrieval
    look healthy while silently losing the in-company boost.
    """
    root = Path(root or os.environ.get("FINDER_HTML_DIR", "10-k"))
    cache = Path("names.json")
    if cache.exists():
        got = json.loads(cache.read_text(encoding="utf-8"))
        if len(got) >= 400:
            return got
    files = sorted(root.glob("*.html"))
    if not files:
        raise FileNotFoundError(
            f"no filing HTML under {root.resolve()} and no usable names.json beside the scripts.\n"
            f"  set FINDER_HTML_DIR to the FinDER 10-K tree (see README §5)")
    out = {}
    for f in files:
        m = PAT.search(f.read_bytes())
        if m:
            out[f.stem] = html.unescape(m.group(1).decode("utf-8", "ignore")).replace("\xa0", " ").strip()
    if not out:
        raise ValueError(f"found {len(files)} HTML files under {root.resolve()} but none carried "
                         f"dei:EntityRegistrantName — wrong corpus?")
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


class Entity:
    def __init__(self):
        names = load_names()
        # ticker 全集取索引 meta（497 份），注册名可能缺一部分
        all_tickers = set(names)
        mpath = Path("meta.jsonl")
        if mpath.exists():
            for line in mpath.open(encoding="utf-8"):
                all_tickers.add(json.loads(line)["ticker"])
        self.tickers = sorted(all_tickers)
        self.safe = [t for t in self.tickers if t not in COMMON and len(t) > 2]
        alias = {}
        for t, n in names.items():
            core = SUFFIX.sub("", n).strip(" ,.")
            a = {n.lower()}
            if len(core) >= 4:
                a.add(core.lower())
            alias[t] = a
        # ticker 本身只有当它==注册名首词时才当别名（CBOE→"Cboe Global…" ✓；TECH→"Bio-Techne" ✗）
        for t in self.safe:
            n = names.get(t)
            if not n:
                continue
            core = SUFFIX.sub("", n).strip(" ,.")
            first = (core.split()[0] if core.split() else "").strip(".,").lower()
            if first == t.lower():
                alias.setdefault(t, set()).add(t.lower())
        self.alias = alias
        self._tk = re.compile(r"(?<![A-Za-z])(" + "|".join(
            sorted(map(re.escape, self.safe), key=len, reverse=True)) + r")(?![A-Za-z])")
        self._nm = {t: [re.compile(r"(?<![A-Za-z])" + re.escape(x) + r"(?![A-Za-z])", re.I) for x in a]
                    for t, a in alias.items()}

    def find(self, q):
        """返回 (命中的 ticker 集合, 命中方式)。"""
        t_hit = set(self._tk.findall(q))
        n_hit = {t for t, rs in self._nm.items() if any(rx.search(q) for rx in rs)}
        return t_hit | n_hit, ("ticker" if t_hit else "") + ("+name" if n_hit else "")


if __name__ == "__main__":
    e = Entity()
    for q in ["Delta in CBOE Data & Access Solutions rev from 2021-23.",
              "Cboe's repurchase costs & the impact of its authorization on cap alloc.",
              "Trend in accrued CapEx for investment pace at LULU.",
              "Tech integration at Nasdaq's data biz vs ICE's Cboe & TSX."]:
        print(e.find(q), "<-", q[:60])
