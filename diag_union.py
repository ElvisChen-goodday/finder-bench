"""稠密 ∪ 词法 的候选池覆盖率：词法路到底能补多少。

对每题比较：
  dense   : 稠密 top-K（含 ticker 软加分 0.15）
  lex     : 稀有词 AND 候选（df≤MAXDF，覆盖 ≥RATIO 的选择性词）
  union   : 两者并集
"""
import json
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

NUMR = re.compile(r"-?\d[\d,]*\.?\d+")
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{3,}")
STOP = set("""that this with from have has had been being were was are will would could should their there
than then them they these those into over under about above below after before during while where when
what which whose whom each other some such only also more most less least very much many both either
neither because since although though unless until whether within without across between among against
""".split())


def main(n=200, K=60, maxdf=500, ratio=0.6):
    import entity as E
    import search as S

    items = [json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")][:n]
    pages = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
    pnums = pickle.loads(open("page_nums.pkl", "rb").read())
    d = S.load()
    meta, V = d["meta"], d["vecs"]
    ents = E.Entity()
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}

    qvocab, qterms = set(), []
    for it in items:
        t = {w.lower() for w in WORD.findall(it["text"])} - STOP
        qterms.append((it, t))
        qvocab |= t
    post = defaultdict(list)
    for i, p in enumerate(pages):
        words = {w.lower() for w in WORD.findall(p["text"][:20000])}
        for w in qvocab & words:
            post[w].append(i)
    print(f"倒排：{len(post)} 词｜posting {sum(len(v) for v in post.values()):,}", flush=True)

    tot = 0
    c_dense = c_lex = c_union = 0
    add = 0
    for it, terms in qterms:
        want = set()
        for r in it["references"]:
            want |= set(NUMR.findall(r if isinstance(r, str) else r.get("text", "")))
        if not want:
            continue
        tot += 1

        qv = S.embed([it["text"]])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(it["text"])
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        dense = set(int(i) for i in np.argsort(-sc)[:K])

        sel = [t for t in terms if 2 <= len(post.get(t, [])) <= maxdf]
        lex = set()
        if sel:
            cnt = defaultdict(int)
            for t in sel:
                for i in post[t]:
                    cnt[i] += 1
            need = max(1, int(round(ratio * len(sel))))
            lex = {i for i, c in cnt.items() if c >= need}

        cov = lambda i: len(want & pnums[i]) / len(want) >= 0.6
        hd = any(cov(i) for i in dense)
        hl = any(cov(i) for i in lex)
        hu = any(cov(i) for i in dense | lex)
        c_dense += hd
        c_lex += hl
        c_union += hu
        if hu and not hd:
            add += 1

    print(f"\nn={tot}｜K={K}｜maxdf={maxdf}｜ratio={ratio}")
    print(f"  dense : {100*c_dense/tot:5.1f}%")
    print(f"  lex   : {100*c_lex/tot:5.1f}%")
    print(f"  union : {100*c_union/tot:5.1f}%   （dense 独有缺失被补回 {add} 题，+{100*add/tot:.1f}pp）")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 200, int(a[1]) if len(a) > 1 else 60,
         int(a[2]) if len(a) > 2 else 500, float(a[3]) if len(a) > 3 else 0.6)
