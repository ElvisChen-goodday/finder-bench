"""ticker 策略对比：软加分 / 硬限域 / 限域∪全库兜底。

对 200 题（有数字金标的 172 题）比较候选池覆盖率与候选页数。
"""
import json
import pickle
import re

import numpy as np

NUMR = re.compile(r"-?\d[\d,]*\.?\d+")
NEG = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)


def main(n=200):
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
    neg = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])

    strat = {"soft60": 0, "scope_all": 0, "scope_all+global30": 0}
    sizes = {"soft60": [], "scope_all": [], "scope_all+global30": []}
    tot = 0

    for it in items:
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
        sc2 = sc.copy()
        if hit:
            sc2[np.concatenate([tick[t] for t in hit])] += 0.15
        sc2[neg] -= 0.10
        cov = lambda idx: any(len(want & pnums[int(i)]) / len(want) >= 0.6 for i in idx)

        soft = np.argsort(-sc2)[:60]
        strat["soft60"] += cov(soft)
        sizes["soft60"].append(len(soft))

        if hit:
            scoped = np.concatenate([tick[t] for t in hit])
            if len(scoped) > 400:                      # 多实体时截断
                sub = sc2[scoped]
                scoped = scoped[np.argsort(-sub)[:400]]
        else:
            scoped = np.argsort(-sc2)[:60]             # 未命中退化为全库
        strat["scope_all"] += cov(scoped)
        sizes["scope_all"].append(len(scoped))

        g30 = np.argsort(-sc2)[:30]
        union = np.union1d(scoped, g30)
        strat["scope_all+global30"] += cov(union)
        sizes["scope_all+global30"].append(len(union))

    print(f"n={tot}")
    print(f"{'策略':24s}{'覆盖':>8s}{'候选页中位':>12s}{'p90':>8s}")
    for k, v in strat.items():
        s = sorted(sizes[k])
        print(f"{k:24s}{100*v/tot:7.1f}%{s[len(s)//2]:12d}{s[int(.9*len(s))]:8d}")


if __name__ == "__main__":
    main()
