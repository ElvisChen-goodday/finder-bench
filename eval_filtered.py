"""软过滤 + 负向页过滤 的 A/B：同一批 100 题，比较 hit@k。

A 臂：纯稠密（现状）
B 臂：cos + 0.08·[页属于目标报告] − 0.10·[页是 EXHIBITS/TOC/SIGNATURES/封面]

指标与 eval_content.py 完全一致（参考数字覆盖 ≥60%，single / union 两口径），可直接对比。
"""
import json
import re
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

import entity as E

NUM = re.compile(r"-?\d[\d,]*\.?\d+")
NEG = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)


def main(n=100, k=5, thr=0.6, bonus=0.08, pen=0.10):
    import search as S

    d = S.load()
    ents = E.Entity()
    meta = d["meta"]
    pages = d["pages"]
    V = d["vecs"]

    # 预计算：负向页标记
    neg = np.zeros(len(meta), dtype=bool)
    for i, p in enumerate(pages):
        t = p["text"]
        if NEG.search(t) or (p["n_tables"] == 0 and len(t) < 900):
            neg[i] = True
    print(f"负向页 {neg.sum():,}/{len(meta):,}（{100*neg.sum()/len(meta):.1f}%）")

    tick_index = {}
    for i, m in enumerate(meta):
        tick_index.setdefault(m["ticker"], []).append(i)
    tick_arr = {t: np.array(v, dtype=np.int32) for t, v in tick_index.items()}

    rows = pq.ParquetFile("finder.parquet").read().to_pylist()[:n]
    res = {"A": Counter(), "B": Counter()}
    ent_stat = Counter()
    gain_rank = []

    for r in rows:
        q = r["text"]
        refs = r["references"] or []
        want = set()
        for x in refs:
            want |= set(NUM.findall(x if isinstance(x, str) else x.get("text", "")))
        if not want:
            continue

        qv = S.embed([q])[0]
        base = (V.astype(np.float32) @ qv)

        # A 臂
        topA = np.argsort(-base)[:k]
        # B 臂
        sc = base.copy()
        hit, how = ents.find(q)
        hit = {t for t in hit if t in tick_arr}
        ent_stat[how or "none"] += 1
        if hit:
            idx = np.concatenate([tick_arr[t] for t in hit])
            sc[idx] += bonus
        sc[neg] -= pen
        topB = np.argsort(-sc)[:k]

        def cov(idxs):
            w = set()
            per = []
            cum = []
            for i in idxs:
                got = set(NUM.findall(pages[i]["text"]))
                w |= got
                per.append(len(want & got) / len(want))
                cum.append(len(want & w) / len(want))
            return per, cum

        for arm, top in (("A", topA), ("B", topB)):
            per, cum = cov(top)
            for K in (1, 3):
                K2 = min(K, len(per))
                if any(c >= thr for c in per[:K2]):
                    res[arm][f"single@{K}"] += 1
                if cum[K2 - 1] >= thr:
                    res[arm][f"union@{K}"] += 1
            res[arm]["single@5"] += any(c >= thr for c in per)
            res[arm]["union@5"] += cum[-1] >= thr

        # 首个可覆盖页的排名变化
        ra = next((i + 1 for i, c in enumerate(cov(topA)[0]) if c >= thr), 99)
        rb = next((i + 1 for i, c in enumerate(cov(topB)[0]) if c >= thr), 99)
        gain_rank.append(rb - ra)

    tot = len([r for r in rows if r["references"]])
    print(f"\nn={tot}｜thr={thr:.0%}｜bonus +{bonus}｜penalty −{pen}")
    print(f"实体识别：{dict(ent_stat)}")
    print(f"\n{'指标':12s}{'A 纯稠密':>12s}{'B 软过滤':>12s}{'Δ':>8s}")
    for key in ("single@1", "single@3", "single@5", "union@1", "union@3", "union@5"):
        a, b = res["A"][key], res["B"][key]
        print(f"{key:12s}{100*a/tot:11.1f}%{100*b/tot:11.1f}%{100*(b-a)/tot:+7.1f}")
    better = sum(1 for x in gain_rank if x < 0)
    worse = sum(1 for x in gain_rank if x > 0)
    print(f"\n逐题首个命中页排名：改善 {better}｜变差 {worse}｜不变 {tot-better-worse}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 100, 5, float(a[1]) if len(a) > 1 else 0.6,
         float(a[2]) if len(a) > 2 else 0.08, float(a[3]) if len(a) > 3 else 0.10)
