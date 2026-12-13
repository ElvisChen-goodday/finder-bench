"""融合公式扫参：同一批候选 + 同一 CE 分数，只改融合方式，看 R@k 怎么变。

配置：
  dense        纯稠密排序（对照）
  rrf a=0.5 k=60   现行
  rrf a=0.8 k=60   CE 权重加倍
  rrf a=0.5 k=10   放大秩差
  ce           纯 CE 排序
另报：金标在候选池中时，CE 单独排名是多少（衡量 reranker 自身判别力）。
"""
import json
import pickle
import re

import numpy as np

import entity as E
import search as S

NUMR = re.compile(r"-?[\d,]*\.?\d+")
CFGS = [("dense", None, None), ("rrf a=.5 k=60", 0.5, 60), ("rrf a=.8 k=60", 0.8, 60),
        ("rrf a=.5 k=10", 0.5, 10), ("rrf a=.9 k=60", 0.9, 60), ("ce", None, 0)]

d = S.load()
S.encoder()
meta, pages, V = d["meta"], d["pages"], d["vecs"]
pnums = [set(x.replace(",", "") for x in s)
         for s in pickle.loads(open("page_nums.pkl", "rb").read())]
ents = E.Entity()
tick = {}
for i, m in enumerate(meta):
    tick.setdefault(m["ticker"], []).append(i)
NEGP = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
bad = np.array([bool(NEGP.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                for p in pages])

import torch
from eval_rerank import ce_scores, load_ce

MODELS = {"narrative": ("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base"),
          "number": ("D:/RAG/table_qa/models/qwen3_reranker_number", None)}

items = {json.loads(l)["qid"]: json.loads(l) for l in open("test_num.jsonl", encoding="utf-8")}

# 先固定题目与金标
qs = []
for q, it in items.items():
    want = set()
    for x in it.get("references", []):
        want |= set(y.replace(",", "") for y in NUMR.findall(x if isinstance(x, str) else ""))
    if not want:
        continue
    cov = {i: len(want & pn) / len(want) for i, pn in enumerate(pnums)}
    best = max(cov.values())
    if best < 0.6:
        continue
    gs = [i for i, c in cov.items() if c == best]
    if len(gs) != 1:
        continue
    qs.append((q, it["text"], gs[0]))
print(f"评测题 {len(qs)}", flush=True)

# 预计算候选池
cands = {}
for q, text, gold in qs:
    qv = S.embed([text])[0]
    sc = V.astype(np.float32) @ qv
    hit, _ = ents.find(text)
    hit = [t for t in hit if t in tick]
    if hit:
        sc[np.concatenate([tick[t] for t in hit])] += 0.15
    sc[bad] -= 0.10
    cands[q] = [int(i) for i in np.argsort(-sc)[:60]]

for name, (path, base) in MODELS.items():
    ce = load_ce(path, base)
    res = {c[0]: {1: 0, 3: 0, 5: 0} for c in CFGS}
    ce_rank_gold = []
    for q, text, gold in qs:
        cand = cands[q]
        cs = ce_scores(torch, *ce, text, [pages[i]["text"] for i in cand], batch=32)
        cs = {cand[i]: v for i, v in cs.items()}
        coarse = {p: r for r, p in enumerate(cand)}
        cr = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
        if gold in cr:
            ce_rank_gold.append(cr[gold] + 1)
        for cname, a, k in CFGS:
            if cname == "dense":
                order = cand
            elif k == 0:
                order = [p for p, _ in sorted(cs.items(), key=lambda x: -x[1])]
            else:
                f = {p: a / (k + coarse[p]) + (1 - a) / (k + cr[p]) for p in cs}
                order = [p for p, _ in sorted(f.items(), key=lambda x: -x[1])]
            if gold in order:
                pos = order.index(gold) + 1
                for K in (1, 3, 5):
                    res[cname][K] += pos <= K
    n = len(qs)
    print(f"\n=== CE = {name} ===")
    for cname, _, _ in CFGS:
        print(f"  {cname:15s} R@1 {100*res[cname][1]/n:5.1f}%  R@3 {100*res[cname][3]/n:5.1f}%"
              f"  R@5 {100*res[cname][5]/n:5.1f}%")
    if ce_rank_gold:
        arr = np.array(ce_rank_gold)
        print(f"  金标 CE 排名（在候选池内时）：中位 {np.median(arr):.0f}｜"
              f"top-5 命中 {100*(arr<=5).mean():.1f}%（这些题里）")
