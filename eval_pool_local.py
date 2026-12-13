"""本地：三种候选池 + 纯 CE 排序，报 R@1/3/5。

池来自 prep_pools.jsonl（dense60 / dense100 / dense60∪实体域BM25）。
每题对三池并集算一次 CE，再在各池内部排序。
"""
import argparse
import json
import statistics
import time

import torch
from eval_rerank import ce_scores, load_ce

AP = argparse.ArgumentParser()
AP.add_argument("--pages", default="pages.jsonl")
AP.add_argument("--prep", default="prep_pools.jsonl")
AP.add_argument("--batch", type=int, default=32)
AP.add_argument("--limit", type=int, default=0)
AP.add_argument("--model", default="narrative")
a = AP.parse_args()

MODELS = {"narrative": ("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base"),
          "base": ("D:/RAG/table_qa/models/qwen3_reranker_base", None),
          "number": ("D:/RAG/table_qa/models/qwen3_reranker_number", None)}
tok, mdl = load_ce(*MODELS[a.model])
print(f"[CE] {a.model} loaded", flush=True)

texts = [json.loads(l)["text"] for l in open(a.pages, encoding="utf-8")]
rows = [json.loads(l) for l in open(a.prep, encoding="utf-8")]
if a.limit:
    rows = rows[: a.limit]
print(f"页 {len(texts)}｜题 {len(rows)}", flush=True)

POOLS = ["dense60", "dense100", "union"]
rec = {p: {1: 0, 3: 0, 5: 0} for p in POOLS}
sizes = {p: [] for p in POOLS}
detail = []
n_gold, t0 = 0, time.time()

for k, r in enumerate(rows, 1):
    if r["gold"] is None:
        continue
    g, q = r["gold"], r["q"]
    cand = sorted(set().union(*[set(r["pools"][p]) for p in POOLS]))
    sc = ce_scores(torch, tok, mdl, q, [texts[i] for i in cand], batch=a.batch)
    ce = {cand[i]: v for i, v in sc.items()}
    n_gold += 1
    row = {"qid": r["qid"], "gold": g}
    for p in POOLS:
        ids = r["pools"][p]
        order = sorted(ids, key=lambda x: -ce.get(x, 0.0))
        sizes[p].append(len(ids))
        pr = order.index(g) + 1 if g in order else 999
        row[p] = pr
        for K in (1, 3, 5):
            rec[p][K] += pr <= K
    detail.append(row)
    if k % 25 == 0:
        el = time.time() - t0
        print(f"  {k}/{len(rows)}｜金标 {n_gold}｜{el/k:.2f}s/题"
              f"｜eta {(len(rows)-k)*el/k/60:.0f} min", flush=True)

n = max(n_gold, 1)
print(f"\n金标 {n_gold} 题（纯 CE 排序，模型 {a.model}）")
print(f"{'池':12s}{'页数中位':>10s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
for p in POOLS:
    print(f"{p:12s}{statistics.median(sizes[p]):10.0f}"
          + "".join(f"{100*rec[p][K]/n:7.1f}%" for K in (1, 3, 5)))
json.dump({"n_gold": n_gold, "model": a.model,
           "recall": {p: {K: rec[p][K] / n for K in (1, 3, 5)} for p in POOLS}},
          open("pool_result_local.json", "w"), indent=1)
with open("pool_result_local.jsonl", "w", encoding="utf-8") as f:
    for r in detail:
        f.write(json.dumps(r) + "\n")
print("→ pool_result_local.json")
