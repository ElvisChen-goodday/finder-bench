"""本地预处理：为 448 论述题生成三种候选池（稠密60 / 稠密100 / 稠密60∪实体域BM25）。

远端只做 CE 打分，不用装 BGE-M3。
输出 prep_pools.jsonl: {qid, gold, pools:{dense60,dense100,union}}
"""
import collections
import json
import re
import time

import numpy as np

import entity as E
import search as S
from eval_rerank import NEG, probes
from pilot_a15 import bm25, norm_query

if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description="Build candidate pools (dense60 / dense100 / union) for the narrative questions.").parse_args()

items = [json.loads(l) for l in open("test_locked.jsonl", encoding="utf-8")]
S.encoder()
d = S.load()
meta, pages, V = d["meta"], d["pages"], d["vecs"]
npages = [re.sub(r"[^a-z0-9]", "", p["text"].lower()) for p in pages]

ents = E.Entity()
tick = {}
for i, m in enumerate(meta):
    tick.setdefault(m["ticker"], []).append(i)
tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                for p in pages])

out = open("prep_pools.jsonl", "a", encoding="utf-8")
done = set()
try:
    for line in open("prep_pools.jsonl", encoding="utf-8"):
        done.add(json.loads(line)["qid"])
except FileNotFoundError:
    pass
if done:
    print(f"续跑：已完成 {len(done)}", flush=True)
n_gold = 0
t0 = time.time()
for k, it in enumerate(items, 1):
    if it["qid"] in done:
        continue
    ref = it["references"][0] if it.get("references") else ""
    ref = ref if isinstance(ref, str) else ref.get("text", "")
    ps = probes(ref)
    qv = S.embed([it["text"]])[0]
    sc = V.astype(np.float32) @ qv
    hit, _ = ents.find(it["text"])
    hit = [t for t in hit if t in tick]
    if hit:
        sc[np.concatenate([tick[t] for t in hit])] += 0.15
    sc[bad] -= 0.10

    # 金标页（与 eval_pure_ce 完全一致）
    gold = None
    if ps:
        cand_gold = set(int(i) for i in np.argsort(-sc)[:200])
        for t in hit:
            cand_gold |= set(int(i) for i in tick[t])
        cnt = collections.Counter()
        for i in cand_gold:
            c = sum(1 for p in ps if p in npages[i])
            if c:
                cnt[i] = c
        if cnt:
            best = max(cnt.values())
            top = [i for i, c in cnt.items() if c == best]
            if len(top) == 1:
                gold = top[0]
    if gold is not None:
        n_gold += 1

    d100 = [int(i) for i in np.argsort(-sc)[:100]]
    d60 = d100[:60]
    pool = [int(i) for t in hit for i in tick[t]] if hit else [int(i) for i in np.argsort(-sc)[:200]]
    b = bm25(norm_query(it["text"]), {p: pages[p]["text"] for p in pool}, pool)
    bm = [pool[j] for j in np.argsort(-b)[:60]]
    union = list(dict.fromkeys(d60 + bm))

    out.write(json.dumps({"qid": it["qid"], "q": it["text"], "gold": gold,
                          "pools": {"dense60": d60, "dense100": d100, "union": union}},
                         ensure_ascii=False) + "\n")
    if k % 50 == 0:
        el = time.time() - t0
        print(f"  {k}/{len(items)}｜金标 {n_gold}｜{el/k:.2f}s/题"
              f"｜eta {(len(items)-k)*el/k/60:.0f} min", flush=True)
out.close()
print(f"完成，金标 {n_gold}/{len(items)} → prep_pools.jsonl")
