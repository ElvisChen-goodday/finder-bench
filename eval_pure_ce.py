"""448 论述题：RRF 融合 vs 纯 CE 排序（同一候选池、同一 CE 分数）。

沿用 eval_mcnemar 的金标定义（references 探针唯一命中），保证与既有数字可比。
"""
import argparse
import collections
import json
import re
import time

import numpy as np

import entity as E
import search as S
from eval_rerank import NEG, ce_scores, load_ce, probes

CFG_MODELS = {"narrative": ("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base"),
              "base": ("D:/RAG/table_qa/models/qwen3_reranker_base", None),
              "number": ("D:/RAG/table_qa/models/qwen3_reranker_number", None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="test_locked.jsonl")
    ap.add_argument("--models", default="narrative,base")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    import torch

    loaded = {m: load_ce(*CFG_MODELS[m]) for m in a.models.split(",")}
    print(f"[CE] {list(loaded)} loaded", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    npages = [re.sub(r"[^a-z0-9]", "", p["text"].lower()) for p in pages]
    ents = E.Entity()
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])

    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    rec = {m: {"rrf": {1: 0, 3: 0, 5: 0}, "ce": {1: 0, 3: 0, 5: 0}} for m in loaded}
    rows = []
    n_gold, t0 = 0, time.time()

    for k, it in enumerate(items, 1):
        ref = it["references"][0] if it.get("references") else ""
        ref = ref if isinstance(ref, str) else ref.get("text", "")
        ps = probes(ref)
        if not ps:
            continue
        qv = S.embed([it["text"]])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(it["text"])
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10

        cand_gold = set(int(i) for i in np.argsort(-sc)[:200])
        for t in hit:
            cand_gold |= set(int(i) for i in tick[t])
        cnt = collections.Counter()
        for i in cand_gold:
            c = sum(1 for p in ps if p in npages[i])
            if c:
                cnt[i] = c
        if not cnt:
            continue
        best = max(cnt.values())
        top = [i for i, c in cnt.items() if c == best]
        if len(top) != 1:
            continue
        gold = top[0]
        n_gold += 1

        cand = [int(i) for i in np.argsort(-sc)[:60]]
        texts = [pages[i]["text"] for i in cand]
        row = {"qid": it["qid"], "gold": meta[gold]["doc_id"]}
        for name, (tok, mdl) in loaded.items():
            cs = ce_scores(torch, tok, mdl, it["text"], texts, batch=a.batch)
            cs = {cand[i]: v for i, v in cs.items()}
            coarse = {p: r for r, p in enumerate(cand)}
            ce_rank = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + ce_rank[p]) for p in cs}
            for mode, order in (("rrf", [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])]),
                                ("ce", [p for p, _ in sorted(cs.items(), key=lambda x: -x[1])])):
                r = order.index(gold) + 1 if gold in order else 999
                row[f"{name}_{mode}"] = r
                for K in (1, 3, 5):
                    rec[name][mode][K] += r <= K
        rows.append(row)
        if k % 25 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(items)}｜金标 {n_gold}｜{el/k:.2f}s/题"
                  f"｜eta {(len(items)-k)*el/k/60:.0f} min", flush=True)

    n = n_gold
    print(f"\n有金标页 {n} 题")
    print(f"{'模型/排序':22s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
    for m in loaded:
        for mode in ("rrf", "ce"):
            print(f"{m+'/'+mode:22s}" + "".join(f"{100*rec[m][mode][K]/n:7.1f}%" for K in (1, 3, 5)))
    json.dump({"n_gold": n, "recall": {f"{m}_{md}": {K: rec[m][md][K] / n for K in (1, 3, 5)}
                                       for m in loaded for md in ("rrf", "ce")}},
              open("pure_ce_448.json", "w"), indent=1)
    with open("pure_ce_448.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("→ pure_ce_448.json / pure_ce_448.jsonl")


if __name__ == "__main__":
    main()
